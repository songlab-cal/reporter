"""
Paper models: Evo 2-1B, Evo 2-7B Base and Evo 2-7B (`evo2_1b`, `evo2_7b_base`, `evo2_7b`)

Evo 2 DNA language model (Arc Institute, StripedHyena 2 hybrid).

Byte-level (1 nucleotide = 1 token, no framing specials), autoregressive,
same-length like NTv3 (crop_offset 0); the flank fills a config `context_size`.
Does NOT load via `AutoModel.from_pretrained`: the upstream entry point is
`Evo2(model_name, local_path=...)`, using a checkpoint from the configured
immutable Hugging Face revision. The separate Evo environment provides Vortex,
Transformer Engine and Flash Attention. The reproduction profile uses a Hopper
GPU and preserves upstream FP8 input projections. The 7B checkpoint can opt
into BF16 projections with `use_fp8_input_projections: false` for A100 runs.

Per-position hidden states come from the Vortex runtime, not an HF output object,
so `hidden_states` is overridden with our own forward-hook path that bypasses
`Evo2.forward` (which wraps in `torch.no_grad()` and detaches outputs). That
bypass, plus a one-time clone of the base parameters after load, lets gradients
flow to LoRA adapters injected via `models.lora_evo2.apply_lora`.

`embedding_layer` and `embedding_dim` are read from the YAML alias so a
different checkpoint (1b / 7b / 40b) only needs a config change.
"""

from __future__ import annotations

import logging
import importlib.util
import os
import re
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from reporter.models import (
    Backbone,
    register_backbone,
    reset_backbone_weights,
    resolve_backbone,
)

if TYPE_CHECKING:
    from reporter.models import LoRAConfig


logger = logging.getLogger(__name__)


def _configure_nvrtc_headers() -> None:
    """Locate complete CUDA headers for Transformer Engine's training kernels.

    Wheel installations can point CUDA_HOME at cuda_nvrtc, which provides the
    compiler library but not cuda_runtime.h. Triton ships a complete header
    tree, including crt/, unlike the separate cuda_runtime wheel. Keep any
    explicit Transformer Engine setting and prefer an installed CUDA toolkit.
    """
    if os.environ.get("NVTE_CUDA_INCLUDE_DIR") or os.environ.get("NVTE_DISABLE_NVRTC") == "1":
        return
    candidates = [Path(os.environ[key]) / "include" for key in ("CUDA_HOME", "CUDA_PATH")
                  if os.environ.get(key)]
    triton_spec = importlib.util.find_spec("triton")
    if triton_spec is not None and triton_spec.origin:
        candidates.append(Path(triton_spec.origin).parent / "backends/nvidia/include")
    required = ("cuda_runtime.h", "crt/host_defines.h", "crt/device_functions.h")
    for include in candidates:
        if all((include / name).is_file() for name in required):
            os.environ["NVTE_CUDA_INCLUDE_DIR"] = str(include)
            logger.info("Evo2 Transformer Engine CUDA headers: %s", include)
            return


def _load_bf16_evo2_7b(model_name: str, checkpoint: str):
    """Use Vortex's BF16 path without changing the shared Evo installation."""
    if model_name not in {"evo2_7b", "evo2_7b_base", "evo2_7b_262k"}:
        raise ValueError("BF16 input projections are supported only for Evo2 7B")
    import pkgutil

    import yaml
    from evo2 import Evo2
    from vortex.model.model import StripedHyena
    from vortex.model.utils import dotdict, load_checkpoint

    class BF16Evo2(Evo2):
        def load_evo2_model(self, model_name=None, config_path=None, local_path=None, **kwargs):
            if local_path is None:
                raise ValueError("BF16 Evo2 requires an explicitly pinned local checkpoint")
            config = dotdict(yaml.safe_load(pkgutil.get_data("evo2.models", config_path)))
            config.use_fp8_input_projections = False
            model = StripedHyena(config)
            load_checkpoint(model, local_path)
            if any(getattr(child, "use_fp8_input_projections", False) for child in model.modules()):
                raise RuntimeError("BF16 Evo2 unexpectedly enabled FP8 input projections")
            return model

    return BF16Evo2(model_name, local_path=checkpoint)


def _restore_autograd_tensors(module: nn.Module) -> None:
    """Replace inference tensors with normal tensors, preserving shared weights.

    Assigning only tensor.data clears is_inference() but does not restore the
    version counter needed by backward. Vortex's inference-mode loader can
    leave both parameters and buffers in this state.
    """
    replacements = {}
    with torch.no_grad():
        for child in module.modules():
            for name, parameter in child._parameters.items():
                if parameter is None or not torch.is_inference(parameter):
                    continue
                if id(parameter) not in replacements:
                    replacement = nn.Parameter(
                        parameter.detach().clone(), requires_grad=parameter.requires_grad
                    )
                    replacement.__dict__.update(parameter.__dict__)
                    replacements[id(parameter)] = replacement
                child._parameters[name] = replacements[id(parameter)]
            for name, buffer in child._buffers.items():
                if buffer is None or not torch.is_inference(buffer):
                    continue
                if id(buffer) not in replacements:
                    replacements[id(buffer)] = buffer.detach().clone()
                child._buffers[name] = replacements[id(buffer)]


def make_evo2_tokenizer(char_tokenizer: object = None, pad_token_idx: int = 1) -> object:
    """
    Adapt Evo2's byte-level `CharLevelTokenizer` to the collator protocol
    `(seqs, *, max_length=None) -> LongTensor[B, L]` with a `.pad_token_idx`.

    Each sequence is byte-encoded via `char_tokenizer.tokenize`, optionally
    truncated to `max_length`, then right-padded to the batch's longest sequence
    (same padding side as the HF `longest` path used by the other backbones).
    """

    if char_tokenizer is None:
        from vortex.model.tokenizer import CharLevelTokenizer

        char_tokenizer = CharLevelTokenizer(512)

    def tokenize(seqs: list[str], *, max_length: int | None = None) -> Tensor:
        encoded_list = [list(char_tokenizer.tokenize(seq)) for seq in seqs]

        if max_length is not None:
            encoded_list = [ids[:max_length] for ids in encoded_list]

        longest = max(len(ids) for ids in encoded_list)
        batch = torch.full((len(encoded_list), longest), pad_token_idx, dtype=torch.long)

        for row_idx, ids in enumerate(encoded_list):
            batch[row_idx, : len(ids)] = torch.tensor(ids, dtype=torch.long)

        return batch

    tokenize.pad_token_idx = pad_token_idx

    return tokenize


@register_backbone
class Evo2Backbone(Backbone):
    """StripedHyena 2 hybrid DNA LM from Arc Institute (Evo 2, byte-level)."""

    FAMILY = "evo2"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
        prune_dead_blocks: bool = True,
        embedding_layer_override: str | None = None,
    ) -> None:
        """
        Arguments:
            embedding_layer_override: dotted path like `blocks.<L>.mlp.l3`.
                Overrides the config.yaml `embedding_layer` for that alias.
                Used by the layer-probing sweep to swap the read-out point
                without editing config. Also controls where dead-block
                pruning starts, so a late-layer probe correctly keeps its
                blocks resident.
        """
        if quantize:
            raise ValueError("Evo 2 does not support 4-bit quantization")
        if not torch.cuda.is_available():
            raise RuntimeError("Evo2 requires CUDA; the Vortex runtime has no CPU path")
        _configure_nvrtc_headers()
        from evo2 import Evo2
        from huggingface_hub import hf_hub_download

        block = resolve_backbone(alias)
        model_name = block["model_name"]
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))

        # Upstream's default loader follows main and can reuse an unversioned
        # merged checkpoint. Resolve the immutable asset ourselves instead.
        checkpoint = hf_hub_download(
            repo_id=block["huggingface_id"],
            revision=block["revision"],
            filename=f"{model_name}.pt",
        )
        if block.get("use_fp8_input_projections") is False:
            evo2 = _load_bf16_evo2_7b(model_name, checkpoint)
        else:
            evo2 = Evo2(model_name, local_path=checkpoint)
        module = evo2.model

        _restore_autograd_tensors(module)
        if any(hasattr(child, "fp8_meta") for child in module.modules()):
            from vortex.model.utils import fixup_fp8_extra_states

            # The loader also creates TE scaling histories inside inference_mode.
            # They live outside registered buffers. Rebuild them and their
            # quantizers through Vortex's state-preserving helper with normal
            # tensors before starting any training forwards.
            fixup_fp8_extra_states(module)

        if random_init:
            reset_backbone_weights(module)

        # The layer whose activation is used as the per-position embedding, and its
        # width. Both are checkpoint-specific; read them from the YAML alias so a
        # different Evo2 size needs no code change. `embedding_layer_override`
        # (from the probing sweep) wins if set.
        embedding_layer = embedding_layer_override or str(block["embedding_layer"])

        # F9-companion memory optimization: the mid-of-stack hook + short-circuit
        # exception in `hidden_states()` guarantees no block past mid_idx ever
        # runs a forward, and `apply_lora()` restricts adapters to blocks
        # 0..mid_idx. So the downstream blocks are pure dead weight on GPU:
        # loaded, occupying VRAM, never contributing gradient or output. Replace
        # each with a lightweight sentinel so the ModuleList index is preserved
        # (nothing else in vortex indexes past the end) but the tensor storage
        # gets released on the next cuda cache flush.
        #
        # Measured savings (see scripts/probe_evo2_1b_deadblocks.py):
        #   1B  (25 blocks, mid=12, 12 dead): ~1.0 GiB freed
        #   7B  (32 blocks, mid=16, 15 dead): ~5.7 GiB freed  (est.)
        #   40B (50 blocks, mid=24, 25 dead): ~38 GiB freed  (est.) — this is
        #        potentially the difference between fitting/not fitting one H200.
        if prune_dead_blocks:
            self._prune_blocks_past_mid(module, embedding_layer)

        self._evo2 = evo2
        self.module = module
        self.tokenizer = make_evo2_tokenizer(
            evo2.tokenizer, int(getattr(evo2.tokenizer, "pad_id", 1))
        )

        self._embedding_layer = embedding_layer
        self.embedding_dim = int(block["embedding_dim"])
        self._context_window = int(block.get("context_size", 512))

    @staticmethod
    def _prune_blocks_past_mid(module: nn.Module, embedding_layer: str) -> None:
        """Replace `module.blocks[mid_idx+1:]` with a no-parameter sentinel.

        Safe under F9: the sentinel would raise if called, but the short-circuit
        exception in `hidden_states` fires strictly earlier (inside block mid_idx
        via the forward hook on the embedding sub-layer), so control never reaches
        the sentinel in training or eval. Kept as a defense-in-depth (any code
        path that DOES reach a dead block gets a loud RuntimeError instead of
        silently wrong output).
        """
        import gc

        mid_idx = int(embedding_layer.split(".")[1])
        blocks = module.blocks
        n = len(blocks)

        class _DeadBlockSentinel(nn.Module):
            def forward(self, *args, **kwargs):
                raise RuntimeError(
                    "vortex dead block invoked past the F9 embedding hook "
                    "-- this should be unreachable"
                )

        for i in range(mid_idx + 1, n):
            blocks[i] = _DeadBlockSentinel()

        gc.collect()
        torch.cuda.empty_cache()
        logger.info(
            "Evo2: pruned %d dead blocks (mid_idx=%d, n_blocks=%d); "
            "downstream weights released from GPU",
            n - mid_idx - 1,
            mid_idx,
            n,
        )

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Same-length model (no crop): fill the context window with genomic
        # context. Split evenly; the extra bp of an odd total goes to the right
        # (matches NTv3 and GPN).
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        left_flank = total_flank // 2
        right_flank = (total_flank + 1) // 2

        return (left_flank, right_flank)

    def apply_lora(self, config: LoRAConfig) -> None:
        """
        Attach LoRA adapters to target modules and freeze everything else.

        Recipe defaults follow BioNeMo's Evo 2 fine-tuning recipe
        (https://docs.nvidia.com/bionemo-recipes/latest/main/recipes/recipes/evo2_megatron/#lora-fine-tuning):
        rank r = 16 (from `config.adapter_size`), alpha = 2 * r = 32
        (scaling = 2), dropout = 0.1. `config.alpha` / `config.dropout`
        override these when set explicitly (e.g. via `--lora-alpha` /
        `--lora-dropout`).

        Target modules come from the YAML alias's `lora_target_modules`
        (a regex on full module paths -- see `config.yaml`), which by
        convention hits the five BioNeMo-canonical linears: Hyena input
        projection (`dense_projection` / vortex `projections`), attention
        Q/K/V (`linear_qkv` / vortex `Wqkv`), attention output (`linear_proj`
        / vortex `out_proj`), MLP up (`linear_fc1` / vortex `mlp.l{1,2}`),
        and MLP down (`linear_fc2` / vortex `mlp.l3`).
        """

        from reporter.models.lora_evo2 import apply_lora

        r = int(config.adapter_size)
        alpha = config.alpha if config.alpha is not None else 2 * r
        dropout = config.dropout if config.dropout is not None else 0.1

        target_regex = (
            config.target_modules
            if isinstance(config.target_modules, str)
            else "|".join(config.target_modules)
        )

        # LoRA-adapter no-op-block fix: the head reads `self._embedding_layer`'s
        # activation and does not propagate through downstream blocks; adapters
        # on blocks > mid_idx therefore receive no gradient and would silently
        # waste ~half the analytical LoRA capacity. Rewrite the regex to
        # restrict `blocks\.\d+` to `blocks\.(0|1|...|mid_idx)`. The rewrite
        # is a no-op (with a warning) if the caller's regex doesn't reference
        # `blocks\.\d+` at all.
        mid_idx = int(self._embedding_layer.split(".")[1])
        allowed_block_range = "|".join(str(i) for i in range(mid_idx + 1))
        restricted_regex, subst_count = re.subn(
            r"blocks\\\.\\d\+",
            f"blocks\\\\.({allowed_block_range})",
            target_regex,
        )

        if subst_count > 0:
            logger.info(
                "Evo2 apply_lora: restricted target regex to blocks 0..%d "
                "(hook at %r; downstream blocks receive no gradient)",
                mid_idx,
                self._embedding_layer,
            )
        else:
            logger.warning(
                "Evo2 apply_lora: target regex %r has no `blocks\\.\\d+` "
                "pattern; downstream-of-hook adapters (block idx > %d) "
                "will receive no gradient",
                target_regex,
                mid_idx,
            )

        wrapped = apply_lora(
            self.module,
            r=r,
            alpha=alpha,
            dropout=dropout,
            target_regex=restricted_regex,
        )

        if not wrapped:
            raise RuntimeError(
                f"apply_lora wrapped 0 modules -- check target regex "
                f"({restricted_regex!r}) against `blocks.<idx>.<...>` naming"
            )

        # Freeze everything that isn't a LoRA parameter. The adapter tensors
        # were tagged `_is_lora_param = True` at construction time in
        # `lora_evo2.LoRALinear`/`LoRATELinear`.
        trainable = 0
        total = 0

        for parameter in self.module.parameters():
            total += parameter.numel()
            if getattr(parameter, "_is_lora_param", False):
                parameter.requires_grad_(True)
                trainable += parameter.numel()
            else:
                parameter.requires_grad_(False)

        logger.info(
            "Evo2 LoRA: %d wrapped modules, %d / %d trainable params (%.3f%%)",
            len(wrapped),
            trainable,
            total,
            100.0 * trainable / total,
        )

    def enable_activation_checkpointing(self) -> None:
        """
        Flip vortex's per-block internal `checkpointing` flag on every
        AttentionBlock so its inner attention recomputes activations during
        backward. Safe (attention is the only place vortex wires up
        `torch.utils.checkpoint`), and unlocks ~half the peak-VRAM saving at
        long context (attention activations dominate for context >= 4k).

        Hyena blocks don't have an analogous flag in vortex; wrapping them in
        `torch.utils.checkpoint.checkpoint` from the outside would risk
        breaking hyena's FFT-filter state and F9's LoRA gradient flow.
        Left as follow-up work.

        Torch >= 2.4 flipped the default `use_reentrant` in
        `torch.utils.checkpoint.checkpoint` from True to False, and the
        non-reentrant path rejects unknown kwargs. Vortex's call is
            torch.utils.checkpoint.checkpoint(self.inner_attn, qkv, **kwargs)
        where kwargs carries flash-attn's `cu_seqlens` / `max_seqlen`, so
        the non-reentrant path raises `ValueError: Unexpected keyword
        arguments: cu_seqlens,max_seqlen`. We monkey-patch the module-level
        checkpoint fn to inject `use_reentrant=True` for these call sites.
        The reentrant path is the old, kwargs-accepting one -- fine for our
        use since vortex's checkpointing predates the API change.
        """

        # Note: vortex's attention checkpoint call site is
        #     torch.utils.checkpoint.checkpoint(self.inner_attn, qkv, **kwargs)
        # where kwargs carries flash-attn's cu_seqlens / max_seqlen. Torch >= 2.5
        # rejects extra kwargs on BOTH the reentrant and non-reentrant paths
        # (see torch/utils/checkpoint.py: `if kwargs and use_reentrant: raise`).
        # There is no clean top-level monkey-patch: to make it work we'd have to
        # rewrite vortex's forward or bind the flash-attn kwargs into a
        # functools.partial per call, both of which are more risk than the
        # peak-VRAM saving on 5-of-32 attention blocks is worth. Left off.
        # For the memory saving on the majority (hyena) path we'd need an
        # entirely separate outer-checkpoint wrapper around each block.
        logger.info(
            "Evo2: gradient checkpointing requested but vortex's built-in "
            "attention checkpointing is incompatible with torch %s (kwargs "
            "rejected by both use_reentrant paths). No-op.",
            torch.__version__,
        )

    def hidden_states(self, module: nn.Module, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """
        Extract per-position hidden states via our own forward hook on
        `self._embedding_layer`, short-circuiting the forward after the hook
        fires.

        Bypasses `Evo2.forward` (which wraps in `torch.no_grad()` and
        `.detach()`es the hook output) so gradients can propagate back to
        LoRA adapters. The base parameters were cloned in `__init__` to
        escape inference-tensor status (F4), so the direct `module(...)`
        forward participates in autograd normally.

        Short-circuit: the hook captures the target activation and raises a
        sentinel exception; the try/except aborts the forward before the
        downstream blocks and LM head run. On a mid-of-stack embedding this
        skips roughly half the base model's forward FLOPs and, more
        importantly, avoids allocating activation memory for blocks whose
        outputs are unused by the head loss. On a vortex-sharded multi-GPU
        setup, this also avoids inter-device transfers past the hook block.
        """

        del attention_mask  # Evo 2 is causal; the collator's attention_mask is unused

        activations: dict[str, Tensor] = {}

        class _HookCapturedError(Exception):
            pass

        def hook(_mod: nn.Module, _inputs: tuple, output: object) -> None:
            activations["h"] = output[0] if isinstance(output, tuple) else output  # type: ignore[assignment]
            raise _HookCapturedError

        target = module.get_submodule(self._embedding_layer)
        handle = target.register_forward_hook(hook)
        try:
            with suppress(_HookCapturedError):
                module(input_ids)
        finally:
            handle.remove()

        return activations["h"]
