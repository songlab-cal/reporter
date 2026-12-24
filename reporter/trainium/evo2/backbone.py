"""
`Evo2TrnBackbone` -- Evo 2 for CPU / AWS Trainium, without vortex or CUDA.

A subclass of the repo's own `models.evo2.Evo2Backbone` that replaces exactly
two methods:

  * `__init__`   -- builds `reporter.trainium.evo2.arc.StripedHyena` from Arc's weights
                    instead of instantiating the vortex runtime, which asserts
                    CUDA (`reporter/models/evo2.py`).
  * `hidden_states` -- reads out via a plain forward hook rather than a hook that
                    raises an exception to abort the stack.

Everything else is inherited unchanged and deliberately so: `apply_lora` (with
its blocks-0..mid regex rewrite), `flank_size`, `_prune_blocks_past_mid`. The
whole point of matching vortex's module names in `evo2_arc` is that the repo's
own LoRA scoping runs against this backbone with no fork.

Importing `models.evo2` does NOT require the `evo2` package -- its `from evo2
import Evo2` is inside `__init__`, which this subclass overrides.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor, nn

from reporter.models import resolve_backbone
from reporter.models.evo2 import Evo2Backbone, make_evo2_tokenizer

logger = logging.getLogger(__name__)


class ByteTokenizer:
    """Evo 2's `CharLevelTokenizer`: 1 nucleotide -> 1 byte, no framing specials.

    `A=65 C=67 G=71 T=84`, `pad_id=1`. Reimplemented rather than imported so the
    port needs neither the `evo2` package nor a network round-trip; the byte
    encoding is fully specified by the checkpoint's 512-row embedding.
    """

    pad_id = 1

    def tokenize(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


class Evo2TrnBackbone(Evo2Backbone):
    """Evo 2 backbone on CPU / Trainium. Same surface as `Evo2Backbone`."""

    FAMILY = "evo2"

    #: How `hidden_states` extracts the read-out. Both produce **bit-identical**
    #: output (verified: 245 tensors across `blocks0_10`/`hidden0`/`w0`/`g1`/`wN`),
    #: so this is purely a performance switch.
    #:
    #: ``"hook"``    - register a forward hook on `blocks.<mid>.mlp.l3` per call.
    #: ``"return"``  - `StripedHyena.forward(readout_idx=...)` returns it directly.
    #:
    #: `"return"` is the structurally clean one: the hook costs 2 dynamo graph
    #: breaks, because `RemovableHandle.__init__` does `RemovableHandle.next_id
    #: += 1` -- a `setattr` on a *class*, which dynamo cannot trace. Removing it
    #: does what it says: 9 compiled graphs -> 3, and `torch._dynamo.explain`
    #: goes from "3 graphs, 2 breaks" to "1 graph, 0 breaks".
    #:
    #: It is nevertheless **not** the default, because fusing made the backward
    #: SLOWER, measured on evo2-7b at seq 200 (warm cache, synchronised, n>=10):
    #:
    #: ===============  ==================  ==================  ========
    #: compiled step    "hook" (3 graphs)   "return" (1 graph)  change
    #: ===============  ==================  ==================  ========
    #: fp32             0.2672 s            0.3314 s            +24%
    #: bf16             0.2136 s            0.3413 s            +60%
    #: ===============  ==================  ==================  ========
    #:
    #: The forward is unchanged either way (fp32 0.0659 -> 0.0664 s); the whole
    #: cost is in the fused backward, and bf16 loses its advantage over fp32
    #: entirely. Fewer graph breaks is not automatically faster on this backend.
    #:
    #: Re-measure this after any change that alters the graph -- in particular
    #: NKI custom ops, which break the graph anyway and may invert the result.
    readout_mode: str = "hook"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.float32,
        quantize: bool = False,
        random_init: bool = False,
        prune_dead_blocks: bool = True,
        embedding_layer_override: str | None = None,
        checkpoint: str | None = None,
        hcl_chunk: int | None = None,
        hcl_kernel: str | None = None,
    ) -> None:
        """
        `dtype` defaults to fp32, NOT bf16 as on the vortex path. Evo2 emits very
        large activations in its deeper blocks that the final norm absorbs; in
        bf16 on Neuron those collapse to exactly zero. fp32 is the port's source
        of truth and bf16 is a separate, separately-gated escalation.
        """
        if quantize or random_init:
            raise ValueError('Current Trainium adapter supports the pinned pretrained 7B model only')

        from reporter.trainium.evo2.arc import Evo2ArcConfig, default_checkpoint_path, load_into
        from reporter.trainium.evo2.arc.model import StripedHyena

        block = resolve_backbone(alias)
        fp8_pins = {'evo2_1b_base': '2279e1df422c991037470302360edd40d0d2ea1e',
                    'evo2_7b_base': '074097e9dc788e8bfe045d6495b9f6153a7c6bfc'}
        fp8 = (block.get('model_name') in fp8_pins and block.get('use_fp8_input_projections') is not False
               and block.get('revision') == fp8_pins[block['model_name']])
        if not fp8 and (block.get('model_name') != 'evo2_7b'
                or block.get('use_fp8_input_projections') is not False
                or block.get('revision') != 'bda0089f92582d5baabf0f22d9fc85f3588f6b58'):
            raise ValueError('This adapter requires a pinned initialization: FP8-free Evo2 7B, Evo2 1B Base or Evo2 7B Base')
        self.uses_fp8 = fp8

        if checkpoint is not None:
            raise ValueError('Unpinned checkpoint overrides are disabled')
        from huggingface_hub import hf_hub_download
        checkpoint = hf_hub_download(repo_id=block['huggingface_id'], revision=block['revision'],
                                     filename=block["model_name"] + ".pt")
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))

        embedding_layer = embedding_layer_override or str(block["embedding_layer"])
        mid_idx = int(embedding_layer.split(".")[1])

        from pathlib import Path
        if fp8:
            # The base checkpoints: Arc's 8k configs, with the FP8 projections the CUDA runs keep
            config = Evo2ArcConfig.for_alias(block['model_name'], use_fp8_input_projections=True,
                hcl_chunk=hcl_chunk, hcl_kernel=hcl_kernel)
        else:
            config = Evo2ArcConfig.from_yaml(str(Path(__file__).resolve().parent / 'arc/evo2-7b-1m.yml'))
            values = dict(config.values)
            values.update({k: v for k, v in {'hcl_chunk': hcl_chunk, 'hcl_kernel': hcl_kernel}.items() if v is not None})
            config = Evo2ArcConfig(values)
            assert config.inner_mlp_size == 11264
            assert config.use_interpolated_rotary_pos_emb and config.rotary_emb_scaling_factor == 128
            assert config.max_seqlen == 1048576

        # Cross-check the vendored Arc config against `config.yaml`'s own view of
        # this alias, BEFORE the multi-GB `torch.load`. The two are independent
        # sources -- `config.py`'s `_REGISTRY` and `config.yaml`'s `backbones:`
        # block -- and the failure mode they guard is registering an alias to the
        # wrong dict (e.g. `evo2-7b` -> the 1B values). That would otherwise
        # surface minutes later as an opaque state-dict shape error, or worse,
        # not at all.
        expected_dim = int(block["embedding_dim"])
        if config.hidden_size != expected_dim:
            raise ValueError(
                f"{alias}: vendored Arc config has hidden_size={config.hidden_size} but "
                f"config.yaml declares embedding_dim={expected_dim}. One of them is wrong."
            )

        if mid_idx >= config.num_layers:
            raise ValueError(
                f"{alias}: read-out {embedding_layer!r} needs block {mid_idx}, but the "
                f"vendored Arc config has only {config.num_layers} layers."
            )

        # Build only blocks 0..mid_idx. `Evo2Backbone` loads every block and then
        # replaces the tail with sentinels to reclaim VRAM; building fewer is the
        # same optimisation done earlier, and it keeps the graph free of modules
        # that can never be reached. (evo2-1b: 11 of 25. evo2-7b: 11 of 32.)
        max_blocks = None if not prune_dead_blocks else mid_idx + 1
        module = StripedHyena(config, max_blocks=max_blocks)

        if not random_init:
            path = checkpoint or default_checkpoint_path(str(block["huggingface_id"]))
            load_into(
                module, path, dtype=dtype, max_blocks=max_blocks,
                column_split=config.get("column_split", True),
            )

        # Unconditional, and NOT redundant with `load_into(dtype=...)`.
        # `load_into` casts the state dict, but `load_state_dict` COPIES into the
        # already-constructed parameters, which are fp32 -- so on the checkpoint
        # path that argument only rounds the VALUES to bf16 while leaving the
        # module fp32, i.e. bf16 weights with fp32 compute. The random-init path
        # did cast, so the same call returned two different dtypes depending on a
        # flag that has nothing to do with dtype. Measured cost of the confusion:
        # a bf16 calibration run that silently produced fp32 numbers.
        # Match Vortex's mixed parameter storage without rounding FP32 poles,
        # residues, or long convolution filters through BF16 first.
        for name,parameter in module.named_parameters():
            keep_fp32=('log_poles' in name or 'residues' in name or tuple(parameter.shape)==(config.hidden_size,1,128))
            parameter.data=parameter.data.to(torch.float32 if keep_fp32 else dtype)
        # Vortex load_checkpoint explicitly keeps inv_freq buffers in FP32.
        # The checkpoint contains BF16-rounded frequencies copied into FP32
        # buffers; their stored values must be used, without analytic recompute.
        # This matches both the pinned loader source and the actual H200 state.
        from reporter.trainium.evo2.arc.rotary import RotaryEmbedding
        for rotary in module.modules():
            if isinstance(rotary, RotaryEmbedding):
                assert rotary.inv_freq.dtype == torch.float32


        logger.info(
            "Evo2Trn: built %d/%d blocks (read-out %s), dtype=%s",
            module.num_built_blocks, config.num_layers, embedding_layer,
            next(module.parameters()).dtype,
        )

        self._evo2 = None
        self.module = module
        self.tokenizer = make_evo2_tokenizer(ByteTokenizer(), ByteTokenizer.pad_id)
        self._embedding_layer = embedding_layer
        # Index form of `_embedding_layer`, for the hook-free read-out in
        # `hidden_states`. Kept alongside the string because `config.yaml`, the
        # manifest and the stream dump all key off the name.
        self._readout_idx = mid_idx
        # Copied onto the INSTANCE, and named explicitly rather than via
        # `type(self)`. `dump_align_artifacts.port_evo2_backbone` grafts this
        # class's `__init__` and `hidden_states` onto `models.Evo2Backbone`, so at
        # runtime `type(self)` is `Evo2Backbone` -- which has no such class
        # attribute, and `self.readout_mode` would raise. The class attribute
        # stays the knob; set it before constructing the backbone.
        self.readout_mode = Evo2TrnBackbone.readout_mode
        self.embedding_dim = int(block["embedding_dim"])
        self._context_window = int(block.get("context_size", 512))

    def enable_activation_checkpointing(self) -> None:
        """Recompute every block except the read-out one during the backward.

        Diverges from the vortex path, which is a no-op here
        (`reporter/models/evo2.py` flips vortex's *attention* checkpointing
        flag, which this port has no equivalent of). See
        `StripedHyena.enable_gradient_checkpointing` for why `use_reentrant`
        must be False and why the read-out block is excluded.

        Called by `training/run.py:103` under `--gradient-checkpointing` and by
        HF Trainer via `training/model.py:60`.
        """
        self.module.enable_gradient_checkpointing(skip=(self._readout_idx,))
        logger.info(
            "Evo2Trn: gradient checkpointing on for %d/%d built block(s) "
            "(read-out block %d excluded)",
            len(self.module._checkpoint_blocks), self.module.num_built_blocks,
            self._readout_idx,
        )

    def hidden_states(self, module: nn.Module, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Per-position read-out: the output of `blocks.<mid>.mlp.l3`.

        Same tensor the vortex path captures -- the MLP down-projection, taken
        BEFORE the residual add -- so `hidden0.pt` is directly comparable.

        Differs from `Evo2Backbone.hidden_states` in using **no forward hook at
        all**. The vortex path raises `_HookCaptured` out of a hook to unwind the
        stack; an earlier version of this method registered a recording hook per
        call instead. Both are hostile to graph capture, and the second was
        measured: `RemovableHandle.__init__` does `RemovableHandle.next_id += 1`,
        a `setattr` on a *class*, which dynamo cannot trace
        (`Dynamo does not know how to trace builtin operator setattr with
        argument types ['type', 'str', 'int']`). That produced 2 graph breaks and
        compiled the backbone, head and loss as three separate graphs.

        `StripedHyena.forward` now returns the read-out directly. The exception
        the vortex path needed was there to skip blocks 11..24; this module never
        builds them, so the only thing left to skip is the final RMSNorm, which
        `readout_idx` already bypasses.
        """
        del attention_mask  # Evo 2 is causal; the collator's mask is unused

        if self.readout_mode == "return":
            return module(input_ids, readout_idx=self._readout_idx)

        # Hook path. Slower to compile *conceptually* -- it costs 2 dynamo graph
        # breaks -- but MEASURED FASTER end to end, which is why it is the
        # default. See the table in `readout_mode`'s docstring below.
        captured: dict[str, Tensor] = {}

        def hook(_module: nn.Module, _inputs: tuple, output: object) -> None:
            captured["h"] = output[0] if isinstance(output, tuple) else output

        handle = module.get_submodule(self._embedding_layer).register_forward_hook(hook)
        try:
            module(input_ids)
        finally:
            handle.remove()

        return captured["h"]
