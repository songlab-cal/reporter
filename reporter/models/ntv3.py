"""
Paper models: NTv3-8M/100M/650M, NTv3-650M-Post and JEPA-NTv3-100M (`ntv3_*`, `jepa_ntv3_100m`)

HF Nucleotide-Transformer (and any `family: hf-transformers` backbone).
Wraps the HF tokenizer so it conforms to the trainer's minimal protocol.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from reporter.models import (
    Backbone,
    default_extract_hidden,
    register_backbone,
    reset_backbone_weights,
    resolve_backbone,
)

logger = logging.getLogger(__name__)



def _overlay_tempdir_parent() -> str | None:
    """
    Where the JEPA overlay round-trip writes its intermediate checkpoint

    The QLoRA overlay path below calls `save_pretrained`, which lands a FULL fp32 checkpoint
    (~400 MB for the 100M NTv3) on disk before reloading it in 4-bit. Defaulting to the
    system temp put that on the compute node's local `/tmp`, and a job killed by a timeout or
    a cancel never runs the cleanup -- so every killed JEPA run leaked ~400 MB there until the
    node filled and later runs died with `OSError: [Errno 28] No space left on device`. That
    took out three jobs on 2026-07-30.

    Scratch is the right home: it is large, shared across nodes, and a leak there is harmless.
    Falls back to the system temp only if no scratch mount is found, so a laptop checkout
    still works.
    """

    override = os.environ.get("REPORTER_OVERLAY_TMPDIR")

    if override:
        Path(override).mkdir(parents=True, exist_ok=True)

        return override

    # `checkpoints/` is the repo's existing symlink onto the scratch filesystem.
    scratch_root = Path("checkpoints")

    if scratch_root.exists():
        parent = scratch_root / "_overlay_tmp"
        parent.mkdir(parents=True, exist_ok=True)

        return str(parent)

    return None


def _overlay_state_dict(module: nn.Module, override: dict[str, str]) -> None:
    """
    Overlay a bare `.pt` state dict onto an architecturally-identical base model.

    The base HF id supplies the architecture (built by the caller); `override` = {repo, file}
    supplies the parameters -- e.g. a JEPA-DNA continual-trained NTv3 checkpoint, which is an
    exact NTv3 parameter match but ships as a raw state dict with no `config.json`. Loads only the
    keys that exist in the base model (the checkpoint may carry extra JEPA-only heads) and asserts
    the base model is fully covered so a silent partial overlay can't pass as the JEPA model.

    Optional `override["strip_prefix"]` drops a leading key component before matching, for
    checkpoints saved as a full model whose encoder is nested under a wrapper (e.g. DNABERT-2's
    JEPA ships a `BertForMaskedLM` dict where the base module's keys sit under `bert.`).

    Optional `override["allow_missing"]` is a list of key prefixes exempt from the full-coverage
    assertion, for base-model submodules the benchmark never reads and the checkpoint legitimately
    omits (e.g. DNABERT-2's `pooler`, absent from a masked-LM checkpoint; we take token-level hidden
    states, never the pooled CLS vector). Exempt params keep their from-scratch init.
    """

    from huggingface_hub import hf_hub_download

    checkpoint = torch.load(
        hf_hub_download(
            override["repo"], override["file"], revision=override.get("revision")
        ), map_location="cpu", weights_only=False,
    )
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    strip_prefix = override.get("strip_prefix")

    if strip_prefix:
        state_dict = {
            (key[len(strip_prefix):] if key.startswith(strip_prefix) else key): value
            for key, value in state_dict.items()
        }
    model_keys = set(module.state_dict().keys())
    overlay = {key: value for key, value in state_dict.items() if key in model_keys}
    allow_missing = tuple(override.get("allow_missing", ()))
    missing = {key for key in model_keys - overlay.keys() if not key.startswith(allow_missing)}

    assert not missing, (
        f"state_dict_override {override['repo']}/{override['file']} is missing "
        f"{len(missing)} base-model params (e.g. {sorted(missing)[:3]}); not an architecture match"
    )

    module.load_state_dict(overlay, strict=False)
    exempt = len(model_keys - overlay.keys() - missing)
    logger.info("overlaid %d params from %s/%s (%d checkpoint-only keys skipped, %d base params left at init)",
        len(overlay), override["repo"], override["file"], len(state_dict) - len(overlay), exempt)


@register_backbone
class NTV3Backbone(Backbone):
    """ HF Nucleotide-Transformer (and any `family: hf-transformers` backbone). """

    FAMILY = "hf-transformers"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

        block = resolve_backbone(alias)
        huggingface_id = block.get("huggingface_id", alias)
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 128))
        load_dtype: torch.dtype | None = dtype

        if random_init:
            quantize = False

        # A non-quantized base must load in float32: without QLoRA's k-bit prep the
        # forward here is not autocast-covered (bf16 conv weights collide with the
        # fp32 inputs), so load fp32 for both the --no-qlora and random-init paths.
        if not quantize:
            load_dtype = torch.float32

        quant_config = None

        if quantize:
            from transformers import BitsAndBytesConfig

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                # The upstream attention output and species modulation cast
                # activations to weight.dtype. Packed uint8 storage would
                # truncate them and sever the attention adapter gradients.
                # Float storage still holds packed NF4 bits, but those casts
                # remain differentiable (the same strategy used for FSDP).
                bnb_4bit_quant_storage=torch.float32,
            )

        def load_base(source: str, **extra: Any) -> nn.Module:
            """ Load the NTv3 base module (AutoModel, falling back to the masked-LM base_model) """

            build_kwargs = {
                "trust_remote_code": True,
                "revision": block.get("revision"),
                **({"code_revision": block["code_revision"]} if "code_revision" in block else {}),
                **extra,
            }

            try:
                return AutoModel.from_pretrained(source, **build_kwargs)
            except (ValueError, KeyError):
                return AutoModelForMaskedLM.from_pretrained(source, **build_kwargs).base_model

        # Optional weight overlay (e.g. a JEPA-DNA continual-trained NTv3 checkpoint): the base
        # HF id provides the architecture, this replaces its parameters. The overlay is a bare fp32
        # state dict, so under QLoRA we build fp32, overlay, then round-trip through a temp
        # checkpoint so the 4-bit load sees the JEPA weights (fp32 cannot be pushed into a 4-bit
        # module after the fact). The temp dir is tied to the backbone's lifetime.
        override = block.get("state_dict_override")

        if override is not None:
            module = load_base(huggingface_id, torch_dtype=torch.float32)
            _overlay_state_dict(module, override)

            if quant_config is not None:
                self._overlay_tempdir = tempfile.TemporaryDirectory(
                    prefix="jepa_overlay_", ignore_cleanup_errors=True,
                    dir=_overlay_tempdir_parent(),
                )
                module.save_pretrained(self._overlay_tempdir.name)
                module = load_base(self._overlay_tempdir.name, quantization_config=quant_config)
        elif quant_config is not None:
            module = load_base(huggingface_id, quantization_config=quant_config)
        else:
            module = load_base(huggingface_id, torch_dtype=load_dtype)

        if quantize:
            import peft

            module = peft.prepare_model_for_kbit_training(
                module, use_gradient_checkpointing=False
            )

        if random_init:
            reset_backbone_weights(module)

        self.module = module
        self.tokenizer = wrap_huggingface_tokenizer(
            AutoTokenizer.from_pretrained(
                huggingface_id,
                revision=block.get("revision"),
                **({"code_revision": block["code_revision"]} if "code_revision" in block else {}),
                trust_remote_code=True,
            )
        )
        # NTv3 releases name the hidden width differently (older: hidden_size;
        # current Ntv3PreTrainedConfig: embed_dim), so probe both.
        hidden_width = getattr(module.config, "hidden_size", None) or getattr(
            module.config, "embed_dim", None
        )

        if hidden_width is None:
            raise ValueError(
                f"cannot determine NTv3 hidden width from {type(module.config).__name__} "
                f"(no hidden_size or embed_dim)"
            )

        self.embedding_dim = int(hidden_width)
        self._context_window = int(block.get("context_size", 0))

        # The post-trained NTv3 checkpoint is species-aware: its forward requires
        # a per-sequence `species_ids` input. Only that checkpoint exposes
        # `encode_species`, so probing for it distinguishes post (needs species)
        # from the species-agnostic pre checkpoints. `set_species` must be called
        # before training when this is set; the pre models leave it None.
        if hasattr(module, "encode_species"):
            self._encode_species = module.encode_species
            self._species_token_map = dict(module.config.species_to_token_id)
        else:
            self._encode_species = None
            self._species_token_map = {}

        self._species_ids: Tensor | None = None
        self._species_policy = block.get("species_conditioning", {})
        self.species_conditioning = None

    @property
    def requires_species(self) -> bool:
        """ True for the species-aware post checkpoint, which needs `set_species` before training """

        return self._encode_species is not None

    def set_species(self, species_name: str) -> None:
        """
        Pin the per-run organism so `hidden_states` can supply `species_ids`.

        Stores a 1-element `species_ids` LongTensor for `species_name`. Fails
        loudly if the checkpoint isn't species-aware or the name is unknown.
        """

        assert self.requires_species, "set_species called on a species-agnostic backbone"
        assert species_name in self._species_token_map, (
            f"species {species_name!r} is not in the NTv3-post vocabulary "
            f"({sorted(self._species_token_map)})"
        )
        self._species_ids = self._encode_species([species_name])

    def set_species_from_src(self, src_value_list: list[str], *, source_group=None) -> dict:
        """Pin exact or nearest-clade conditioning and retain the decision provenance."""
        from reporter.models.ntv3_species import resolve_species_conditioning

        decision = resolve_species_conditioning(
            src_value_list, self._species_token_map, self._species_policy,
            source_group=source_group,
        )
        self.set_species(decision["species"])
        self.species_conditioning = decision
        logger.info("NTv3-post conditioning: %s", decision)
        return decision

    def hidden_states(
        self, module: nn.Module, input_ids: Tensor, attention_mask: Tensor,
    ) -> Tensor:
        """
        Per-position hidden states `(B, L, D)`, supplying `species_ids` for the
        species-aware post checkpoint and falling back to the agnostic path.
        """

        if not self.requires_species:
            return default_extract_hidden(module, input_ids, attention_mask)

        assert self._species_ids is not None, (
            "NTv3-post requires a species; call set_species before training"
        )
        species_ids = self._species_ids.to(input_ids.device).expand(input_ids.shape[0])
        out = module(
            input_ids=input_ids, attention_mask=attention_mask, species_ids=species_ids,
        )

        # The post checkpoint returns an `NTv3PostTrainedOutput` (no
        # `last_hidden_state`). `embedding` is the post-deconv nucleotide-resolution
        # state `(B, L, embed_dim)` -- the analog of the pre model's last hidden state.
        return out.embedding

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Same-length model (no crop): fill the context window EXACTLY with genomic
        # context. The flank itself need not be a pad multiple -- only the input
        # length does, and `oligo + left_flank + right_flank == context_window` is
        # already a multiple of pad_to_multiple_of, so there is zero padding. Split
        # the total as evenly as possible; the extra bp of an odd total goes right.
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        left_flank = total_flank // 2
        right_flank = (total_flank + 1) // 2

        return (left_flank, right_flank)


def wrap_huggingface_tokenizer(huggingface_tokenizer: Any) -> Any:
    """
    Adapt a `transformers` tokenizer to the minimal `(seqs, *, max_length=None) -> Tensor`
    protocol the trainer's collator expects. Returns a callable whose
    `.pad_token_idx` is copied from the HuggingFace tokenizer's
    `.pad_token_id` (HF's own attribute name; falling back to 0 if None).
    """

    def tokenize(seqs: list[str], *, max_length: int | None = None) -> Tensor:
        result_dict = huggingface_tokenizer(
            seqs,
            padding="longest",
            truncation=max_length is not None,
            max_length=max_length,
            return_tensors="pt",
        )

        return result_dict["input_ids"]

    tokenize.pad_token_idx = huggingface_tokenizer.pad_token_id or 0

    return tokenize
