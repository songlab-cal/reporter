"""
Paper models: GPN-Brassicales (`gpn_brassicales`)

GPN (Genomic Pretrained Network) from Songlab (Benegas et al.).

Character-level (1 token = 1 nucleotide) ConvNet or ByteNet DNA language model.
Architectures register through `import gpn.model`. Local safetensors load with
strict tensor assignment after construction; Hub models use the HF loader.
Neither path uses trust_remote_code. Same-length like
NTv3 (crop_offset 0); the flank fills a config `context_size`. The model is small
(66-152M), so it loads full-dtype + LoRA -- no 4-bit path.
"""

from __future__ import annotations

from pathlib import Path

import torch

from reporter.models import (
    Backbone,
    register_backbone,
    reset_backbone_weights,
    resolve_backbone,
)


def load_gpn_tokenizer(block):
    """Use the checkpoint's pinned tokenizer when provided, preserving legacy defaults."""
    import gpn.model  # noqa: F401 -- register checkpoint config for AutoTokenizer
    from transformers import AutoTokenizer

    from reporter.models.ntv3 import wrap_huggingface_tokenizer

    tokenizer_id = block.get("tokenizer_id", "gonzalobenegas/tokenizer-dna-mlm")
    return wrap_huggingface_tokenizer(AutoTokenizer.from_pretrained(
        tokenizer_id,
        revision=block.get("tokenizer_revision"),
        local_files_only=Path(tokenizer_id).is_dir(),
    ))


def load_local_gpn(checkpoint: Path, dtype: torch.dtype):
    """Load every local tensor strictly, avoiding upstream post-load reinitialization.

    GPN's custom initialization is incompatible with the Transformers 5.8 loading
    lifecycle: from_pretrained can report no missing keys while reinitializing
    pretrained tensors. Build on meta and assign the complete saved state after
    initialization, so no initialization hook runs after the weights are loaded.
    """
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForMaskedLM

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    with torch.device("meta"):
        module = AutoModelForMaskedLM.from_config(config)
    try:
        module.load_state_dict(load_file(checkpoint / "model.safetensors"), strict=True, assign=True)
    except RuntimeError as error:
        raise ValueError(f"GPN checkpoint does not match its architecture: {error}") from error
    return module.to(dtype=dtype).eval()


@register_backbone
class GPNBackbone(Backbone):
    """Songlab GPN nucleotide-resolution encoder, without its pretraining head."""

    FAMILY = "gpn"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        import gpn.model  # noqa: F401 -- registers the ConvNet arch with transformers
        from transformers import AutoModelForMaskedLM

        block = resolve_backbone(alias)
        huggingface_id = block.get("huggingface_id", alias)
        revision = block.get("revision")
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))

        if block.get("model_assets_sha256"):
            from reporter.experiments.artifacts import file_digest

            for name, expected in block["model_assets_sha256"].items():
                if file_digest(Path(huggingface_id) / name) != expected:
                    raise ValueError(f"GPN checkpoint asset changed: {name}")

        # GPN is small; skip 4-bit entirely (quantize is accepted for the shared
        # backbone protocol but ignored). bf16 on GPU, float32 on CPU.
        load_dtype = dtype if torch.cuda.is_available() else torch.float32

        if Path(huggingface_id).is_dir():
            module = load_local_gpn(Path(huggingface_id), load_dtype)
        else:
            module, loading = AutoModelForMaskedLM.from_pretrained(
                huggingface_id, revision=revision, dtype=load_dtype,
                output_loading_info=True,
            )
            if any(loading.get(key) for key in (
                "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs",
            )):
                raise ValueError(f"GPN checkpoint does not match its architecture: {loading}")
        module = getattr(module, "base_model", module)

        if random_init:
            reset_backbone_weights(module)

        self.module = module
        self.tokenizer = load_gpn_tokenizer(block)
        self.embedding_dim = int(module.config.hidden_size)
        self._context_window = int(block.get("context_size", 512))

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Same-length model (no crop): fill the context window with genomic
        # context. Split evenly; the extra bp of an odd total goes to the
        # read-frame right (matches NTv3).
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        left_flank = total_flank // 2
        right_flank = (total_flank + 1) // 2

        return (left_flank, right_flank)
