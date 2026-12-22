"""
Paper models: Caduceus-PS and PlantCAD2-Small/Medium/Large (`caduceus_ps`, `plantcad2_*`)

Caduceus -- bidirectional state-space (Mamba) DNA LM from the Kuleshov lab.

Character-level over ACGT(N) (1 token = 1 nucleotide). Loads via
`AutoModelForMaskedLM.from_pretrained(..., trust_remote_code=True)` against a
`kuleshov-group/caduceus-*` / `kuleshov-group/PlantCaduceus_*` repo (both ship
custom modeling code + an `mamba_ssm` runtime dependency). PlantCaduceus uses the
same architecture and loader path -- it gets its own YAML alias with
`family: caduceus`, no separate subclass.

Both shipped checkpoints set `rcps: true` (RC-parameter-sharing): the model is
reverse-complement EQUIVARIANT and its hidden state carries the forward and the
reverse-complement channels concatenated, so `last_hidden_state` has width
`2 * d_model`. We use those states as-is (no forward+RC averaging) -- the
equivariance is baked into the representation.

NOTE: `mamba_ssm` / `causal_conv1d` need a CUDA+triton runtime, so this backbone
can only be loaded / forwarded on a GPU. Config-level unit tests run on CPU.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

# Patch transformers.generation before any Caduceus checkpoint's trust_remote_code
# path pulls in mamba_ssm, whose 2.2.x import references generation-output classes
# that modern transformers removed.
import reporter.models._mamba_compat  # noqa: F401
from reporter.models import (
    Backbone,
    register_backbone,
    reset_backbone_weights,
    resolve_backbone,
)


def make_caduceus_tokenizer(huggingface_tokenizer: Any) -> Any:
    """
    Adapt the Caduceus char tokenizer to the collator protocol
    `(seqs, *, max_length=None) -> LongTensor[B, L]` with a `.pad_token_idx`.

    Single-nucleotide: 1 token per base. The shipped tokenizer defaults to
    LEFT padding and appends one trailing `[SEP]`; we force RIGHT padding (so
    nucleotide `i` lands at position `i`, matching how the collator builds
    `central_mask`) and pass `add_special_tokens=False` (the lone trailing
    `[SEP]` is not needed for feature extraction and would push the input one
    token past the model's context window). The result is an exact 1-token-per-
    nucleotide identity mapping -- no special tokens to trim.
    """

    huggingface_tokenizer.padding_side = "right"

    def tokenize(seqs: list[str], *, max_length: int | None = None) -> Tensor:
        result_dict = huggingface_tokenizer(
            seqs,
            padding="longest",
            truncation=max_length is not None,
            max_length=max_length,
            add_special_tokens=False,
            return_tensors="pt",
        )

        return result_dict["input_ids"]

    tokenize.pad_token_idx = huggingface_tokenizer.pad_token_id or 0

    return tokenize


@register_backbone
class CaduceusBackbone(Backbone):
    """ Bidirectional state-space (Mamba) DNA LM from the Kuleshov group. """

    FAMILY = "caduceus"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        block = resolve_backbone(alias)
        huggingface_id = block.get("huggingface_id", alias)
        revision = block.get("revision")
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))
        load_dtype: torch.dtype | None = dtype

        # Never 4-bit quantize Caduceus: mamba_ssm's non-fused forward does a manual
        # `self.in_proj.weight @ x`, and a bitsandbytes 4-bit `.weight` is a packed
        # blob (shape (out*in/2, 1)), so that matmul fails. The models are small
        # (<=225M), so bf16 LoRA is fine without QLoRA.
        quantize = False

        if random_init:
            quantize = False
            load_dtype = torch.float32

        # On CPU without quantization the model's bf16 autocast doesn't cover all
        # ops, so load in float32; on GPU bf16 is fine. (Caduceus can only load on
        # GPU anyway -- mamba_ssm needs triton -- so this is a defensive default.)
        if not quantize and not torch.cuda.is_available():
            load_dtype = torch.float32

        kwargs: dict = {"trust_remote_code": True}

        if revision is not None:
            kwargs["revision"] = revision

        if quantize:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        elif load_dtype is not None:
            kwargs["dtype"] = load_dtype

        # AutoModelForMaskedLM -> CaduceusForMaskedLM; `.caduceus` is the trunk
        # (Caduceus) whose forward returns `last_hidden_state`. Drop the MLM head.
        full_model = AutoModelForMaskedLM.from_pretrained(huggingface_id, **kwargs)
        module = full_model.caduceus

        if quantize:
            import peft

            module = peft.prepare_model_for_kbit_training(
                module, use_gradient_checkpointing=False
            )

        if random_init:
            reset_backbone_weights(module)

        self.module = module
        self.tokenizer = make_caduceus_tokenizer(
            AutoTokenizer.from_pretrained(
                huggingface_id, revision=revision, trust_remote_code=True
            )
        )

        config = module.config
        d_model = int(getattr(config, "d_model", None) or config.hidden_size)
        # RCPS concatenates the forward and reverse-complement channels, so the
        # hidden state is twice `d_model` wide (see `RCPSEmbedding` in the repo).
        self.embedding_dim = 2 * d_model if getattr(config, "rcps", False) else d_model
        self._context_window = int(block.get("context_size", 0))

        import logging

        logging.getLogger(__name__).info(
            "Caduceus loaded: d_model=%d rcps=%s -> embedding_dim=%d",
            d_model, getattr(config, "rcps", False), self.embedding_dim,
        )

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Same-length model (no crop): max-fill the context window with genomic
        # context (NTv3 pattern). Split the total as evenly as possible; the extra
        # bp of an odd total goes to the right.
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        left_flank = total_flank // 2
        right_flank = (total_flank + 1) // 2

        return (left_flank, right_flank)

    def apply_lora(self, config) -> None:
        if any(type(module).__name__ == 'Mamba' for module in self.module.modules()):
            # Mamba1's fused and explicit paths both read projection .weight;
            # ordinary PEFT Linear.forward hooks cannot adapt those operations.
            from reporter.models.lora_weights import apply_weight_lora

            self.module = apply_weight_lora(self.module, config)
            return
        # Mamba2's fused path reads out_proj.weight directly, bypassing PEFT's
        # adapter forward. The explicit path calls out_proj(y), so both input
        # and output projection adapters receive gradients.
        for module in self.module.modules():
            if hasattr(module, "use_mem_eff_path"):
                module.use_mem_eff_path = False
        super().apply_lora(config)

    def hidden_states(
        self, module: Any, input_ids: Tensor, attention_mask: Tensor,
    ) -> Tensor:
        """
        Return per-position hidden states `(B, L, 2*d_model)` at nucleotide
        resolution (1 token = 1 nucleotide, no special tokens, so identity).

        Mamba is a dense SSM with no attention mask, and the Caduceus trunk's
        forward does not accept `attention_mask` -- so drop it here. Padding and
        any trailing positions are excluded downstream by the collator's
        `central_mask`, which pools only the original-oligo nucleotides.
        """

        del attention_mask

        out = module(input_ids=input_ids, return_dict=True)
        hidden = out.last_hidden_state

        assert hidden.shape[-1] == self.embedding_dim, (
            f"Caduceus hidden width {tuple(hidden.shape)} last dim != embedding_dim "
            f"{self.embedding_dim} (input_ids {tuple(input_ids.shape)}); the trunk's "
            "last_hidden_state is not the (B, L, 2*d_model) state the head expects"
        )

        return hidden
