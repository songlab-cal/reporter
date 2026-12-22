"""
Paper models: Carbon-3B and Carbon-8B (`carbon_3b`, `carbon_8b`)

Carbon DNA language model (HuggingFaceBio/Carbon-500M/3B/8B).

Llama/Qwen-style decoder over a non-overlapping 6-mer tokenization wrapped in
`<dna>...</dna>` framing tokens (the hybrid vocab is 6-mer for DNA + Qwen3 BPE
for text). Loads via `AutoModel.from_pretrained(..., trust_remote_code=True)`
(falling back to `AutoModelForCausalLM(...).base_model`). Per-position states are
k-mer resolution, so `hidden_states` upsamples each 6-mer embedding back to 6
nucleotides and `tokens_to_nucleotides` reports the resulting length, keeping the
shared head uniform with the 1-nt-per-token backbones.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from reporter.models import (
    Backbone,
    register_backbone,
    reset_backbone_weights,
    resolve_backbone,
)

KMER_SIZE = 6


def make_carbon_tokenizer(huggingface_tokenizer: Any) -> Any:
    """
    Adapt Carbon's hybrid tokenizer to the collator protocol
    `(seqs, *, max_length=None) -> LongTensor[B, L]` with a `.pad_token_idx`.

    Each raw ACGT sequence is right-padded to a multiple of 6 (so it splits into
    whole 6-mers with no ragged remainder), wrapped in `<dna>...</dna>`, then
    tokenized with `add_special_tokens=False` so the only framing is the explicit
    tags. The token layout is `[<dna>, kmer_1..K, </dna>]`, which `hidden_states`
    relies on (drop the two framing tokens, then repeat each 6-mer 6x).
    """

    def tokenize(seqs: list[str], *, max_length: int | None = None) -> Tensor:
        framed_list = []

        for seq in seqs:
            pad_length = (-len(seq)) % KMER_SIZE
            framed_list.append(f"<dna>{seq}{'A' * pad_length}</dna>")

        result_dict = huggingface_tokenizer(
            framed_list,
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
class CarbonBackbone(Backbone):
    """ Llama/Qwen-style 6-mer DNA LM from HuggingFaceBio (Carbon-500M/3B/8B). """

    FAMILY = "carbon"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        block = resolve_backbone(alias)
        huggingface_id = block.get("huggingface_id", alias)
        revision = block.get("revision")
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))
        load_dtype: torch.dtype | None = dtype

        if random_init:
            quantize = False

        # A non-quantized base must load in float32: without QLoRA's k-bit prep the
        # forward here is not autocast-covered (bf16 weights collide with the fp32
        # inputs), so load fp32 for both the --no-qlora and random-init paths.
        if not quantize:
            load_dtype = torch.float32

        kwargs: dict = {"trust_remote_code": True, "revision": revision}

        if quantize:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            # Quantized modules must load directly onto the assigned GPU.
            kwargs["device_map"] = {"": torch.cuda.current_device()}
        elif load_dtype is not None:
            kwargs["dtype"] = load_dtype

        # AutoModel gives the decoder trunk (last_hidden_state); if the repo only
        # registers a causal-LM class, drop its LM head via `.base_model`.
        try:
            module = AutoModel.from_pretrained(huggingface_id, **kwargs)
        except (ValueError, KeyError):
            module = AutoModelForCausalLM.from_pretrained(huggingface_id, **kwargs).base_model

        if quantize:
            import peft

            module = peft.prepare_model_for_kbit_training(
                module, use_gradient_checkpointing=False
            )

        if random_init:
            reset_backbone_weights(module)

        self.module = module
        self.tokenizer = make_carbon_tokenizer(
            AutoTokenizer.from_pretrained(
                huggingface_id, revision=revision, trust_remote_code=True
            )
        )
        self.embedding_dim = int(module.config.hidden_size)
        self._context_window = int(block.get("context_size", 510))

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Same-length model: fill the context window (a multiple of 6 so the
        # sequence splits into whole 6-mers). Split evenly; the extra bp of an
        # odd total goes to the right (matches NTv3 and GPN).
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        left_flank = total_flank // 2
        right_flank = (total_flank + 1) // 2

        return (left_flank, right_flank)

    def tokens_to_nucleotides(self, token_length: int) -> int:
        """
        `<dna>` prefix + K non-overlapping 6-mer tokens + `</dna>` suffix maps to
        6K nucleotides. The head is uniform across backbones and pools per
        nucleotide, so `hidden_states` upsamples the K 6-mer embeddings back to
        6K positions -- this returns that length for the collator's `central_mask`.
        """

        return max(token_length - 2, 0) * KMER_SIZE

    def hidden_states(
        self, module: Any, input_ids: Tensor, attention_mask: Tensor,
    ) -> Tensor:
        """
        Return NUCLEOTIDE-resolution hidden states so the shared head sees the
        same per-position layout as the 1-nt-per-token backbones.

        Run Carbon, drop the two `<dna>`/`</dna>` framing tokens, then repeat each
        6-mer embedding 6x along the sequence axis. Repeat (not interpolate): a
        6-mer embedding jointly encodes its 6 bp with no sub-token structure, so
        nearest-neighbour upsampling is the honest reconstruction, and a boundary
        6-mer then contributes to the central pool only through its covered
        nucleotides. (Assumes `pad_to_multiple_of = 1`, so the `</dna>` suffix is
        the last token; a token-padded variant would strip padding via
        `attention_mask` before repeating.)
        """

        from reporter.models import default_extract_hidden

        hidden = default_extract_hidden(module, input_ids, attention_mask)
        kmer_hidden = hidden[:, 1:-1, :]

        return kmer_hidden.repeat_interleave(KMER_SIZE, dim=1)
