"""
Paper models: MarinDNA-m5.1 (`marindna_m5_1`)

MarinDNA (Open Athena, `marin-dna/marin-dna-exp135-m5.1`)

A 1.12B-parameter `Qwen3ForCausalLM` decoder trained on ~166B nucleotides of curated animal
genomic regions (CDS, upstream/promoter, downstream, plus enhancer and ncRNA projected through
the Zoonomia alignment). Single-nucleotide vocabulary, so hidden states are already at nucleotide
resolution and both `tokens_to_nucleotides` and `default_extract_hidden` apply unchanged.

Two properties set it apart from every other backbone in the panel:

The context window is 256 TOKENS = 1 `[BOS]` + 255 bases, an order of magnitude below the next
smallest (PhyloGPN's 481 bp receptive field, GPN's 512 bp window). Since the panel's longest oligo
is 249 bp, every element fits, but with at most a few bp of genomic flank per side -- this model is
scored essentially flank-free while the rest of the panel gets a padded window. That is the
checkpoint's design (the authors chose a short window deliberately, to sit on individual functional
elements) and not a defect, but it is the reading to keep in mind in the context-length figures.

The trunk is CAUSAL. Position `i` reads only positions `<= i`, so an oligo's positions carry left
flank but no right flank context -- the same caveat `ArGambaBackbone` documents. `flank_size` still
splits the window evenly rather than pushing it all left: the head pools the oligo's own positions,
whose later bases do see the earlier ones, and an even split keeps the window convention uniform
with every other same-length backbone.

Loads through plain `AutoModelForCausalLM` (no `trust_remote_code`: the checkpoint declares a
stock Qwen3 architecture) and drops the LM head via `.base_model`. The shipped fast tokenizer is
bypassed in favour of a hand-built char map, matching `make_gamba_tokenizer`'s collator protocol;
the ids below are pinned against the checkpoint's vocabulary by
`tests/test_marindna_backbone.py`, behaviourally as well as by file.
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

# The shipped vocabulary (`tokenizer.json`): ids are positional and the base symbols are LOWERCASE.
MARINDNA_PAD_ID = 0
MARINDNA_UNK_ID = 1
MARINDNA_BOS_ID = 2
MARINDNA_BASE_TO_ID = {"A": 3, "C": 4, "G": 5, "T": 6}

# 1 [BOS] + 255 bases. `context_size` in config.yaml is the DNA half (255); this is the token axis.
MARINDNA_TOKEN_WINDOW = 256


def make_marindna_tokenizer() -> Any:
    """
    Hand-built char tokenizer matching the collator protocol
    `(seqs, *, max_length=None) -> LongTensor[B, L]` with a `.pad_token_idx`.

    Prepends `[BOS]`, which the model was trained with, so the token axis is one longer than the
    nucleotide axis; `MarinDNABackbone.hidden_states` strips that column back off and
    `tokens_to_nucleotides` reports the shortened length, keeping nucleotide `i` at position `i`
    for the collator's `central_mask`. Non-ACGT characters map to `[UNK]`; right-padded to the
    batch's longest sequence with `[PAD]`.
    """

    def tokenize(seqs: list[str], *, max_length: int | None = None) -> Tensor:
        row_list = []

        for seq in seqs:
            seq = seq.upper()

            if max_length is not None:
                seq = seq[:max_length]

            row_list.append(
                [MARINDNA_BOS_ID] + [MARINDNA_BASE_TO_ID.get(char, MARINDNA_UNK_ID) for char in seq]
            )

        width = max(len(row) for row in row_list)
        padded_list = [row + [MARINDNA_PAD_ID] * (width - len(row)) for row in row_list]

        return torch.tensor(padded_list, dtype=torch.long)

    tokenize.pad_token_idx = MARINDNA_PAD_ID

    return tokenize


@register_backbone
class MarinDNABackbone(Backbone):
    """ MarinDNA: 1.12B causal Qwen3 DNA LM over a single-nucleotide vocabulary, 255 bp window. """

    FAMILY = "marindna"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        from transformers import AutoModelForCausalLM

        block = resolve_backbone(alias)
        huggingface_id = block.get("huggingface_id", alias)
        revision = block.get("revision")
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))
        load_dtype: torch.dtype | None = dtype

        if random_init:
            quantize = False

        # Same rule as Carbon: without QLoRA's k-bit prep the forward is not autocast-covered, so a
        # non-quantized base must load fp32 or bf16 weights collide with fp32 inputs.
        if not quantize:
            load_dtype = torch.float32

        kwargs: dict = {}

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

        module = AutoModelForCausalLM.from_pretrained(huggingface_id, **kwargs).base_model

        if quantize:
            import peft

            module = peft.prepare_model_for_kbit_training(module, use_gradient_checkpointing=False)

        if random_init:
            reset_backbone_weights(module)

        self.module = module
        self.tokenizer = make_marindna_tokenizer()
        self.embedding_dim = int(module.config.hidden_size)
        self._context_window = int(block.get("context_size", MARINDNA_TOKEN_WINDOW - 1))

        assert self._context_window <= MARINDNA_TOKEN_WINDOW - 1, (
            f"MarinDNA holds {MARINDNA_TOKEN_WINDOW - 1} bases beside [BOS]; "
            f"config asks for {self._context_window}"
        )

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Same-length model: fill the window with genomic flank, splitting the total as evenly as
        # possible with the odd bp going right (identical to NTv3, GPN, Carbon and ArGamba). At a
        # 255 bp window this is a handful of bp for most studies and (0, 0) for the longest oligos.
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        return (total_flank // 2, (total_flank + 1) // 2)

    def tokens_to_nucleotides(self, token_length: int) -> int:
        """
        The tokenizer prepends `[BOS]`, so `L` tokens carry `L - 1` nucleotides

        `hidden_states` drops that column, and the collator builds `central_mask` against this
        length -- so nucleotide `i` sits at position `i` as it does for every 1-nt-per-token
        backbone.
        """

        return max(token_length - 1, 0)

    def hidden_states(
        self, module: Any, input_ids: Tensor, attention_mask: Tensor,
    ) -> Tensor:
        """
        Per-position hidden states `(B, L - 1, hidden_size)` at nucleotide resolution

        The `[BOS]` column is stripped so the axis is nucleotide-aligned. The trunk is causal:
        position `i` reads only positions `<= i`, so the oligo's bases see the left flank and each
        other but never the right flank.
        """

        from reporter.models import default_extract_hidden

        hidden = default_extract_hidden(module, input_ids, attention_mask)

        assert hidden.shape[-1] == self.embedding_dim, (
            f"MarinDNA hidden width {tuple(hidden.shape)} last dim != embedding_dim "
            f"{self.embedding_dim} (input_ids {tuple(input_ids.shape)})"
        )

        return hidden[:, 1:, :]
