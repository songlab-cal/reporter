"""
gLM2 (Tattabio) mixed-modality genomic language model -- bare-nucleotide arm.

gLM2 represents a genomic contig as an ordered list of elements, where each
element is either a coding sequence tokenized per amino acid (uppercase) or an
intergenic sequence tokenized per nucleotide (lowercase), with a `<+>` or `<->`
strand token prepended to every element (Cornman et al., ICLR 2025, sec. 4.1).
It is a masked encoder: 30% of both CDS and IGS tokens are masked and
cross-entropy is applied ONLY at masked positions, so output at an unmasked
position is untrained -- the same regime that makes Caduceus and PhyloGPN copy
their input. Score it masked, and check `top1_accuracy`, before trusting any
unmasked likelihood from this family.

This backbone is the protocol-consistent arm: the same 2,048-bp genomic window
every other backbone receives, presented as a single positive-strand intergenic
element. It requires no gene calls. Consequently the flanking nucleotides are
NOT translated and the model's mixed-modality contextualization -- its entire
claim over a plain nucleotide LM -- goes unused. Note also that gLM2's
preprocessing removed every edge intergenic element from the corpus, so an IGS
at the boundary of the context is out of distribution by construction.

Two facts drive this implementation:

- The vocabulary is 37 tokens and the nucleotides sit at ids 29-32 in the order
  `a, t, c, g` -- NOT ACGT. Never slice four contiguous logits assuming ACGT
  order; resolve ids through the tokenizer by token string. `NUCLEOTIDE_TOKENS`
  below exists so downstream likelihood code has one place to get this right.
- There is no lowercase `n`. Ambiguity codes exist only for amino acids, so an
  `N` in a genomic flank would tokenize to `<unk>`, which gLM2 never saw in
  pretraining. Ambiguous bases are rewritten to `<mask>` instead: an MLM saw
  `<mask>` at exactly the positions whose base it was asked to infer, so it is
  the in-distribution spelling of "unknown nucleotide here". Note that `N` at id
  17 is ASPARAGINE, the amino acid, and must never be used for this.
  On `prokaryote_promoter` at a 2,048-bp window this touches 0.35 percent of
  training rows (0.0346 percent of bases); the affected rows are contig-edge
  windows whose flank runs off the assembly, up to 41 percent ambiguous. Every
  other backbone in the panel has a real `N` token and scores those rows, so
  rewriting rather than dropping them keeps the eval set comparable.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from reporter.models import (
    Backbone,
    register_backbone,
    reset_backbone_weights,
    resolve_backbone,
)

# Canonical DNA bases as gLM2 spells them. Order here is OUR convention (ACGT);
# the ids are resolved through the tokenizer, never assumed contiguous.
NUCLEOTIDE_TOKENS = ("a", "c", "g", "t")

# A positive-strand element marker. The bare-oligo arm emits exactly one.
POSITIVE_STRAND_TOKEN = "<+>"

# Any symbol that is not a canonical base -- N and the IUPAC degeneracy codes --
# is rewritten to this. `<mask>` is one token, so the 1-token-per-base length
# accounting that `nucleotides_to_tokens` relies on is preserved exactly.
AMBIGUOUS_BASE_TOKEN = "<mask>"
_CANONICAL_BASES = frozenset(NUCLEOTIDE_TOKENS)

# A sanity ceiling, not a quality bar: the measured worst single window on
# prokaryote_promoter is 41 percent ambiguous, so anything above half the batch
# means a staging or coordinate fault upstream, not real assembly gaps.
MAX_AMBIGUOUS_FRACTION = 0.5

# `<unk>` must never reach the model: gLM2 has no out-of-vocabulary nucleotide,
# so an `<unk>` means the rewrite below missed a symbol.
MAX_UNKNOWN_FRACTION = 0.0


def nucleotide_token_ids(huggingface_tokenizer: Any) -> dict[str, int]:
    """
    Map each canonical base to its gLM2 token id, by token string.

    Exists to keep callers away from `range(29, 33)`: gLM2 orders its
    nucleotides `a, t, c, g`, so a contiguous slice read as ACGT silently
    transposes C and T and yields plausible, wrong log-probabilities.
    """

    ids = {}
    for base in NUCLEOTIDE_TOKENS:
        token_id = huggingface_tokenizer.convert_tokens_to_ids(base)
        if token_id is None or token_id == huggingface_tokenizer.unk_token_id:
            raise ValueError(f"gLM2 tokenizer does not define base {base!r}")
        ids[base] = int(token_id)

    if len(set(ids.values())) != len(NUCLEOTIDE_TOKENS):
        raise ValueError(f"gLM2 nucleotide ids are not distinct: {ids}")

    return ids


def rewrite_ambiguous(seq: str) -> str:
    """
    Lowercase `seq` and rewrite every non-canonical symbol to `<mask>`.

    gLM2 distinguishes its two modalities by case, so the lowercasing is what
    declares this window to be nucleotides rather than a peptide. `N` and the
    IUPAC degeneracy codes have no lowercase nucleotide token; each becomes one
    `<mask>` token, which keeps the window's token count equal to its base count
    and hands the model a symbol it saw throughout pretraining.
    """

    lowered = seq.lower()
    if _CANONICAL_BASES.issuperset(lowered):
        return lowered
    return "".join(
        char if char in _CANONICAL_BASES else AMBIGUOUS_BASE_TOKEN for char in lowered
    )


def wrap_glm2_tokenizer(huggingface_tokenizer: Any, *, context_window: int) -> Any:
    """
    Adapt gLM2's tokenizer to the trainer's `(seqs, *, max_length=None) -> Tensor`
    protocol, presenting each window as one positive-strand intergenic element.

    Lowercases the sequence, because gLM2 disambiguates its two modalities by
    case: uppercase `A` is alanine and lowercase `a` is adenine. Prepends
    `<+>`, which costs one token, so a 2,048-bp window is 2,049 tokens -- well
    inside the 4,096-token window even before coding stretches compress.
    """

    unknown_id = huggingface_tokenizer.unk_token_id
    mask_id = huggingface_tokenizer.mask_token_id

    def tokenize(seqs: list[str], *, max_length: int | None = None) -> Tensor:
        elements = [
            POSITIVE_STRAND_TOKEN + rewrite_ambiguous(seq) for seq in seqs
        ]
        result = huggingface_tokenizer(
            elements,
            padding="longest",
            truncation=max_length is not None,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = result["input_ids"]

        if mask_id is not None:
            ambiguous = (input_ids == mask_id).float().mean().item()
            if ambiguous > MAX_AMBIGUOUS_FRACTION:
                raise ValueError(
                    f"gLM2 batch is {ambiguous:.1%} ambiguous bases (ceiling "
                    f"{MAX_AMBIGUOUS_FRACTION:.0%}); the worst single real window "
                    "measured is 41%, so this is a staging or coordinate fault, "
                    "not assembly gaps"
                )

        if unknown_id is not None:
            unknown = (input_ids == unknown_id).float().mean().item()
            if unknown > MAX_UNKNOWN_FRACTION:
                raise ValueError(
                    f"gLM2 window is {unknown:.2%} <unk>; every symbol must map to "
                    "a base or to <mask>, so the ambiguity rewrite missed one"
                )

        return input_ids

    tokenize.pad_token_idx = huggingface_tokenizer.pad_token_id or 0
    tokenize.nucleotide_ids = nucleotide_token_ids(huggingface_tokenizer)
    tokenize.context_window = context_window

    return tokenize


@register_backbone
class GLM2Backbone(Backbone):
    """Tattabio gLM2 encoder over a single intergenic element, head discarded."""

    FAMILY = "glm2"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        if quantize:
            raise ValueError("gLM2 uses unquantized LoRA")

        block = resolve_backbone(alias)
        huggingface_id = block.get("huggingface_id", alias)
        revision = block.get("revision")
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))
        self._context_window = int(block.get("context_size", 2048))

        # gLM2 ships its own configuration/modeling/tokenizer modules inside the
        # model repo, so `revision` pins the executed remote code as well as the
        # weights. Keep both callers below on the same pinned revision.
        load_dtype = dtype if torch.cuda.is_available() else torch.float32
        module, loading = AutoModelForMaskedLM.from_pretrained(
            huggingface_id,
            revision=revision,
            trust_remote_code=True,
            dtype=load_dtype,
            output_loading_info=True,
        )
        if any(loading.get(key) for key in (
            "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs",
        )):
            raise ValueError(f"gLM2 checkpoint does not match its architecture: {loading}")

        # `gLM2ForMaskedLM` holds the encoder as `.glm2`; drop the pretraining
        # head for the fine-tuning arm. The head stays reachable from the
        # checkpoint for the masked likelihood screen, which needs it.
        encoder = getattr(module, "glm2", module)

        if random_init:
            reset_backbone_weights(encoder)

        self.module = encoder
        self.tokenizer = wrap_glm2_tokenizer(
            AutoTokenizer.from_pretrained(
                huggingface_id, revision=revision, trust_remote_code=True,
            ),
            context_window=self._context_window,
        )
        # gLM2Config names the width `dim`, not `hidden_size`.
        self.embedding_dim = int(encoder.config.dim)
        self.crop_offset = 0

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Same-length model: fill the context window with native genomic
        # context, matching NTv3 and GPN. The odd bp goes right.
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        return (total_flank // 2, (total_flank + 1) // 2)

    def nucleotides_to_tokens(self, nucleotide_length: int) -> int:
        # The leading `<+>` element marker needs a token of its own, so a
        # 2,048 bp window is 2,049 tokens. Well inside gLM2's 4,096-token
        # window even before coding stretches compress threefold.
        return nucleotide_length + 1

    def tokens_to_nucleotides(self, token_length: int) -> int:
        # One leading `<+>` element marker covers no nucleotide.
        return token_length - 1

    def hidden_states(
        self, module: nn.Module, input_ids: Tensor, attention_mask: Tensor,
    ) -> Tensor:
        output = module(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            hidden = output.hidden_states[-1]

        # Drop the `<+>` position so the shared nucleotide-resolution head and
        # the collator's `central_mask` line up with every other backbone.
        return hidden[:, 1:, :]
