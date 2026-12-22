"""
Paper models: SpeciesLM 5' (`specieslm_5prime`)

SpeciesLM 5' upstream backbone (Gagneur lab, gagneurlab/SpeciesLM).

DNABERT-style BERT masked LM over an overlapping stride-1 6-mer tokenization,
trained on 806 fungal species. Each input is a space-joined "word" sequence: an
optional species-name word followed by one word per overlapping 6-mer. Two
aliases exercise the paper's species-token claim:

- `specieslm-upstream` prepends a yeast proxy species token (Saccharomyces was
  held out of training, so a Saccharomycetaceae relative stands in).
- `specieslm-upstream-agnostic` (revision upstream_agnostic_lm) prepends nothing.

The 5' model expects a 1003 bp window (1000 bp upstream + the 3 bp start codon);
the flank fills it NTv3-style. Loads without trust_remote_code via AutoModelForMaskedLM.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from reporter.models import (
    Backbone,
    default_extract_hidden,
    register_backbone,
    reset_backbone_weights,
    resolve_backbone,
)


KMER_SIZE = 6


def kmers_stride1(seq: str, kmer_size: int = KMER_SIZE) -> list[str]:
    """ Overlapping stride-1 k-mers: the k-mer at index i starts at nucleotide i """

    return [seq[i:i + kmer_size] for i in range(len(seq) - kmer_size + 1)]


@register_backbone
class SpeciesLMBackbone(Backbone):
    """ Gagneur-lab SpeciesLM 5' upstream BERT (species-aware and agnostic). """

    FAMILY = "specieslm"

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
        species_proxy = block.get("species_proxy")
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))
        load_dtype: torch.dtype | None = dtype

        if random_init:
            quantize = False

        # A non-quantized base must load in float32: without QLoRA's k-bit prep the
        # forward here is not autocast-covered (bf16 weights collide with the fp32
        # inputs), so load fp32 for both the --no-qlora and random-init paths.
        if not quantize:
            load_dtype = torch.float32

        kwargs: dict[str, Any] = {"revision": revision}

        if quantize:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        elif load_dtype is not None:
            kwargs["torch_dtype"] = load_dtype

        full_model = AutoModelForMaskedLM.from_pretrained(huggingface_id, **kwargs)
        module = full_model.bert

        if quantize:
            import peft

            module = peft.prepare_model_for_kbit_training(
                module, use_gradient_checkpointing=False
            )

        if random_init:
            reset_backbone_weights(module)

        tokenizer = AutoTokenizer.from_pretrained(huggingface_id, revision=revision)

        if species_proxy is not None:
            vocab = tokenizer.get_vocab()
            assert species_proxy in vocab, (
                f"species proxy {species_proxy!r} is not a token in the {alias!r} vocab"
            )

        self.module = module
        self.embedding_dim = int(full_model.config.hidden_size)
        self.tokenizer = make_specieslm_tokenizer(tokenizer, species_proxy=species_proxy)
        self._context_window = int(block.get("context_size", 1003))

        # Non-k-mer tokens flanking the k-mer words: [CLS] + optional species word
        # (prefix) and [SEP] (suffix). Fixed at load time so `tokens_to_nucleotides`
        # and `hidden_states` share the k-mer alignment.
        self._prefix_length = 1 + (1 if species_proxy is not None else 0)
        self._suffix_length = 1

    def tokens_to_nucleotides(self, token_length: int) -> int:
        """
        Nucleotide length of the per-position states for `token_length` tokens.

        The token sequence is [CLS] (+species) then K overlapping-6-mer words then
        [SEP], so K = token_length - prefix - suffix k-mer tokens. Stride-1 6-mers
        cover K + 5 nucleotides (the k-mer at index i starts at nucleotide i; the
        last 5 nucleotides have no starting k-mer), so `hidden_states` returns
        K + 5 positions.
        """

        num_kmers = token_length - self._prefix_length - self._suffix_length

        return max(num_kmers, 0) + (KMER_SIZE - 1)

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Fill the 1000 bp window exactly with genomic context (NTv3-style). Split
        # the total as evenly as possible; the extra bp of an odd total goes right.
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        left_flank = total_flank // 2
        right_flank = (total_flank + 1) // 2

        return (left_flank, right_flank)

    def hidden_states(
        self, module: Any, input_ids: Tensor, attention_mask: Tensor,
    ) -> Tensor:
        """
        Return NUCLEOTIDE-resolution hidden states `(B, L_nuc, D)` so the shared
        head sees the same per-position layout as the 1-nt-per-token backbones.

        Drop the [CLS] + optional species prefix and the [SEP] suffix, keeping the
        K k-mer token states (the k-mer at index i represents nucleotide i). The
        last 5 nucleotides have no starting k-mer token, so extend by repeating the
        final k-mer state (nearest-neighbour), matching Carbon's upsampling spirit.
        Assumes `pad_to_multiple_of == 1` and a uniform-length batch (deboer is
        window-filled to 1000 bp), so [SEP] is the last real token.
        """

        hidden = default_extract_hidden(module, input_ids, attention_mask)
        kmer_hidden = hidden[:, self._prefix_length:hidden.shape[1] - self._suffix_length, :]
        tail = kmer_hidden[:, -1:, :].expand(-1, KMER_SIZE - 1, -1)

        return torch.concat([kmer_hidden, tail], dim=1)


def make_specieslm_tokenizer(huggingface_tokenizer: Any, *, species_proxy: str | None) -> Any:
    """
    Adapt the SpeciesLM BERT tokenizer to the `(seqs, *, max_length=None) -> Tensor`
    collator protocol. Each nucleotide sequence becomes overlapping 6-mer words
    joined by spaces, with the proxy species word prepended for the species-aware
    variant. Forces right padding; `.pad_token_idx` mirrors the HF pad id.
    """

    huggingface_tokenizer.padding_side = "right"
    prefix = f"{species_proxy} " if species_proxy is not None else ""

    def tokenize(seqs: list[str], *, max_length: int | None = None) -> Tensor:
        del max_length  # window is fixed; k-mer count < nucleotide count, no truncation
        word_sequence_list = [prefix + " ".join(kmers_stride1(seq)) for seq in seqs]
        result_dict = huggingface_tokenizer(
            word_sequence_list, padding="longest", return_tensors="pt",
        )

        return result_dict["input_ids"]

    tokenize.pad_token_idx = huggingface_tokenizer.pad_token_id or 0

    return tokenize
