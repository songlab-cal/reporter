"""
Paper models: DNABERT-2 (`dnabert2`)

Pinned DNABERT-2 encoder with BPE states expanded to nucleotide positions.
"""

from __future__ import annotations

import sys

import torch
from torch import Tensor

from reporter.models import Backbone, register_backbone, reset_backbone_weights, resolve_backbone


class DNABERT2Tokenizer:
    """Preserve every base, including individual unknown bases, without truncation."""

    def __init__(self, tokenizer):
        self.hf = tokenizer
        self.pad_token_idx = tokenizer.pad_token_id
        if not tokenizer.is_fast or self.pad_token_idx is None:
            raise ValueError("DNABERT-2 requires a fast tokenizer with a padding token")
        self.base_lengths = torch.zeros(len(tokenizer), dtype=torch.long)
        special = set(tokenizer.all_special_ids)
        for token, index in tokenizer.get_vocab().items():
            if index not in special:
                if not token or set(token) - set("ACGT"):
                    raise ValueError(f"Unexpected DNABERT-2 vocabulary token: {token!r}")
                self.base_lengths[index] = len(token)
        self.base_lengths[tokenizer.unk_token_id] = 1

    def __call__(self, sequences, *, max_length=None):
        sequences = [str(sequence).upper() for sequence in sequences]
        if any(not seq or set(seq) - set("ACGTNRYSWKMBDHV") for seq in sequences):
            raise ValueError("Expected nonempty DNA sequences without framing tokens")
        if max_length is not None and any(len(seq) != max_length for seq in sequences):
            raise ValueError("DNABERT-2 input must match the resolved nucleotide context")
        batch = self.hf(
            sequences, padding=True, truncation=False, add_special_tokens=True,
            return_offsets_mapping=True, return_tensors="pt",
        )
        ids, offsets = batch["input_ids"], batch["offset_mapping"]
        spans = self.base_lengths[ids]
        # Check every token's offsets, not just the total: dropping an N would
        # shift the central assay even if a later padding step restored the length.
        if not torch.equal(spans, offsets[..., 1] - offsets[..., 0]):
            raise ValueError("DNABERT-2 token spans disagree with nucleotide offsets")
        stops = spans.cumsum(1)
        active = spans > 0
        if not torch.equal((stops - spans)[active], offsets[..., 0][active]):
            raise ValueError("DNABERT-2 tokenizer skipped or reordered nucleotides")
        if spans.sum(1).tolist() != [len(seq) for seq in sequences]:
            raise ValueError("DNABERT-2 tokenizer lost nucleotide positions")
        return ids


def load_encoder_state(module, state):
    """Require every encoder weight; discard only the unused MLM/pooler heads."""
    encoder = {}
    for name, value in state.items():
        if name.startswith("cls."):
            continue
        name = name.removeprefix("bert.")
        if name.startswith("pooler."):
            continue
        encoder[name] = value
    module.load_state_dict(encoder, strict=True)


def _load_base(source, revision, pad_token_id):
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(source, revision=revision, trust_remote_code=True)
    config.pad_token_id = pad_token_id
    # The upstream ALiBi constructor cannot run on a meta device.
    with torch.device("cpu"):
        module = AutoModel.from_config(
            config, trust_remote_code=True, code_revision=revision, add_pooling_layer=False,
        )
    state = torch.load(
        hf_hub_download(source, "pytorch_model.bin", revision=revision),
        map_location="cpu", weights_only=True,
    )
    load_encoder_state(module, state)
    # Upstream's historical Triton kernels do not support current Triton.
    # Use its own PyTorch attention implementation with identical ALiBi masking.
    sys.modules[type(module).__module__].flash_attn_qkvpacked_func = None
    return module


@register_backbone
class DNABERT2Backbone(Backbone):
    FAMILY = "dnabert2"

    def __init__(self, alias, *, dtype=torch.bfloat16, quantize=False, random_init=False):
        from transformers import AutoTokenizer

        del dtype  # FP32 weights; the training loop controls autocast.
        if quantize:
            raise ValueError("DNABERT-2 uses unquantized LoRA")
        block = resolve_backbone(alias)
        source, revision = block["huggingface_id"], block["revision"]
        self.tokenizer = DNABERT2Tokenizer(AutoTokenizer.from_pretrained(
            source, revision=revision, trust_remote_code=True,
        ))
        self.module = _load_base(source, revision, self.tokenizer.pad_token_idx)
        if random_init:
            reset_backbone_weights(self.module)
        self.embedding_dim = int(self.module.config.hidden_size)
        self._context_window = int(block["context_size"])
        self.pad_to_multiple_of = 1
        self.crop_offset = 0

    def flank_size(self, oligo_length):
        if oligo_length > self._context_window:
            raise ValueError("Assayed sequence exceeds DNABERT-2 context")
        total = self._context_window - oligo_length
        return total // 2, total - total // 2

    def tokens_to_nucleotides(self, token_length):
        return self._context_window

    def hidden_states(self, module, input_ids: Tensor, attention_mask: Tensor):
        hidden = module(input_ids=input_ids, attention_mask=attention_mask)[0]
        spans = self.tokenizer.base_lengths.to(input_ids.device)[input_ids]
        if not (spans.sum(1) == self._context_window).all():
            raise ValueError("DNABERT-2 tokens do not cover the resolved nucleotide context")
        return torch.stack([
            row.repeat_interleave(lengths, dim=0, output_size=self._context_window)
            for row, lengths in zip(hidden, spans, strict=True)
        ])
