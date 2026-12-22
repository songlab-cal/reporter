"""
Baseline embedding: frozen seed-deterministic random projection over the
closed alphabet `ACGT-` (`-` at id 4). Used as the "no pretraining at
all" floor for head/probe sweeps.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from transformers.modeling_outputs import BaseModelOutput

from reporter.models import Backbone, LoRAConfig, register_backbone, resolve_backbone


BASELINE_ALPHABET: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3, "-": 4}
BASELINE_PAD_TOKEN_IDX: int = BASELINE_ALPHABET["-"]


def baseline_tokenizer(seqs: list[str], *, max_length: int | None = None) -> Tensor:
    """
    1-bp tokenizer for `BASELINE_ALPHABET` (`ACGT-`, `-` at id 4). The vocab
    is closed: any character outside `ACGT-` raises `KeyError`. Pure-MPRA
    sequences are all ACGT, so this is the right strictness for the
    baseline; the gated CNN tokenizer is the one that accepts N (because the CNN
    model was pretrained on data containing N).

    Returns a `(B, L)` LongTensor right-padded to the longest sequence with
    `BASELINE_PAD_TOKEN_IDX`. `max_length`, if given, truncates each
    sequence to that many tokens before padding.
    """

    encoded_seqs = [[BASELINE_ALPHABET[char] for char in seq.upper()] for seq in seqs]

    if max_length is not None:
        encoded_seqs = [id_list[:max_length] for id_list in encoded_seqs]

    max_length = max((len(id_list) for id_list in encoded_seqs), default=0)

    for id_list in encoded_seqs:
        id_list.extend([BASELINE_PAD_TOKEN_IDX] * (max_length - len(id_list)))

    return torch.tensor(encoded_seqs, dtype=torch.long)


baseline_tokenizer.pad_token_idx = BASELINE_PAD_TOKEN_IDX


class EmbeddingModule(nn.Module):
    """ Embedding lookup wrapped to return an HF-shaped `BaseModelOutput`. """

    def __init__(self, embedding: nn.Embedding) -> None:
        super().__init__()
        self.embedding = embedding

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None, **__: Any) -> Any:
        return BaseModelOutput(last_hidden_state=self.embedding(input_ids))


@register_backbone
class BaselineEmbedding(Backbone):
    """
    Frozen random-projection baseline: each base in `ACGT-` maps to a fixed
    `embedding_dim`-vector drawn N(0, 1) from `seed`. The head is the only
    learnable part of the assembled model.

    YAML fields (all optional): `embedding_dim: 512`, `seed: 0`.
    """

    FAMILY = "baseline-embedding"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        del dtype, quantize, random_init  # baseline is always frozen & untrained

        block = resolve_backbone(alias)
        embedding_dim = int(block.get("embedding_dim", 512))
        seed = int(block.get("seed", 0))

        embedding = nn.Embedding(len(BASELINE_ALPHABET), embedding_dim)
        generator = torch.Generator().manual_seed(seed)

        with torch.no_grad():
            nn.init.normal_(embedding.weight, generator=generator)

        embedding.weight.requires_grad_(False)

        self.module = EmbeddingModule(embedding)
        self.tokenizer = baseline_tokenizer
        self.embedding_dim = embedding_dim
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))

    def apply_lora(self, config: LoRAConfig) -> None:
        """ No-op: the baseline backbone is frozen by construction. """

        del config
