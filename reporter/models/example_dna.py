"""Small, self-contained adapter template. No pretrained assets or benchmark claims."""

from types import SimpleNamespace

import torch
from torch import nn

from reporter.models import Backbone, register_backbone, resolve_backbone


def tokenize(sequences, *, max_length=None):
    alphabet = {base: i + 1 for i, base in enumerate("ACGTN")}
    rows = [[alphabet[base] for base in sequence.upper()[:max_length]] for sequence in sequences]
    length = max(map(len, rows), default=0)
    return torch.tensor([row + [0] * (length - len(row)) for row in rows], dtype=torch.long)


tokenize.pad_token_idx = 0


class DNAEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embedding = nn.Embedding(6, width, padding_idx=0)
        self.conv = nn.Conv1d(width, width, kernel_size=3, padding=1)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        hidden = self.embedding(input_ids)
        hidden = torch.nn.functional.gelu(self.conv(hidden.transpose(1, 2))).transpose(1, 2)
        if attention_mask is not None:
            hidden = hidden * attention_mask.unsqueeze(-1)
        return SimpleNamespace(last_hidden_state=hidden)


@register_backbone
class ExampleDNABackbone(Backbone):
    FAMILY = "example-dna"

    def __init__(self, alias, *, dtype=torch.float32, quantize=False, random_init=False):
        if quantize:
            raise ValueError("The example adapter does not support quantization")
        self.embedding_dim = int(resolve_backbone(alias).get("embedding_dim", 16))
        self.module = DNAEncoder(self.embedding_dim).to(dtype=dtype)
        self.tokenizer = tokenize

