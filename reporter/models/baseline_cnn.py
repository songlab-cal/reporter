"""
Paper models: From-Scratch Baseline (`from_scratch_baseline`)

Baseline: a plain gated dilated 1D CNN trained fully from scratch on each study.

Cloned (encoder only) from the songlab MLM-baseline CNN
(https://huggingface.co/songlab/mlm-baseline-tair10), trimmed to the parts we use:
the embedding + gated dilated conv stack, run same-length (no `reduce_window`
trimming) so the model is fed the oligo alone with no genomic flank -- the
convolutions' `"same"` padding is the only context outside the oligo. The MLM
`output_layer` is dropped; the study's task head replaces it. There is no
reverse-complement machinery: the RC equivariance of the original was a
training-time weight constraint, not architecture, and we train from random init.

Used as the from-scratch supervised baseline (full training, no LoRA -- see
`full_finetune` in the training pipeline): the answer to "how far can you get
training from scratch instead of adapting a pretrained model?".
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.modeling_outputs import BaseModelOutput

from reporter.models import Backbone, register_backbone, resolve_backbone


# 6-token alphabet A, C, G, T, N, pad -- matches the source CNN's num_input_tokens.
# Non-ACGT characters map to N (id 4); the pad token is id 5.
_ALPHABET: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4, "-": 5}
_UNKNOWN_TOKEN_IDX: int = _ALPHABET["N"]
_PAD_TOKEN_IDX: int = _ALPHABET["-"]


def baseline_cnn_tokenizer(seqs: list[str], *, max_length: int | None = None) -> Tensor:
    """
    1-bp tokenizer over `ACGTN-` (pad id 5); unknown characters map to N (id 4).

    Returns a `(B, L)` LongTensor right-padded to the longest sequence.
    `max_length`, if given, truncates each sequence before padding.
    """

    encoded_seqs = [[_ALPHABET.get(char, _UNKNOWN_TOKEN_IDX) for char in seq.upper()] for seq in seqs]

    if max_length is not None:
        encoded_seqs = [id_list[:max_length] for id_list in encoded_seqs]

    width = max((len(id_list) for id_list in encoded_seqs), default=0)

    for id_list in encoded_seqs:
        id_list.extend([_PAD_TOKEN_IDX] * (width - len(id_list)))

    return torch.tensor(encoded_seqs, dtype=torch.long)


baseline_cnn_tokenizer.pad_token_idx = _PAD_TOKEN_IDX


class GatedConv1dBlock(nn.Module):
    """ Gated 1D conv block with residual + LayerNorm (same-length, `"same"` padding) """

    def __init__(self, model_dim: int, kernel_size: int, dilation_rate: int = 1) -> None:
        super().__init__()

        assert kernel_size % 2 == 1, "kernel_size must be odd"

        self.filter_conv = nn.Conv1d(
            model_dim, model_dim, kernel_size=kernel_size, dilation=dilation_rate, padding="same"
        )
        self.gate_conv = nn.Conv1d(
            model_dim, model_dim, kernel_size=kernel_size, dilation=dilation_rate, padding="same"
        )
        self.layer_norm = nn.LayerNorm(model_dim)

    def forward(self, input_tensor: Tensor) -> Tensor:
        filter_tensor = self.filter_conv(input_tensor.swapaxes(1, 2)).swapaxes(1, 2)
        gate_tensor = self.gate_conv(input_tensor.swapaxes(1, 2)).swapaxes(1, 2)

        return input_tensor + self.layer_norm(filter_tensor * F.silu(gate_tensor))


class FFNBlock(nn.Module):
    """ Two-layer feedforward block with residual """

    def __init__(self, model_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(model_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, model_dim),
            nn.LayerNorm(model_dim),
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        return input_tensor + self.layers(input_tensor)


class BaselineCNN(nn.Module):
    """
    Residual gated dilated 1D CNN encoder over the 6-token alphabet.

    Forward returns an HF-shaped `BaseModelOutput` whose `last_hidden_state` is
    `(B, L, model_dim)` at nucleotide resolution (same length as the input), so the
    existing `NBSequenceModel` / task head consume it with no changes.
    """

    def __init__(
        self,
        *,
        model_dim: int,
        num_stacks: int,
        num_blocks_per_stack: int,
        feedforward_dim: int,
        kernel_size: int | list[int],
        num_input_tokens: int,
    ) -> None:
        super().__init__()

        kernel_size_list = (
            [kernel_size] * num_blocks_per_stack if isinstance(kernel_size, int) else list(kernel_size)
        )
        assert len(kernel_size_list) == num_blocks_per_stack, (
            f"kernel_size length {len(kernel_size_list)} != num_blocks_per_stack {num_blocks_per_stack}"
        )

        self._kernel_size_list = kernel_size_list
        self.num_stacks = num_stacks
        self.embedding = nn.Embedding(num_input_tokens, model_dim)
        block_list: list[nn.Module] = []

        for __ in range(num_stacks):
            dilation_rate = 1

            for block_idx in range(num_blocks_per_stack):
                block_list.append(GatedConv1dBlock(model_dim, kernel_size_list[block_idx], dilation_rate))
                block_list.append(FFNBlock(model_dim, feedforward_dim))
                dilation_rate *= 2

        self.submodules = nn.Sequential(*block_list)

    @property
    def receptive_field(self) -> int:
        """ Per-position receptive field in bp (must exceed the largest oligo) """

        return self.num_stacks * sum((k - 1) * 2**i for i, k in enumerate(self._kernel_size_list)) + 1

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None,
        output_hidden_states: bool = False, **__: Any,
    ) -> Any:
        del attention_mask, output_hidden_states  # dense CNN: no mask, single hidden state

        hidden_state = self.submodules(self.embedding(input_ids))

        return BaseModelOutput(last_hidden_state=hidden_state)


@register_backbone
class Baseline(Backbone):
    """
    From-scratch supervised baseline: a plain gated dilated CNN, fully trained (no
    LoRA) from random init on each study, fed the oligo alone (same-length, no flank).

    YAML fields: `model_dim`, `num_stacks`, `num_blocks_per_stack`, `feedforward_dim`,
    `kernel_size`, `num_input_tokens`. `crop_offset`/`flank_size` stay at the ABC
    defaults (0 / (0, 0)), so the pipeline feeds the oligo with no genomic context.
    """

    FAMILY = "baseline-cnn"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        del dtype, quantize, random_init  # always from scratch; no-LoRA via full_finetune

        block = resolve_backbone(alias)
        model_dim = int(block.get("model_dim", 256))

        self.module = BaselineCNN(
            model_dim=model_dim,
            num_stacks=int(block.get("num_stacks", 6)),
            num_blocks_per_stack=int(block.get("num_blocks_per_stack", 4)),
            feedforward_dim=int(block.get("feedforward_dim", 2048)),
            kernel_size=block.get("kernel_size", [11, 5, 5, 5]),
            num_input_tokens=int(block.get("num_input_tokens", 6)),
        )
        self.tokenizer = baseline_cnn_tokenizer
        self.embedding_dim = model_dim
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))
