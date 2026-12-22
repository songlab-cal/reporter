"""
AlphaGenome backbone tests

The backbone tests build a randomly-initialized encoder (`random_init=True`) so they run
without the 878 MB checkpoint; they check shapes, the flank contract and the LoRA padding
repair, none of which depend on the weights.
"""

from __future__ import annotations

import pytest
import torch

from reporter.models import FAMILY_TO_BACKBONE, LoRAConfig
from reporter.models.alphagenome import ENCODER_DIM, ENCODER_RESOLUTION_BP

LORA_TARGETS = ".*\\.(conv1|conv)$"


@pytest.fixture(scope="module")
def backbone():
    return FAMILY_TO_BACKBONE["alphagenome"]("alphagenome", random_init=True)


def test_backbone_fills_its_context_window_with_genomic_flank(backbone) -> None:
    # The canonical config uses the shared 2,048-bp context cap.
    assert backbone.flank_size(200) == (924, 924)
    assert backbone.flank_size(2047) == (0, 1)
    assert backbone.flank_size(2048) == (0, 0)
    assert backbone.crop_offset == 0
    assert backbone.pad_to_multiple_of == ENCODER_RESOLUTION_BP
    assert backbone.embedding_dim == ENCODER_DIM


@pytest.mark.parametrize("oligo_length", [50, 200, 249])
def test_hidden_states_are_nucleotide_resolution(backbone, oligo_length: int) -> None:
    """ The `Backbone.hidden_states` contract: `(B, L, D)` with L the collated input length """

    padded_length = -(-oligo_length // ENCODER_RESOLUTION_BP) * ENCODER_RESOLUTION_BP

    seq_list = ["ACGT" * padded_length, "TTGA" * padded_length]
    input_ids = backbone.tokenizer(seq_list, max_length=padded_length)
    attention_mask = torch.ones_like(input_ids)

    assert input_ids.shape == (2, padded_length)

    with torch.no_grad():
        hidden = backbone.hidden_states(backbone.module, input_ids, attention_mask)

    assert hidden.shape == (2, padded_length, ENCODER_DIM)
    assert backbone.tokens_to_nucleotides(padded_length) == padded_length


def test_lora_forward_survives_self_padding_convs() -> None:
    """
    Regression for `_sync_lora_conv_self_padding`

    AlphaGenome's `StandardizedConv1d` pads inside its own forward, so peft builds a LoRA
    branch that emits `L - (k - 1)` and the residual add raises a size mismatch. Without
    the repair this forward fails with
    `The size of tensor a (384) must match the size of tensor b (380)`.
    """

    backbone = FAMILY_TO_BACKBONE["alphagenome"]("alphagenome", random_init=True)
    input_ids = backbone.tokenizer(["ACGT" * 96])
    attention_mask = torch.ones_like(input_ids)

    backbone.apply_lora(LoRAConfig(adapter_size=16, target_modules=LORA_TARGETS))

    trainable = sum(p.numel() for p in backbone.module.parameters() if p.requires_grad)
    assert trainable > 0, "LoRA matched no modules"

    with torch.no_grad():
        hidden = backbone.hidden_states(backbone.module, input_ids, attention_mask)

    assert hidden.shape == (1, 384, ENCODER_DIM)
