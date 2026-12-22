"""
Shape, flank and parametrization contract for the PhyloGPN 1 backbone

The trunk is valid-convolution, so the alignment check matters more than any single shape:
a wrong `crop_offset` still produces a tensor, just a misaligned one.

The weight-dependent tests are `slow` because they download an 83M-parameter checkpoint.
"""

from __future__ import annotations

import pytest
import torch

from reporter.models.phylogpn import (
    PHYLOGPN_CROP_OFFSET,
    PHYLOGPN_HIDDEN_DIM,
    phylogpn_flank_size,
    phylogpn_tokenizer,
)


def test_crop_offset_matches_the_dilation_schedule():
    """40 blocks alternating dilation 1 and 5, kernel 5: receptive field 481 -> trim 240"""

    dilation_rate_list = 20 * [1, 5]
    receptive_field = 1 + sum((5 - 1) * rate for rate in dilation_rate_list)

    assert receptive_field == 481
    assert PHYLOGPN_CROP_OFFSET == (receptive_field - 1) // 2 == 240
    assert PHYLOGPN_HIDDEN_DIM == 960


def test_flank_size_is_the_receptive_field_radius():
    for oligo_length in (50, 101, 150, 161, 200, 249):
        assert phylogpn_flank_size(oligo_length) == (PHYLOGPN_CROP_OFFSET, PHYLOGPN_CROP_OFFSET)


def test_tokenizer_contract():
    """Reuses the shared nucleotide tokenizer: pad id 5, unknown characters map to N (id 4)"""

    input_ids = phylogpn_tokenizer(["ACGT", "ACGTNX"])

    assert input_ids.shape == (2, 6)
    assert input_ids[0].tolist() == [0, 1, 2, 3, 5, 5]
    assert input_ids[1].tolist() == [0, 1, 2, 3, 4, 4]
    assert phylogpn_tokenizer.pad_token_idx == 5


@pytest.mark.slow
def test_trunk_trims_the_receptive_field():
    from reporter.models.phylogpn import load_phylogpn_module

    module = load_phylogpn_module("songlab/PhyloGPN", revision=None)
    module.eval()

    for input_length in (512, 1024):
        input_ids = torch.randint(0, 4, (2, input_length))

        with torch.no_grad():
            embeddings = module.get_embeddings(input_ids)

        assert embeddings.shape == (2, input_length - 2 * PHYLOGPN_CROP_OFFSET, PHYLOGPN_HIDDEN_DIM)


@pytest.mark.slow
def test_oligo_plus_flank_yields_exactly_the_oligo():
    from reporter.models.phylogpn import load_phylogpn_module

    module = load_phylogpn_module("songlab/PhyloGPN", revision=None)
    module.eval()

    for oligo_length in (101, 200):
        left_flank, right_flank = phylogpn_flank_size(oligo_length)
        input_ids = torch.randint(0, 4, (1, left_flank + oligo_length + right_flank))

        with torch.no_grad():
            embeddings = module.get_embeddings(input_ids)

        assert embeddings.shape[1] == oligo_length, f"oligo {oligo_length} misaligned"


@pytest.mark.slow
def test_conv_involution_parametrization_is_exact():
    """
    Every block convolution is exactly symmetric under its involution

    This is the guard that the reverse-complement parametrizations loaded correctly. It
    replaces an end-to-end `f(revcomp(x)) == revcomp(f(x))` check, which does NOT hold for
    this checkpoint: `layer_norm1`/`2`/`3` and `output_layer_norm` carry free elementwise
    affine parameters with no involution constraint, and the trained values deviate from
    symmetry by up to 1.82, so the model is only approximately equivariant end to end. The
    convolutions, which ARE parametrized, are exact.
    """

    from reporter.models.phylogpn import load_phylogpn_module

    module = load_phylogpn_module("songlab/PhyloGPN", revision=None)
    module.eval()

    for block_idx in (0, 17, 39):
        weight = module._model.blocks[block_idx].conv2.weight
        deviation = (weight - weight.flip(0).flip(1).flip(2)).abs().max().item()

        assert deviation == 0.0, f"block {block_idx} conv2 is not involution-symmetric"
