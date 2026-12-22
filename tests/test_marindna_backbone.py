"""
Contract for the MarinDNA backbone and its causal scorer

Two things here are inferences rather than facts the loader can check for itself, and both fail
silently if wrong.

The token map is hard-coded in `models/marindna.py` so the collator's tokenizer stays a plain
callable with no network dependency. A permuted map still builds, still trains and still reports a
number -- it just feeds the model a substitution cipher of the oligo. The slow tests check the ids
behaviourally, by asking the checkpoint what follows a homopolymer, and against the shipped vocab.

The `[BOS]` offset is the other one. The tokenizer prepends a token the nucleotide axis does not
have, so `hidden_states` must strip it and `tokens_to_nucleotides` must report the shortened
length. Get that wrong by one and every position the head pools is shifted against the label, which
degrades a run without breaking it.

The weight-dependent tests are `slow`: they download a 4.2 GB fp32 checkpoint.
"""

from __future__ import annotations

import pytest
import torch

from reporter.config import load_config
from reporter.models.marindna import (
    MARINDNA_BASE_TO_ID,
    MARINDNA_BOS_ID,
    MARINDNA_PAD_ID,
    MARINDNA_TOKEN_WINDOW,
    MARINDNA_UNK_ID,
    MarinDNABackbone,
    make_marindna_tokenizer,
)

MARINDNA_ALIAS = "marindna_m5_1"
MARINDNA_REPO = "marin-dna/marin-dna-exp135-m5.1"

# The panel's longest oligo, from config.yaml's study schemas. It is the case that decides whether
# every element fits the window at all.
LONGEST_OLIGO_LENGTH = 249


def test_alias_has_pinned_model_settings():
    """ A backbone with no batch profile dies partway into every sweep job, looking like a fast pass """

    config = load_config()
    block = config["backbones"][MARINDNA_ALIAS]

    assert block["family"] == "marindna"
    assert block["huggingface_id"] == MARINDNA_REPO
    assert block["context_size"] == 255
    assert block["embedding_dim"] == 1920
    assert block["pad_to_multiple_of"] == 1


def test_config_window_leaves_room_for_the_bos_token():
    """
    `context_size` is the DNA half of the window, not the token count

    The checkpoint holds 256 tokens and the tokenizer spends one of them on `[BOS]`, so a config
    that advertised 256 bases would silently truncate the last base of a full-width window.
    """

    config = load_config()

    assert config["backbones"][MARINDNA_ALIAS]["context_size"] == MARINDNA_TOKEN_WINDOW - 1


def test_every_oligo_in_the_panel_fits_the_window():
    """
    The window is the panel's smallest, so this is the check that it is usable at all

    At 255 bases the longest oligo still fits, but with almost no flank. That is the reading the
    manuscript reports, and it stops being true if either number moves.
    """

    config = load_config()
    window = config["backbones"][MARINDNA_ALIAS]["context_size"]
    oligo_length_list = [study["schema"]["oligo_length"] for study in config["studies"].values()]

    assert max(oligo_length_list) == LONGEST_OLIGO_LENGTH
    assert max(oligo_length_list) <= window


def test_tokenizer_maps_each_base_to_a_distinct_id_after_bos():
    tokenize = make_marindna_tokenizer()
    token_array = tokenize(["ACGT"])

    assert token_array.shape == (1, 5)
    assert token_array[0, 0].item() == MARINDNA_BOS_ID
    assert token_array[0, 1:].tolist() == [MARINDNA_BASE_TO_ID[base] for base in "ACGT"]
    assert len(set(MARINDNA_BASE_TO_ID.values())) == 4
    assert MARINDNA_UNK_ID not in MARINDNA_BASE_TO_ID.values()
    assert tokenize.pad_token_idx == MARINDNA_PAD_ID


def test_tokenizer_is_case_insensitive_and_maps_n_to_unknown():
    tokenize = make_marindna_tokenizer()

    assert tokenize(["acgt"]).tolist() == tokenize(["ACGT"]).tolist()
    assert tokenize(["N"])[0, 1].item() == MARINDNA_UNK_ID


def test_tokenizer_right_pads_ragged_batches_with_pad():
    tokenize = make_marindna_tokenizer()
    token_array = tokenize(["ACGT", "AC"])

    assert token_array.shape == (2, 5)
    assert token_array[1, 3:].tolist() == [MARINDNA_PAD_ID, MARINDNA_PAD_ID]


def test_tokens_to_nucleotides_removes_exactly_the_bos_column():
    """ The collator builds `central_mask` from this, so an off-by-one shifts every pooled base """

    assert MarinDNABackbone.tokens_to_nucleotides(MarinDNABackbone, 256) == 255
    assert MarinDNABackbone.tokens_to_nucleotides(MarinDNABackbone, 1) == 0
    assert MarinDNABackbone.tokens_to_nucleotides(MarinDNABackbone, 0) == 0

    tokenize = make_marindna_tokenizer()
    seq = "ACGT" * 10
    token_length = tokenize([seq]).shape[1]

    assert MarinDNABackbone.tokens_to_nucleotides(MarinDNABackbone, token_length) == len(seq)


def test_flank_size_fills_the_window_with_the_odd_base_going_right():
    """ Must match NTv3, GPN, Carbon and ArGamba, or the model is scored in a different window """

    backbone = MarinDNABackbone.__new__(MarinDNABackbone)
    backbone._context_window = 255

    assert backbone.flank_size(255) == (0, 0)
    assert backbone.flank_size(LONGEST_OLIGO_LENGTH) == (3, 3)
    assert backbone.flank_size(200) == (27, 28)
    # An oligo at or past the window gets no flank rather than a negative one.
    assert backbone.flank_size(300) == (0, 0)


def test_causal_scorer_refuses_to_be_masked():
    """
    A causal LM has no mask token, and `masked_log_probs` would be `stride` redundant forwards

    The base class gates on `supports_masking`, so the flag is what stops a caller quietly paying
    that cost and getting the identical numbers back.
    """

    from reporter.sequence_likelihood import CausalLMScorer, MarinDNAScorer

    assert CausalLMScorer.supports_masking is False
    assert MarinDNAScorer.supports_masking is False
    assert CausalLMScorer.crop_offset == 0


def test_causal_scorer_shifts_logits_onto_the_nucleotide_axis():
    """
    Position `t` predicts token `t + 1`, and token `i + 1` is base `i`

    Checked against a stub whose logits encode their own position, so a missing or doubled shift
    shows up as an off-by-one rather than as a plausible-looking distribution. This is the whole
    correctness content of the causal backend.
    """

    from reporter.sequence_likelihood import ACGT_LIST, CausalLMScorer

    base_to_token_id = {"A": 3, "C": 4, "G": 5, "T": 6}
    vocab_size = 7

    class PositionEncodingModel:
        """ Emits, at every position `t`, a one-hot over the base whose index is `t % 4` """

        def __call__(self, input_ids: torch.Tensor):
            batch_size, token_length = input_ids.shape
            logits = torch.zeros(batch_size, token_length, vocab_size)

            for position in range(token_length):
                base = ACGT_LIST[position % len(ACGT_LIST)]
                logits[:, position, base_to_token_id[base]] = 10.0

            return type("Output", (), {"logits": logits})()

    scorer = CausalLMScorer(PositionEncodingModel(), "cpu", 255, 2, base_to_token_id, 1)
    scorer.window = 255

    seq = "A" * 12
    log_prob_array = scorer.log_probs([seq])

    assert log_prob_array.shape == (1, len(seq), 4)

    # Base `i` is read from token position `i`, so its argmax is `ACGT_LIST[i % 4]`.
    for index in range(len(seq)):
        assert log_prob_array[0, index].argmax() == index % len(ACGT_LIST), index

    # Renormalized over the four channels, not the full vocab.
    assert log_prob_array[0].max() < 0.0
    assert abs(float(torch.tensor(log_prob_array[0, 0]).exp().sum()) - 1.0) < 1e-5


def test_causal_scorer_flank_matches_the_backbone():
    """ Scoring and fine-tuning must place the oligo in the same window """

    from reporter.sequence_likelihood import CausalLMScorer

    scorer = CausalLMScorer.__new__(CausalLMScorer)
    scorer.window = 255

    backbone = MarinDNABackbone.__new__(MarinDNABackbone)
    backbone._context_window = 255

    for oligo_length in (59, 150, 200, LONGEST_OLIGO_LENGTH, 255, 300):
        assert scorer.flank_size(oligo_length) == backbone.flank_size(oligo_length), oligo_length


@pytest.mark.slow
def test_shipped_vocab_matches_the_hard_coded_token_map():
    """ The ids in `models/marindna.py` are a copy of the checkpoint's; catch a re-upload """

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MARINDNA_REPO)

    assert tokenizer.bos_token_id == MARINDNA_BOS_ID
    assert tokenizer.unk_token_id == MARINDNA_UNK_ID
    assert tokenizer.pad_token_id == MARINDNA_PAD_ID

    for base, token_id in MARINDNA_BASE_TO_ID.items():
        encoded_list = tokenizer(base.lower(), add_special_tokens=False)["input_ids"]

        assert encoded_list == [token_id], base


@pytest.mark.slow
def test_token_ids_mean_what_the_hand_built_tokenizer_says():
    """
    Each homopolymer's next-token prediction is its own base

    The behavioural counterpart to the vocab check: under a permuted map the model would predict a
    different base here even though every id is in range.
    """

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(MARINDNA_REPO, dtype=torch.float32).eval()
    tokenize = make_marindna_tokenizer()

    for base in "ACGT":
        input_ids = tokenize([base * 64])

        with torch.no_grad():
            predicted_id = model(input_ids=input_ids).logits[0, -1].argmax().item()

        assert predicted_id == MARINDNA_BASE_TO_ID[base], base


@pytest.mark.slow
def test_backbone_emits_nucleotide_resolution_hidden_states():
    backbone = MarinDNABackbone(MARINDNA_ALIAS, dtype=torch.float32)
    tokenize = backbone.tokenizer
    seq_list = ["ACGT" * 16, "TGCA" * 16]
    input_ids = tokenize(seq_list)

    assert backbone.embedding_dim == 1920
    assert input_ids.shape == (2, 65)

    with torch.no_grad():
        hidden = backbone.hidden_states(backbone.module, input_ids, torch.ones_like(input_ids))

    assert hidden.shape == (2, 64, 1920)
