"""The token budget a backbone declares for a window, and the gLM2 adapter."""

import importlib.util
from pathlib import Path

import pytest
import torch

from reporter.cli import list_models
from reporter.experiments import engine
from reporter.models import Backbone
from reporter.models.glm2 import (GLM2Backbone, nucleotide_token_ids, rewrite_ambiguous,
    wrap_glm2_tokenizer)


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def example_spec(path):
    source = Path(__file__).resolve().parents[1] / "examples/quickstart.py"
    loader = importlib.util.spec_from_file_location("token_budget_example", source)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module.create_example(path)


def build_capturing_max_length(spec, monkeypatch):
    captured = {}
    original = engine.make_collator

    def recording(tokenizer, schema, **kwargs):
        captured.update(kwargs)

        return original(tokenizer, schema, **kwargs)

    monkeypatch.setattr(engine, "make_collator", recording)
    engine.build(spec)

    return captured["max_length"]


def test_default_token_budget_is_the_identity():
    assert Backbone.nucleotides_to_tokens(None, 2048) == 2048


def test_collator_receives_the_backbone_token_budget(tmp_path, monkeypatch):
    """A backbone whose tokenization adds a token gets a window one token wider"""

    default_length = build_capturing_max_length(example_spec(tmp_path / "default"), monkeypatch)
    monkeypatch.setattr(Backbone, "nucleotides_to_tokens", lambda self, n: n + 1, raising=False)
    widened_length = build_capturing_max_length(example_spec(tmp_path / "widened"), monkeypatch)

    assert widened_length == default_length + 1


def test_glm2_adds_one_token_for_the_strand_marker():
    assert GLM2Backbone.nucleotides_to_tokens(None, 2048) == 2049
    assert GLM2Backbone.tokens_to_nucleotides(None, 2049) == 2048


def test_glm2_aliases_are_listed_with_their_pinned_weights():
    row_dict = {row["model"]: row for row in list_models(CONFIGS)}

    assert row_dict["glm2_650m"]["weights"] == "tattabio/gLM2_650M"
    assert row_dict["glm2_650m"]["revision"] == "3c4037ae578193e1c012732e28ef24a54cdb15e5"
    assert row_dict["glm2_150m"]["precision"] == "float32"
    assert row_dict["glm2_150m"]["tasks"] == 3


def test_evo2_aliases_name_the_checkpoints_they_load():
    row_dict = {row["model"]: row for row in list_models(CONFIGS)}

    assert row_dict["evo2_7b"]["weights"] == "arcinstitute/evo2_7b"
    assert row_dict["evo2_7b"]["revision"] == "bda0089f92582d5baabf0f22d9fc85f3588f6b58"
    assert row_dict["evo2_7b_base"]["weights"] == "arcinstitute/evo2_7b_base"
    assert row_dict["evo2_7b_base"]["revision"] == "074097e9dc788e8bfe045d6495b9f6153a7c6bfc"
    assert "evo2_7b_nonbase" not in row_dict


class FakeGLM2Tokenizer:
    """gLM2's vocabulary order, which puts the bases at a, t, c, g -- not ACGT"""

    VOCABULARY = {"<+>": 0, "<mask>": 1, "<unk>": 2, "<pad>": 3,
        "a": 29, "t": 30, "c": 31, "g": 32}

    unk_token_id = 2
    mask_token_id = 1
    pad_token_id = 3

    def convert_tokens_to_ids(self, token):
        return self.VOCABULARY.get(token, self.unk_token_id)

    def __call__(self, elements, **kwargs):
        id_list = [[self.VOCABULARY.get(token, self.unk_token_id) for token in tokenize_elements(element)]
            for element in elements]

        return {"input_ids": torch.tensor(id_list)}


def tokenize_elements(element):
    token_list = []
    index = 0

    while index < len(element):
        if element[index] == "<":
            stop = element.index(">", index) + 1
            token_list.append(element[index:stop])
            index = stop
        else:
            token_list.append(element[index])
            index += 1

    return token_list


def test_nucleotide_ids_are_resolved_by_token_string_not_by_position():
    """A contiguous ACGT slice would transpose c and t in gLM2's vocabulary"""

    id_dict = nucleotide_token_ids(FakeGLM2Tokenizer())

    assert id_dict == {"a": 29, "c": 31, "g": 32, "t": 30}


def test_nucleotide_ids_reject_a_tokenizer_missing_a_base():
    class MissingBase(FakeGLM2Tokenizer):
        VOCABULARY = {key: value for key, value in FakeGLM2Tokenizer.VOCABULARY.items() if key != "g"}

    with pytest.raises(ValueError, match="does not define base 'g'"):
        nucleotide_token_ids(MissingBase())


def test_ambiguous_bases_become_one_mask_token_each():
    """The n+1 token accounting holds only if <mask> is a single token"""

    rewritten = rewrite_ambiguous("ACGTNRY")
    tokenizer = FakeGLM2Tokenizer()

    assert tokenize_elements(rewritten) == ["a", "c", "g", "t", "<mask>", "<mask>", "<mask>"]
    assert len(tokenizer(["<+>" + rewritten])["input_ids"][0]) == 8


def test_a_window_of_bases_costs_one_token_per_base_plus_the_strand_marker():
    tokenize = wrap_glm2_tokenizer(FakeGLM2Tokenizer(), context_window=2048)
    window = "acgt" * 8

    assert tokenize([window]).shape[1] == len(window) + 1
    assert tokenize.nucleotide_ids == {"a": 29, "c": 31, "g": 32, "t": 30}
    assert tokenize.pad_token_idx == 3


def test_tokenizer_refuses_a_window_that_is_mostly_ambiguous():
    tokenize = wrap_glm2_tokenizer(FakeGLM2Tokenizer(), context_window=2048)

    with pytest.raises(ValueError, match="ambiguous bases"):
        tokenize(["acgtNNNNNNNNNNNN"])


def test_tokenizer_refuses_a_window_that_reached_unk():
    """The backstop for a tokenizer revision that stops spelling <mask>"""

    class NoMaskToken(FakeGLM2Tokenizer):
        VOCABULARY = {key: value for key, value in FakeGLM2Tokenizer.VOCABULARY.items()
            if key != "<mask>"}

    tokenize = wrap_glm2_tokenizer(NoMaskToken(), context_window=2048)

    with pytest.raises(ValueError, match="<unk>"):
        tokenize(["acgtN"])


def test_adapter_contract_table_documents_the_token_budget_hook():
    """A framing-token adapter written from docs/models.md must learn about the hook"""

    text = (Path(__file__).resolve().parents[1] / "docs/models.md").read_text()

    assert "`nucleotides_to_tokens(nucleotide_length)`" in text
