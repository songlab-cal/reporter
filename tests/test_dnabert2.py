"""BPE alignment must preserve ambiguous bases and the shared assay mask."""

from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, processors
from transformers import PreTrainedTokenizerFast

from reporter.models.dnabert2 import DNABERT2Backbone, DNABERT2Tokenizer, load_encoder_state


def test_model_code_and_weights_use_the_same_pinned_revision(monkeypatch):
    import sys
    import huggingface_hub
    import transformers
    from reporter.models.dnabert2 import _load_base

    revision = "7bce263b15377fc15361f52cfab88f8b586abda0"
    calls = {}
    class Encoder(torch.nn.Linear):
        pass
    Encoder.__module__ = "dnabert_pin_fixture"
    monkeypatch.setitem(sys.modules, Encoder.__module__, SimpleNamespace())
    encoder = Encoder(2, 3)
    state = {"bert." + name: value for name, value in encoder.state_dict().items()}
    def config(source, **kwargs):
        calls["config"] = kwargs
        return SimpleNamespace()
    def model(config, **kwargs):
        calls["model"] = kwargs
        return encoder
    def weights(source, filename, **kwargs):
        calls["weights"] = kwargs
        return "fixture.bin"
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(transformers.AutoModel, "from_config", model)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", weights)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: state)
    assert _load_base("zhihan1996/DNABERT-2-117M", revision, 3) is encoder
    assert calls["model"]["code_revision"] == revision
    assert calls["config"]["revision"] == calls["weights"]["revision"] == revision


def tokenizer(*, fuse_unk=False):
    vocab = {s: i for i, s in enumerate(["[UNK]", "[CLS]", "[SEP]", "[PAD]", "A", "C", "G", "T", "AC"])}
    backend = Tokenizer(models.BPE(vocab, [("A", "C")], unk_token="[UNK]", fuse_unk=fuse_unk))
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    return DNABERT2Tokenizer(PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
        cls_token="[CLS]", sep_token="[SEP]",
    ))


def test_unknown_bases_keep_their_positions_and_special_tokens_have_no_span():
    tok = tokenizer()
    ids = tok(["acNNgt", "ACACGT"], max_length=6)
    assert tok.base_lengths[ids].sum(1).tolist() == [6, 6]
    backbone = DNABERT2Backbone.__new__(DNABERT2Backbone)
    backbone.tokenizer, backbone._context_window = tok, 6

    class PositionEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, input_ids, attention_mask):
            positions = torch.arange(input_ids.shape[1], dtype=torch.float32)
            return (positions[None, :, None].expand(len(input_ids), -1, -1) * self.scale, None)

    module = PositionEncoder()
    hidden = backbone.hidden_states(module, ids, (ids != tok.pad_token_idx).long())
    assert hidden[0, :, 0].tolist() == [1, 1, 2, 3, 4, 5]
    assert hidden[1, :, 0].tolist() == [1, 1, 2, 2, 3, 4]
    hidden[:, 2:4].sum().backward()
    assert module.scale.grad.item() == 9


def test_fused_unknown_tokens_are_rejected_instead_of_shifting_coordinates():
    with pytest.raises(ValueError, match="token spans"):
        tokenizer(fuse_unk=True)(["ACNNGT"], max_length=6)


@pytest.mark.parametrize("sequence,context", [("ACGT", 3), ("AC GT", 5), ("[MASK]", 6)])
def test_invalid_or_truncated_inputs_fail(sequence, context):
    with pytest.raises(ValueError):
        tokenizer()([sequence], max_length=context)


def test_missing_encoder_weights_cannot_silently_use_random_initialization():
    module = torch.nn.Linear(2, 3)
    state = {"bert." + name: value.clone() for name, value in module.state_dict().items()}
    state["cls.decoder.weight"] = torch.zeros(2, 3)
    load_encoder_state(module, state)
    del state["bert.weight"]
    with pytest.raises(RuntimeError, match="Missing key"):
        load_encoder_state(module, state)


def test_collator_keeps_unknown_bases_attended_and_central_mask_aligned():
    from reporter.data import StudySchema
    from reporter.training.collate import make_collator

    schema = StudySchema(study="fixture", kind="count", oligo_length=2, subtasks=["x"], input_columns=["dna"], output_columns=["rna"])
    tok = tokenizer()
    collate = make_collator(tok, schema, max_length=6, pad_to_multiple_of=1,
                            tokens_to_nucleotides=lambda _: 6)
    batch = collate([{"seq": seq, "central_start": 2, "central_length": 2,
                      "dna": 10, "rna": 20, "weight": 1} for seq in ["ACNNGT", "ACACGT"]])
    assert batch["central_mask"].tolist() == [[0, 0, 1, 1, 0, 0]] * 2
    assert batch["attention_mask"][batch["input_ids"] == tok.hf.unk_token_id].all()
    assert not batch["attention_mask"][batch["input_ids"] == tok.pad_token_idx].any()
