"""Species fallback decisions, conditioning inputs, and reproduction coverage."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from reporter.experiments.configuration import read_yaml, resolve, run_identity
from reporter.models.ntv3 import NTV3Backbone
from reporter.models.ntv3_species import (
    ANIMALS,
    DICOTS,
    SPECIES,
    resolve_species_conditioning,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
POLICY = {"method": "nearest_clade_v1", "tie_break_order": ["human", "arabidopsis_thaliana"]}
VOCAB = {name: i + 6 for i, name in enumerate(sorted(SPECIES))} | {"<unk>": 0}
BACTERIAL_TASKS = {"ecoli_promoter_scanmut", "ecoli_promoter_tss", "prokaryote_promoter"}


@pytest.mark.parametrize("sources,expected", [
    (["hg19", "hg38"], "human"), (["mm10"], "mouse"),
    (["dm3", "dm6"], "drosophila_melanogaster"),
    (["TAIR10", "Bur-0"], "arabidopsis_thaliana"), (["B73_RefGen_v4"], "zea_mays"),
])
def test_exact_species_take_priority_over_tie_preferences(sources, expected):
    result = resolve_species_conditioning(sources, VOCAB, POLICY)
    assert result["species"] == expected
    assert all(m["mode"] == "exact" for m in result["mappings"])


@pytest.mark.parametrize("source,expected,candidates,clade", [
    ("Sorghum_bicolor_NCBIv3", "zea_mays", {"zea_mays"}, "Andropogoneae"),
    ("SL3.0", "arabidopsis_thaliana", DICOTS, "Pentapetalae"),
    ("sacCer3", "human", ANIMALS, "Opisthokonta"),
])
def test_fallback_records_nearest_candidates_and_ties(source, expected, candidates, clade):
    result = resolve_species_conditioning([source], VOCAB, POLICY)
    assert result["species"] == expected
    decision, = result["mappings"]
    assert set(decision["nearest_candidates"]) == candidates
    assert decision["shared_clade"] == clade
    assert decision["mode"] == ("tie_break" if len(candidates) > 1 else "nearest_clade")
    assert "<unk>" not in decision["nearest_candidates"]


def test_bacteria_cannot_fall_back_to_a_eukaryotic_token():
    sources = ["637000001", "651053076"]
    with pytest.raises(ValueError, match="no reviewed"):
        resolve_species_conditioning(sources, VOCAB, POLICY)
    with pytest.raises(ValueError, match="excludes bacterial"):
        resolve_species_conditioning(sources, VOCAB, POLICY, source_group="johns_2018_prokaryotes")
    with pytest.raises(ValueError, match="excludes bacterial"):
        resolve_species_conditioning(["ASM584v2"], VOCAB, POLICY)


def test_unreviewed_vocab_and_unknown_or_mixed_assemblies_fail():
    for vocabulary in [VOCAB | {"saccharomyces_cerevisiae": 30}, {"human": 27}]:
        with pytest.raises(ValueError, match="vocabulary changed"):
            resolve_species_conditioning(["sacCer3"], vocabulary, POLICY)
    for sources, message in [([], "without source"), (["unknown"], "no reviewed"),
                             (["hg38", "mm10"], "multiple")]:
        with pytest.raises(ValueError, match=message):
            resolve_species_conditioning(sources, VOCAB, POLICY)


def test_species_id_is_broadcast_to_every_sequence_and_embeddings_are_returned():
    backbone = object.__new__(NTV3Backbone)
    backbone._species_token_map = VOCAB
    backbone._species_policy = POLICY
    backbone._encode_species = lambda names: torch.tensor([VOCAB[n] for n in names])
    backbone._species_ids = None
    backbone.set_species_from_src(["Sorghum_bicolor_NCBIv3"])
    expected = torch.rand(3, 2048, 2)

    def module(**kwargs):
        assert kwargs["species_ids"].tolist() == [VOCAB["zea_mays"]] * 3
        assert kwargs["input_ids"].shape == (3, 2048)
        return SimpleNamespace(embedding=expected)

    inputs = torch.zeros(3, 2048, dtype=torch.long)
    assert backbone.hidden_states(module, inputs, torch.ones_like(inputs)) is expected


@pytest.mark.parametrize("experiment", ["main"])
def test_post_covers_19_nonbacterial_tasks_at_2048_and_policy_is_part_of_identity(tmp_path, experiment):
    tasks = read_yaml(CONFIGS / "experiment.yaml")["tasks"]
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "metadata.json").write_text(json.dumps({
        "task_holdout_sizes": {task: 1024 for task in tasks},
    }))
    assert len(tasks) == 22
    assert len(set(tasks) - BACTERIAL_TASKS) == 19
    for task in tasks:
        if task in BACTERIAL_TASKS:
            with pytest.raises(ValueError, match="not eligible"):
                resolve(
                    CONFIGS, experiment, task, "ntv3_650m_post", data_root=tmp_path,
                    artifact_root=tmp_path / "runs",
                    _verified_dataset_id="fixture", _code_id="fixture",
                )
            continue
        spec = resolve(
            CONFIGS, experiment, task, "ntv3_650m_post", data_root=tmp_path,
            artifact_root=tmp_path / "runs",
            _verified_dataset_id="fixture", _code_id="fixture",
        )
        block = spec["settings"]["backbones"]["ntv3_650m_post"]
        assert block["context_size"] == spec["context"]["input_size_limit"] == 2048
        assert len(block["code_revision"]) == len(block["revision"]) == 40
        assert spec["training"]["batch_size"] * spec["training"]["grad_accum"] == 64
        assert spec["training"]["validation_every_examples"] == 20480
        assert spec["training"]["max_examples"] == 3072000
        before = repr(run_identity(spec))
        block["species_conditioning"]["tie_break_order"] = ["mouse", "glycine_max"]
        assert repr(run_identity(spec)) != before


def test_all_nt_configs_default_to_2048():
    for path in (CONFIGS / "backbones").glob("*ntv3*.yaml"):
        assert read_yaml(path)["context_size"] == 2048


def test_nf4_storage_preserves_upstream_activation_casts(monkeypatch):
    import peft
    import transformers

    from reporter.models import ntv3

    captured = {}

    def load(source, **kwargs):
        captured.update(kwargs)
        model = torch.nn.Linear(4, 4)
        model.config = SimpleNamespace(embed_dim=4)
        return model

    monkeypatch.setattr(ntv3, "resolve_backbone", lambda _: read_yaml(
        CONFIGS / "backbones/ntv3_650m_post.yaml"
    ))
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k:
                        SimpleNamespace(pad_token_id=1))
    monkeypatch.setattr(peft, "prepare_model_for_kbit_training", lambda model, **k: model)
    ntv3.NTV3Backbone("ntv3_650m_post", quantize=True)
    quantization = captured["quantization_config"]
    assert quantization.load_in_4bit and quantization.bnb_4bit_quant_type == "nf4"
    assert captured["code_revision"] == "0ecff3637f0d3ba5b686d1095083218157c2ca34"
    # Reproduce the upstream weight.dtype cast, without native quantization
    # kernels (those require a GPU preflight).
    activation = torch.tensor([-0.37, 0.21, 1.5], requires_grad=True)
    cast = activation.to(quantization.bnb_4bit_quant_storage)
    torch.testing.assert_close(cast, activation)
    cast.square().sum().backward()
    torch.testing.assert_close(activation.grad, 2 * activation.detach())
