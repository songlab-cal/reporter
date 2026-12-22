"""Pinned Evo assets, context limits and GPU-backend checkpoint semantics."""

import copy
import json
import pkgutil
import sys
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch
from torch import nn

from reporter.experiments.configuration import read_yaml, resolve
from reporter.experiments.protocols import model_state, restore_model
from reporter.models import evo2

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def dataset_metadata_at(root):
    """Supply the holdout metadata required by the current patience policy."""
    (root / "splits").mkdir(parents=True, exist_ok=True)
    metadata = {"task_holdout_sizes": read_yaml(CONFIGS / "dataset.yaml")["task_holdout_sizes"]}
    (root / "splits/metadata.json").write_text(json.dumps(metadata))


@pytest.mark.parametrize("alias", ["evo2_1b", "evo2_7b_base"])
@pytest.mark.parametrize("experiment", ["main"])
def test_evo_roster_caps_every_task_and_keeps_shared_schedule(tmp_path, alias, experiment):
    dataset_metadata_at(tmp_path)
    tasks = read_yaml(CONFIGS / "experiment.yaml")["tasks"]
    for task in tasks:
        spec = resolve(
            CONFIGS,
            experiment,
            task,
            alias,
            data_root=tmp_path,
            artifact_root=tmp_path / "runs",
            _verified_dataset_id="fixture",
            _code_id="fixture",
        )
        block = spec["settings"]["backbones"][alias]
        assert spec["context"]["effective_context_size"] == block["context_size"] == 2048
        assert spec["context"]["input_size_limit"] == 2048
        assert block["huggingface_id"] == "arcinstitute/" + block["model_name"]
        assert len(block["revision"]) == 40
        recipe = spec["training"]
        assert recipe["batch_size"] * recipe["grad_accum"] == 64
        assert recipe["validation_every_examples"] == 20480
        assert recipe["max_examples"] == 3072000
        assert spec["protocol"]["name"] == "lora"
        assert spec["execution"]["num_workers"] == 0
        assert spec["execution"]["precision"] == "bfloat16"


@pytest.mark.parametrize("alias", ["evo2_1b", "evo2_7b_base"])
def test_evo_loads_exact_revision_and_supports_autograd(monkeypatch, alias):
    block = read_yaml(CONFIGS / "backbones" / f"{alias}.yaml")
    monkeypatch.setattr(evo2, "resolve_backbone", lambda _: block)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with torch.inference_mode():
        module = nn.Linear(2, 2)
        module.register_buffer("offset", torch.ones(2))
    downloads, loads = [], []

    def download(**kwargs):
        downloads.append(kwargs)
        return "/fixture/pinned.pt"

    def load(name, **kwargs):
        loads.append((name, kwargs))
        tokenizer = SimpleNamespace(tokenize=lambda seq: list(seq.encode()), pad_id=1)
        return SimpleNamespace(model=module, tokenizer=tokenizer)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setitem(sys.modules, "evo2", SimpleNamespace(Evo2=load))
    backbone = evo2.Evo2Backbone(alias, prune_dead_blocks=False)
    assert downloads == [
        {
            "repo_id": block["huggingface_id"],
            "revision": block["revision"],
            "filename": block["model_name"] + ".pt",
        }
    ]
    assert loads == [(block["model_name"], {"local_path": "/fixture/pinned.pt"})]
    assert all(not torch.is_inference(t) for t in (*module.parameters(), *module.buffers()))
    x = torch.ones(1, 2, requires_grad=True)
    (module(x) * module.offset).sum().backward()
    assert x.grad is not None
    assert sum(backbone.flank_size(200)) + 200 == 2048
    batch = backbone.tokenizer(["ACGTN", "AC"], max_length=4)
    assert batch.tolist() == [[65, 67, 71, 84], [65, 67, 1, 1]]


@pytest.mark.parametrize("protocol", ["lora", "frozen"])
def test_checkpoint_restores_non_tensor_backend_state(protocol):
    class Backend(nn.Linear):
        def __init__(self):
            super().__init__(2, 2)
            self.requires_grad_(False)
            self.scaling = {"history": [1.0, 2.0]}

        def get_extra_state(self):
            return copy.deepcopy(self.scaling)

        def set_extra_state(self, state):
            self.scaling = copy.deepcopy(state)

    model = nn.Sequential(Backend(), nn.Linear(2, 1))
    state = model_state(model, protocol)
    assert "0._extra_state" in state
    assert "0.weight" not in state
    model[0].scaling["history"][0] = 99.0
    restore_model(model, state, protocol)
    assert model[0].scaling == {"history": [1.0, 2.0]}


def test_autograd_conversion_preserves_tied_parameters_and_normal_tensors():
    with torch.inference_mode():
        left = nn.Linear(2, 2)
        right = nn.Linear(2, 2)
        right.weight = left.weight
    head = nn.Linear(2, 1)
    original_head = head.weight
    model = nn.Sequential(left, right, head)
    evo2._restore_autograd_tensors(model)
    assert left.weight is right.weight
    assert head.weight is original_head
    model(torch.ones(1, 2, requires_grad=True)).sum().backward()
    assert left.weight.grad is not None


def test_bf16_loader_keeps_pinned_weights_and_changes_only_local_config(monkeypatch):
    block = read_yaml(CONFIGS / "backbones/evo2_7b_base.yaml")
    block["use_fp8_input_projections"] = False
    monkeypatch.setattr(evo2, "resolve_backbone", lambda _: block)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    downloads, loads, configs = [], [], []
    raw_config = b"use_fp8_input_projections: true\nhidden_size: 4096\n"

    class DotDict(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    class UpstreamEvo:
        def __init__(self, name, local_path=None):
            assert name == "evo2_7b_base"
            self.model = self.load_evo2_model(None, "configs/evo2-7b-8k.yml", local_path)
            self.tokenizer = SimpleNamespace(tokenize=lambda seq: list(seq.encode()), pad_id=1)

    def config_data(package, path):
        assert package == "evo2.models"
        assert path == "configs/evo2-7b-8k.yml"
        return raw_config

    def build(config):
        configs.append(dict(config))
        module = nn.Linear(2, 2)
        module.use_fp8_input_projections = config.use_fp8_input_projections
        return module

    def load(module, path):
        loads.append(path)
        with torch.no_grad():
            module.weight.fill_(0.5)

    def download(**kwargs):
        downloads.append(kwargs)
        return "/fixture/pinned.pt"

    monkeypatch.setattr(pkgutil, "get_data", config_data)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setitem(sys.modules, "evo2", SimpleNamespace(Evo2=UpstreamEvo))
    monkeypatch.setitem(sys.modules, "vortex.model.model", SimpleNamespace(StripedHyena=build))
    monkeypatch.setitem(sys.modules, "vortex.model.utils", SimpleNamespace(dotdict=DotDict, load_checkpoint=load))
    backbone = evo2.Evo2Backbone("evo2_7b_base", prune_dead_blocks=False)
    assert configs == [{"use_fp8_input_projections": False, "hidden_size": 4096}]
    assert loads == ["/fixture/pinned.pt"]
    assert downloads == [{"repo_id": block["huggingface_id"], "revision": block["revision"],
                          "filename": "evo2_7b_base.pt"}]
    assert not hasattr(UpstreamEvo, "load_evo2_model")
    assert b"true" in raw_config
    assert torch.all(backbone.module.weight == 0.5)
    backbone.module(torch.ones(1, 2)).sum().backward()
    assert backbone.module.weight.grad is not None


@pytest.mark.parametrize("name", ["evo2_1b_base", "evo2_40b_base"])
def test_bf16_loader_rejects_models_requiring_fp8(name):
    with pytest.raises(ValueError, match="only for Evo2 7B"):
        evo2._load_bf16_evo2_7b(name, "/fixture/pinned.pt")


def test_projection_mode_is_part_of_scientific_run_identity(tmp_path):
    from reporter.experiments.artifacts import digest
    from reporter.experiments.configuration import run_identity

    dataset_metadata_at(tmp_path)
    spec = resolve(CONFIGS, "main", "yeast_promoter", "evo2_7b_base", data_root=tmp_path,
        artifact_root=tmp_path / "runs",
        _verified_dataset_id="fixture", _code_id="fixture")
    previous_id = spec["run_id"]
    spec["settings"]["backbones"]["evo2_7b_base"]["use_fp8_input_projections"] = False
    spec["run_id"] = digest(run_identity(spec))[:20]
    assert spec["run_id"] != previous_id
    assert spec["training"]["batch_size"] * spec["training"]["grad_accum"] == 64
