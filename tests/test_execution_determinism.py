"""Fast seeded runs and strict legacy runs have explicit, distinct provenance."""

import copy
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from reporter.config import use_config
from reporter.experiments import engine
from reporter.experiments.artifacts import digest
from reporter.experiments.configuration import run_identity, validate_resolved


@pytest.fixture(autouse=True)
def restore_kernel_flags():
    previous = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    yield
    torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
    torch.backends.cudnn.deterministic = previous[2]
    torch.backends.cudnn.benchmark = previous[3]


def example_spec(path):
    source = Path(__file__).resolve().parents[1] / "examples/quickstart.py"
    loader = importlib.util.spec_from_file_location("numerical_policy_example", source)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module.create_example(path)


@pytest.mark.parametrize("strict", [False, True])
def test_seeds_repeat_in_both_modes_and_flags_do_not_leak(strict):
    def draw():
        return random.random(), np.random.random(), torch.rand(3)

    engine.seed_everything(42, deterministic=not strict)
    engine.seed_everything(42, deterministic=strict)
    first = draw()
    engine.seed_everything(42, deterministic=strict)
    second = draw()
    assert first[:2] == second[:2]
    assert torch.equal(first[2], second[2])
    assert torch.are_deterministic_algorithms_enabled() == strict
    assert torch.backends.cudnn.deterministic == strict
    assert not torch.backends.cudnn.benchmark


@pytest.mark.parametrize("strict", [False, True])
def test_training_records_effective_kernel_policy(tmp_path, strict):
    spec = example_spec(tmp_path / "example")
    assert spec["deterministic"] is False
    spec["deterministic"] = strict
    spec["run_id"] = digest(run_identity(spec))[:20]
    run = engine.train(spec)
    environment = json.loads((run / "environment.json").read_text())
    assert environment["deterministic_algorithms"] == strict
    assert environment["cudnn_deterministic"] == strict
    assert not environment["cudnn_benchmark"]
    assert json.loads((run / "resolved.json").read_text())["deterministic"] == strict


def test_policy_changes_identity_and_cannot_silently_change_on_resume(tmp_path):
    spec = example_spec(tmp_path / "example")
    strict = copy.deepcopy(spec)
    strict["deterministic"] = True
    assert digest(run_identity(strict))[:20] != spec["run_id"]
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_resolved(strict)


def test_legacy_roster_without_policy_remains_strict(tmp_path):
    spec = example_spec(tmp_path / "example")
    spec.pop("deterministic")
    assert "deterministic" not in run_identity(spec)
    spec["run_id"] = digest(run_identity(spec))[:20]
    validate_resolved(spec)
    engine.seed_everything(42, deterministic=False)
    with use_config(spec["settings"]):
        engine.build(spec)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_invalid_policy_is_rejected(value):
    with pytest.raises(ValueError, match="deterministic must be a boolean"):
        validate_resolved({"task": "synthetic_promoter", "deterministic": value})
