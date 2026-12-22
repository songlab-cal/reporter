"""
Hardware adaptation changes only the micro-batch, never the protocol, and never silently
changes the paper's precision
"""

import importlib.util
from pathlib import Path

import pytest
import torch

from reporter.experiments.configuration import validate_resolved
from reporter.hardware import (
    candidate_batch_sizes,
    fit_batch_size,
    select_device,
    select_precision,
    with_batch_size,
)

ROOT = Path(__file__).resolve().parents[1]


def load_quickstart():
    module_spec = importlib.util.spec_from_file_location("quickstart_for_hardware", ROOT / "examples/quickstart.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_candidates_halve_from_the_paper_batch_size():
    assert candidate_batch_sizes(8, 64) == [8, 4, 2, 1]
    assert candidate_batch_sizes(64, 64) == [64, 32, 16, 8, 4, 2, 1]
    assert candidate_batch_sizes(2, 64) == [2, 1]


def test_fit_returns_the_largest_size_that_fits():
    tried = []

    def step_fits(size):
        tried.append(size)
        return size <= 2

    spec = {"backbone": "fixture", "task": "fixture", "training": {"batch_size": 8, "effective_batch_size": 64}}
    assert fit_batch_size(spec, step_fits) == 2
    assert tried == [8, 4, 2]


def test_fit_names_the_model_when_nothing_fits():
    spec = {"backbone": "big_model", "task": "some_task", "training": {"batch_size": 4, "effective_batch_size": 64}}

    with pytest.raises(RuntimeError, match="big_model does not fit"):
        fit_batch_size(spec, lambda size: False)


def test_precision_defaults_to_the_paper_and_accepts_explicit_overrides():
    assert select_precision("paper", "bfloat16", "cpu") == "bfloat16"
    assert select_precision("paper", "float32", "cpu") == "float32"
    assert select_precision("float32", "bfloat16", "cpu") == "float32"

    with pytest.raises(ValueError, match="Unknown precision"):
        select_precision("float16", "float32", "cpu")


def test_bfloat16_model_stops_on_a_gpu_without_bfloat16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *args, **kwargs: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "Old GPU")

    with pytest.raises(RuntimeError, match="Pass --precision float32"):
        select_precision("paper", "bfloat16", "cuda")

    assert select_precision("float32", "bfloat16", "cuda") == "float32"


def test_requesting_cuda_without_a_gpu_fails(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device("auto") == "cpu"

    with pytest.raises(RuntimeError, match="no CUDA GPU"):
        select_device("cuda")


def test_new_micro_batch_keeps_the_effective_batch_and_a_valid_identity(tmp_path):
    spec = load_quickstart().create_example(tmp_path / "example")
    adapted = with_batch_size(spec, 2)
    assert adapted["training"]["batch_size"] == 2
    assert adapted["training"]["grad_accum"] == 32
    assert adapted["run_id"] != spec["run_id"]
    validate_resolved(adapted)
    assert spec["training"]["batch_size"] == 8
