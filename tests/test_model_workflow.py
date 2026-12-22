"""Contributor workflow: model-only resolution and meaningful adapter checks."""

import importlib.util
from pathlib import Path

import pytest
import torch
import yaml

from reporter.experiments.validation import validate_model


def example(tmp_path, kind="count"):
    path = Path(__file__).resolve().parents[1] / "examples/quickstart.py"
    module_spec = importlib.util.spec_from_file_location("cpu_example", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.create_example(
        tmp_path / kind, kind=kind, backbone_id="example_dna",
        backbone_spec={"family": "example-dna", "embedding_dim": 8, "supported_protocols": ["scratch"]},
    )


@pytest.mark.parametrize("kind", ["count", "binned"])
def test_custom_adapter_trains_and_restores_without_benchmark_run(tmp_path, kind):
    torch.set_num_threads(1)
    result = validate_model(example(tmp_path, kind))
    assert result["kind"] == kind
    assert result["checkpoint_reload_matches"]
    assert any(name.startswith("backbone.") for name in result["nonzero_gradients"])
    assert not (tmp_path / kind / "artifacts/runs").exists()


def test_validation_rejects_disconnected_backbone(tmp_path, monkeypatch):
    from reporter.models.example_dna import DNAEncoder

    original = DNAEncoder.forward

    def detached(self, *args, **kwargs):
        output = original(self, *args, **kwargs)
        output.last_hidden_state = output.last_hidden_state.detach()
        return output

    monkeypatch.setattr(DNAEncoder, "forward", detached)
    with pytest.raises(ValueError, match="No nonzero gradient for backbone"):
        validate_model(example(tmp_path))
