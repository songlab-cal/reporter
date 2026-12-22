"""Example-count cadence, shared IID draws, and early stopping in the real engine."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import yaml

from reporter.config import use_config
from reporter.experiments import engine
from reporter.experiments.configuration import resolve
from reporter.experiments.schedule import validate_schedule


def example_at(path):
    module_path = Path(__file__).resolve().parents[1] / "examples/quickstart.py"
    loader = importlib.util.spec_from_file_location("cpu_example_schedule", module_path)
    example = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(example)
    return example.create_example(path)


def resolve_example(root):
    return resolve(
        root / "configs",
        "fixture",
        "synthetic_promoter",
        "from_scratch_baseline",
        data_root=root / "data",
        artifact_root=root / "artifacts",
    )


def edit_yaml(path, **changes):
    value = yaml.safe_load(path.read_text())
    value.update(changes)
    path.write_text(yaml.safe_dump(value))


def test_models_and_microbatches_share_draws_and_validation_counts(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    original_dataset = engine.StudyDataset
    original_build = engine.build
    original_predict = engine.predict
    traces = []
    for microbatch, hidden_dim in [(8, 8), (32, 16), (64, 24)]:
        root = tmp_path / str(microbatch)
        example_at(root)
        # Stop before one pass could cover the 250 training rows.
        edit_yaml(
            root / "configs/training.yaml",
            batch_size=microbatch,
            validation_every_examples=64,
            max_examples=128,
            head_hidden_dim=hidden_dim,
        )
        spec = resolve_example(root)
        assert spec["training"]["grad_accum"] == 64 // microbatch
        draws, evaluations = [], []

        class RecordingDataset:
            def __init__(self, dataset):
                self.dataset = dataset

            def __len__(self):
                return len(self.dataset)

            def __getattr__(self, name):
                return getattr(self.dataset, name)

            def __getitem__(self, index):
                draws.append(index)
                return self.dataset[index]

        def dataset(study, split, **kwargs):
            value = original_dataset(study, split, **kwargs)
            return RecordingDataset(value) if split == "training" else value

        def build(value):
            result = original_build(value)
            # Different backbones consume different amounts of randomness.
            torch.rand(hidden_dim)
            return result

        def predict(*args, **kwargs):
            evaluations.append(len(draws))
            return original_predict(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(engine, "StudyDataset", dataset)
            patch.setattr(engine, "build", build)
            patch.setattr(engine, "predict", predict)
            folder = root / "attempt"
            with use_config(spec["settings"]):
                engine.train_attempt(spec, folder, lr=spec["training"]["lr"])
        saved = torch.load(folder / "resume.pt", weights_only=False)
        assert saved["progress"]["examples_seen"] == 128
        assert saved["progress"]["step"] == 2
        assert saved["progress"]["stop_reason"] == "max_examples"
        assert evaluations == [64, 128, 128]  # final selected-model diagnostics
        logs = [json.loads(p.read_text()) for p in sorted(folder.glob("validation-*.json"))]
        assert [log["examples_seen"] for log in logs] == [64, 128]
        assert len(draws) == 128 < 250
        assert len(set(draws)) < len(draws)  # replacement sampling
        traces.append(draws)
    assert traces[0] == traces[1] == traces[2]


def test_early_stopping_counts_validation_checks(tmp_path, monkeypatch):
    root = tmp_path / "early"
    example_at(root)
    edit_yaml(
        root / "configs/training.yaml",
        validation_every_examples=64,
        max_examples=640,
        early_stopping_patience=2,
    )
    spec = resolve_example(root)
    monkeypatch.setattr(engine, "score", lambda *args: {"loss": 1.0})
    folder = root / "attempt"
    with use_config(spec["settings"]):
        engine.train_attempt(spec, folder, lr=spec["training"]["lr"])
    saved = torch.load(folder / "resume.pt", weights_only=False)
    assert saved["progress"]["validations"] == 3
    assert saved["progress"]["examples_seen"] == 192
    assert saved["progress"]["stop_reason"] == "early_stopping"
    selected = torch.load(folder / "selected.pt", weights_only=False)
    assert selected["examples_seen"] == 64


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"validation_every_examples": 100}, "multiple of effective_batch_size"),
        ({"max_examples": 192}, "multiple of validation_every_examples"),
        ({"batch_size": 3}, "divide effective_batch_size"),
        ({"grad_accum": 2}, "must equal effective_batch_size"),
        ({"epochs": 2}, "epochs is obsolete"),
        ({"effective_batch_size": 32}, "must be 64"),
    ],
)
def test_invalid_example_schedules_rejected(changes, message):
    recipe = dict(
        effective_batch_size=64,
        validation_every_examples=128,
        max_examples=256,
        batch_size=8,
        early_stopping_patience=8,
    )
    recipe.update(changes)
    with pytest.raises(ValueError, match=message):
        validate_schedule(recipe)


def test_model_cannot_override_validation_interval(tmp_path):
    root = tmp_path / "override"
    example_at(root)
    edit_yaml(
        root / "configs/backbones/from_scratch_baseline.yaml",
        training_overrides={"validation_every_examples": 64},
    )
    with pytest.raises(ValueError, match="cannot override"):
        resolve_example(root)


def test_patience_uses_prepared_holdout_target_not_mutable_config(tmp_path):
    root = tmp_path / "holdout_patience"
    example_at(root)
    manifest = json.loads((root / "data/splits/metadata.json").read_text())
    target = manifest["task_holdout_sizes"]["synthetic_promoter"]
    recipe = root / "configs/training.yaml"
    edit_yaml(recipe, early_stopping_patience=10,
              early_stopping_patience_by_holdout_size={target: 5})
    assert resolve_example(root)["training"]["early_stopping_patience"] == 5
    edit_yaml(recipe, early_stopping_patience_by_holdout_size={target + 1: 5})
    assert resolve_example(root)["training"]["early_stopping_patience"] == 10


def test_invalid_holdout_patience_rejected(tmp_path):
    root = tmp_path / "invalid_patience"
    example_at(root)
    edit_yaml(root / "configs/training.yaml",
              early_stopping_patience_by_holdout_size={20000: 0})
    with pytest.raises(ValueError, match="positive integer"):
        resolve_example(root)
