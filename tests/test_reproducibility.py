from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from reporter.data import StudySchema
from reporter.datasets.prepare import load_partition, prepare, verify
from reporter.experiments.reporting import export
from reporter.experiments.scoring import collapse_diagnostics, score


def source(path, n=500):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    seqs = ["".join(rng.choice(list("ACGT"), 24)) for _ in range(n // 2)]
    frame = pd.DataFrame(
        {
            "seq": np.repeat(seqs, 2),
            "subset": np.repeat(np.arange(n // 2), 2),
            "cluster90": np.repeat(np.arange(n // 2), 2),
            "x": rng.integers(1, 100, n),
            "y": rng.integers(1, 100, n),
        }
    )
    frame.to_parquet(path, index=False)
    return frame


def test_fixed_holdouts_use_all_rows_and_are_joint_and_immutable(tmp_path):
    a = source(tmp_path / "raw/a.parquet")
    a.iloc[::-1].to_parquet(tmp_path / "raw/b.parquet", index=False)
    specs = {
        s: {"path": tmp_path / "raw" / f"{s}.parquet", "cluster_pool": "shared"}
        for s in ("a", "b")
    }
    target = tmp_path / "splits"
    manifest = prepare(
        specs,
        target,
        task_holdout_sizes={"a": 30, "b": 30},
        processing_version="fixture",
    )
    assert verify(target) == manifest["dataset_id"]
    assert "holdout_size" not in manifest
    assert manifest["task_holdout_sizes"] == {"a": 30, "b": 30}
    assert all(spec["holdout_size"] == 30 for spec in manifest["tasks"].values())
    memberships = [pd.read_parquet(target / f"{s}.parquet") for s in ("a", "b")]
    joint = pd.concat(memberships)
    assert joint.groupby("cluster").split.nunique().max() == 1
    assert joint.groupby("group").split.nunique().max() == 1
    loaded = {
        split: load_partition(target, "a", split) for split in ("training", "validation", "test")
    }
    assert {split: len(rows) for split, rows in loaded.items()} == {
        "training": 440,
        "validation": 30,
        "test": 30,
    }
    assert sum(map(len, loaded.values())) == len(a)
    for rows in loaded.values():
        assert rows.groupby("subset").size().eq(2).all()
    with pytest.raises(ValueError, match="obsolete training subset"):
        load_partition(target, "a", "training", "partial")
    with pytest.raises(FileExistsError):
        prepare(specs, target, task_holdout_sizes={"a": 30, "b": 30}, processing_version="fixture")
    other_root = tmp_path / "other"
    (other_root / "raw").mkdir(parents=True)
    a.to_parquet(other_root / "raw/a.parquet", index=False)
    a.iloc[::-1].to_parquet(other_root / "raw/b.parquet", index=False)
    other = other_root / "splits"
    other_specs = {
        s: {"path": other_root / "raw" / f"{s}.parquet", "cluster_pool": "shared"}
        for s in ("a", "b")
    }
    again = prepare(
        other_specs,
        other,
        task_holdout_sizes={"a": 30, "b": 30},
        processing_version="fixture",
    )
    assert manifest == again


def test_indivisible_holdouts_round_up_without_discarding_rows(tmp_path):
    source(tmp_path / "raw/a.parquet", n=100)
    manifest = prepare(
        {"a": {"path": tmp_path / "raw/a.parquet"}},
        tmp_path / "splits",
        task_holdout_sizes={"a": 5},
        processing_version="fixture",
    )
    assert manifest["tasks"]["a"]["counts"] == {"training": 88, "validation": 6, "test": 6}
    assert verify(tmp_path / "splits") == manifest["dataset_id"]


def test_small_datasets_require_suitable_explicit_holdout_sizes(tmp_path):
    source(tmp_path / "raw/a.parquet", n=20)
    sources = {"a": {"path": tmp_path / "raw/a.parquet"}}
    with pytest.raises(ValueError, match="smaller task_holdout_sizes"):
        prepare(
            sources,
            tmp_path / "splits",
            task_holdout_sizes={"a": 10},
            processing_version="fixture",
        )
    assert not (tmp_path / "splits").exists()
    manifest = prepare(
        sources,
        tmp_path / "splits",
        task_holdout_sizes={"a": 2},
        processing_version="fixture",
    )
    assert manifest["tasks"]["a"]["counts"] == {"training": 16, "validation": 2, "test": 2}
    assert "holdout_size" not in manifest
    assert manifest["tasks"]["a"]["holdout_size"] == 2
    assert verify(tmp_path / "splits") == manifest["dataset_id"]


@pytest.mark.parametrize("size", [0, -1, True, 1.5, {"validation": 2, "test": 4}])
def test_holdout_size_rejects_nonpositive_or_asymmetric_settings(tmp_path, size):
    with pytest.raises(ValueError, match="holdout_size must be a positive integer"):
        prepare(
            {"task": {"path": tmp_path / "unused.parquet"}},
            tmp_path / "splits",
            task_holdout_sizes={"task": size},
            processing_version="fixture",
        )
    assert not (tmp_path / "splits").exists()


def test_holdout_sizes_reject_separate_partition_sizes(tmp_path):
    with pytest.raises(ValueError, match="holdout_size must be a positive integer"):
        prepare(
            {"task": {"path": tmp_path / "unused.parquet"}},
            tmp_path / "splits",
            task_holdout_sizes={"task": {"validation": 2, "test": 4}},
            processing_version="fixture",
        )


@pytest.mark.parametrize("sizes", [None, {}, {"a": 2}])
def test_every_task_requires_an_explicit_holdout_size(tmp_path, sizes):
    with pytest.raises(ValueError, match="task_holdout_sizes"):
        prepare(
            {task: {"path": tmp_path / f"{task}.parquet"} for task in ("a", "b")},
            tmp_path / "splits",
            task_holdout_sizes=sizes,
            processing_version="fixture",
        )
    assert not (tmp_path / "splits").exists()


def test_empty_partition_not_published(tmp_path):
    frame = source(tmp_path / "raw/a.parquet")
    frame["cluster90"] = 0
    frame.to_parquet(tmp_path / "raw/a.parquet")
    with pytest.raises(ValueError, match="no complete group"):
        prepare(
            {"a": {"path": tmp_path / "raw/a.parquet"}},
            tmp_path / "out",
            task_holdout_sizes={"a": 2},
            processing_version="fixture",
        )
    assert not (tmp_path / "out").exists()


def test_collapse_any_subtask_and_near_constant():
    schema = StudySchema("fixture", "count", subtasks=("a", "b"))
    arrays = {
        "log_rate": np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]),
        "input_count": np.ones((3, 2)),
        "output_count": np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
    }
    assert collapse_diagnostics(arrays, schema)["collapsed"]
    arrays["log_rate"][1, 0] += 1e-10
    info = collapse_diagnostics(arrays, schema)
    assert not info["collapsed"] and info["subtasks"]["a"]["near_constant"]
    arrays["log_rate"][0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        collapse_diagnostics(arrays, schema)


def test_binned_collapse_uses_distribution_not_logits_or_mean():
    schema = StudySchema("fixture", "binned", bins=("a", "b", "c"))
    arrays = {
        "log_rate": np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]]),
        "bin_counts": np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]),
    }
    assert collapse_diagnostics(arrays, schema)["collapsed"]
    arrays["log_rate"] = np.log(np.array([[0.2, 0.6, 0.2], [0.4, 0.2, 0.4]]))
    assert not collapse_diagnostics(arrays, schema)["collapsed"]


def test_nll_macro_ratio_of_sums():
    schema = StudySchema("fixture", "count", subtasks=("a", "b"))
    arrays = {
        "log_rate": np.array([[0.0, 1.0], [2.0, 0.0]]),
        "input_count": np.array([[10.0, 0.0], [20.0, np.nan]]),
        "output_count": np.array([[5.0, 100.0], [4.0, np.nan]]),
    }
    metrics = score(arrays, schema)
    subtasks = list(metrics["subtasks"].values())
    assert metrics["nll_per_read"] == pytest.approx(
        np.mean([s["excess_nll_sum"] / s["read_count_sum"] for s in subtasks])
    )
    pooled = sum(s["excess_nll_sum"] for s in subtasks) / sum(s["read_count_sum"] for s in subtasks)
    assert abs(pooled - metrics["nll_per_read"]) > 1e-4


def test_export_missing_is_not_silently_omitted(tmp_path):
    spec = {
        "run_id": "missing",
        "task": "a",
        "study": "source_a",
        "backbone": "b",
        "seed": 42,
        "dataset_id": "fixture",
        "artifact_root": str(tmp_path),
        "experiment": "fixture",
    }
    with pytest.raises(ValueError, match="Incomplete"):
        export([spec], tmp_path / "out")


@pytest.mark.parametrize("protocol", ["frozen", "lora", "full", "scratch"])
def test_protocol_gradient_and_state_roundtrip(protocol):
    from torch import nn

    from reporter.experiments.protocols import configure, model_state, restore_model
    from reporter.models.lora_evo2 import apply_lora

    class Handler:
        def __init__(self):
            self.module = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 4))

        def apply_lora(self, config):
            apply_lora(
                self.module,
                r=config.adapter_size,
                alpha=config.alpha,
                dropout=0.0,
                target_regex=r"0|2",
            )
            for name, parameter in self.module.named_parameters():
                parameter.requires_grad_("lora_" in name)

    torch.manual_seed(42)
    handler, head = Handler(), nn.Linear(4, 1)
    configuration = {"name": protocol, "lora_rank": 2, "target_modules": ["0", "2"]}
    configure(handler, head, configuration)
    handler.module.register_buffer("running_stat", torch.tensor([3.0]))
    handler.module.register_buffer("derived_cache", torch.tensor([7.0]), persistent=False)
    model = nn.ModuleDict({"backbone": handler.module, "head": head})
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.1)
    head(handler.module(torch.randn(8, 3))).square().sum().backward()
    optimizer.step()
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert any(n.startswith("head.") for n in changed)
    if protocol == "frozen":
        assert all(n.startswith("head.") for n in changed)
    elif protocol == "lora":
        assert all("lora_" in n or n.startswith("head.") for n in changed)
    else:
        assert any(n.startswith("backbone.") for n in changed)
    saved = model_state(model, protocol)
    assert torch.equal(saved["backbone.running_stat"], torch.tensor([3.0]))
    assert "backbone.derived_cache" not in saved
    expected = {n: p.detach().clone() for n, p in model.named_parameters()}
    with torch.no_grad():
        handler.module.running_stat.zero_()
        handler.module.derived_cache.fill_(9)
        for n, p in model.named_parameters():
            if n in saved:
                p.zero_()
    restore_model(model, saved, protocol)
    assert torch.equal(handler.module.running_stat, torch.tensor([3.0]))
    assert torch.equal(handler.module.derived_cache, torch.tensor([9.0]))
    for n, p in model.named_parameters():
        assert torch.equal(p, expected[n])


@pytest.mark.parametrize("interrupted_step", [1, 2, 4])
def test_interrupted_resume_matches_uninterrupted(tmp_path, monkeypatch, interrupted_step):
    import importlib.util

    module_path = Path(__file__).resolve().parents[1] / "examples/quickstart.py"
    loader = importlib.util.spec_from_file_location("cpu_example", module_path)
    example = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(example)
    from reporter.experiments import engine

    torch.set_num_threads(1)
    uninterrupted = example.create_example(tmp_path / "uninterrupted")
    reference = engine.train(uninterrupted)
    interrupted = example.create_example(tmp_path / "interrupted")
    save = engine.save_torch
    fired = False

    def fail_after_saved_step(path, value):
        nonlocal fired
        save(path, value)
        if (
            Path(path).name == "resume.pt"
            and value["progress"]["step"] == interrupted_step
            and not fired
        ):
            fired = True
            raise RuntimeError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "save_torch", fail_after_saved_step)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            engine.train(interrupted)
    resumed = engine.train(interrupted, resume=True)
    assert fired
    a = torch.load(reference / "attempt-0/resume.pt", weights_only=False)
    b = torch.load(resumed / "attempt-0/resume.pt", weights_only=False)
    assert a["progress"] == b["progress"]
    assert a["scheduler"] == b["scheduler"]
    assert torch.equal(a["sampler_rng"], b["sampler_rng"])
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name]), name
    for name in ("torch",):
        assert torch.equal(a["rng"][name], b["rng"][name])
    result = engine.evaluate(resumed)
    assert np.isfinite(result["nll_per_read"])
    assert (resumed / "test_predictions.npz").exists()
    with pytest.raises(ValueError, match="validation-selected"):
        engine.evaluate(resumed)


def test_cell_line_centering_and_fraction():
    from reporter.cell_line import cell_line_metrics

    observed = np.array([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [2.0, 3.0, 1.0], [4.0, 2.0, 1.0]])
    x = np.full_like(observed, 100.0)
    y = (x + 1) * np.exp(observed) - 1
    result = cell_line_metrics(observed + np.array([10.0, 20.0, 30.0]), x, y, np.arange(4))
    assert result["r_CellLine"] == pytest.approx(0.999999)
    assert 0 <= result["f_CellLine"] <= 1
    assert result["n_complete"] == 4


def test_prepare_rejects_unexpected_source_hash(tmp_path):
    path = tmp_path / "raw" / "a.parquet"
    source(path)
    with pytest.raises(ValueError, match="source SHA-256"):
        prepare(
            {"a": {"path": path, "sha256": "0" * 64}},
            tmp_path / "splits",
            task_holdout_sizes={"a": 2},
            processing_version="fixture",
        )


def test_reused_source_identifiers_preserved(tmp_path):
    frame = source(tmp_path / "raw/a.parquet")
    frame["oligo_id"] = np.repeat(np.arange(len(frame) // 2), 2)
    frame.to_parquet(tmp_path / "raw/a.parquet", index=False)
    prepare(
        {"a": {"path": tmp_path / "raw/a.parquet"}},
        tmp_path / "out",
        task_holdout_sizes={"a": 2},
        processing_version="fixture",
    )
    membership = pd.read_parquet(tmp_path / "out/a.parquet")
    assert len(membership) == len(frame)
    assert membership.oligo_id.is_unique


@pytest.mark.parametrize("retry_collapses", [False, True])
@pytest.mark.parametrize("initial_lr", [1e-4, 1e-3])
def test_recovery_is_one_fresh_validation_only_attempt(
    tmp_path, monkeypatch, retry_collapses, initial_lr
):
    import importlib.util

    from reporter.experiments import engine

    module_path = Path(__file__).resolve().parents[1] / "examples/quickstart.py"
    loader = importlib.util.spec_from_file_location("cpu_example_recovery", module_path)
    example = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(example)
    spec = example.create_example(tmp_path / "example")
    from reporter.experiments.artifacts import digest
    from reporter.experiments.configuration import run_identity

    spec["training"]["lr"] = initial_lr
    spec["run_id"] = digest(run_identity(spec))[:20]
    calls = []

    def fake_attempt(resolved, folder, *, lr, resume=False, initial_expected=None):
        calls.append((lr, resume, initial_expected, resolved["seed"]))
        collapsed = True if len(calls) == 1 else retry_collapses
        return {"collapsed": collapsed, "recovery_required": collapsed}, "same-initialization"

    monkeypatch.setattr(engine, "train_attempt", fake_attempt)
    run = engine.train(spec)
    assert calls == [(initial_lr, False, None, 42), (1e-5, False, "same-initialization", 42)]
    import json

    status = json.loads((run / "status.json").read_text())
    assert status["status"] == ("failed" if retry_collapses else "selected")
    assert not (run / "test_predictions.npz").exists()


@pytest.mark.parametrize("configured,effective", [(32768, 8192), (8192, 8192), (4096, 4096)])
def test_context_cap_preserves_smaller_windows(configured, effective):
    from reporter.experiments.configuration import apply_context_policy

    backbone = {"context_size": configured}
    metadata = apply_context_policy(backbone, {"max_context_size": 8192}, "fixture")
    assert backbone["context_size"] == effective
    assert metadata["configured_context_size"] == configured
    assert metadata["input_size_limit"] == 8192


def test_context_cap_rounds_kmer_windows_down():
    from reporter.experiments.configuration import apply_context_policy

    backbone = {"context_size": 49152, "context_size_multiple": 6}
    metadata = apply_context_policy(backbone, {"max_context_size": 8192}, "carbon-3b")
    assert metadata["configured_context_size"] == 49152
    assert backbone["context_size"] == metadata["effective_context_size"] == 8190


def test_context_exception_requires_documented_configured_window():
    from reporter.experiments.configuration import apply_context_policy

    policy = {
        "max_context_size": 8192,
        "exceptions": {"fixture": {"context_size": 8200, "reason": "Fixture native window"}},
    }
    backbone = {"context_size": 8200}
    assert apply_context_policy(backbone, policy, "fixture")["input_size_limit"] == 8200
    assert backbone["context_size"] == 8200
    with pytest.raises(ValueError, match="exceptions"):
        apply_context_policy({"context_size": 32768}, policy, "fixture")
