"""Reserved-library evaluation must use an unchanged source-selected checkpoint."""

import importlib.util
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from reporter.experiments.task_roles import TRANSFER_SOURCES, require_training_task
from reporter.experiments.transfer import output_indices


@pytest.mark.parametrize("task", TRANSFER_SOURCES)
def test_training_rejects_transfer_tasks(task):
    with pytest.raises(ValueError, match="transfer task"):
        require_training_task(task)


def test_saved_recipe_cannot_bypass_source_split_version_check(tmp_path):
    from reporter.experiments.configuration import validate_resolved

    (tmp_path / "metadata.json").write_text(json.dumps({"schema_version": 6}))
    with pytest.raises(ValueError, match="reserved-test split protocol"):
        validate_resolved({"task": "human_tx_s26_snp", "dataset": str(tmp_path)})


def test_gatc_uses_matched_downstream_readouts():
    configs = Path(__file__).resolve().parents[1] / "configs/tasks"
    source = yaml.safe_load((configs / "at_promoter_v24_native.yaml").read_text())
    target = yaml.safe_load((configs / "at_promoter_v24_gatc.yaml").read_text())
    assert output_indices(source["schema"]["subtasks"], target["schema"]["subtasks"], target["transfer_outputs"]) == [4, 12]
    with pytest.raises(ValueError, match="each target"):
        output_indices(["a", "b"], ["x", "y"], {"x": "a", "y": "a"})


@pytest.mark.parametrize("task,schema", [(task, 6) for task in [*TRANSFER_SOURCES, *TRANSFER_SOURCES.values()]] + [
    (task, 7) for task in ("ecoli_promoter_tss", "ecoli_promoter_scanmut", "at_promoter_v24_native", "at_promoter_v24_gatc")
])
def test_retired_fits_cannot_supply_current_exports(tmp_path, task, schema):
    from reporter.experiments.reporting import aggregate, export

    (tmp_path / "metadata.json").write_text(json.dumps({"schema_version": schema}))
    spec = {"run_id": "legacy", "task": task, "study": "old", "seed": 42,
            "backbone": "fixture", "dataset_id": "old", "dataset": str(tmp_path),
            "artifact_root": str(tmp_path), "experiment": "fixture"}
    root = tmp_path / "runs/fixture/legacy"
    root.mkdir(parents=True)
    (root / "status.json").write_text(json.dumps({"status": "evaluated"}))
    rows, coverage = aggregate([spec])
    assert rows == [] and coverage[0]["status"] == "superseded_protocol"
    with pytest.raises(ValueError, match="Incomplete experiment"):
        export([spec], tmp_path / "strict")
    export([spec], tmp_path / "draft", allow_incomplete=True)
    assert pd.read_parquet(tmp_path / "draft/metrics.parquet").empty
    assert not json.loads((tmp_path / "draft/metadata.json").read_text())["complete"]


@pytest.mark.parametrize("shared_input", [False, True])
@pytest.mark.parametrize("ordinary_shards", [False, True])
def test_real_source_training_and_reserved_transfer(tmp_path, monkeypatch, shared_input, ordinary_shards):
    from reporter.datasets.prepare import load_partition, prepare
    from reporter.experiments.configuration import resolve, source_code_id
    from reporter.experiments.engine import evaluate, train
    from reporter.experiments.artifacts import file_digest
    from reporter.experiments.transfer import evaluate_transfer, resolve_transfer
    from reporter.experiments.reporting import aggregate, export

    torch.set_num_threads(1)
    path = Path(__file__).resolve().parents[1] / "examples/quickstart.py"
    module_spec = importlib.util.spec_from_file_location("transfer_example", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    root = tmp_path / "fixture"
    module.create_example(root)
    source, target = "synthetic_promoter", "synthetic_transfer"
    monkeypatch.setitem(TRANSFER_SOURCES, target, source)
    configs, data = root / "configs", root / "newdata"
    raw = data / "raw"
    raw.mkdir(parents=True)
    frame = pd.read_parquet(root / "data/raw/fixture_study.parquet")
    if shared_input:
        frame["y2"] = frame.y + 10
    frame["shard"] = np.arange(len(frame))
    frame["cluster90"] = np.arange(len(frame))
    if not ordinary_shards:
        frame.loc[:9, "shard"] = -1
    frame.to_parquet(raw / "source.parquet", index=False)
    held = (frame if ordinary_shards else frame.iloc[:10]).rename(columns={"x": "dna", "y": "rna"})
    held.to_parquet(raw / "target.parquet", index=False)
    prepare({source: {"path": raw / "source.parquet", "cluster_pool": "paired"},
             target: {"path": raw / "target.parquet", "cluster_pool": "paired", "role": "transfer", "transfer_source": source}},
            data / "splits", task_holdout_sizes={source: 25}, processing_version="fixture")
    held = load_partition(data / "splits", target, "test")
    source_task = yaml.safe_load((configs / "tasks/synthetic_promoter.yaml").read_text())
    if shared_input:
        source_task["schema"].update(subtasks=["reporter", "unassayed"], input=["x", "x"], output=["y", "y2"])
        (configs / "tasks/synthetic_promoter.yaml").write_text(yaml.safe_dump(source_task))
    target_task = {**source_task, "role": "transfer", "transfer_source": source,
                   "transfer_partition_policy": "source_test_parent" if ordinary_shards else "reserved_test",
                   "transfer_outputs": {"target_readout": "reporter"},
                   "schema": {**source_task["schema"], "subtasks": ["target_readout"], "input": ["dna"], "output": ["rna"]}}
    (configs / "tasks/synthetic_transfer.yaml").write_text(yaml.safe_dump(target_task))
    spec = resolve(configs, "fixture", source, "from_scratch_baseline", data_root=data, artifact_root=root / "results")
    from reporter.experiments.transfer import transfer_recipe

    wrong_policy = {**target_task, "transfer_partition_policy": "reserved_test" if ordinary_shards else "source_test_parent"}
    with pytest.raises(ValueError, match="partition policy differs"):
        transfer_recipe(spec, target, wrong_policy, root / "results")
    from reporter.experiments.configuration import with_seed

    second_seed = with_seed(spec, 43)
    assert spec["settings"]["studies"][target] == target_task
    rows, coverage = aggregate([spec, second_seed])
    assert rows == [] and len(coverage) == 4
    waiting = [row for row in coverage if row["task"] == target]
    assert {row["status"] for row in waiting} == {"awaiting_source"}
    assert all(row["run_id"] is None for row in waiting)
    assert {row["source_run_id"] for row in waiting} == {spec["run_id"], second_seed["run_id"]}
    run = Path(train(spec))
    evaluate(run)
    rows, coverage = aggregate([spec])
    assert len(rows) == 1 and len(coverage) == 2
    missing = next(row for row in coverage if row["task"] == target)
    assert missing["status"] == "missing" and missing["run_id"]
    with pytest.raises(ValueError, match="Incomplete experiment"):
        export([spec], root / "premature_export")
    status = json.loads((run / "status.json").read_text())
    checkpoint = run / status["attempt"] / "selected.pt"
    before = file_digest(checkpoint)
    assert resolve_transfer(run, target, configs, root / "results") == resolve_transfer(run, target, None, root / "results")
    # A subsequent config edit cannot change an already frozen transfer recipe.
    (configs / "tasks/synthetic_transfer.yaml").write_text("invalid: edited\n")
    result = evaluate_transfer(run, target, None, root / "results")
    assert file_digest(checkpoint) == before
    output = Path(result["run"])
    with np.load(output / "test_predictions.npz", allow_pickle=False) as predictions:
        assert predictions["log_rate"].shape == (len(held), 1)
        np.testing.assert_array_equal(predictions["input_count"][:, 0], held.dna)
        np.testing.assert_array_equal(predictions["output_count"][:, 0], held.rna)
        assert predictions["subtask_names"].tolist() == ["target_readout"]
    transfer_spec = json.loads((output / "resolved.json").read_text())
    assert transfer_spec["transfer"]["eligible_rows"] == len(held)
    assert transfer_spec["transfer"]["partition_policy"] == target_task["transfer_partition_policy"]
    rows, coverage = aggregate([transfer_spec])
    assert rows[0]["role"] == "transfer" and coverage[0]["source_task"] == source
    export([transfer_spec], root / "export")
    metrics = pd.read_parquet(root / "export/metrics.parquet")
    assert set(metrics.split) == {"test"}
    # A source-only roster discovers its exact frozen transfer result, even
    # after benchmark code or mutable task configs have changed.
    monkeypatch.setattr("reporter.experiments.configuration.source_code_id", lambda: "new_code")
    rows, coverage = aggregate([spec])
    assert {row["task"] for row in rows} == {source, target}
    assert {row["status"] for row in coverage} == {"evaluated"}
    assert aggregate([spec, transfer_spec]) == (rows, coverage)
    export([spec], root / "complete_export")
    combined = pd.read_parquet(root / "complete_export/metrics.parquet")
    assert set(combined.loc[combined.task == target, "split"]) == {"test"}
    assert set(combined.loc[combined.task == source, "split"]) == {"test", "validation"}
    assert json.loads((root / "complete_export/metadata.json").read_text())["complete"]
    export([spec, second_seed], root / "partial_seeds", allow_incomplete=True)
    summary = pd.read_parquet(root / "partial_seeds/seed_summary.parquet")
    transferred = summary.loc[summary.task == target]
    assert not transferred.empty
    assert set(transferred.expected_seeds) == {2}
    assert set(transferred.valid_seeds) == {1}
    assert not transferred.complete.any()
    wrong = copy.deepcopy(transfer_spec)
    wrong["transfer"]["checkpoint_sha256"] = "different_checkpoint"
    with pytest.raises(ValueError, match="differs from frozen source/checkpoint"):
        aggregate([spec, wrong])
    monkeypatch.setattr("reporter.experiments.configuration.source_code_id", source_code_id)
    with pytest.raises(FileExistsError):
        evaluate_transfer(run, target, None, root / "results")
