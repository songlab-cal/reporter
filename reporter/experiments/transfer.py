"""Evaluate a source-validation-selected predictor on eligible transfer test rows."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from reporter.experiments.artifacts import digest, file_digest, publish_directory, write_completion, write_json
from reporter.experiments.configuration import read_yaml, replicate_group_id, run_identity, validate_resolved
from reporter.experiments.task_roles import TRANSFER_SOURCES, require_current_transfer_protocol


def output_indices(source_names, target_names, mapping):
    if set(mapping) != set(target_names) or len(set(mapping.values())) != len(mapping):
        raise ValueError("Transfer mapping must specify each target output exactly once")
    if not set(mapping.values()) <= set(source_names):
        raise ValueError("Transfer mapping references an absent source output")
    return [list(source_names).index(mapping[name]) for name in target_names]


def transfer_recipe(source, target, task, artifact_root):
    """Freeze a paired evaluation recipe before its source checkpoint exists.

    This is sufficient for expected seed accounting, but has no run ID until a
    source-validation-selected checkpoint supplies the remaining dependencies.
    """
    if TRANSFER_SOURCES.get(target) != source["task"]:
        raise ValueError("Wrong source task for this transfer target")
    manifest = json.loads((Path(source["dataset"]) / "metadata.json").read_text())
    require_current_transfer_protocol(target, manifest)
    if manifest["schema_version"] < 7 or manifest["tasks"][target].get("role") != "transfer":
        raise ValueError("Transfer evaluation requires the reserved-test split protocol")
    if task.get("role") != "transfer" or task.get("transfer_source") != source["task"]:
        raise ValueError("Transfer task configuration disagrees with source")
    target_split = manifest["tasks"][target]
    if target_split.get("transfer_source") != source["task"]:
        raise ValueError("Transfer split configuration disagrees with source")
    policy = target_split.get("transfer_partition_policy", "reserved_test")
    if task.get("transfer_partition_policy", policy) != policy:
        raise ValueError("Transfer partition policy differs from prepared data")
    if source["backbone"] not in task["compatible_backbones"]:
        raise ValueError("Source backbone is not eligible for the transfer target")
    source_schema = source["settings"]["studies"][source["task"]]["schema"]
    if source_schema["kind"] != "count" or task["schema"]["kind"] != "count":
        raise ValueError("Transfer evaluation requires paired-count assays")
    if source_schema["oligo_length"] != task["schema"]["oligo_length"]:
        raise ValueError("Transfer requires matching source/target oligo lengths")
    output_indices(source_schema["subtasks"], task["schema"]["subtasks"], task["transfer_outputs"])
    spec = copy.deepcopy(source)
    spec.pop("run_id")
    spec.update(task=target, study=task["study_id"], role="transfer", artifact_root=str(Path(artifact_root).resolve()))
    spec["settings"]["studies"][target] = copy.deepcopy(task)
    spec["transfer"] = {
        "source_task": source["task"], "outputs": copy.deepcopy(task["transfer_outputs"]),
        "source_replicate_group_id": replicate_group_id(source),
    }
    if manifest["schema_version"] >= 8:
        spec["transfer"].update(
            partition_policy=policy,
            eligible_rows=target_split["counts"]["test"],
            excluded_rows=target_split["excluded_rows"],
            target_split_sha256=target_split["split_sha256"],
        )
    return spec


def selected_transfer_recipe(source, run, target, task, artifact_root):
    """Resolve recorded dependencies without requiring the current source code.

    Reporting may read completed runs made with an older, frozen runtime.
    Execution additionally calls validate_resolved in resolve_transfer below.
    """
    run = Path(run).resolve()
    if json.loads((run / "resolved.json").read_text()) != source:
        raise ValueError("Source configuration differs from expected roster")
    spec = transfer_recipe(source, target, task, artifact_root)
    status = json.loads((run / "status.json").read_text())
    if status["status"] not in {"selected", "evaluated"}:
        raise ValueError("Source checkpoint must be selected using source validation")
    checkpoint = run / status["attempt"] / "selected.pt"
    spec["transfer"].update({
        "source_run_id": source["run_id"],
        "source_run": str(run), "source_resolved_sha256": file_digest(run / "resolved.json"),
        "checkpoint_sha256": file_digest(checkpoint), "attempt": status["attempt"],
    })
    spec["run_id"] = digest(run_identity(spec))[:20]
    return spec


def resolve_transfer(run, target, configs, artifact_root):
    run = Path(run).resolve()
    source = json.loads((run / "resolved.json").read_text())
    validate_resolved(source)
    if configs is None:
        task = source["settings"]["studies"].get(target)
        if task is None:
            raise ValueError("Source recipe has no frozen transfer task; supply --configs for this older source run")
    else:
        task = read_yaml(Path(configs) / "tasks" / f"{target}.yaml")
    return selected_transfer_recipe(source, run, target, task, artifact_root)


def evaluate_transfer(run, target, configs, artifact_root):
    import torch
    from reporter.config import use_config
    from reporter.data import StudyDataset, get_study_schema, remap_dataset_to_schema
    from reporter.experiments.engine import build, predict
    from reporter.experiments.protocols import restore_model
    from reporter.experiments.scoring import score

    spec = resolve_transfer(run, target, configs, artifact_root)
    run = Path(run)
    source = json.loads((run / "resolved.json").read_text())
    destination = Path(spec["artifact_root"]) / "runs" / spec["experiment"] / spec["run_id"]
    checkpoint = run / spec["transfer"]["attempt"] / "selected.pt"
    with publish_directory(destination) as output, use_config(spec["settings"]):
        model, source_schema, collate, _, device, inventory = build(source)
        selected = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if selected["run_id"] != source["run_id"] or selected["initialization"] != inventory["initialization_sha256"]:
            raise ValueError("Source checkpoint initialization or run identity differs")
        restore_model(model, selected["model"], source["protocol"]["name"])
        target_schema = get_study_schema(target, spec["settings"])
        mapping = spec["transfer"]["outputs"]
        columns = output_indices(source_schema.subtasks, target_schema.subtasks, mapping)
        dataset = StudyDataset(target, "test", left_flank=inventory["flank"][0],
                               right_flank=inventory["flank"][1], config=spec["settings"])
        expected_ids = np.asarray(dataset._features["oligo_id"], dtype=str).copy()
        target_counts = {
            key: np.stack([dataset._features[column] for column in names], axis=1).astype(np.float32)
            for key, names in (("input_count", target_schema.input_columns), ("output_count", target_schema.output_columns))
        }
        # Rename assay axes explicitly, then use the existing count-layout adapter.
        dataset.schema = replace(target_schema, subtasks=tuple(mapping[name] for name in target_schema.subtasks))
        remap_dataset_to_schema(dataset, source_schema)
        arrays = predict(model, dataset, collate, spec, device, inference_only=True)
        arrays["log_rate"] = arrays["log_rate"][:, columns]
        # Native promoters share a DNA column across 18 outputs. Preserve the
        # original target counts rather than slicing a zero-filled shared column.
        arrays.update(target_counts)
        arrays["subtask_names"] = np.asarray(target_schema.subtask_names, dtype=str)
        if not np.array_equal(arrays["oligo_id"], expected_ids) or len(set(expected_ids)) != len(expected_ids):
            raise ValueError("Transfer prediction coverage differs from target test rows")
        if file_digest(checkpoint) != spec["transfer"]["checkpoint_sha256"]:
            raise ValueError("Source checkpoint changed during transfer evaluation")
        metrics = score(arrays, target_schema)
        write_json(output / "resolved.json", spec)
        write_json(output / "environment.json", {"torch": torch.__version__, "cuda": torch.version.cuda,
                   "source_environment_sha256": file_digest(run / "environment.json")})
        write_json(output / "model.json", inventory)
        write_json(output / "test_metrics.json", metrics)
        np.savez_compressed(output / "test_predictions.npz", **arrays)
        names = ["resolved.json", "test_metrics.json", "test_predictions.npz", "environment.json", "model.json"]
        write_json(output / "status.json", {"status": "evaluated", "role": "transfer",
                   "attempt": spec["transfer"]["attempt"],
                   "artifacts": {name: file_digest(output / name) for name in names}})
        write_completion(output, dependencies={"dataset": spec["dataset_id"],
                         "source_checkpoint": spec["transfer"]["checkpoint_sha256"],
                         "source_resolved": spec["transfer"]["source_resolved_sha256"]},
                         outputs=[*names, "status.json"])
    return {"run": str(destination), "metrics": metrics}
