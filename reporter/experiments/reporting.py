"""Strict completeness checks and immutable, versioned manuscript handoffs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from reporter.experiments.artifacts import (
    file_digest,
    publish_directory,
    verify_completion,
    write_completion,
    write_json,
)
from reporter.experiments.configuration import replicate_group_id
from reporter.experiments.task_roles import TRANSFER_SOURCES, require_current_transfer_protocol
from reporter.metrics import METRIC_VERSION


def _run_root(spec):
    return Path(spec["artifact_root"]) / "runs" / spec["experiment"] / spec["run_id"]


def _coverage_entry(spec):
    return {
        "run_id": spec.get("run_id"),
        "task": spec["task"],
        "study": spec["study"],
        "backbone": spec["backbone"],
        "seed": spec["seed"],
        "dataset_id": spec["dataset_id"],
        "status": "missing",
        "role": spec.get("role", "training"),
        "source_task": spec.get("transfer", {}).get("source_task", spec["task"]),
        "source_run_id": spec.get("transfer", {}).get("source_run_id"),
    }


def _retired_protocol(spec, manifests):
    task = spec["task"]
    if task in TRANSFER_SOURCES:
        if spec.get("role") != "transfer":
            return "Direct training of this transfer task is retired"
        if spec.get("transfer", {}).get("source_task") != TRANSFER_SOURCES[task]:
            return "Transfer checkpoint comes from the wrong source task"
    if task in TRANSFER_SOURCES or task in TRANSFER_SOURCES.values():
        dataset = spec["dataset"]
        if dataset not in manifests:
            manifests[dataset] = json.loads((Path(dataset) / "metadata.json").read_text())
        try:
            require_current_transfer_protocol(task, manifests[dataset])
        except ValueError as exc:
            return str(exc)
    return None


def _expected_evaluations(specs):
    """Expand frozen source recipes into their paired expected evaluations.

    Pending sources have no selected checkpoint and therefore no transfer run
    ID. Keep their planned recipes separate for coverage and seed accounting.
    """
    from reporter.experiments.transfer import selected_transfer_recipe, transfer_recipe

    runs, pending, manifests = list(specs), [], {}
    ids = set()
    explicit = {}
    for spec in specs:
        if spec["run_id"] in ids:
            raise ValueError(f"Duplicate run in expected roster: {spec['run_id']}")
        ids.add(spec["run_id"])
        if spec.get("role") == "transfer":
            pair = (spec["transfer"]["source_run_id"], spec["task"])
            if pair in explicit:
                raise ValueError(f"Multiple transfer evaluations for source/target: {pair}")
            explicit[pair] = spec
    for source in specs:
        if source.get("role") == "transfer" or _retired_protocol(source, manifests):
            continue
        studies = source.get("settings", {}).get("studies", {})
        for target, source_task in TRANSFER_SOURCES.items():
            if source_task != source["task"] or target not in studies:
                continue
            supplied = explicit.get((source["run_id"], target))
            artifact_root = supplied["artifact_root"] if supplied else source["artifact_root"]
            root = _run_root(source)
            status_path = root / "status.json"
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            if status.get("status") in {"selected", "evaluated"}:
                spec = selected_transfer_recipe(source, root, target, studies[target], artifact_root)
                if supplied is not None:
                    if supplied != spec:
                        raise ValueError("Transfer configuration differs from frozen source/checkpoint")
                else:
                    runs.append(spec)
            else:
                if supplied is not None:
                    raise ValueError("Transfer evaluation has no source-selected checkpoint")
                spec = transfer_recipe(source, target, studies[target], artifact_root)
                spec["transfer"]["source_run_id"] = source["run_id"]
                pending.append(spec)
    return runs, pending


def _aggregate_runs(specs, pending):
    rows, coverage, manifests = [], [], {}
    for spec in specs:
        run_id, root = spec["run_id"], _run_root(spec)
        entry = _coverage_entry(spec)
        if (root / "status.json").exists():
            entry.update(json.loads((root / "status.json").read_text()))
        reason = _retired_protocol(spec, manifests)
        if reason:
            entry.update(status="superseded_protocol", reason=reason)
        coverage.append(entry)
        if entry["status"] != "evaluated":
            continue
        verify_completion(root)
        if not entry.get("artifacts"):
            raise ValueError(f"Evaluated run lacks artifact checksums: {run_id}")
        for name, expected in entry["artifacts"].items():
            if file_digest(root / name) != expected:
                raise ValueError(f"Changed result artifact: {run_id}/{name}")
        resolved = json.loads((root / "resolved.json").read_text())
        if resolved != spec:
            raise ValueError(f"Run configuration differs from expected roster: {run_id}")
        metrics = json.loads((root / "test_metrics.json").read_text())
        if metrics["metric_version"] != METRIC_VERSION:
            raise ValueError(f"Incompatible metric version: {run_id}")
        row = {
            key: spec[key]
            for key in ("run_id", "task", "study", "backbone", "seed", "training_set", "dataset_id")
        }
        row.update(protocol=spec["protocol"]["name"], selected_attempt=entry["attempt"])
        row.update(role=entry["role"], source_task=entry["source_task"])
        row["replicate_group_id"] = replicate_group_id(spec)
        row.update(
            {
                key: value
                for key, value in metrics.items()
                if key not in {"subtasks", "cell_line_cohort"}
            }
        )
        rows.append(row)
    for spec in pending:
        coverage.append({**_coverage_entry(spec), "status": "awaiting_source"})
    return rows, coverage


def aggregate(specs):
    return _aggregate_runs(*_expected_evaluations(specs))


def summarize_seeds(metrics, specs):
    """Describe variability across training seeds; never pool incompatible runs."""
    keys = [
        "replicate_group_id",
        "task",
        "study",
        "backbone",
        "protocol",
        "training_set",
        "dataset_id",
        "split",
        "subtask",
        "metric",
    ]
    columns = [
        *keys,
        "expected_seeds",
        "valid_seeds",
        "seeds",
        "mean",
        "std",
        "min",
        "max",
        "complete",
    ]
    if metrics.empty:
        return pd.DataFrame(columns=columns)
    expected = {}
    for spec in specs:
        expected.setdefault(replicate_group_id(spec), set()).add(spec["seed"])
    if metrics.duplicated([*keys, "seed"]).any():
        raise ValueError("Duplicate metric for one training seed")
    records = []
    for group, rows in metrics.groupby(keys, sort=True, dropna=False):
        record = dict(zip(keys, group, strict=True))
        valid = rows.loc[np.isfinite(rows.value.astype(float))]
        values = valid.value.astype(float)
        seeds = sorted(int(seed) for seed in valid.seed)
        planned = expected[record["replicate_group_id"]]
        record.update(
            expected_seeds=len(planned),
            valid_seeds=len(seeds),
            seeds=json.dumps(seeds),
            mean=float(values.mean()),
            std=float(values.std(ddof=1)),
            min=float(values.min()),
            max=float(values.max()),
            complete=set(seeds) == planned,
        )
        records.append(record)
    return pd.DataFrame(records, columns=columns)


def export(specs, destination, *, allow_incomplete=False):
    if not specs:
        raise ValueError("Expected roster must not be empty")
    specs, pending = _expected_evaluations(specs)
    rows, coverage = _aggregate_runs(specs, pending)
    output_keys = [(s["task"], s["backbone"], s["seed"]) for s in [*specs, *pending]]
    if len(set(output_keys)) != len(output_keys):
        raise ValueError("Export separately when task/model/seed output paths would overlap")
    if not allow_incomplete and any(row["status"] != "evaluated" for row in coverage):
        raise ValueError(
            "Incomplete experiment: inspect coverage before exporting; "
            "--allow-incomplete marks a draft"
        )
    with publish_directory(destination) as target:
        coverage_frame = pd.DataFrame(coverage).copy()
        for column in coverage_frame:
            if coverage_frame[column].map(lambda value: isinstance(value, dict | list)).any():
                coverage_frame[column] = coverage_frame[column].map(
                    lambda value: (
                        json.dumps(value, sort_keys=True)
                        if isinstance(value, dict | list)
                        else value
                    )
                )
        coverage_frame.to_parquet(target / "coverage.parquet", index=False, compression="zstd")
        metric_rows = []
        evaluated = {row["run_id"] for row in rows}
        for spec in specs:
            if spec["run_id"] not in evaluated:
                continue
            root = _run_root(spec)
            status = json.loads((root / "status.json").read_text())
            attempt = root / status["attempt"]
            for split, metrics_path, outputs_path in (
                (
                    "validation",
                    attempt / "validation_metrics.json",
                    attempt / "validation_predictions.npz",
                ),
                ("test", root / "test_metrics.json", root / "test_predictions.npz"),
            ):
                if spec.get("role") == "transfer" and split == "validation":
                    continue
                metrics = json.loads(metrics_path.read_text())
                common = {
                    "task": spec["task"],
                    "study": spec["study"],
                    "backbone": spec["backbone"],
                    "protocol": spec["protocol"]["name"],
                    "seed": spec["seed"],
                    "split": split,
                    "training_set": spec["training_set"],
                    "run_id": spec["run_id"],
                    "dataset_id": spec["dataset_id"],
                    "code_id": spec["code_id"],
                    "replicate_group_id": replicate_group_id(spec),
                    "role": spec.get("role", "training"),
                    "source_task": spec.get("transfer", {}).get("source_task", spec["task"]),
                }
                for metric, value in metrics.items():
                    if metric not in {
                        "subtasks",
                        "cell_line_cohort",
                        "metric_version",
                    } and isinstance(value, int | float):
                        metric_rows.append(
                            {**common, "subtask": "mean", "metric": metric, "value": value}
                        )
                for subtask, values in metrics.get("subtasks", {}).items():
                    for metric, value in values.items():
                        if value is not None:
                            metric_rows.append(
                                {**common, "subtask": subtask, "metric": metric, "value": value}
                            )
                with np.load(outputs_path) as arrays:
                    logits = arrays["log_rate"]
                    schema = spec["settings"]["studies"][spec["task"]]["schema"]
                    names = schema.get("bins") if schema["kind"] == "binned" else schema["subtasks"]
                    if len(names) != logits.shape[1]:
                        raise ValueError(f"{spec['run_id']}: output names do not match logits")
                    output_frame = pd.DataFrame(logits, columns=names)
                    output_frame.insert(0, "oligo_id", arrays["oligo_id"].astype(str))
                output_dir = (
                    target / "outputs" / spec["task"] / spec["backbone"] / str(spec["seed"])
                )
                output_dir.mkdir(parents=True, exist_ok=True)
                output_frame.to_parquet(
                    output_dir / f"{split}.parquet", index=False, compression="zstd"
                )
            receipt = target / "provenance" / f"{spec['run_id']}.json"
            write_json(
                receipt,
                {
                    "resolved": spec,
                    "environment": json.loads((root / "environment.json").read_text()),
                    "status": status,
                    "model": json.loads(((root if spec.get("role") == "transfer" else attempt) / "model.json").read_text()),
                    "diagnostics": ({"selection": "source_validation_only", **spec["transfer"]}
                                    if spec.get("role") == "transfer" else json.loads((attempt / "diagnostics.json").read_text())),
                },
            )
        metrics_frame = pd.DataFrame(metric_rows)
        metrics_frame.to_parquet(target / "metrics.parquet", index=False, compression="zstd")
        summarize_seeds(metrics_frame, [*specs, *pending]).to_parquet(
            target / "seed_summary.parquet", index=False, compression="zstd"
        )
        manifest = {
            "schema_version": 1,
            "metric_version": METRIC_VERSION,
            "complete": all(row["status"] == "evaluated" for row in coverage),
            "experiment": specs[0]["experiment"],
            "created_from_runs": len(rows),
            "files": {
                str(p.relative_to(target)): file_digest(p)
                for p in sorted(target.rglob("*"))
                if p.is_file()
            },
        }
        write_json(target / "metadata.json", manifest)
        write_completion(
            target,
            dependencies={
                "dataset:" + dataset_id: file_digest(Path(dataset) / "metadata.json")
                for dataset_id, dataset in {s["dataset_id"]: s["dataset"] for s in specs}.items()
            },
            outputs=[
                str(path.relative_to(target))
                for path in sorted(target.rglob("*"))
                if path.is_file()
            ],
        )
    return manifest
