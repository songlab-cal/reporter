"""
Train, evaluate and score one task/model pair with a single call

This is what `reporter run` executes. Re-running the same command reuses a finished
result, resumes an unfinished run, and scores any paired transfer task it has not
scored yet. Each finished pair writes `<output>/summaries/<task>/<model>/<name>.json`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from reporter.experiments.artifacts import digest, write_json
from reporter.experiments.configuration import read_yaml, resolve, run_identity, with_seed
from reporter.experiments.schedule import validate_schedule
from reporter.experiments.task_roles import TRANSFER_SOURCES
from reporter.hardware import (
    candidate_batch_sizes,
    fit_batch_size,
    select_device,
    select_precision,
    with_batch_size,
)

SHARED_MLM_BASELINE = "species_specific_mlm_baseline"
SMOKE_SCHEDULE = {"max_examples": 128, "validation_every_examples": 64}
METRIC_KEYS = ("r_Global", "r_Variant", "r_MeanWindow", "r_CellLine", "nll_per_read")


def with_smoke_schedule(spec: dict) -> dict:
    """ Shrink training to two optimizer updates to check a model end to end """

    smoke = copy.deepcopy(spec)
    smoke["training"].update(SMOKE_SCHEDULE)
    validate_schedule(smoke["training"])
    smoke["run_id"] = digest(run_identity(smoke))[:20]
    return smoke


def summary_path(output: Path, task: str, model: str, seed: int, *, smoke: bool, precision: str,
        paper_precision: str) -> Path:
    """ Predictable location of a pair's summary, derived only from the command's options """

    name = f"seed-{seed}"

    if precision != paper_precision:
        name += f"-{precision}"

    if smoke:
        name += "-smoke"

    return Path(output) / "summaries" / task / model / f"{name}.json"


def configured_model(configs: Path, task: str, model: str) -> str:
    """
    Map a model ID to the alias the task config lists

    Tasks list the six species-specific MLM baselines under one alias,
    `species_specific_mlm_baseline`, which resolves to the task's own species.
    Either that alias or the specific `mlm_baseline_*` ID selects it.
    """

    path = Path(configs) / "tasks" / f"{task}.yaml"

    if not path.is_file():
        raise ValueError(f"Unknown task {task!r}; see `reporter list tasks`")

    task_spec = read_yaml(path)
    shared = SHARED_MLM_BASELINE

    if model != shared and model.startswith("mlm_baseline_") and shared in task_spec["compatible_backbones"]:
        if task_spec.get("species_specific_mlm_backbone") != model:
            raise ValueError(f"{model} is not the species-specific MLM baseline for {task}; "
                f"use {task_spec.get('species_specific_mlm_backbone')}")

        return shared

    return model


def run_pair(task: str, model: str, *, configs: Path = Path("configs"), data_root: Path = Path("data"),
        output: Path = Path("outputs"), seed: int | None = None, device: str = "auto", precision: str = "paper",
        batch_size: str | int = "auto", smoke: bool = False, dry_run: bool = False) -> dict:
    """ Resolve, train, evaluate and transfer-score one pair; return its summary """

    arguments = {"configs": configs, "data_root": data_root, "output": output, "seed": seed, "device": device,
        "precision": precision, "batch_size": batch_size, "smoke": smoke, "dry_run": dry_run}

    if device != "neuron" or dry_run:
        return _run_pair(task, model, **arguments)

    from reporter.trainium import session

    alias = configured_model(Path(configs).resolve(), task, model)

    if alias == SHARED_MLM_BASELINE:
        # The adapter is chosen by the species-specific model the shared alias stands for
        alias = read_yaml(Path(configs).resolve() / "tasks" / f"{task}.yaml")["species_specific_mlm_backbone"]

    with session(alias):
        return _run_pair(task, model, **arguments)


def _run_pair(task: str, model: str, *, configs: Path, data_root: Path, output: Path, seed: int | None, device: str,
        precision: str, batch_size: str | int, smoke: bool, dry_run: bool) -> dict:

    from reporter.experiments.engine import evaluate, train
    from reporter.experiments.transfer import evaluate_transfer, resolve_transfer

    configs, data_root, output = (Path(path).resolve() for path in (configs, data_root, output))

    if task in TRANSFER_SOURCES:
        raise ValueError(f"{task} is test-only. Run its source task {TRANSFER_SOURCES[task]}, "
            f"which scores {task} automatically.")

    experiment = read_yaml(configs / "experiment.yaml")["name"]
    alias = configured_model(configs, task, model)
    spec = resolve(configs, experiment, task, alias, data_root=data_root, artifact_root=output)

    if alias == SHARED_MLM_BASELINE:
        model = spec["settings"]["studies"][task]["species_specific_mlm_backbone"]

    paper_precision = spec["execution"]["precision"]
    device_name = select_device(device)
    chosen_precision = select_precision(precision, paper_precision, device_name)

    if spec["protocol"]["quantize"] and device_name not in ("cuda", "neuron"):
        raise RuntimeError(f"{model} uses 4-bit (NF4) LoRA, which needs a CUDA GPU or a Trainium adapter")

    spec["execution"] = {"device": device_name, "num_workers": 0, "precision": chosen_precision,
        "paper_precision": paper_precision}
    spec["run_id"] = digest(run_identity(spec))[:20]

    if seed is not None and seed != spec["seed"]:
        spec = with_seed(spec, seed)

    if smoke:
        spec = with_smoke_schedule(spec)

    if batch_size != "auto" and int(batch_size) != spec["training"]["batch_size"]:
        spec = with_batch_size(spec, int(batch_size))

    destination = summary_path(output, task, model, spec["seed"], smoke=smoke, precision=chosen_precision,
        paper_precision=paper_precision)

    if dry_run:
        batch_note = batch_size if batch_size != "auto" else (f"auto: starts at {spec['training']['batch_size']} "
            "and halves until a training step fits the GPU; a smaller size changes the run ID")
        return {"dry_run": True, "summary_path": str(destination), "batch_size": batch_note, "resolved": spec}

    if destination.exists():
        return json.loads(destination.read_text())

    if batch_size == "auto":
        spec = _reuse_or_fit_batch_size(spec, output, device_name)

    run_dir = _run_dir(output, spec)
    status = _read_status(run_dir)

    if status is None or status["status"] not in {"selected", "evaluated"}:
        if status is not None and status.get("reason") == "validation_collapse":
            raise RuntimeError(f"Training collapsed to constant validation predictions; see {run_dir}")

        try:
            train(spec, resume=run_dir.exists())
        except ValueError as error:
            if "Resume environment differs" not in str(error):
                raise

            raise RuntimeError(f"{run_dir} was started with different packages or GPUs and can only resume "
                "there. Delete it to start this run over here.") from error

        status = _read_status(run_dir)

    if status["status"] == "failed":
        raise RuntimeError(f"Training failed ({status.get('reason')}); see {run_dir}")

    if status["status"] == "selected":
        for name in ("test_metrics.json", "test_predictions.npz"):
            (run_dir / name).unlink(missing_ok=True)  # left behind by an interrupted evaluation

        evaluate(run_dir)

    transfer_dict = {}

    for target in sorted(spec["settings"]["studies"]):
        if target == task:
            continue

        target_spec = resolve_transfer(run_dir, target, None, output)
        target_dir = Path(target_spec["artifact_root"]) / "runs" / target_spec["experiment"] / target_spec["run_id"]

        if not (target_dir / "test_metrics.json").exists():
            evaluate_transfer(run_dir, target, None, output)

        transfer_dict[target] = {"run_dir": str(target_dir),
            "test_metrics": json.loads((target_dir / "test_metrics.json").read_text())}

    summary = {
        "task": task,
        "model": model,
        "seed": spec["seed"],
        "smoke": smoke,
        "run_id": spec["run_id"],
        "run_dir": str(run_dir),
        "device": device_name,
        "precision": chosen_precision,
        "precision_matches_paper": chosen_precision == paper_precision,
        "batch_size": spec["training"]["batch_size"],
        "grad_accum": spec["training"]["grad_accum"],
        "test_metrics": json.loads((run_dir / "test_metrics.json").read_text()),
        "transfers": transfer_dict,
    }
    write_json(destination, summary)
    return summary


def collect_results(output: Path = Path("outputs")) -> list[dict]:
    """ One row per finished task/model/seed, including scored transfer tasks """

    row_list = []

    for path in sorted((Path(output) / "summaries").rglob("*.json")):
        summary = json.loads(path.read_text())
        shared = {key: summary[key] for key in ("model", "seed", "smoke", "precision_matches_paper")}
        scored = [(summary["task"], summary["test_metrics"])]
        scored += [(target, entry["test_metrics"]) for target, entry in summary["transfers"].items()]

        for task, metrics in scored:
            row_list.append({"task": task, **shared, **{key: metrics.get(key) for key in METRIC_KEYS}})

    return row_list


def _reuse_or_fit_batch_size(spec: dict, output: Path, device_name: str) -> dict:
    """ Reuse the micro-batch of an earlier attempt at this run, so it resumes; else fit one to the GPU """

    training = spec["training"]

    for size in candidate_batch_sizes(training["batch_size"], training["effective_batch_size"]):
        candidate = with_batch_size(spec, size)

        if _run_dir(output, candidate).exists():
            return candidate

    if device_name != "cuda":
        return spec

    return with_batch_size(spec, fit_batch_size(spec))


def _run_dir(output: Path, spec: dict) -> Path:
    return Path(output) / "runs" / spec["experiment"] / spec["run_id"]


def _read_status(run_dir: Path) -> dict | None:
    path = run_dir / "status.json"
    return json.loads(path.read_text()) if path.exists() else None
