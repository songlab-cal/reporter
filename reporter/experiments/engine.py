"""Readable single-device training with resumable steps and validation-only recovery.

The same entry points run the CPU tutorial and GPU jobs on any machine.
No test dataset is constructed until an attempt has passed validation diagnostics.
"""

from __future__ import annotations

import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from reporter.config import use_config
from reporter.data import StudyDataset, get_study_schema
from reporter.experiments.artifacts import file_digest, write_json
from reporter.experiments.configuration import validate_resolved
from reporter.experiments.protocols import (
    configure,
    model_state,
    restore_model,
    save_torch,
    state_digest,
)
from reporter.experiments.schedule import validate_schedule
from reporter.experiments.scoring import collapse_diagnostics, score
from reporter.training.collate import make_collator
from reporter.training.model import SequenceActivityModel


def seed_everything(seed, *, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic


def _rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


# Devices that may run NF4 adaptation. bitsandbytes needs CUDA; a Trainium session adds its own.
QUANTIZED_DEVICES = {"cuda"}


def build(spec):
    from reporter.models import HEAD_REGISTRY, backbone_for_alias

    seed_everything(spec["seed"], deterministic=spec.get("deterministic", True))
    schema = get_study_schema(spec["task"], spec["settings"])
    protocol, training_set = spec["protocol"], spec["training"]
    device = spec["execution"]["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if protocol["quantize"] and device not in QUANTIZED_DEVICES:
        raise ValueError("Quantized adaptation requires CUDA")
    if spec["execution"]["num_workers"] != 0:
        raise ValueError("Exact resume currently requires num_workers=0")
    backbone = backbone_for_alias(spec["backbone"])(
        spec["backbone"],
        quantize=protocol["quantize"],
        random_init=protocol["name"] == "scratch",
        dtype=torch.bfloat16 if spec["execution"]["precision"] == "bfloat16" else torch.float32,
    )
    head = HEAD_REGISTRY[training_set["head"]](
        input_dim=backbone.embedding_dim,
        output_dim=schema.num_outputs,
        kernel_size=schema.oligo_length,
        hidden_dim=training_set["head_hidden_dim"],
    )
    # Hash before adaptation; records the actual pretrained or random initialization.
    initialization = state_digest(backbone.module)
    inventory = configure(backbone, head, protocol)
    model = SequenceActivityModel(
        backbone.module, head, schema.kind, extract_hidden=backbone.hidden_states
    )
    if protocol["quantize"] and device == "cuda":
        # bitsandbytes placed the quantized backbone on the GPU when it loaded
        model.head.to(device)
    else:
        model.to(device)
    left, right = backbone.flank_size(schema.oligo_length)
    context_limit = spec.get("context", {}).get("input_size_limit")
    if context_limit is not None and schema.oligo_length + left + right > context_limit:
        raise ValueError("Backbone input exceeds the resolved context limit")
    if hasattr(backbone, "set_central_span"):
        backbone.set_central_span(left, schema.oligo_length)
    species_conditioning = None
    if getattr(backbone, "requires_species", False):
        from reporter.datasets import load_partition

        sources = load_partition(
            Path(spec["dataset"]),
            spec["task"],
            "training",
            spec["training_set"],
            columns=["src"],
        )
        species_conditioning = backbone.set_species_from_src(
            sorted(sources.src.unique()),
            source_group=spec["settings"]["studies"][spec["task"]].get("ntv3_source_group"),
        )
    collate = make_collator(
        backbone.tokenizer,
        schema,
        pad_to_multiple_of=backbone.pad_to_multiple_of,
        max_length=backbone.nucleotides_to_tokens(schema.oligo_length + left + right),
        tokens_to_nucleotides=backbone.tokens_to_nucleotides,
        crop_offset=backbone.crop_offset,
    )

    def dataset(split):
        return StudyDataset(
            spec["task"], split, left_flank=left, right_flank=right, config=spec["settings"]
        )

    return (
        model,
        schema,
        collate,
        dataset,
        device,
        {
            "initialization_sha256": initialization,
            "trainable_parameters": inventory,
            "trainable_count": sum(inventory.values()),
            "flank": [left, right],
            **({"species_conditioning": species_conditioning} if species_conditioning else {}),
        },
    )


def _autocast(spec, device):
    precision = spec["execution"]["precision"]
    if precision == "float32":
        return nullcontext()
    if precision != "bfloat16":
        raise ValueError("Supported precision: float32, bfloat16")
    return torch.autocast(device_type=device, dtype=torch.bfloat16)


def predict(model, dataset, collate, spec, device, *, inference_only=False):
    model.eval()
    arrays = {}
    # A separate loader generator keeps evaluation from advancing training RNG state.
    loader = DataLoader(
        dataset,
        batch_size=spec["training"]["batch_size"],
        collate_fn=collate,
        generator=torch.Generator().manual_seed(0),
    )
    with torch.no_grad():
        for batch in loader:
            moved = {k: v.to(device) for k, v in batch.items()}
            if inference_only:
                moved = {k: v for k, v in moved.items() if k not in {"input_count", "output_count", "bin_counts", "weights"}}
            with _autocast(spec, device):
                output = model(**moved)
            arrays.setdefault("log_rate", []).append(output["log_rate"].float().cpu().numpy())
            for key in ("input_count", "output_count", "bin_counts", "subset_ids", "allele_ids"):
                if key in batch:
                    arrays.setdefault(key, []).append(batch[key].numpy())
    result = {key: np.concatenate(parts) for key, parts in arrays.items()}
    result["oligo_id"] = np.asarray(dataset._features["oligo_id"], dtype=str)
    result["subtask_names"] = np.asarray(dataset.schema.subtask_names, dtype=str)
    cohort = spec["settings"]["studies"][spec["task"]].get("cell_line_cohort")
    if cohort:
        import pandas as pd

        membership = pd.read_parquet(
            Path(spec["dataset"]) / f"{spec['task']}.parquet",
            columns=["oligo_id", "cluster"],
        ).set_index("oligo_id")
        result["cluster_ids"] = membership.loc[result["oligo_id"], "cluster"].to_numpy(dtype=str)
        result["cell_line_columns"] = np.asarray([dataset.schema.subtasks.index(c) for c in cohort])
        result["cell_line_names"] = np.asarray(cohort, dtype=str)
    return result


def train_attempt(spec, folder, *, lr, resume=False, initial_expected=None):
    folder.mkdir(parents=True, exist_ok=True)
    model, schema, collate, dataset, device, inventory = build(spec)
    if initial_expected is not None and inventory["initialization_sha256"] != initial_expected:
        raise ValueError("Retry initialization differs from primary attempt")
    write_json(folder / "model.json", inventory)
    training_set, validation_set = dataset("training"), dataset("validation")
    inventory["dataset_rows_used"] = {
        "training": len(training_set),
        "validation": len(validation_set),
    }
    write_json(folder / "model.json", inventory)
    recipe = spec["training"]
    accumulation = validate_schedule(recipe)
    effective_batch = recipe["effective_batch_size"]
    interval = recipe["validation_every_examples"]
    sampler = torch.Generator().manual_seed(spec["seed"])
    if recipe["optimizer"] != "adamw" or recipe["scheduler"] != "cosine":
        raise ValueError("Unsupported optimizer or scheduler")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=recipe["weight_decay"],
        betas=(recipe["adam_beta1"], recipe["adam_beta2"]),
        eps=recipe["adam_epsilon"],
    )
    total_steps = recipe["max_examples"] // effective_batch
    warmup = math.ceil(total_steps * recipe["warmup_ratio"])

    def schedule(step):
        if step < warmup:
            return step / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    protocol = spec["protocol"]["name"]
    progress = {
        "examples_seen": 0,
        "interval_offset": 0,
        "validations": 0,
        "step": 0,
        "best": None,
        "bad_validations": 0,
        "indices": None,
        "done": False,
    }
    resume_path = folder / "resume.pt"
    if resume:
        if not resume_path.exists():
            raise FileNotFoundError(f"No resumable state: {resume_path}")
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if (
            saved["run_id"] != spec["run_id"]
            or saved["lr"] != lr
            or saved["initialization"] != inventory["initialization_sha256"]
        ):
            raise ValueError("Incompatible resume configuration or base initialization")
        restore_model(model, saved["model"], protocol)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        progress = saved["progress"]
        _restore_rng(saved["rng"])
        sampler.set_state(saved["sampler_rng"])

    def checkpoint():
        save_torch(
            resume_path,
            {
                "run_id": spec["run_id"],
                "lr": lr,
                "initialization": inventory["initialization_sha256"],
                "protocol": protocol,
                "model": model_state(model, protocol),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": _rng_state(),
                "sampler_rng": sampler.get_state(),
                "progress": progress,
            },
        )

    while not progress["done"]:
        if progress["indices"] is None:
            # A dedicated generator makes the IID row stream independent of model
            # initialization, dropout, and how the effective batch is microbatched.
            progress["indices"] = torch.multinomial(
                training_set.weights, interval, replacement=True, generator=sampler
            ).tolist()
        model.train()
        if protocol == "frozen":
            model.backbone.eval()
        optimizer.zero_grad(set_to_none=True)
        # Persist only at optimizer boundaries: every update consumes exactly 64 draws.
        while progress["interval_offset"] < interval:
            start = progress["interval_offset"]
            stop = start + effective_batch
            for offset in range(start, stop, recipe["batch_size"]):
                indices = progress["indices"][offset : offset + recipe["batch_size"]]
                batch = {
                    k: v.to(device) for k, v in collate([training_set[i] for i in indices]).items()
                }
                with _autocast(spec, device):
                    loss = model(**batch)["loss"] / accumulation
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                recipe["max_grad_norm"],
                error_if_nonfinite=True,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            progress["interval_offset"] = stop
            progress["step"] += 1
            progress["examples_seen"] += effective_batch
            if progress["step"] % recipe.get("save_steps", 500) == 0:
                checkpoint()
        arrays = predict(model, validation_set, collate, spec, device)
        metrics = score(arrays, schema)
        validation_diagnostics = collapse_diagnostics(arrays, schema)
        best = progress["best"]
        improved = best is None or metrics["loss"] < best
        significant = best is None or best - metrics["loss"] > recipe["early_stopping_threshold"]
        progress["bad_validations"] = 0 if significant else progress["bad_validations"] + 1
        if improved:
            progress["best"] = metrics["loss"]
            save_torch(
                folder / "selected.pt",
                {
                    "protocol": protocol,
                    "model": model_state(model, protocol),
                    "run_id": spec["run_id"],
                    "initialization": inventory["initialization_sha256"],
                    "examples_seen": progress["examples_seen"],
                    "step": progress["step"],
                },
            )
        progress["validations"] += 1
        log = {
            "validation_index": progress["validations"],
            "examples_seen": progress["examples_seen"],
            "step": progress["step"],
            "validation": metrics,
            "diagnostics": validation_diagnostics,
        }
        write_json(folder / f"validation-{progress['validations']:06d}.json", log)
        reached_budget = progress["examples_seen"] >= recipe["max_examples"]
        stopped_early = progress["bad_validations"] >= recipe["early_stopping_patience"]
        progress.update(
            interval_offset=0,
            indices=None,
            validation_diagnostics=validation_diagnostics,
            done=reached_budget or stopped_early,
            stop_reason="max_examples"
            if reached_budget
            else "early_stopping"
            if stopped_early
            else None,
        )
        checkpoint()
    # Preserve the final training state's diagnostics before restoring an earlier
    # best checkpoint. Saving them in progress also covers resume after training.
    terminal_validation = {
        "step": progress["step"],
        "examples_seen": progress["examples_seen"],
        **progress["validation_diagnostics"],
    }
    selected = torch.load(folder / "selected.pt", map_location="cpu", weights_only=False)
    restore_model(model, selected["model"], protocol)
    arrays = predict(model, validation_set, collate, spec, device)
    np.savez_compressed(folder / "validation_predictions.npz", **arrays)
    diagnostics = collapse_diagnostics(arrays, schema)
    diagnostics["terminal_validation"] = terminal_validation
    diagnostics["recovery_required"] = diagnostics["collapsed"] or terminal_validation["collapsed"]
    write_json(folder / "validation_metrics.json", score(arrays, schema))
    write_json(folder / "diagnostics.json", diagnostics)
    from reporter.experiments.artifacts import write_completion

    write_completion(
        folder,
        dependencies={"resolved": file_digest(Path(spec["resolved_path"]))}
        if spec.get("resolved_path")
        else {"run_id": spec["run_id"]},
        outputs=[
            "selected.pt",
            "validation_predictions.npz",
            "validation_metrics.json",
            "diagnostics.json",
        ],
    )
    return diagnostics, inventory["initialization_sha256"]


def _train_unlocked(spec, *, resume=False):
    validate_resolved(spec)
    # Record the settings used by build(), rather than process-start defaults.
    seed_everything(spec["seed"], deterministic=spec.get("deterministic", True))
    run = Path(spec["artifact_root"]) / "runs" / spec["experiment"] / spec["run_id"]
    run.mkdir(parents=True, exist_ok=resume)
    if (
        resume
        and (run / "status.json").exists()
        and json.loads((run / "status.json").read_text())["status"] == "evaluated"
    ):
        raise ValueError("An evaluated run is immutable; resolve a new experiment")
    import importlib.metadata
    import platform

    versions = {}
    for package in (
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "numpy",
        "pandas",
        "pyarrow",
        "pysam",
        "safetensors",
        "evo2",
        "vtx",
        "flash-attn",
        "transformer-engine",
        "transformer-engine-torch",
        "mamba-ssm",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    environment = {
        "python": platform.python_version(),
        "packages": versions,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if (
        resume
        and (run / "environment.json").exists()
        and json.loads((run / "environment.json").read_text()) != environment
    ):
        raise ValueError("Resume environment differs from the original attempt")
    write_json(run / "environment.json", environment)
    write_json(run / "resolved.json", spec)
    try:
        with use_config(spec["settings"]):
            first = run / "attempt-0"
            diagnostics, initialization = train_attempt(
                spec,
                first,
                lr=spec["training"]["lr"],
                resume=resume and (first / "resume.pt").exists(),
            )
            chosen = "attempt-0"
            if diagnostics["recovery_required"] and spec["training"]["lr"] > spec["recovery"]["lr"]:
                chosen = "attempt-1"
                retry = run / chosen
                diagnostics, _ = train_attempt(
                    spec,
                    retry,
                    lr=spec["recovery"]["lr"],
                    initial_expected=initialization,
                    resume=resume and (retry / "resume.pt").exists(),
                )
            if diagnostics["recovery_required"]:
                write_json(
                    run / "status.json",
                    {"status": "failed", "reason": "validation_collapse", "attempt": chosen},
                )
                return run
            write_json(run / "status.json", {"status": "selected", "attempt": chosen})
        return run
    except Exception as exc:
        write_json(
            run / "status.json",
            {"status": "failed", "reason": type(exc).__name__, "message": str(exc)},
        )
        raise


def _evaluate_unlocked(run):
    run = Path(run)
    spec = json.loads((run / "resolved.json").read_text())
    validate_resolved(spec)
    status = json.loads((run / "status.json").read_text())
    if status["status"] != "selected":
        raise ValueError("Only a validation-selected run may be evaluated")
    if (run / "test_metrics.json").exists():
        raise FileExistsError("Test results already exist")
    with use_config(spec["settings"]):
        model, schema, collate, dataset, device, inventory = build(spec)
        selected = torch.load(
            run / status["attempt"] / "selected.pt", map_location="cpu", weights_only=False
        )
        if (
            selected["run_id"] != spec["run_id"]
            or selected["initialization"] != inventory["initialization_sha256"]
        ):
            raise ValueError("Selected checkpoint provenance does not match run")
        restore_model(model, selected["model"], spec["protocol"]["name"])
        arrays = predict(model, dataset("test"), collate, spec, device)
        np.savez_compressed(run / "test_predictions.npz", **arrays)
        metrics = score(arrays, schema)
        write_json(run / "test_metrics.json", metrics)
        names = [
            "resolved.json",
            "environment.json",
            "test_metrics.json",
            "test_predictions.npz",
            f"{status['attempt']}/selected.pt",
            f"{status['attempt']}/diagnostics.json",
        ]
        hashes = {name: file_digest(run / name) for name in names}
        write_json(run / "status.json", {**status, "status": "evaluated", "artifacts": hashes})
        from reporter.experiments.artifacts import write_completion

        write_completion(
            run,
            dependencies={
                "dataset": spec["dataset_id"],
                "code": spec["code_id"],
                "resolved": file_digest(run / "resolved.json"),
            },
            outputs=[*names, "status.json"],
        )
    return metrics


def train(spec, *, resume=False):
    """Prevent concurrent writers; the OS releases locks if a worker is killed."""
    from reporter.experiments.artifacts import exclusive_lock

    run = Path(spec["artifact_root"]) / "runs" / spec["experiment"] / spec["run_id"]
    with exclusive_lock(run.parent / ("." + spec["run_id"] + ".lock")):
        return _train_unlocked(spec, resume=resume)


def evaluate(run):
    from reporter.experiments.artifacts import exclusive_lock

    run = Path(run)
    with exclusive_lock(run.parent / ("." + run.name + ".lock")):
        return _evaluate_unlocked(run)
