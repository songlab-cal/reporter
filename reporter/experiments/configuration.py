"""Compose study, backbone, adaptation, scientific recipe and execution settings"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

from reporter.experiments.artifacts import digest, file_digest
from reporter.experiments.schedule import SHARED_SCHEDULE_KEYS, validate_schedule


def read_yaml(path):
    with Path(path).open() as stream:
        return yaml.safe_load(stream)


def read_experiment(configs, name):
    spec = read_yaml(Path(configs) / "experiment.yaml")
    if spec["name"] != name:
        raise ValueError(f"Experiment {name!r} does not match experiment.yaml name {spec['name']!r}")
    return spec


def read_dataset(configs, name="main"):
    spec = read_yaml(Path(configs) / "dataset.yaml")
    if spec.get("name", "main") != name:
        raise ValueError(f"Dataset {name!r} does not match dataset.yaml")
    return spec


def validate_catalog(configs: Path) -> None:
    """Validate canonical snake-case IDs and every task-to-study/model reference."""
    import re

    pattern = re.compile(r"^[a-z][a-z0-9_]*$")
    configs = Path(configs)
    studies = read_yaml(configs / "sources.yaml")["studies"]
    for study in studies:
        if not pattern.fullmatch(study):
            raise ValueError(f"Non-canonical study ID: {study}")
    for kind in ("tasks", "backbones"):
        for path in (configs / kind).glob("*.yaml"):
            if not pattern.fullmatch(path.stem):
                raise ValueError(f"Non-canonical {kind} ID: {path.stem}")
    for path in (configs / "tasks").glob("*.yaml"):
        task = read_yaml(path)
        if task["study_id"] not in studies:
            raise ValueError(f"{path.stem}: unknown study {task['study_id']}")
        for backbone in task["compatible_backbones"]:
            configured = (
                task.get("species_specific_mlm_backbone")
                if backbone == "species_specific_mlm_baseline"
                else backbone
            )
            if not configured or not (configs / "backbones" / f"{configured}.yaml").is_file():
                raise ValueError(f"{path.stem}: unknown backbone {backbone}")


def apply_context_policy(backbone_spec, policy, backbone):
    """Limit total sequence length in bp, preserving the configured window in metadata."""
    configured = backbone_spec.get("context_size")
    cap = policy.get("max_context_size")
    exception = policy.get("exceptions", {}).get(backbone)
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("max_context_size must be a positive integer")
    limit = cap
    if exception is not None:
        limit = exception["context_size"]
        if (
            cap is None
            or type(limit) is not int
            or limit <= cap
            or not exception.get("reason")
            or configured != limit
        ):
            raise ValueError("Context exceptions must document an existing window above the cap")
    if configured is not None and limit is not None:
        effective = min(configured, limit)
        multiple = backbone_spec.get("context_size_multiple", 1)
        if type(multiple) is not int or multiple < 1:
            raise ValueError("context_size_multiple must be a positive integer")
        # Carbon represents sequence in non-overlapping 6-mers. Never round a
        # capped window up merely to fill a final k-mer: doing so would violate
        # the stated nucleotide cap.
        effective -= effective % multiple
        if effective < 1:
            raise ValueError("Context cap is smaller than the backbone input unit")
        backbone_spec["context_size"] = effective
    return {
        "max_context_size": cap,
        "configured_context_size": configured,
        "effective_context_size": backbone_spec.get("context_size"),
        "input_size_limit": limit,
        "exception": exception,
    }


def run_identity(spec):
    """Scientific identity only; cluster paths and scheduler resources are relocatable."""
    identity = {
        key: spec[key]
        for key in (
            "schema_version",
            "task",
            "study",
            "backbone",
            "seed",
            "training_set",
            "dataset_id",
            "code_id",
            "context",
            "protocol",
            "training",
            "recovery",
            "full_evaluation",
        )
    }
    if spec.get("role") == "transfer":
        identity["transfer"] = {key: value for key, value in spec["transfer"].items() if key != "source_run"}
    settings = copy.deepcopy(spec["settings"])
    settings.pop("paths", None)
    for backbone in settings.get("backbones", {}).values():
        if "checkpoint_path" in backbone:
            backbone["checkpoint_path"] = Path(backbone["checkpoint_path"]).name
    identity["settings"] = settings
    # Older sealed rosters predate this option and always used strict kernels.
    # Preserve their identity; new rosters explicitly record either policy.
    if "deterministic" in spec:
        identity["deterministic"] = spec["deterministic"]

    execution = spec.get("execution") or {}

    # A precision other than the paper's is a different run; paper-precision IDs are unchanged.
    if execution.get("paper_precision") not in (None, execution.get("precision")):
        identity["precision"] = execution["precision"]

    return identity


def source_code_id() -> str:
    """Hash the installed benchmark source once for a resolved roster."""
    source_root = Path(__file__).resolve().parents[1]
    return digest(
        {
            str(path.relative_to(source_root)): file_digest(path)
            for path in sorted(source_root.rglob("*.py"))
        }
    )


def replicate_group_id(spec):
    """Identify runs whose scientific settings differ only in training seed."""
    identity = run_identity(spec)
    identity.pop("seed")
    if spec.get("role") == "transfer":
        for key in ("source_run_id", "source_resolved_sha256", "checkpoint_sha256", "attempt"):
            identity["transfer"].pop(key, None)
    return digest(identity)[:20]


def resolve(
    configs: Path,
    experiment: str,
    task: str,
    backbone: str,
    *,
    data_root: Path,
    artifact_root: Path,
    execution: dict | None = None,
    protocol=None,
    _verified_dataset_id=None,
    _code_id=None,
):
    configs, data_root, artifact_root = (
        Path(path).resolve() for path in (configs, data_root, artifact_root)
    )
    validate_catalog(configs)
    experiment_spec = read_experiment(configs, experiment)
    deterministic = experiment_spec.get("deterministic", False)
    if type(deterministic) is not bool:
        raise ValueError("deterministic must be a boolean")
    full_evaluation = experiment_spec.get("full_evaluation", False)
    if type(full_evaluation) is not bool:
        raise ValueError("full_evaluation must be a boolean")
    if task not in experiment_spec["tasks"]:
        raise ValueError(f"{task} is not in experiment {experiment}")
    task_spec = read_yaml(configs / "tasks" / f"{task}.yaml")
    from reporter.experiments.task_roles import require_training_task

    require_training_task(task, task_spec)
    from reporter.experiments.task_roles import require_training_dataset

    current_manifest = json.loads((data_root / "splits" / "metadata.json").read_text())
    require_training_dataset(task, current_manifest)
    configured_backbone = backbone
    if backbone == "species_specific_mlm_baseline":
        configured_backbone = task_spec["species_specific_mlm_backbone"]
    backbone_spec = read_yaml(configs / "backbones" / f"{configured_backbone}.yaml")
    if backbone_spec.get("huggingface_id", "").count("/") == 1:
        revision = str(backbone_spec.get("revision", ""))
        if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
            raise ValueError(f"{backbone}: Hugging Face models require a pinned commit revision")
    if backbone not in task_spec["compatible_backbones"]:
        raise ValueError(f"{backbone} is not eligible for {task}")
    name = protocol or (
        "scratch"
        if backbone in experiment_spec["scratch_backbones"]
        else experiment_spec["protocol"]
    )
    if name not in backbone_spec["supported_protocols"]:
        raise ValueError(f"{backbone} does not support {name}")
    adaptation = read_yaml(configs / "protocols.yaml")[name]
    if name == "lora":
        adaptation["quantize"] = backbone_spec.get("quantization", "none") == "nf4"
    if adaptation.get("quantize") and name != "lora":
        raise ValueError("Quantization requires the LoRA protocol")
    adaptation["target_modules"] = backbone_spec.get("lora_target_modules")
    adaptation.setdefault("lora_alpha", adaptation["lora_rank"])
    adaptation.setdefault("lora_dropout", 0.0)
    train = read_yaml(configs / "training.yaml")
    overrides = backbone_spec.get("training_overrides", {})
    if SHARED_SCHEDULE_KEYS & overrides.keys():
        raise ValueError("Backbones cannot override the shared example-count schedule")
    train.update(overrides)
    train.pop("full_finetune", None)
    patience_by_holdout = train.pop("early_stopping_patience_by_holdout_size", {})
    if not isinstance(patience_by_holdout, dict) or any(
        type(size) is not int or size < 1 or type(patience) is not int or patience < 1
        for size, patience in patience_by_holdout.items()
    ):
        raise ValueError("early_stopping_patience_by_holdout_size requires positive integer sizes and patience")
    if patience_by_holdout:
        # Use the immutable dataset actually being resolved, including rounded holdouts.
        manifest = json.loads((data_root / "splits" / "metadata.json").read_text())
        holdout_size = manifest["task_holdout_sizes"][task]
        train["early_stopping_patience"] = patience_by_holdout.get(
            holdout_size, train["early_stopping_patience"]
        )
    train["grad_accum"] = validate_schedule(train)
    if train["lr"] <= 0:
        raise ValueError("Invalid training recipe")
    if experiment_spec.get("training_set", "full") != "full":
        raise ValueError("Training uses all remaining rows; training_set must be full")
    if experiment_spec["recovery"] != {"max_retries": 1, "lr": 1e-5}:
        raise ValueError("Recovery policy must be one fresh retry at 1e-5")
    for key in ("checkpoint_path",):
        if key in backbone_spec:
            relative = Path(backbone_spec[key])
            if relative.is_absolute():
                raise ValueError("Backbone asset paths must be relative to data root")
            if relative.parts[0] == "data":
                relative = Path(*relative.parts[1:])
            backbone_spec[key] = str(data_root / "assets" / relative)
    context = apply_context_policy(backbone_spec, experiment_spec.get("context", {}), backbone)
    dataset = data_root / "splits"
    from reporter.datasets.prepare import verify

    dataset_id = _verified_dataset_id or verify(dataset)
    code_id = _code_id or source_code_id()
    spec = {
        "schema_version": 2,
        "experiment": experiment,
        "task": task,
        "study": task_spec["study_id"],
        "backbone": backbone,
        "seed": experiment_spec["seed"],
        "deterministic": deterministic,
        "full_evaluation": full_evaluation,
        "training_set": experiment_spec.get("training_set", "full"),
        "dataset_id": dataset_id,
        "dataset": str(dataset),
        "artifact_root": str(artifact_root),
        "code_id": code_id,
        "context": context,
        "protocol": adaptation,
        "training": train,
        "recovery": experiment_spec["recovery"],
        "execution": execution if execution is not None else default_execution(configured_backbone, backbone_spec),
        "settings": {
            "studies": {task: task_spec},
            "backbones": {backbone: backbone_spec},
            "paths": {
                "dataset_bundle": str(dataset),
                "reference_dir": str(data_root / "raw" / "genomes"),
            },
            "training_set": experiment_spec.get("training_set", "full"),
        },
    }
    # Freeze paired inference settings with the source recipe. Submission and
    # later scoring must not depend on a mutable config directory.
    from reporter.experiments.task_roles import TRANSFER_SOURCES

    for target, source_task in TRANSFER_SOURCES.items():
        if source_task == task:
            target_spec = read_yaml(configs / "tasks" / f"{target}.yaml")
            if target_spec.get("role") != "transfer" or target_spec.get("transfer_source") != task:
                raise ValueError(f"{target}: invalid paired transfer configuration")
            if backbone in target_spec["compatible_backbones"]:
                spec["settings"]["studies"][target] = target_spec
    spec["run_id"] = digest(run_identity(spec))[:20]
    return spec


def default_execution(backbone: str, backbone_spec: dict) -> dict:
    """ Run on any visible GPU at the precision the paper used for this backbone """

    precision = backbone_spec.get("precision")

    if precision not in {"float32", "bfloat16"}:
        raise ValueError(f"{backbone}: backbone config must set precision to float32 or bfloat16")

    return {"device": "auto", "num_workers": 0, "precision": precision}


def with_seed(spec: dict, seed: int) -> dict:
    """ Return a copy of a resolved run that differs only in training seed """

    assert type(seed) is int and 0 <= seed < 2**32, "seed must be an integer in [0, 2**32)"
    repeated = copy.deepcopy(spec)
    repeated["seed"] = seed
    repeated["run_id"] = digest(run_identity(repeated))[:20]
    return repeated


def validate_resolved(spec):
    from reporter.experiments.task_roles import require_training_run

    require_training_run(spec)
    if type(spec.get("deterministic", True)) is not bool:
        raise ValueError("deterministic must be a boolean")
    value = copy.deepcopy(spec)
    run_id = value.pop("run_id")
    if value["schema_version"] != 2 or digest(run_identity(value))[:20] != run_id:
        raise ValueError("Resolved configuration identity mismatch")
    validate_schedule(value["training"])
    from reporter.datasets.prepare import verify

    if verify(Path(value["dataset"])) != value["dataset_id"]:
        raise ValueError("Dataset has changed since experiment resolution")
    code_id = source_code_id()
    if code_id != value["code_id"]:
        raise ValueError("Installed source differs from the resolved experiment")
