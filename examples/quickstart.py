"""Offline end-to-end example using production preparation, training and evaluation.

Run: python examples/quickstart.py --output /tmp/reporter-quickstart
The synthetic observations demonstrate software behavior, not model quality.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from reporter.datasets import prepare
from reporter.experiments.configuration import resolve
from reporter.experiments.engine import evaluate, train
from reporter.experiments.reporting import export

CPU_EXECUTION = {"device": "cpu", "num_workers": 0, "precision": "float32"}


def create_example(output, *, backbone_id="from_scratch_baseline", backbone_spec=None, kind="count"):
    if kind not in {"count", "binned"}:
        raise ValueError("kind must be count or binned")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    sequence = ["".join(rng.choice(list("ACGT"), size=24)) for _ in range(300)]
    frame = pd.DataFrame(
        {
            "seq": sequence,
            "x": np.full(300, 100.0),
            "y": [float(5 + s.count("G") * 8) for s in sequence],
        }
    )
    if kind == "binned":
        frame["low"] = [40 - s.count("G") for s in sequence]
        frame["middle"] = 20
        frame["high"] = [5 + s.count("G") * 8 for s in sequence]
    source = output / "data" / "raw" / "fixture_study.parquet"
    source.parent.mkdir(parents=True)
    frame.to_parquet(source, index=False)
    prepare(
        {"synthetic_promoter": {"path": source, "study_id": "fixture_study"}},
        output / "data/splits",
        task_holdout_sizes={"synthetic_promoter": 25},
        processing_version="synthetic-v1",
    )
    configurations = {
        "sources": {
            "studies": {
                "fixture_study": {"study_id": "fixture_study", "file": "fixture_study.parquet"},
            },
        },
        "tasks/synthetic_promoter": {
            "study_id": "fixture_study",
            "schema": {
                "kind": "count",
                "oligo_length": 24,
                "subtasks": ["reporter"],
                "input": ["x"],
                "output": ["y"],
            },
            "compatible_backbones": {backbone_id: "agnostic"},
        },
        "backbones/from_scratch_baseline": {
            "family": "baseline-cnn",
            "model_dim": 8,
            "num_stacks": 1,
            "num_blocks_per_stack": 1,
            "feedforward_dim": 16,
            "kernel_size": [3],
            "num_input_tokens": 6,
            "supported_protocols": ["scratch"],
            "precision": "float32",
        },
        "training": {
            "effective_batch_size": 64,
            "validation_every_examples": 128,
            "max_examples": 256,
            "lr": 0.001,
            "weight_decay": 0.0,
            "warmup_ratio": 0.0,
            "batch_size": 8,
            "head": "cnn",
            "head_hidden_dim": 8,
            "max_grad_norm": 1.0,
            "optimizer": "adamw",
            "scheduler": "cosine",
            "adam_beta1": 0.9,
            "adam_beta2": 0.999,
            "adam_epsilon": 1e-8,
            "early_stopping_patience": 8,
            "early_stopping_threshold": 0.001,
            "save_steps": 1,
        },
        "protocols": {"scratch": {"name": "scratch", "quantize": False, "lora_rank": 16}},
        "experiment": {
            "name": "fixture",
            "seed": 42,
            "training_set": "full",
            "tasks": ["synthetic_promoter"],
            "protocol": "scratch",
            "scratch_backbones": [backbone_id],
            "recovery": {"max_retries": 1, "lr": 0.00001},
        },
    }
    default_backbone = configurations.pop("backbones/from_scratch_baseline")
    configurations[f"backbones/{backbone_id}"] = backbone_spec or default_backbone
    if kind == "binned":
        configurations["tasks/synthetic_promoter"]["schema"] = {
            "kind": "binned", "oligo_length": 24, "bins": ["low", "middle", "high"],
        }
    for name, spec in configurations.items():
        target = output / "configs" / f"{name}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(yaml.safe_dump(spec))
    return resolve(
        output / "configs",
        "fixture",
        "synthetic_promoter",
        backbone_id,
        data_root=output / "data",
        artifact_root=output / "artifacts",
        execution=CPU_EXECUTION,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    spec = create_example(args.output)
    run = train(spec)
    print(evaluate(run))
    export([spec], args.output / "data/results/fixture")
    print(f"Run: {run}\nExport: {args.output / 'data/results/fixture'}")


if __name__ == "__main__":
    main()
