"""Run the adapter template on synthetic count and binned tasks, entirely offline."""

import argparse
from pathlib import Path

import torch

from quickstart import create_example
from reporter.experiments.artifacts import write_json
from reporter.experiments.engine import evaluate, train
from reporter.experiments.reporting import export
from reporter.experiments.validation import validate_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    for kind in ("count", "binned"):
        root = args.output / kind
        spec = create_example(
            root, kind=kind, backbone_id="example_dna",
            backbone_spec={
                "family": "example-dna", "embedding_dim": 16,
                "supported_protocols": ["scratch"], "quantization": "none",
            },
        )
        write_json(root / "resolved.json", spec)
        write_json(root / "model_validation.json", validate_model(spec))
        run = train(spec)
        evaluate(run)
        export([spec], root / "data/results/example")
        print(f"{kind}: model validation and result export passed in {root}")


if __name__ == "__main__":
    main()
