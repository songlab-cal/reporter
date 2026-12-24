"""
REPORTER command line

  reporter download assays|genomes|checkpoints   fetch pinned inputs into data/
  reporter prepare                               build the task splits from the assays
  reporter list tasks|models                     show tasks, models and where each model is implemented
  reporter run --task TASK --model MODEL         train, evaluate and score one task/model pair
  reporter results                               table of every finished run

Every command is non-interactive. Add --help to any command for its options.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

from reporter.experiments.configuration import read_dataset, read_yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def prepare_benchmark(configs: Path, data_root: Path) -> str:
    """ Build every task's processed rows and seeded splits; return the dataset ID """

    from reporter.datasets.prepare import prepare

    spec = read_dataset(configs)
    studies = read_yaml(configs / "sources.yaml")["studies"]
    sources = {}

    for task in spec["tasks"]:
        task_spec = read_yaml(configs / "tasks" / f"{task}.yaml")
        study = task_spec["study_id"]
        study_spec = studies[study]
        sources[task] = {
            "path": data_root / "raw" / study_spec["file"],
            "study_id": study,
            "sha256": study_spec.get("sha256"),
            "role": task_spec.get("role", "training"),
            "transfer_source": task_spec.get("transfer_source"),
            "transfer_partition_policy": task_spec.get("transfer_partition_policy"),
            **{
                key: study_spec[key]
                for key in ("cluster_pool", "unit_col", "group_column", "cluster_column")
                if key in study_spec
            },
        }

    pool_set = {source["cluster_pool"] for source in sources.values() if "cluster_pool" in source}

    for task_path in sorted((configs / "tasks").glob("*.yaml")):
        other_study = studies[read_yaml(task_path)["study_id"]]

        if other_study.get("cluster_pool") in pool_set and task_path.stem not in sources:
            raise ValueError(f"Shared cluster pool {other_study['cluster_pool']} requires task "
                f"{task_path.stem} in the same preparation")

    result = prepare(
        sources,
        data_root / "splits",
        seed=spec["seed"],
        task_holdout_sizes=spec.get("task_holdout_sizes"),
        minimum_training_rows=spec.get("minimum_training_rows", 1),
        minimum_holdout_clusters=spec.get("minimum_holdout_clusters", 1),
        processing_version=spec["processing_version"],
    )
    return result["dataset_id"]


def list_models(configs: Path) -> list[dict]:
    """ Every configured backbone with its implementing class, pinned weights and paper settings """

    from reporter.models import FAMILY_TO_BACKBONE

    task_list = [read_yaml(path) for path in sorted((configs / "tasks").glob("*.yaml"))]
    row_list = []

    for path in sorted((configs / "backbones").glob("*.yaml")):
        spec = read_yaml(path)
        backbone_class = FAMILY_TO_BACKBONE[spec.get("family", "hf-transformers")]
        source_file = Path(inspect.getsourcefile(backbone_class)).resolve()
        task_count = sum(
            path.stem in task["compatible_backbones"]
            or ("species_specific_mlm_baseline" in task["compatible_backbones"]
                and task.get("species_specific_mlm_backbone") == path.stem)
            for task in task_list
        )
        row_list.append({
            "model": path.stem,
            "name": spec.get("name", path.stem),
            "implementation": f"{_display_path(source_file)}:{backbone_class.__name__}",
            "config": _display_path(path.resolve()),
            "weights": spec.get("huggingface_id") or spec.get("checkpoint_path") or "random initialization",
            "revision": spec.get("revision"),
            "precision": spec["precision"],
            "protocols": spec["supported_protocols"],
            "tasks": task_count,
        })

    return row_list


def list_tasks(configs: Path) -> list[dict]:
    """ Every task with its source study, role and eligible models """

    row_list = []

    for path in sorted((configs / "tasks").glob("*.yaml")):
        spec = read_yaml(path)
        model_list = [
            spec["species_specific_mlm_backbone"] if model == "species_specific_mlm_baseline" else model
            for model in spec["compatible_backbones"]
        ]
        row_list.append({
            "task": path.stem,
            "study": spec["study_id"],
            "role": spec.get("role", "training"),
            "transfer_source": spec.get("transfer_source"),
            "oligo_length": spec["schema"]["oligo_length"],
            "models": sorted(model_list),
        })

    return row_list


def _display_path(path: Path) -> str:
    return str(path.relative_to(PACKAGE_ROOT)) if path.is_relative_to(PACKAGE_ROOT) else str(path)


def _print_table(row_list: list[dict], as_json: bool) -> None:
    if as_json:
        print(json.dumps(row_list, indent=2))
        return

    if not row_list:
        print("No rows")
        return

    column_list = list(row_list[0])
    cell_rows = [[_format_cell(row[column]) for column in column_list] for row in row_list]
    width_list = [max(len(column), *(len(cells[index]) for cells in cell_rows))
        for index, column in enumerate(column_list)]
    print("  ".join(column.ljust(width) for column, width in zip(column_list, width_list)).rstrip())

    for cells in cell_rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(cells, width_list)).rstrip())


def _format_cell(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"

    if isinstance(value, list):
        return f"{len(value)} models" if len(value) > 3 else ",".join(value)

    return "" if value is None else str(value)


def _seed(value: str) -> int:
    seed = int(value)

    if not 0 <= seed < 2**32:
        raise argparse.ArgumentTypeError("seed must be an integer in [0, 2**32)")

    return seed


def _batch_size(value: str) -> str | int:
    if value == "auto":
        return value

    size = int(value)

    if size < 1 or 64 % size:
        raise argparse.ArgumentTypeError("batch size must be auto or a divisor of 64")

    return size


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reporter", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Fetch pinned assays, reference genomes or checkpoints",
        description="Fetch pinned inputs. Options after the target go to that downloader; "
        "for example `reporter download genomes --list`.")
    download.add_argument("target", choices=["assays", "genomes", "checkpoints"])
    download.add_argument("options", nargs=argparse.REMAINDER, help="Options for the chosen downloader")

    prepare = commands.add_parser("prepare", help="Build the task splits from downloaded assays")
    prepare.add_argument("--configs", type=Path, default=Path("configs"))
    prepare.add_argument("--data-root", type=Path, default=Path("data"))

    listing = commands.add_parser("list", help="List tasks or models")
    listing.add_argument("kind", choices=["tasks", "models"])
    listing.add_argument("--configs", type=Path, default=Path("configs"))
    listing.add_argument("--json", action="store_true", help="Print JSON instead of a table")

    run = commands.add_parser("run", help="Train, evaluate and score one task/model pair",
        description="Train on the task's training split, select the checkpoint on validation, score "
        "the test split, and score any paired transfer task. Re-running the same command reuses "
        "finished results and resumes unfinished ones. Prints the summary as JSON.")
    run.add_argument("--task", required=True, help="Task ID; see `reporter list tasks`")
    run.add_argument("--model", required=True, help="Model ID; see `reporter list models`")
    run.add_argument("--seed", type=_seed, help="Training seed (default: the paper's seed, 42)")
    run.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "neuron"],
        help="neuron runs on AWS Trainium through the adapters in reporter/trainium")
    run.add_argument("--precision", default="paper", choices=["paper", "float32", "bfloat16"],
        help="Default: the precision this model used in the paper")
    run.add_argument("--batch-size", type=_batch_size, default="auto",
        help="Examples per forward pass. Default auto: the paper's size, halved until it fits the GPU. "
        "Gradient accumulation keeps the effective batch at 64.")
    run.add_argument("--smoke", action="store_true",
        help="Train for two updates only, to check that the model runs on this machine")
    run.add_argument("--dry-run", action="store_true", help="Print the resolved configuration and exit")
    run.add_argument("--configs", type=Path, default=Path("configs"))
    run.add_argument("--data-root", type=Path, default=Path("data"))
    run.add_argument("--output", type=Path, default=Path("outputs"))

    results = commands.add_parser("results", help="Table of every finished run under --output")
    results.add_argument("--output", type=Path, default=Path("outputs"))
    results.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "download":
        from reporter.download import assays, checkpoints, genomes

        module = {"assays": assays, "checkpoints": checkpoints, "genomes": genomes}[args.target]
        return module.main(args.options, prog=f"reporter download {args.target}") or 0

    if args.command == "prepare":
        print(prepare_benchmark(args.configs, args.data_root))
    elif args.command == "list":
        row_list = list_models(args.configs) if args.kind == "models" else list_tasks(args.configs)
        _print_table(row_list, args.json)
    elif args.command == "run":
        from reporter.run import run_pair

        summary = run_pair(args.task, args.model, configs=args.configs, data_root=args.data_root,
            output=args.output, seed=args.seed, device=args.device, precision=args.precision,
            batch_size=args.batch_size, smoke=args.smoke, dry_run=args.dry_run)
        print(json.dumps(summary, indent=2))
    elif args.command == "results":
        from reporter.run import collect_results

        _print_table(collect_results(args.output), args.json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
