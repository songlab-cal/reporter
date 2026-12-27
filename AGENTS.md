# AGENTS.md

REPORTER benchmarks pretrained genomic sequence models on 22 transfer-learning tasks built from MPRA studies. This file orients coding agents. The [README](README.md) is the user guide.

## Layout

| Path | Contents |
| --- | --- |
| `reporter/cli.py` | The `reporter` command: `download`, `prepare`, `list`, `run`, `results` |
| `reporter/run.py` | `run_pair()`, which runs one task/model end to end, and `collect_results()` |
| `reporter/hardware.py` | Device, precision and micro-batch selection |
| `reporter/models/` | One adapter file per model family. `__init__.py` holds the `Backbone` base class and the family registry. |
| `reporter/experiments/` | `configuration.py` resolves configs into a run, `engine.py` trains and evaluates, plus transfer scoring, metrics and reporting |
| `reporter/datasets/` | Split preparation and loading |
| `reporter/download/` | Pinned downloads of assays, genomes and checkpoints |
| `configs/backbones/<model>.yaml` | One model: pinned checkpoint, context, LoRA targets, paper precision and micro-batch |
| `configs/tasks/<task>.yaml` | One task: assay schema and eligible models (`compatible_backbones`) |
| `configs/training.yaml`, `experiment.yaml`, `dataset.yaml`, `sources.yaml` | Shared recipe, task list, split settings, pinned assay files |
| `leaderboards/` | Published results as CSV; all 402 are the paper's |
| `tests/` | pytest suite |
| `CONTRIBUTING.md` | How to report a problem, add a model, and report results |

## Commands

All commands are non-interactive and run from the repository root.

```bash
reporter list models --json                      # model IDs, implementation file:class, weights, paper precision
reporter list tasks --json                       # task IDs, roles, transfer sources, eligible models
reporter run --task T --model M --dry-run        # resolved configuration as JSON; writes nothing
reporter run --task T --model M --smoke          # two training updates end to end
reporter run --task T --model M                  # full protocol; prints the summary JSON
reporter results --json                          # every finished run
python examples/quickstart.py --output /tmp/q    # offline install check on synthetic data
python -m pytest -q tests                        # test suite
```

Each run writes its summary to `outputs/summaries/<task>/<model>/seed-<seed>.json` and run artifacts to `outputs/runs/main/<run_id>/`. Re-running a command reuses or resumes earlier work. Inputs live in `data/raw/` (assays, genomes) and `data/splits/` (from `reporter prepare`).

## Invariants

Do not change these without the user's explicit approval. They define the benchmark.

- The effective batch is 64 and the example budget, validation interval and recovery rule are fixed, enforced by `reporter/experiments/schedule.py` and `configuration.py`.
- Checkpoints are selected on validation only. The test split is read once, after selection. Transfer tasks (`human_tx_s26_satmut`, `at_promoter_v24_gatc`, `ecoli_promoter_scanmut`) are never trained. They are scored from their source task's checkpoint.
- Hugging Face checkpoints are pinned to 40-character commit revisions.
- Each model's default precision is the one its config records from the paper. Only an explicit `--precision` changes it, and the summary records the change.
- Splits come from `reporter prepare` with seed 42 over all 22 tasks together.
- Run IDs hash the code, configs and dataset. Any source edit gives new run IDs, and an unfinished run refuses to resume under changed code.

## Common tasks

- **Find how a model is implemented:** `reporter list models` gives `file:Class`. The class reads its config through `resolve_backbone(alias)`.
- **Add a model:** follow [docs/models.md](docs/models.md#adding-your-own-model). Use a copied config directory (`--configs my_configs`) rather than editing `configs/` for experiments.
- **Model-specific environments:** Evo 2 needs its own environment, and AlphaGenome needs an extra package and checkpoint. See [docs/models.md](docs/models.md).
- **Hardware:** pretrained models need a CUDA GPU, and NF4-quantized models need CUDA. The From-Scratch Baseline, the examples and the tests run on CPU.

## Tests

Running `python -m pytest -q tests` covers everything. The CPU lock file (`requirements/cpu-linux-py312.lock.txt`) lacks `peft`, so model tests that apply LoRA need the GPU environment. CI runs the rest (see `.github/workflows/reproduction.yml`). AlphaGenome tests need `alphagenome-pytorch`. The suite `tests/test_docs.py` checks that the README model table matches `configs/backbones/`, that links resolve, and that no images or scheduler-specific files exist.
