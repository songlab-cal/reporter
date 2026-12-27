# Contributing

Thanks for looking. This repository holds the benchmark behind the REPORTER paper: the data
pipeline, the training and evaluation protocol, the model adapters, and the published results.

## Reporting a problem

Open an issue with the command you ran, the run summary it wrote under `results/runs/`, and your
Python, PyTorch and GPU. A dry run, `reporter run --task T --model M --dry-run`, prints the
resolved configuration and writes nothing; its output pins down most setup problems on its own.

## Fixing documentation or code

Send a pull request against `main`. Run `pytest` first and say in the description what you ran.
Your change should not add failures; a few tests need model weights or extra runtimes that are
not in the default install, and those skip or fail on their own.

## Adding a model

The steps are in [docs/models.md](docs/models.md#adding-your-own-model): an adapter under
`reporter/models/`, a backbone config, and an entry in the `compatible_backbones` of each task
you want it eligible for. Before you open the pull request, run `examples/custom_model.py`
against your adapter, which calls `validate_model` to check gradients, mask alignment, finite
outputs and checkpoint reload, and then a `--smoke` run on one task. Put both outputs in the
description.

Alignment is where adapters usually go wrong. K-mer, BPE, pooled, cropped and special-token
outputs all need explicit handling, and `hidden_states` must return states aligned with the assay
mask. The adapter interface table in `docs/models.md` lists what to override.

## Contributing results

Every number in [leaderboards/](leaderboards/) is from the paper, produced on one set of
hardware from a pinned dataset and a pinned source tree. Two things follow, and neither is a
judgment about your run.

A run's identity includes `code_id`, a digest of every `*.py` file in the `reporter` package.
Adding an adapter changes it, so your runs carry a different `code_id` from the published ones by
construction. Hardware and precision move the numbers as well. A contributed cell is therefore
not comparable with a published cell, and the tables stay as they are: to join them, a model has
to be run here, on the benchmark's hardware and from a release tree.

So report results in the pull request or an issue rather than editing `leaderboards/*.csv`. A
result is legible to someone else when it carries the task, the model, the seed, the `dataset_id`,
the `code_id`, the `run_id`, the GPU and the precision. The run summary holds all of them.

## Changing the benchmark itself

Adding or redefining a task changes what the benchmark measures and what its published numbers
mean, so open an issue before writing code. The same goes for widening a model's
`compatible_backbones`, which decides the clades a model is scored on.

## License

Contributions are under this repository's MIT license.
