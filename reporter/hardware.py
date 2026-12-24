"""
Adapt a resolved run to the local hardware without changing the training protocol

The effective batch stays at 64 examples. Only the micro-batch (examples per forward
pass) and gradient accumulation change. No backbone normalizes with batch statistics
(AlphaGenome's batch-norm layers use fixed running statistics), so the optimization is
the same up to floating-point order. Precision defaults to the precision each backbone
used in the paper and never changes silently.
"""

from __future__ import annotations

import copy
import gc
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch

from reporter.experiments.artifacts import digest
from reporter.experiments.configuration import run_identity
from reporter.experiments.schedule import validate_schedule

PRECISIONS = ("float32", "bfloat16")


def select_device(requested: str = "auto") -> str:
    """ Resolve `auto` to `cuda` when a GPU is visible, else `cpu` """

    assert requested in {"auto", "cuda", "cpu", "neuron"}, f"Unknown device {requested!r}; use auto, cuda, cpu or neuron"

    if requested == "neuron":
        return requested  # AWS Trainium; `reporter.trainium.session` checks the software stack when the run starts

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but PyTorch sees no CUDA GPU")

    return requested


def select_precision(requested: str, paper_precision: str, device: str) -> str:
    """ Use the paper's precision unless the caller explicitly overrides it """

    assert paper_precision in PRECISIONS, f"Unknown paper precision {paper_precision!r}"
    precision = paper_precision if requested == "paper" else requested

    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision {requested!r}; use paper, float32 or bfloat16")

    if precision == "bfloat16" and device == "cuda" and not torch.cuda.is_bf16_supported():
        reason = "This backbone ran in bfloat16 for the paper" if requested == "paper" else "bfloat16 was requested"
        raise RuntimeError(
            f"{reason}, but {torch.cuda.get_device_name()} does not support bfloat16. Pass "
            "--precision float32 to run anyway; the run records that its precision differs from the paper."
        )

    return precision


def candidate_batch_sizes(paper_batch_size: int, effective_batch_size: int) -> list[int]:
    """ Micro-batch sizes to try, from the paper's size down to 1, that divide the effective batch """

    assert paper_batch_size >= 1 and effective_batch_size % paper_batch_size == 0
    size_list = []
    size = paper_batch_size

    while size >= 1:
        if effective_batch_size % size == 0:
            size_list.append(size)

        size //= 2

    return size_list


def with_batch_size(spec: dict, batch_size: int) -> dict:
    """ Return a copy of a resolved run with a new micro-batch and the same effective batch """

    adapted = copy.deepcopy(spec)
    training = adapted["training"]
    training["batch_size"] = batch_size
    training["grad_accum"] = training["effective_batch_size"] // batch_size
    validate_schedule(training)
    adapted["run_id"] = digest(run_identity(adapted))[:20]
    return adapted


def fit_batch_size(spec: dict, step_fits: Callable[[int], bool] | None = None) -> int:
    """
    Return the largest micro-batch, up to the paper's, whose training step fits in memory

    `step_fits(batch_size)` runs two forward/backward passes and optimizer steps, so the
    optimizer state is allocated, and returns False on CUDA out-of-memory. Tests inject it.
    By default the model is built once and probed on real training examples.
    """

    training = spec["training"]
    size_list = candidate_batch_sizes(training["batch_size"], training["effective_batch_size"])

    if step_fits is not None:
        return _first_fitting(spec, size_list, step_fits)

    with probe_training_step(spec) as probe:
        return _first_fitting(spec, size_list, probe)


def _first_fitting(spec: dict, size_list: list[int], step_fits: Callable[[int], bool]) -> int:
    for size in size_list:
        if step_fits(size):
            return size

    device_name = torch.cuda.get_device_name() if torch.cuda.is_available() else "this device"
    raise RuntimeError(
        f"{spec['backbone']} does not fit on {device_name} even at micro-batch 1 for "
        f"{spec['task']}. Use a GPU with more memory."
    )


@contextmanager
def probe_training_step(spec: dict) -> Iterator[Callable[[int], bool]]:
    """ Build the model once and yield a function that tests one training step per micro-batch """

    from reporter.config import use_config
    from reporter.experiments.engine import _autocast, build

    training = spec["training"]

    with use_config(spec["settings"]):
        model, __, collate, dataset, device, __ = build(spec)
        assert device == "cuda", "batch-size probing only applies to CUDA devices"
        training_set = dataset("training")
        generator = torch.Generator().manual_seed(spec["seed"])
        index_tensor = torch.multinomial(training_set.weights, training["effective_batch_size"],
            replacement=True, generator=generator)
        example_list = [training_set[int(index)] for index in index_tensor]
        parameter_list = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(parameter_list, lr=0.0, weight_decay=training["weight_decay"])

        def step_fits(batch_size: int) -> bool:
            try:
                model.train()
                batch = {key: value.to(device) for key, value in collate(example_list[:batch_size]).items()}

                for __ in range(2):
                    with _autocast(spec, device):
                        loss = model(**batch)["loss"]

                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                return True
            except RuntimeError as error:
                # Custom kernels report out-of-memory as a plain RuntimeError.
                if "out of memory" not in str(error).lower():
                    raise

                return False
            finally:
                optimizer.zero_grad(set_to_none=True)
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()

        try:
            yield step_fits
        finally:
            del model, optimizer, parameter_list, example_list, training_set, collate, dataset
            gc.collect()
            torch.cuda.empty_cache()
