"""
Execution adapter for models whose backbone already runs on Neuron as written

Plain PyTorch backbones need no model adapter. They still need what every Neuron run
needs: an optimizer that completes each step on the device, checkpoints copied to host
memory, autocast given a device type without an index, and the CNN head's convolution
as a matrix product.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch

from reporter.trainium.head import neuron_cnn_head


def cpu_tree(value):
    """ Copy a nested structure of tensors to host memory """

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()

    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)

    return value


@contextmanager
def execution(telemetry: str | None = None) -> Iterator[None]:
    """ Patch the engine's optimizer, autocast and checkpoint writer for the Neuron device """

    import torch_neuronx

    import reporter.experiments.engine as engine
    import reporter.experiments.transfer as transfer
    import reporter.experiments.validation as validation

    original_optimizer = torch.optim.AdamW
    original_autocast, original_save = engine._autocast, engine.save_torch

    class NativeAdamW(original_optimizer):
        """ AdamW that updates tensor by tensor and waits for the device after each step """

        def __init__(self, *args, **kwargs):
            kwargs["foreach"] = False
            super().__init__(*args, **kwargs)
            self.previous, self.steps = None, 0

        def step(self, *args, **kwargs):
            result = super().step(*args, **kwargs)
            torch_neuronx.synchronize()
            now = time.monotonic()
            self.steps += 1

            if telemetry:
                value = {"steps_in_process": self.steps, "utc_epoch": time.time(),
                    "complete_step_seconds": None if self.previous is None else now - self.previous}
                path = Path(telemetry)
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(value) + "\n")
                temporary.replace(path)

            self.previous = now

            return result

    def autocast(spec, device):
        return original_autocast(spec, str(device).split(":")[0])

    def save(path, value):
        return original_save(path, cpu_tree(value))

    patched_list = []

    for module, name, value in [(engine, "_autocast", autocast), (validation, "_autocast", autocast),
            (transfer, "_autocast", autocast), (engine, "save_torch", save), (validation, "save_torch", save)]:
        if hasattr(module, name):
            patched_list.append((module, name, getattr(module, name)))
            setattr(module, name, value)

    torch.optim.AdamW = NativeAdamW

    try:
        with neuron_cnn_head():
            yield
    finally:
        torch.optim.AdamW = original_optimizer

        for module, name, value in reversed(patched_list):
            setattr(module, name, value)
