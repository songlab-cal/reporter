"""Scoped native serialization, optimizer and CNN-head execution for PhyloGPN."""
from contextlib import contextmanager
from pathlib import Path
import json
import time

import torch
from reporter.trainium.head import neuron_cnn_head


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return value


@contextmanager
def execution(telemetry=None, *, compiled=False, foreach=False):
    import torch_neuronx
    import reporter.experiments.engine as engine
    import reporter.experiments.validation as validation
    import reporter.experiments.transfer as transfer
    original_optimizer, original_save = torch.optim.AdamW, engine.save_torch
    original_build = engine.build

    class NativeAdamW(original_optimizer):
        def __init__(self, *args, **kwargs):
            kwargs["foreach"] = foreach
            super().__init__(*args, **kwargs)
            self.previous = None
            self.steps = 0

        def step(self, *args, **kwargs):
            result = super().step(*args, **kwargs)
            torch_neuronx.synchronize()
            now = time.monotonic()
            self.steps += 1
            if telemetry:
                value = dict(steps_in_process=self.steps, utc_epoch=time.time(),
                             complete_step_seconds=None if self.previous is None else now - self.previous)
                path = Path(telemetry)
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(value) + "\n")
                temp.replace(path)
            self.previous = now
            return result

    def save(path, value):
        return original_save(path, cpu_tree(value))

    def build(spec):
        if spec["backbone"] != "phylogpn" or spec["execution"]["precision"] != "float32":
            raise ValueError("This native execution adapter admits only float32 PhyloGPN")
        values = original_build(spec)
        if compiled:
            model = values[0]
            original_forward = model.forward

            def first_forward(*args, **kwargs):
                # The published reverse-complement parametrizations lazily
                # construct device index tensors. Warm those caches without
                # gradients, then use compilation for every optimizer input,
                # including the first microbatch after checkpoint resume.
                if any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules()):
                    raise ValueError("Cache warmup requires this zero-dropout PhyloGPN recipe")
                rng = torch.get_rng_state()
                with torch.no_grad():
                    original_forward(*args, **kwargs)
                assert torch.equal(rng, torch.get_rng_state())
                model.forward = torch.compile(original_forward, backend="neuron")
                return model.forward(*args, **kwargs)

            model.forward = first_forward
        return values

    torch.optim.AdamW = NativeAdamW
    engine.save_torch = save
    previous_validation_save = validation.save_torch
    validation.save_torch = save
    previous_builds = []
    for module in (engine, validation, transfer):
        if hasattr(module, "build"):
            previous_builds.append((module, module.build))
            module.build = build
    try:
        with neuron_cnn_head():
            yield
    finally:
        torch.optim.AdamW = original_optimizer
        engine.save_torch = original_save
        validation.save_torch = previous_validation_save
        for module, previous in previous_builds:
            module.build = previous
