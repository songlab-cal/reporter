"""Candidate native serialization and RNG support for stochastic backbones."""
from contextlib import contextmanager
import torch
from reporter.trainium.head import neuron_cnn_head
from reporter.trainium.common.adam import NativeAdamW
from reporter.trainium.common import host_dropout
from reporter.trainium.gamba import checkpointing as gamba_checkpointing
from reporter.trainium.common import scheduler as native_scheduler


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return value


@contextmanager
def execution(*, compiled=False, foreach=True):
    import torch_neuronx
    import reporter.experiments.engine as engine
    import reporter.experiments.validation as validation
    import reporter.experiments.transfer as transfer
    original_optimizer = torch.optim.AdamW
    original_save, original_build = engine.save_torch, engine.build
    original_rng, original_restore = engine._rng_state, engine._restore_rng

    def save(path, value):
        return original_save(path, cpu_tree(value))

    def rng():
        return dict(original_rng(), neuron=torch.neuron.get_rng_state().cpu().clone())

    def restore(state):
        # Native restoration may also reseed the CPU fallback generator.
        # Restore the explicit CPU/Python/NumPy states afterwards.
        torch.neuron.set_rng_state(state['neuron'])
        original_restore(state)

    def build(spec):
        assert spec['backbone'] in ('jepa_dnabert2', 'bigamba_dual', 'argamba_dual')
        assert spec['execution']['precision'] == 'float32' and not spec['protocol']['quantize']
        values = original_build(spec)
        if spec["backbone"] == "jepa_dnabert2":
            assert host_dropout.install(values[0]) == 25
        if spec["backbone"] in ("bigamba_dual", "argamba_dual"):
            assert gamba_checkpointing.install(values[0]) == {"bigamba_dual": 16, "argamba_dual": 11}[spec["backbone"]]
        if compiled:
            values[0].forward = torch.compile(values[0].forward, backend='neuron', dynamic=False)
        return values

    previous = []
    for module in (engine, validation, transfer):
        for name, replacement in [('build', build), ('save_torch', save)]:
            if hasattr(module, name):
                previous.append((module, name, getattr(module, name)))
                setattr(module, name, replacement)
    engine._rng_state, engine._restore_rng = rng, restore
    torch.optim.AdamW = NativeAdamW
    try:
        with neuron_cnn_head(), native_scheduler.execution():
            yield
    finally:
        for module, name, value in previous:
            setattr(module, name, value)
        torch.optim.AdamW = original_optimizer
        engine._rng_state, engine._restore_rng = original_rng, original_restore
