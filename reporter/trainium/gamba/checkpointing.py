"""Recompute deterministic Mamba blocks instead of retaining their scan histories."""
import torch
from torch.utils.checkpoint import checkpoint


def install(model):
    count = 0
    for module in model.modules():
        if type(module).__name__ not in ('NativeMamba', 'JambaMambaMixer', 'JambaExperts'):
            continue
        assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in module.modules())
        original = module.forward
        def forward(*args, _original=original, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_original, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)
            return _original(*args, **kwargs)
        module.forward = forward
        count += 1
    return count
