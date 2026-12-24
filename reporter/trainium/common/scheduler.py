"""Restore scalar scheduler tensors onto the native optimizer's device."""
from contextlib import contextmanager
import torch


@contextmanager
def execution():
    original = torch.optim.lr_scheduler.LambdaLR

    class NativeLambdaLR(original):
        def load_state_dict(self, state):
            super().load_state_dict(state)
            for name in ('base_lrs', '_last_lr'):
                values = getattr(self, name)
                for value in values:
                    assert not isinstance(value, torch.Tensor) or value.numel() == 1
                setattr(self, name, [v.to('neuron') if isinstance(v, torch.Tensor) else v for v in values])

    torch.optim.lr_scheduler.LambdaLR = NativeLambdaLR
    try:
        yield
    finally:
        torch.optim.lr_scheduler.LambdaLR = original
