"""Equivalent per-head matrix products avoiding the failing batched kernel."""
import torch


def independent_matmul(a, b):
    if a.device.type != 'neuron' or a.ndim <= 2:
        return torch.matmul(a, b)
    assert a.ndim == b.ndim and a.shape[:-2] == b.shape[:-2]
    assert a.shape[-1] == b.shape[-2]
    shape = (*a.shape[:-2], a.shape[-2], b.shape[-1])
    left = a.contiguous().view(-1, a.shape[-2], a.shape[-1])
    right = b.contiguous().view(-1, b.shape[-2], b.shape[-1])
    return torch.stack([torch.mm(x, y) for x, y in zip(left.unbind(), right.unbind(), strict=True)]).view(shape)
