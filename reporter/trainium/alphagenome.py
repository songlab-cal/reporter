"""
Neuron kernels for the AlphaGenome encoder

Two operations of `alphagenome_pytorch` have no Neuron lowering and would run on the host
CPU with the activations: the max pooling between encoder stages and the weight variance
of the standardized convolutions. Both are rewritten here from operations that stay on
the device. The host reference of the device gate uses the same rewrites.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn.functional as F


def pool_forward(self, x: torch.Tensor) -> torch.Tensor:
    """ `Pool1d.forward` with max pooling as a fold over the window positions """

    input_size = x.shape[-1]
    output_size = (input_size + self.stride - 1) // self.stride
    pad_total = max((output_size - 1) * self.stride + self.kernel_size - input_size, 0)
    pad_left = pad_total // 2

    if pad_total > 0:
        x = F.pad(x, (pad_left, pad_total - pad_left))

    if self.method != "max" or self.kernel_size != self.stride:
        return self.reference_forward_after_padding(x)

    # Non-overlapping windows: one reshape exposes the window as the last axis
    windows = x[..., : output_size * self.kernel_size].reshape(*x.shape[:-1], output_size, self.kernel_size)
    result = windows[..., 0]

    for index in range(1, self.kernel_size):
        candidate = windows[..., index]
        # A tie keeps the earlier position, as max_pool1d does, so gradients agree
        result = torch.where(candidate > result, candidate, result)

    return result


def reference_forward_after_padding(self, x: torch.Tensor) -> torch.Tensor:
    """ The package's own pooling call, for the cases the fold does not cover """

    if self.method == "max":
        return F.max_pool1d(x, kernel_size=self.kernel_size, stride=self.stride)

    if self.method in ("avg", "mean"):
        return F.avg_pool1d(x, kernel_size=self.kernel_size, stride=self.stride)

    raise NotImplementedError(f"Pooling method {self.method} not implemented")


def standardized_conv_forward(self, x: torch.Tensor) -> torch.Tensor:
    """ `StandardizedConv1d.forward` with the population variance written out """

    weight = self.weight
    centered = weight - weight.mean(dim=(1, 2), keepdim=True)
    variance = (centered * centered).mean(dim=(1, 2), keepdim=True)
    fan_in = self.in_channels * self.kernel_size[0]
    floor = torch.tensor(1e-4, device=weight.device, dtype=weight.dtype)
    standardized = centered * (torch.rsqrt(torch.maximum(variance * fan_in, floor)) * self.scale)

    if self.pad_mode == "same":
        pad_total = self.kernel_size[0] - 1
        x = F.pad(x, (pad_total // 2, pad_total - pad_total // 2))

    return F.conv1d(x, standardized, self.bias, self.stride, 0, self.dilation, self.groups)


@contextmanager
def alphagenome_kernels() -> Iterator[None]:
    """ Swap the two rewrites into `alphagenome_pytorch` for the duration of a run """

    from alphagenome_pytorch import convolutions, layers

    originals = (layers.Pool1d.forward, convolutions.StandardizedConv1d.forward)
    layers.Pool1d.forward = pool_forward
    layers.Pool1d.reference_forward_after_padding = reference_forward_after_padding
    convolutions.StandardizedConv1d.forward = standardized_conv_forward

    try:
        yield
    finally:
        layers.Pool1d.forward, convolutions.StandardizedConv1d.forward = originals
        del layers.Pool1d.reference_forward_after_padding
