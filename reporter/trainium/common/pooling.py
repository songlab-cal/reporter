"""
Average pooling without the host

The Neuron backend has no kernel for `avg_pool1d` and runs it on the host CPU, moving the
activations both ways on every call. A pool whose windows do not overlap is a reshape and a
mean, which the device does have.
"""

from __future__ import annotations

from torch import Tensor, nn


class WindowMean(nn.Module):
    """ `nn.AvgPool1d(size, stride=size)` as a reshape and a mean """

    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size

    def forward(self, x: Tensor) -> Tensor:
        count = x.shape[-1] // self.size

        return x[..., :count * self.size].unflatten(-1, (count, self.size)).mean(-1)

    def extra_repr(self) -> str:
        return f"size={self.size}"


def install(module: nn.Module) -> int:
    """ Replace every non-overlapping, unpadded AvgPool1d under `module`; return how many """

    count = 0

    for name, child in list(module.named_children()):
        if (type(child) is nn.AvgPool1d and child.kernel_size == child.stride and child.padding == (0,)
                and not child.ceil_mode):
            setattr(module, name, WindowMean(child.kernel_size[0]))
            count += 1

        else:
            count += install(child)

    return count
