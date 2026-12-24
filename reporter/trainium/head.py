"""
Neuron-friendly rewrite of the CNN head's convolution.

`models.CNNHead` runs `Conv1d(input_dim, hidden_dim, kernel_size=oligo_length)`
over an input of exactly `oligo_length` positions, so it produces a single output
position -- the docstring says as much ("equivalent to a position-specific
`Linear(L*input_dim, hidden_dim)` but with the spatial structure made explicit").

The forward compiles on Neuron. The BACKWARD does not:

    RuntimeError: Compilation error occurred on Neuron for
      operation=aten::convolution_backward;
      [NCC_ITIN902] TensorInitialization error: idx i4:
      <class 'neuronxcc.pelican.ir.AffineIV'> doesn't appear in params or loopnest

That is a neuronx-cc polyhedral bug (`knowledge_base/error_codes.md`), and
`NEURON_CC_FLAGS=--optlevel=1` -- the documented workaround -- does **not** clear
it for these shapes (`[1,64,1]`, `[1,1920,200]`, `[64,1920,200]` -- measured on
evo2-1b; the rewrite is shape-agnostic, but re-check `get_fallback_ops()` on any
new backbone or dtype, since the fallback set is both).

So the op is rewritten rather than worked around. Since the kernel spans the
whole input, the convolution IS a matmul:

    out[b, o] = sum_{c,k} W[o, c, k] * features[b, c, k] + bias[o]

Flattening both operands in the same `(channel, position)` order turns that into
a single `addmm`, which lowers cleanly and has a well-supported backward. The
math is unchanged -- only the reduction order differs, which is why the rewrite
is CPU-validated against the original before it is allowed near the device.

This lives in `reporter.trainium` rather than being edited into
`reporter/models/__init__.py` on purpose: the CUDA results this port is compared
against were produced by that file, so changing it would invalidate every
comparison the port is gated on.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

import torch
from torch import Tensor

import reporter.models as models
from reporter.models import CNNHead

logger = logging.getLogger(__name__)


def _forward_matmul(self: CNNHead, hidden: Tensor, mask: Tensor) -> Tensor:
    """`CNNHead.forward` with the conv expressed as a matmul. See module docstring."""

    # Resolved through the module, not a bound import, so
    # `reporter.trainium.ops.neuron_safe_ops` can swap in the argmax-free variant.
    central = models.gather_central(hidden, mask, self.kernel_size)
    features = central.to(self.conv.weight.dtype).transpose(1, 2)  # (B, input_dim, L)

    if features.shape[-1] != self.kernel_size:
        # Not the collapse-to-one-position case, so the equivalence above does
        # not hold. Fall back rather than silently compute something else.
        features = self.conv(features).squeeze(-1)
    else:
        weight = self.conv.weight.flatten(1)  # (hidden_dim, input_dim * L)
        features = torch.addmm(self.conv.bias, features.flatten(1), weight.t())

    return self.output_layer(self.mlp(features))


@contextmanager
def neuron_cnn_head():
    """Swap `CNNHead.forward` for the matmul form, for the duration."""

    original = CNNHead.forward
    CNNHead.forward = _forward_matmul
    logger.info("CNNHead: conv rewritten as matmul (NCC_ITIN902 workaround)")
    try:
        yield
    finally:
        CNNHead.forward = original
