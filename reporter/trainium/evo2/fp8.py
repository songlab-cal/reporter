"""
FP8 input projections in ordinary arithmetic

Evo 2-1B and Evo 2-7B Base were trained with their Hyena input projections in FP8:
Transformer Engine rounds the layer input and the weight to 8-bit floats (E4M3) before the
matrix product, and rounds the incoming gradient to E5M2 in the backward pass. The models
depend on it: without the rounding Evo 2-1B predicts 34 percent of next nucleotides on
E. coli, with it 64 percent. Only Hopper GPUs have the FP8 matrix product, but the rounding
is a fixed function, so this module applies it in float32 and multiplies the rounded values.

Scales follow Transformer Engine's delayed scaling. A tensor is multiplied by
`fp8_max / amax` before rounding, where `amax` is the largest magnitude over the last 16
recorded passes, not including the current one. The checkpoint supplies the starting scales
and histories, and the state is saved and restored under the engine's own `_extra_state`
key, so checkpoints move between the two implementations.

Measured against Transformer Engine 2.3 on an H200 (Evo 2-1B, eleven layers): the rounded
operands and every scale update are bit-identical, and the outputs agree to the bfloat16
rounding of the output (0.2 percent) in every layer but the first.

The first layer needs more. The engine's forward product uses Hopper's fast FP8
accumulation, which keeps about 14 bits while it sums, and in Evo 2-1B's first block the
mixer's output nearly cancels the embedding it is added to (each has norm 24.8, the sum 2.5).
The accumulation error there, 1.6 percent of the exact product, is part of the trained
model: with the exact product the read-out lands 110 percent away from the GPU's. That
layer's input depends only on the token at each position, so `TokenLookup` computes its
output once per token on the host with a fitted model of the accumulation (`hopper_product`,
0.36 percent from the GPU against 1.6 percent for the exact product) and gathers it on the
device. The read-out is then 10 percent from the GPU's, cosine 0.995.
"""

from __future__ import annotations

import copy
import io

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

FORMATS = {"e4m3": (3, -6, 8, 448.0), "e5m2": (2, -14, 15, 57344.0)}  # mantissa bits, exponent range, largest value
HISTORY = 16
STATE_NAMES = ("scale_fwd", "amax_history_fwd", "scale_bwd", "amax_history_bwd")
RECOMPUTE = [0]
TOKENS: list = [None]  # the token ids of the forward pass in progress, set by the model
ACCUMULATION = {"group": 32, "bits": 14}  # fitted to Transformer Engine 2.3 on an H200


def hopper_product(x8: Tensor, w8: Tensor, group: int = 32, bits: int = 14) -> Tensor:
    """
    Hopper's fast FP8 accumulation, as fitted: float64 in, float64 out

    Products of FP8 values are exact. They are added `group` at a time to the running sum,
    every term and the sum first truncated to `bits` bits below the largest exponent among
    them, and the sum kept in float32. Fitted on 23,000 outputs of Evo 2-1B's first layer:
    63 percent equal to the GPU's, the rest one bfloat16 step away; the grouping hardly
    matters, so the fit leaves some detail of the hardware out.
    """

    acc = torch.zeros(x8.shape[0], w8.shape[0], dtype=torch.float64)

    for start in range(0, x8.shape[1], group):
        terms = x8[:, None, start:start + group] * w8[None, :, start:start + group]
        biggest = torch.maximum(terms.abs().amax(-1), acc.abs())
        step = torch.exp2(torch.floor(torch.log2(biggest.clamp_min(1e-300))) - bits)
        acc = torch.trunc(acc / step) * step + (torch.trunc(terms / step[..., None]) * step[..., None]).sum(-1)
        acc = acc.float().double()

    return acc


class TokenLookup:
    """
    The output of an FP8 layer whose input is a fixed function of the token, by token

    `rows(ids)` gives the layer's input for each token id. Rows are computed on the host with
    `hopper_product` the first time a token appears under a given weight and scale.
    """

    def __init__(self, rows) -> None:
        self.rows, self.key, self.table, self.device_table, self.known = rows, None, {}, None, None

    def __call__(self, layer, x: Tensor, tokens: Tensor, scale_input: Tensor, scale_weight: Tensor) -> Tensor:
        key = (layer.weight._version, float(scale_input), float(scale_weight), x.device, layer.weight.dtype)

        if key != self.key:
            self.key, self.table, self.device_table, self.known = key, {}, None, None

        present = sorted(set(torch.unique(tokens.detach().cpu()).tolist()))
        missing = [token for token in present if token not in self.table]

        if missing:
            with torch.no_grad():
                rows = self.rows(torch.tensor(missing)).to(torch.float32)

                if self.known is None:
                    # Once per weight and scale: the input really is the token's row
                    sample = x.detach().reshape(-1, x.shape[-1])[:64].float().cpu()
                    expected = self.rows(tokens.detach().reshape(-1)[:64].cpu()).float()
                    gap = float((sample - expected).abs().max() / expected.abs().max().clamp_min(1e-30))

                    if not gap < 1e-2:
                        raise AssertionError(f"The FP8 lookup layer's input is not a function of the token (gap {gap:.3g})")

                    self.known = gap

                x8 = quantize(rows, scale_input, "e4m3").double() * float(scale_input)
                w8 = quantize(layer.weight.detach().cpu(), scale_weight, "e4m3").double() * float(scale_weight)
                values = (hopper_product(x8, w8, **ACCUMULATION) * (1.0 / (float(scale_input) * float(scale_weight)))).float()

                if layer.bias is not None:
                    values = values + layer.bias.detach().float().cpu()

                for token, value in zip(missing, values.to(layer.weight.dtype)):
                    self.table[token] = value

            self.device_table = None

        if self.device_table is None:
            size = max(self.table) + 1
            dense = torch.zeros(size, layer.out_features, dtype=layer.weight.dtype)

            for token, value in self.table.items():
                dense[token] = value

            self.device_table = dense.to(x.device)

        return F.embedding(tokens.to(torch.int64), self.device_table)


def quantum(magnitude: Tensor, kind: str) -> Tensor:
    """ The spacing of FP8 values at each magnitude, exact on any backend """

    bits, low, high, _ = FORMATS[kind]

    # One comparison against each exact power of two in the format's exponent range: no
    # logarithm (Neuron has no lowering for log2, so it would move the values to the host)
    # and no rounding anywhere, so every backend gives the same spacing. Below 2**(low + 1)
    # the spacing is the subnormal one, 2**(low - bits)
    step = torch.full_like(magnitude, 2.0 ** (low - bits))

    for exponent in range(low + 1, high + 1):
        step = torch.where(magnitude >= 2.0 ** exponent, step.new_tensor(2.0 ** (exponent - bits)), step)

    return step


def fp8_round(value: Tensor, kind: str = "e4m3") -> Tensor:
    """ Round float32 values to the nearest FP8 value, ties to even, saturating at the largest """

    largest = FORMATS[kind][3]
    magnitude = value.abs().clamp(max=largest)
    step = quantum(magnitude, kind)
    count = magnitude / step
    lower = torch.floor(count)
    excess = count - lower
    odd = lower - 2.0 * torch.floor(lower * 0.5)
    up = (excess > 0.5) | ((excess == 0.5) & (odd == 1.0))
    rounded = ((lower + up.to(count.dtype)) * step).clamp(max=largest)

    return torch.where(value < 0, -rounded, rounded)


def quantize(value: Tensor, scale: Tensor | float, kind: str) -> Tensor:
    """ The value an FP8 kernel computes with: scaled, rounded, unscaled; float32 """

    scale = torch.as_tensor(scale, dtype=torch.float32).detach().cpu().reshape(())

    return fp8_round(value.to(torch.float32) * float(scale), kind) * float(scale.reciprocal())


def largest_magnitude(value: Tensor) -> float:
    return float(value.detach().abs().max().to(torch.float32).cpu())


def fold(history: Tensor, scale: Tensor, largest: float) -> None:
    """
    Delayed scaling: the next scale comes from the history, which then advances by one slot

    A history whose current slot is empty is left alone. The engine folds every layer's
    statistics whenever any layer finishes a pass, and that is how it skips the others.
    """

    if not bool((history[0] != 0).any()):
        return

    amax = history.max(dim=0).values
    scale.copy_(torch.where((amax > 0) & torch.isfinite(amax), torch.full_like(amax, largest) / amax, scale))
    history.copy_(torch.roll(history, -1, 0))
    history[0].zero_()


class _FP8Product(torch.autograd.Function):
    """ y = x_q W_q^T + b forward; gradients from the E5M2-rounded output gradient """

    @staticmethod
    def forward(ctx, x, weight, bias, input_quantized, weight_quantized, layer, value=None):
        ctx.layer = layer
        ctx.dtypes = (x.dtype, weight.dtype)
        ctx.save_for_backward(input_quantized, weight_quantized)
        ctx.has_bias = bias is not None

        if value is not None:
            return value.to(weight.dtype)

        output = F.linear(input_quantized, weight_quantized)

        if bias is not None:
            output = output + bias.to(output.dtype)

        return output.to(weight.dtype)

    @staticmethod
    def backward(ctx, gradient):
        input_quantized, weight_quantized = ctx.saved_tensors
        layer = ctx.layer
        grad_input = grad_weight = grad_bias = None

        with torch.autocast(device_type=gradient.device.type, enabled=False):
            layer.amax_history_bwd[0, 0] = largest_magnitude(gradient)
            rounded = quantize(gradient, layer.scale_bwd[0], "e5m2")

            if ctx.needs_input_grad[0]:
                grad_input = F.linear(rounded, weight_quantized.t()).to(ctx.dtypes[0])

            if ctx.needs_input_grad[1]:
                grad_weight = (rounded.flatten(0, -2).t() @ input_quantized.flatten(0, -2)).to(ctx.dtypes[1])

            if ctx.has_bias and ctx.needs_input_grad[2]:
                grad_bias = gradient.flatten(0, -2).sum(0)

        # The engine folds a backward pass into the scales as soon as the pass is done
        for member in layer.group or [layer]:
            fold(member.amax_history_bwd, member.scale_bwd, FORMATS["e5m2"][3])

        return grad_input, grad_weight, grad_bias, None, None, None, None


class FP8Linear(nn.Linear):
    """ A linear layer that computes as Transformer Engine's FP8 `Linear` does """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias=bias)
        # Kept on the host whatever device the weights are on. Columns: input, weight, output
        # (forward); output gradient, input gradient (backward).
        self.scale_fwd, self.amax_history_fwd = torch.ones(3), torch.zeros(HISTORY, 3)
        self.scale_bwd, self.amax_history_bwd = torch.ones(2), torch.zeros(HISTORY, 2)
        self.group: list | None = None
        self.lookup: TokenLookup | None = None
        self.tokens: Tensor | None = None
        self.used_scales: tuple | None = None
        self.weight_cache: tuple | None = None

    def get_extra_state(self) -> dict:
        return {name: getattr(self, name).clone() for name in STATE_NAMES}

    def set_extra_state(self, state) -> None:
        """ Take scales and histories: this class's record or Transformer Engine's """

        if isinstance(state, torch.Tensor):
            state = io.BytesIO(state.detach().cpu().numpy().tobytes())

        if not isinstance(state, dict):
            state.seek(0)
            state = torch.load(state, map_location="cpu", weights_only=False)

        for name in STATE_NAMES:
            value = state[name].detach().to(device="cpu", dtype=torch.float32)

            if value.shape != getattr(self, name).shape:
                raise ValueError(f"{name} has shape {tuple(value.shape)}, expected {tuple(getattr(self, name).shape)}")

            getattr(self, name).copy_(value)

        self.used_scales = self.weight_cache = None

    def rounded_weight(self, scale: Tensor) -> tuple[Tensor, float]:
        """ The rounded weight and the weight's largest magnitude; kept while the weight is frozen """

        key = (self.weight._version, float(scale), self.weight.device, self.weight.dtype)

        if self.weight_cache is not None and self.weight_cache[0] == key:
            return self.weight_cache[1:]

        result = (quantize(self.weight.detach(), scale, "e4m3"), largest_magnitude(self.weight))
        self.weight_cache = None if self.weight.requires_grad else (key, *result)

        return result

    def forward(self, x: Tensor) -> Tensor:
        # The engine measures and rounds the input as it arrives (float32 after the norm) and
        # returns the weight dtype. The rounded operands are multiplied in float32 whatever the
        # surrounding autocast says: bfloat16 cannot hold an FP8 value times its inverse scale.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.product(x)

    def product(self, x: Tensor) -> Tensor:
        recompute = RECOMPUTE[0] > 0 and self.used_scales is not None

        with torch.no_grad():
            # A checkpointed block runs again during the backward pass. That second run must
            # repeat the first: same scales, and no second entry in the history.
            scale_input, scale_weight = self.used_scales if recompute else (self.scale_fwd[0].clone(), self.scale_fwd[1].clone())
            self.used_scales = (scale_input, scale_weight)
            input_quantized = quantize(x, scale_input, "e4m3")
            weight_quantized, weight_amax = self.rounded_weight(scale_weight)

            if not recompute:
                self.amax_history_fwd[0, 0] = largest_magnitude(x)
                self.amax_history_fwd[0, 1] = weight_amax

        value = None

        if self.lookup is not None:
            # A checkpointed repeat runs after the model's forward pass has finished
            tokens = self.tokens if recompute else TOKENS[0]

            if tokens is None or tuple(tokens.shape) != tuple(x.shape[:-1]):
                raise RuntimeError("The FP8 lookup layer ran without the token ids of its input")

            self.tokens = tokens
            value = self.lookup(self, x, tokens, scale_input, scale_weight)

        output = _FP8Product.apply(x, self.weight, self.bias, input_quantized, weight_quantized, self, value)

        if torch.is_grad_enabled() and not recompute:
            for member in self.group or [self]:
                fold(member.amax_history_fwd, member.scale_fwd, FORMATS["e4m3"][3])

        return output


def link(module: nn.Module) -> int:
    """ Make the FP8 layers under `module` fold their statistics together; return how many """

    group = [layer for layer in module.modules() if isinstance(layer, FP8Linear)]

    for layer in group:
        layer.group = group

    return len(group)


def enable_token_lookup(model: nn.Module) -> bool:
    """ Give the first block's FP8 projection a token lookup, if its input depends only on the token """

    block = model.blocks[0]
    layer = getattr(block, "projections", None)

    if not isinstance(layer, FP8Linear) or not hasattr(block, "pre_norm"):
        return False

    embedding, norm = model.embedding_layer, block.pre_norm

    def rows(ids: Tensor) -> Tensor:
        # The embedding and the norm, copied to the host: a few thousand weights
        with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
            values = F.embedding(ids.to(torch.int64), embedding.weight.detach().cpu())

            return copy.deepcopy(norm).cpu()(values)

    layer.lookup = TokenLookup(rows)

    return True


def checkpointed(function, x: Tensor) -> Tensor:
    """ Gradient checkpointing that tells FP8 layers which run is the repeat """

    calls = [0]

    def run(value):
        calls[0] += 1

        if calls[0] == 1:
            return function(value)

        RECOMPUTE[0] += 1

        try:
            return function(value)
        finally:
            RECOMPUTE[0] -= 1

    return checkpoint(run, x, use_reentrant=False, preserve_rng_state=False)


def verify(device: str) -> None:
    """ Fail unless `device` rounds exactly as the host does, ties and limits included """

    generator = torch.Generator().manual_seed(0)

    for kind, (bits, low, high, largest) in FORMATS.items():
        grid = torch.tensor([2.0 ** exponent * (1 + mantissa / 2 ** bits) for exponent in range(low - 4, high + 1)
            for mantissa in range(2 ** bits)])
        halfway = (grid[:-1] + grid[1:]) / 2
        noise = torch.randn(20000, generator=generator) * torch.tensor([1e-3, 0.1, 3.0, 60.0, largest]).repeat(4000)
        value = torch.cat([grid, halfway, noise, torch.tensor([0.0, largest, largest * 4, 2.0 ** (low - bits - 2)])])
        value = torch.cat([value, -value])
        expected = fp8_round(value, kind)
        actual = fp8_round(value.to(device), kind).cpu()

        if not torch.equal(expected, actual):
            wrong = int((expected != actual).sum())
            raise AssertionError(f"{kind} rounding on {device} differs from the host in {wrong} of {value.numel()} values")
