"""
NF4 models on Neuron: the quantized weights, held dense

The benchmark adapts fourteen models as 4-bit (NF4) LoRA. bitsandbytes stores each frozen
linear weight as packed 4-bit codes and expands it inside a CUDA kernel on every call.
Neuron has no such kernel. The codes are a fixed function of the pretrained weights, so
this adapter quantizes on the host with bitsandbytes itself, expands each weight once, and
keeps the expanded values in an ordinary linear layer. The values are the ones the CUDA
kernel computes with, and the arithmetic is the same: inputs cast to the compute dtype,
one matrix product, the result cast back.

A model too large for one device held dense (Carbon-8B: 16 GB of bfloat16 weights on a
24 GB core) keeps the codes instead, one byte per weight, with the per-block scales, and
expands each layer's weights while that layer runs, in the forward and again in the
backward pass. Construction checks that this expansion equals the library's, bit for bit.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


class DenseNF4Linear(nn.Module):
    """ A frozen linear layer holding the dequantized values of a bitsandbytes `Linear4bit` """

    def __init__(self, source: nn.Module) -> None:
        import bitsandbytes as bnb

        super().__init__()
        packed = source.weight

        if getattr(packed, "quant_state", None) is None:
            raise ValueError("The layer has not been quantized")

        dense = bnb.functional.dequantize_4bit(packed.data, packed.quant_state)
        self.in_features, self.out_features = source.in_features, source.out_features
        self.compute_dtype = source.compute_dtype
        # Model code that casts activations to `weight.dtype` sees what it saw on CUDA:
        # float32 when the codes were stored in a float tensor, otherwise the compute dtype
        kept = torch.float32 if packed.dtype.is_floating_point or self.compute_dtype is None else self.compute_dtype
        self.register_buffer("weight", dense.to(kept), persistent=False)
        self.bias = source.bias

        # bitsandbytes on a CPU expands the codes in the compute dtype, CUDA in float32 before the
        # cast; this layer follows CUDA, so the host library may differ by bfloat16 rounding
        probe = torch.randn(2, self.in_features, generator=torch.Generator().manual_seed(0))
        self.checked = True

        try:
            expected = source(probe).float()

        except (RuntimeError, AssertionError):
            # bitsandbytes cannot run some shapes on a CPU at all (a width under one 64-value
            # block, or a height its host repacking cannot tile). The weights above come from
            # the library's own dequantization, which does not go through that step.
            self.checked = False

        if self.checked:
            error = float((expected - self(probe).float()).norm() / expected.norm().clamp_min(1e-30))

            if not error < 1e-2:
                raise AssertionError(f"Dense NF4 layer differs from bitsandbytes by relative L2 {error:.3e}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        compute_dtype = self.compute_dtype or input_dtype
        bias = None if self.bias is None else self.bias.to(compute_dtype)

        return F.linear(x.to(compute_dtype), self.weight.to(compute_dtype), bias).to(input_dtype)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, nf4 values held dense"


class _CodedProduct(torch.autograd.Function):
    """ x W^T + b with W expanded from its codes in each pass and never saved """

    @staticmethod
    def forward(ctx, x, bias, layer):
        ctx.layer, ctx.has_bias = layer, bias is not None

        return F.linear(x, layer.expand(), bias)

    @staticmethod
    def backward(ctx, gradient):
        grad_bias = gradient.flatten(0, -2).sum(0) if ctx.has_bias and ctx.needs_input_grad[1] else None

        return gradient @ ctx.layer.expand(), grad_bias, None


class CodedNF4Linear(nn.Module):
    """ A frozen bitsandbytes `Linear4bit` kept as one byte of code per weight, expanded per call """

    def __init__(self, source: nn.Module) -> None:
        import bitsandbytes as bnb

        super().__init__()
        packed, state = source.weight, source.weight.quant_state
        dense = bnb.functional.dequantize_4bit(packed.data, state)
        self.in_features, self.out_features = source.in_features, source.out_features
        self.compute_dtype = source.compute_dtype
        self.kept = torch.float32 if packed.dtype.is_floating_point or self.compute_dtype is None else self.compute_dtype
        self.block = state.blocksize
        absmax = state.absmax

        if state.nested:
            absmax = bnb.functional.dequantize_blockwise(state.absmax, state.state2) + state.offset

        absmax = absmax.to(torch.float32)
        table = state.code.to(torch.float32)

        if dense.numel() % self.block:
            raise ValueError(f"{dense.numel()} weights do not fill whole {self.block}-value blocks")

        normalized = dense.to(torch.float32).reshape(-1, self.block) / absmax.clamp_min(1e-30)[:, None]
        codes = (normalized[..., None] - table).abs().argmin(-1).to(torch.uint8)
        self.register_buffer("codes", codes.reshape(dense.shape), persistent=False)
        self.register_buffer("absmax", absmax, persistent=False)
        self.register_buffer("table", table, persistent=False)
        self.bias = source.bias

        # The expansion must be the library's exactly; two orders of rounding are possible
        for self.order in ("float32", "kept"):
            if torch.equal(self.expand(), dense.to(self.kept)):
                break
        else:
            raise AssertionError("Expanding the NF4 codes does not reproduce bitsandbytes' weights")

        self.checked = True

    def expand(self) -> torch.Tensor:
        dtype = torch.float32 if self.order == "float32" else self.kept
        values = self.table.to(dtype)[self.codes.to(torch.int32)].reshape(-1, self.block)

        return (values * self.absmax.to(dtype)[:, None]).reshape(self.codes.shape).to(self.kept)

    @property
    def weight(self) -> torch.Tensor:
        """ For model code that reads `weight.dtype` or `weight.device`; costs one expansion """

        return self.expand()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        compute_dtype = self.compute_dtype or input_dtype
        bias = None if self.bias is None else self.bias.to(compute_dtype)

        if self.kept != compute_dtype:
            return F.linear(x.to(compute_dtype), self.expand().to(compute_dtype), bias).to(input_dtype)

        return _CodedProduct.apply(x.to(compute_dtype), bias, self).to(input_dtype)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, nf4 codes, expanded per call"


def densify(module: nn.Module, storage: str = "dense") -> int:
    """ Replace every quantized bitsandbytes linear under `module`; return how many """

    import bitsandbytes as bnb

    name_list = [name for name, child in module.named_modules() if isinstance(child, bnb.nn.Linear4bit)]

    for name in name_list:
        parent_name, _, leaf = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        layer = {"dense": DenseNF4Linear, "codes": CodedNF4Linear}[storage]
        setattr(parent, leaf, layer(getattr(parent, leaf)))

    return len(name_list)


@contextmanager
def host_quantization() -> Iterator[None]:
    """ Let a loader written for CUDA quantize on the host: its CUDA placements become CPU ones """

    original_current, original_to = torch.cuda.current_device, nn.Module.to

    def to(self, *args, **kwargs):
        args = tuple("cpu" if isinstance(value, str) and value.startswith("cuda") else value for value in args)

        if isinstance(kwargs.get("device"), str) and kwargs["device"].startswith("cuda"):
            kwargs["device"] = "cpu"

        return original_to(self, *args, **kwargs)

    torch.cuda.current_device, nn.Module.to = (lambda: "cpu"), to

    try:
        yield
    finally:
        torch.cuda.current_device, nn.Module.to = original_current, original_to


def native(base: type, storage: str = "dense") -> type:
    """ A backbone class that quantizes on the host and holds the result dense """

    class NativeNF4(base):
        def __init__(self, alias, *, dtype=torch.bfloat16, quantize=False, random_init=False):
            with host_quantization():
                super().__init__(alias, dtype=dtype, quantize=quantize, random_init=random_init)

            self.quantized = quantize and not random_init

            from reporter.trainium.common import pooling

            self.window_means = pooling.install(self.module)

        def apply_lora(self, config):
            super().apply_lora(config)

            if self.quantized:
                self.dense_layers = densify(self.module, storage)
                self.nf4_storage = storage

                if not self.dense_layers:
                    raise AssertionError("The NF4 protocol produced no quantized layer")

            # The device does not restore its own dropout streams exactly, so a resumed run would
            # draw different masks; masks come from the host generator, which checkpoints restore
            from reporter.trainium.common import host_dropout

            self.host_dropouts = host_dropout.install(self.module)

    NativeNF4.__name__ = f"NativeNF4{base.__name__}"

    return NativeNF4


@contextmanager
def nf4_models(family: str, storage: str = "dense") -> Iterator[None]:
    """ Register the host-quantizing backbone for one model family, and admit NF4 off CUDA """

    import reporter.experiments.engine as engine
    import reporter.models as models

    original = models.FAMILY_TO_BACKBONE[family]
    allowed = set(engine.QUANTIZED_DEVICES)
    models.FAMILY_TO_BACKBONE[family] = native(original, storage)
    engine.QUANTIZED_DEVICES.update({"cpu", "neuron"})

    try:
        yield
    finally:
        models.FAMILY_TO_BACKBONE[family] = original
        engine.QUANTIZED_DEVICES.clear()
        engine.QUANTIZED_DEVICES.update(allowed)
