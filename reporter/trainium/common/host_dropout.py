"""Keep standard dropout masks in the checkpointed CPU generator.

The pinned native beta does not restore its GPSIMD dropout streams exactly.
Only mask generation is on CPU; activations and their gradients stay native.
The probability, scaling, shape and training/evaluation behavior are unchanged.
"""
import torch
from torch.nn import functional as F


@torch._dynamo.disable
def mask(shape, dtype, probability):
    return F.dropout(torch.ones(shape, dtype=dtype, device='cpu'), p=probability, training=True).to('neuron')


class HostDropout(torch.nn.Dropout):
    def forward(self, value):
        if value.device.type != 'neuron' or not self.training or self.p == 0:
            return F.dropout(value, self.p, self.training, self.inplace)
        assert not self.inplace and value.is_floating_point()
        return value * mask(tuple(value.shape), value.dtype, self.p)


def install(module):
    count = 0
    for name, child in list(module.named_children()):
        if type(child) is torch.nn.Dropout and child.p:
            replacement = HostDropout(child.p, child.inplace)
            replacement.train(child.training)
            setattr(module, name, replacement)
            count += 1
        else:
            count += install(child)
    return count


from contextlib import contextmanager


@contextmanager
def functional():
    """
    Route functional dropout on the device through the host generator

    Library attention code calls `F.dropout` or passes `dropout_p` to
    `F.scaled_dot_product_attention` without a Dropout module, so `install` cannot
    reach it. Off the device, and outside training, both functions are untouched.
    """
    original_dropout, original_attention = F.dropout, F.scaled_dot_product_attention

    def dropout(input, p=0.5, training=True, inplace=False):
        if input.device.type != 'neuron' or not training or p == 0:
            return original_dropout(input, p, training, inplace)
        assert not inplace and input.is_floating_point()
        return input * mask(tuple(input.shape), input.dtype, p)

    def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **extra):
        if query.device.type != 'neuron' or dropout_p == 0:
            return original_attention(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, **extra)
        assert not is_causal and not extra
        weights = query @ key.transpose(-2, -1) * (query.size(-1) ** -0.5 if scale is None else scale)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                weights = weights.masked_fill(~attn_mask, float('-inf'))
            else:
                weights = weights + attn_mask
        weights = torch.softmax(weights, dim=-1)
        return (weights * mask(tuple(weights.shape), weights.dtype, dropout_p)) @ value

    F.dropout, F.scaled_dot_product_attention = dropout, attention
    try:
        yield
    finally:
        F.dropout, F.scaled_dot_product_attention = original_dropout, original_attention
