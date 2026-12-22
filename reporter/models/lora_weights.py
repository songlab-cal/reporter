"""LoRA for kernels consuming projection weights instead of Linear.forward."""
import math
import re

import torch
from torch import nn
from torch.nn import functional as F


class WeightLoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base_layer = base.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        # The fused Mamba autograd operation receives this differentiable sum.
        return self.base_layer.weight + (self.lora_B @ self.lora_A) * self.scaling

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, value):
        return F.linear(value, self.weight, self.bias)


def apply_weight_lora(model, config):
    if config.dropout not in (None, 0):
        raise ValueError('Weight-consumer LoRA requires zero dropout')
    model.requires_grad_(False)
    targets = config.target_modules
    selected = [(name, module) for name, module in model.named_modules()
                if isinstance(module, nn.Linear) and
                (re.fullmatch(targets, name) if isinstance(targets, str)
                 else any(name == target or name.endswith('.' + target) for target in targets))]
    if not selected:
        raise ValueError('No Mamba projection matched LoRA targets')
    # Forward/reverse projections share pretrained parameters. Preserve that
    # sharing for their adapters as well, instead of breaking RC equivariance.
    tied = {}
    for name, base in selected:
        key = (id(base.weight), id(base.bias))
        if key not in tied:
            tied[key] = WeightLoRALinear(base, config.adapter_size,
                                        config.alpha if config.alpha is not None else config.adapter_size)
        parent, _, child = name.rpartition('.')
        setattr(model.get_submodule(parent), child, tied[key])
    return model
