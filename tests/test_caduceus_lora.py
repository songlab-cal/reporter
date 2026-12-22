"""PlantCAD2 projection adapters must participate in the training forward."""

import torch
from torch import nn

from reporter.models import LoRAConfig
from reporter.models.caduceus import CaduceusBackbone


def test_lora_uses_projection_forward_instead_of_raw_frozen_weight():
    class FusedProjection(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(3, 4, bias=False)
            self.out_proj = nn.Linear(4, 2, bias=False)
            self.use_mem_eff_path = True

        def forward(self, x):
            hidden = self.in_proj(x)
            if self.use_mem_eff_path:
                return nn.functional.linear(hidden, self.out_proj.weight)
            return self.out_proj(hidden)

    torch.manual_seed(0)
    backbone = CaduceusBackbone.__new__(CaduceusBackbone)
    backbone.module = FusedProjection()
    backbone.apply_lora(LoRAConfig(adapter_size=2, target_modules=("in_proj", "out_proj")))
    backbone.module(torch.randn(4, 3)).square().sum().backward()
    assert not backbone.module.base_model.model.use_mem_eff_path
    adapters = {name: p for name, p in backbone.module.named_parameters() if "lora_B" in name}
    assert len(adapters) == 2
    assert all(p.grad is not None and torch.count_nonzero(p.grad) for p in adapters.values())
