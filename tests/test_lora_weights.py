import torch
from torch import nn

from reporter.models import LoRAConfig
from reporter.models.lora_weights import apply_weight_lora
from reporter.experiments.protocols import model_state, restore_model


def test_direct_weight_consumer_gradients_ties_and_restore():
    class Mixer(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(5, 7)
            self.out_proj = nn.Linear(5, 7)
            self.out_proj.weight = self.in_proj.weight
            self.out_proj.bias = self.in_proj.bias

        def forward(self, x):
            return x @ self.in_proj.weight.T + x @ self.out_proj.weight.T

    model = nn.Module()
    model.backbone = nn.Module()
    model.backbone.mixer = Mixer()
    model.head = nn.Linear(7, 1)
    x = torch.randn(3, 5)
    original = model.backbone.mixer(x).detach()
    base = model.backbone.mixer.in_proj.weight.detach().clone()
    config = LoRAConfig(adapter_size=2, alpha=2, dropout=0, target_modules=r'.*mixer\.(in_proj|out_proj)$')
    apply_weight_lora(model.backbone, config)
    assert model.backbone.mixer.in_proj is model.backbone.mixer.out_proj
    torch.testing.assert_close(model.backbone.mixer(x), original, rtol=0, atol=0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    model.head(model.backbone.mixer(x)).square().sum().backward()
    adapter = model.backbone.mixer.in_proj
    assert adapter.lora_B.grad is not None and adapter.lora_B.grad.abs().sum() > 0
    assert adapter.lora_A.grad is not None
    assert adapter.base_layer.weight.grad is None
    opt.step()
    trained = model.backbone.mixer(x).detach().clone()
    assert not torch.equal(trained, original)
    torch.testing.assert_close(adapter.base_layer.weight, base, rtol=0, atol=0)
    state = model_state(model, 'lora')
    with torch.no_grad():
        adapter.lora_B.zero_()
    restore_model(model, state, 'lora')
    torch.testing.assert_close(model.backbone.mixer(x), trained, rtol=0, atol=0)
