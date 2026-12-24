"""Isolated float32 ArGamba/BiGamba candidates using differentiable NKI scan."""
import types
from reporter.trainium.gamba.static_experts import static_experts
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

from reporter.trainium.gamba.reference.mamba import Mamba as ReferenceMamba
from reporter.trainium.gamba.mamba_scan import selective_scan, jamba_slow_forward
from reporter.models import resolve_backbone
from reporter.models.gamba import ArGambaBackbone, GambaBackbone


class NativeMamba(ReferenceMamba):
    def forward(self, hidden_states, inference_params=None):
        if inference_params is not None:
            raise ValueError("Full-sequence feature extraction only")
        length = hidden_states.shape[1]
        x, z = self.in_proj(hidden_states).transpose(1, 2).chunk(2, dim=1)
        x = self.act(self.conv1d(x)[..., :length])
        dt, B, C = torch.split(self.x_proj(x.transpose(1, 2)),
                               [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt)).transpose(1, 2)
        y = selective_scan(x, dt, -self.A_log.float().exp(), B.transpose(1, 2),
                           C.transpose(1, 2), self.D.float(), z)
        return self.out_proj(y.transpose(1, 2))


def add_norm(x, weight, bias=None, *, residual=None, eps=1e-5, prenorm=False,
             residual_in_fp32=False, is_rms_norm=False, **kwargs):
    assert not kwargs
    value = x.float() if residual is None else x.float() + residual.float()
    if is_rms_norm:
        normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    else:
        centered = value - value.mean(-1, keepdim=True)
        normalized = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + eps)
    result = normalized * weight.float()
    if bias is not None:
        result = result + bias.float()
    result = result.to(x.dtype)
    return (result, value if residual_in_fp32 else value.to(x.dtype)) if prenorm else result


def rms_norm(x, weight, bias=None, **kwargs):
    return add_norm(x, weight, bias, is_rms_norm=True, **kwargs)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))
        self.register_parameter("bias", None)
        self.eps = eps
    def forward(self, x):
        return rms_norm(x, self.weight, eps=self.eps)


class Block(nn.Module):
    def __init__(self, dim, mixer_cls, mlp_cls=nn.Identity, norm_cls=nn.LayerNorm,
                 fused_add_norm=False, residual_in_fp32=False):
        super().__init__()
        assert mlp_cls is nn.Identity
        self.norm, self.mixer = norm_cls(dim), mixer_cls(dim)
        self.residual_in_fp32 = residual_in_fp32
    def forward(self, hidden_states, residual=None, inference_params=None):
        normalized, residual = add_norm(hidden_states, self.norm.weight, getattr(self.norm, "bias", None),
            residual=residual, eps=self.norm.eps, prenorm=True,
            residual_in_fp32=self.residual_in_fp32, is_rms_norm=isinstance(self.norm, RMSNorm))
        return self.mixer(normalized, inference_params=inference_params), residual


class NativeArGamba(ArGambaBackbone):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for module in self.module.modules():
            if type(module).__name__ == "JambaAttention":
                module.config._attn_implementation = "eager"
            if type(module).__name__ == "JambaMambaMixer":
                module.slow_forward = types.MethodType(jamba_slow_forward, module)
            if type(module).__name__ == "JambaExperts":
                # The upstream eager implementation preserves every routed
                # token without the native grouped-MM alignment restriction.
                module.config._experts_implementation = "eager"
                original = module.forward
                def fixed_experts(hidden, indices, weights, _original=original, _module=module):
                    if hidden.device.type == 'neuron':
                        return static_experts(_module, hidden, indices, weights)
                    return _original(hidden, indices, weights)
                module.forward = fixed_experts


class NativeBiGamba(GambaBackbone):
    def __init__(self, alias, **kwargs):
        import reporter.models.vendored.bigamba.modeling_bigamba as implementation
        implementation.Mamba, implementation.Block = NativeMamba, Block
        implementation.RMSNorm = RMSNorm
        implementation.layer_norm_fn, implementation.rms_norm_fn = add_norm, rms_norm
        super().__init__(alias, **kwargs)
        config = resolve_backbone(alias)
        expected = load_file(hf_hub_download(config["huggingface_id"], "model.safetensors", revision=config["revision"]))
        actual = self.module.state_dict()
        assert set(actual) == set(expected)
        assert all(torch.equal(actual[name].cpu(), value) for name, value in expected.items()), "Pretrained tensor mismatch"
