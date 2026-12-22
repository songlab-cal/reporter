# Adapted from Microsoft Gamba and Caduceus; see licenses/README.md.
# REPORTER changes: compatible imports, inlined components, and robust optional-kernel loading.
import inspect
import math
from collections import OrderedDict
from functools import partial
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithNoAttention, MaskedLMOutput, SequenceClassifierOutput

from .configuration_bigamba import CaduceusHFConfig

# VENDORED from micanonsens/bigamba-dual-step44000, with the imports below hardened for
# transformers 5 + mamba_ssm 2.2.x (the upstream code was written against transformers ~4.x).
# `models._mamba_compat` aliases the generation-output classes transformers 5 removed, so a
# bare `import mamba_ssm` no longer raises; without it every symbol below silently falls to
# None (the original nested try nulled Mamba/Block together on any hiccup). Block lives at
# `modules.block` and RMSNorm at `ops.triton.layer_norm` in mamba_ssm 2.2.x.
import reporter.models._mamba_compat  # noqa: F401 -- must precede any mamba_ssm import

try:
    from mamba_ssm.modules.mamba_simple import Mamba
except Exception:  # noqa: BLE001 -- triton/CUDA import can raise beyond ImportError
    Mamba = None

try:
    from mamba_ssm.modules.block import Block
except Exception:  # noqa: BLE001
    try:
        from mamba_ssm.modules.mamba_simple import Block
    except Exception:  # noqa: BLE001
        Block = None

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except Exception:  # noqa: BLE001
    try:
        from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
    except Exception:  # noqa: BLE001
        RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

# Fall back to torch's native RMSNorm when the fused triton kernel is unavailable, so a flaky
# triton import can't null the norm class and crash `create_block`. rms_norm_fn stays None ->
# the model's non-fused path (fused_add_norm=False) is used.
if RMSNorm is None and hasattr(nn, "RMSNorm"):
    RMSNorm = nn.RMSNorm


# ── Inlined CaduceusConfig ─────────────────────────────────────────────────────

class CaduceusConfig:
    model_type = "caduceus"

    def __init__(
        self,
        d_model: int = 256,
        n_layer: int = 8,
        vocab_size: int = 50277,
        ssm_cfg: Optional[dict] = None,
        rms_norm: bool = True,
        residual_in_fp32: bool = True,
        fused_add_norm: bool = True,
        pad_vocab_size_multiple: int = 8,
        norm_epsilon: float = 1e-5,
        initializer_cfg: Optional[dict] = None,
        bidirectional: bool = True,
        bidirectional_strategy: Optional[str] = "add",
        bidirectional_weight_tie: bool = True,
        rcps: bool = False,
        complement_map: Optional[dict] = None,
        output_hidden_states: bool = False,
        use_return_dict: bool = True,
        **kwargs,
    ):
        self.d_model = d_model
        self.n_layer = n_layer
        self.vocab_size = vocab_size
        self.ssm_cfg = ssm_cfg
        self.rms_norm = rms_norm
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.pad_vocab_size_multiple = pad_vocab_size_multiple
        self.norm_epsilon = norm_epsilon
        self.initializer_cfg = initializer_cfg
        self.bidirectional = bidirectional
        self.bidirectional_strategy = bidirectional_strategy
        self.bidirectional_weight_tie = bidirectional_weight_tie
        self.rcps = rcps
        self.complement_map = complement_map
        self.output_hidden_states = output_hidden_states
        self.use_return_dict = use_return_dict


# ── Inlined modeling_rcps ──────────────────────────────────────────────────────

class RCPSEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, complement_map, **factory_kwargs):
        super().__init__()
        self.register_buffer(
            "complement_map",
            torch.tensor(list(OrderedDict(complement_map).values()), dtype=torch.long)
        )
        self.embedding = nn.Embedding(vocab_size, d_model, **factory_kwargs)

    @property
    def weight(self):
        return self.embedding.weight

    def set_weight(self, value):
        self.embedding.weight = value

    def rc(self, x):
        return torch.gather(
            self.complement_map.unsqueeze(0).expand(x.shape[0], -1),
            dim=1,
            index=torch.flip(x, dims=[-1])
        )

    def forward(self, input_ids):
        fwd_out = self.embedding(input_ids)
        rc_out = torch.flip(self.embedding(self.rc(input_ids)), dims=[-2, -1])
        return torch.cat([fwd_out, rc_out], dim=-1)


class RCPSWrapper(nn.Module):
    def __init__(self, submodule):
        super().__init__()
        self.submodule = submodule

    @staticmethod
    def rc(x):
        return torch.flip(x, dims=[-2, -1])

    def forward(self, x, **kwargs):
        n_channels = x.shape[-1]
        fwd_out = self.submodule(x[..., :n_channels // 2], **kwargs)
        rc_out = self.submodule(self.rc(x[..., n_channels // 2:]), **kwargs)
        return torch.cat([fwd_out, self.rc(rc_out)], dim=-1)


class RCPSAddNormWrapper(RCPSWrapper):
    def __init__(self, submodule):
        super().__init__(submodule)

    def forward(self, x, residual=None, prenorm=False):
        n_channels = x.shape[-1]
        if residual is None:
            residual = x
            x_fwd = self.submodule(x[..., :n_channels // 2].to(dtype=self.submodule.weight.dtype))
            x_rc = self.submodule(self.rc(x[..., n_channels // 2:]).to(dtype=self.submodule.weight.dtype))
            x = torch.cat([x_fwd, self.rc(x_rc)], dim=-1)
        else:
            residual_fwd = x[..., :n_channels // 2] + residual[..., :n_channels // 2]
            x_fwd = self.submodule(residual_fwd.to(dtype=self.submodule.weight.dtype))
            residual_rc = self.rc(x[..., n_channels // 2:]) + self.rc(residual[..., n_channels // 2:])
            x_rc = self.submodule(residual_rc.to(dtype=self.submodule.weight.dtype))
            residual = torch.cat([residual_fwd, self.rc(residual_rc)], dim=-1)
            x = torch.cat([x_fwd, self.rc(x_rc)], dim=-1)
        return x if not prenorm else (x, residual)


class RCPSMambaBlock(nn.Module):
    def __init__(self, dim, mixer_cls, norm_cls=nn.LayerNorm, fused_add_norm=False,
                 residual_in_fp32=False, device=None, dtype=None):
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = RCPSWrapper(mixer_cls(dim))
        norm_f = norm_cls(dim)
        self.norm = norm_f if fused_add_norm else RCPSAddNormWrapper(norm_f)

    def forward(self, hidden_states, residual=None, inference_params=None):
        if not self.fused_add_norm:
            hidden_states, residual = self.norm(hidden_states, residual=residual, prenorm=True)
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
            hidden_states_fwd, residual_fwd = fused_add_norm_fn(
                hidden_states[..., hidden_states.shape[-1] // 2:], self.norm.weight, self.norm.bias,
                residual=residual[..., hidden_states.shape[-1] // 2:] if residual is not None else None,
                prenorm=True, residual_in_fp32=self.residual_in_fp32, eps=self.norm.eps,
            )
            hidden_states_rc, residual_rc = fused_add_norm_fn(
                hidden_states[..., :hidden_states.shape[-1] // 2].flip(dims=[-2, -1]), self.norm.weight, self.norm.bias,
                residual=residual[..., :hidden_states.shape[-1] // 2].flip(dims=[-2, -1]) if residual is not None else None,
                prenorm=True, residual_in_fp32=self.residual_in_fp32, eps=self.norm.eps,
            )
            hidden_states = torch.cat([hidden_states_fwd, hidden_states_rc.flip(dims=[-2, -1])], dim=-1)
            residual = torch.cat([residual_fwd, residual_rc.flip(dims=[-2, -1])], dim=-1)
        hidden_states = self.mixer(hidden_states, inference_params=inference_params)
        return hidden_states, residual

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)


class RCPSLMHead(nn.Module):
    def __init__(self, true_dim, vocab_size, complement_map, **factory_kwargs):
        super().__init__()
        self.register_buffer(
            "complement_map",
            torch.tensor(list(OrderedDict(complement_map).values()), dtype=torch.long)
        )
        self.true_dim = true_dim
        self.lm_head = nn.Linear(true_dim, vocab_size, bias=False, **factory_kwargs)

    @property
    def weight(self):
        return self.lm_head.weight

    def set_weight(self, value):
        self.lm_head.weight = value

    def forward(self, x):
        fwd_logits = F.linear(x[..., :self.true_dim], self.weight, bias=self.lm_head.bias)
        rc_logits = F.linear(
            torch.flip(x[..., self.true_dim:], dims=[-1]),
            self.weight[self.complement_map, :],
            bias=self.lm_head.bias
        )
        return fwd_logits + rc_logits


class RCPSConservationHead(nn.Module):
    def __init__(self, true_dim, complement_map, **factory_kwargs):
        super().__init__()
        self.register_buffer(
            "complement_map",
            torch.tensor(list(OrderedDict(complement_map).values()), dtype=torch.long)
        )
        self.true_dim = true_dim
        self.linear = nn.Linear(true_dim, 2, bias=True, **factory_kwargs)

    def forward(self, x):
        fwd = self.linear(x[..., :self.true_dim])
        rc = self.linear(torch.flip(x[..., self.true_dim:], dims=[-1]))
        return 0.5 * (fwd + rc)


# ── Inlined Caduceus model ─────────────────────────────────────────────────────

def cross_entropy(logits, y, ignore_index=-100):
    return F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1), ignore_index=ignore_index)


def weighted_cross_entropy(logits, y, loss_weights, ignore_index=-100):
    logits = logits.view(-1, logits.shape[-1])
    y = y.view(-1)
    ce = F.cross_entropy(logits, y, ignore_index=ignore_index, reduction="none")
    loss_weights = loss_weights.view(-1)
    loss_weights[y == ignore_index] = 0.0
    return (ce * (loss_weights / loss_weights.sum())).sum()


class BiMambaWrapper(nn.Module):
    def __init__(self, d_model, bidirectional=True, bidirectional_strategy="add",
                 bidirectional_weight_tie=True, **mamba_kwargs):
        super().__init__()
        if bidirectional and bidirectional_strategy not in ["add", "ew_multiply"]:
            raise NotImplementedError(f"`{bidirectional_strategy}` strategy not implemented!")
        self.bidirectional = bidirectional
        self.bidirectional_strategy = bidirectional_strategy
        self.mamba_fwd = Mamba(d_model=d_model, **mamba_kwargs)
        if bidirectional:
            self.mamba_rev = Mamba(d_model=d_model, **mamba_kwargs)
            if bidirectional_weight_tie:
                self.mamba_rev.in_proj.weight  = self.mamba_fwd.in_proj.weight
                self.mamba_rev.in_proj.bias    = self.mamba_fwd.in_proj.bias
                self.mamba_rev.out_proj.weight = self.mamba_fwd.out_proj.weight
                self.mamba_rev.out_proj.bias   = self.mamba_fwd.out_proj.bias
        else:
            self.mamba_rev = None

    def forward(self, hidden_states, inference_params=None):
        out = self.mamba_fwd(hidden_states, inference_params=inference_params)
        if self.bidirectional:
            out_rev = self.mamba_rev(
                hidden_states.flip(dims=(1,)), inference_params=inference_params
            ).flip(dims=(1,))
            out = out + out_rev if self.bidirectional_strategy == "add" else out * out_rev
        return out


def create_block(d_model, ssm_cfg=None, norm_epsilon=1e-5, rms_norm=False, residual_in_fp32=False,
                 fused_add_norm=False, layer_idx=None, bidirectional=True, bidirectional_strategy="add",
                 bidirectional_weight_tie=True, rcps=False, device=None, dtype=None):
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    bidirectional_kwargs = dict(bidirectional=bidirectional, bidirectional_strategy=bidirectional_strategy,
                                bidirectional_weight_tie=bidirectional_weight_tie)
    mixer_cls = partial(BiMambaWrapper, layer_idx=layer_idx, **ssm_cfg, **bidirectional_kwargs, **factory_kwargs)
    norm_cls = partial(nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs)
    block_cls = RCPSMambaBlock if rcps else Block
    if "mlp_cls" in inspect.signature(block_cls.__init__).parameters:
        block = block_cls(d_model, mixer_cls, mlp_cls=nn.Identity, norm_cls=norm_cls,
                          fused_add_norm=fused_add_norm, residual_in_fp32=residual_in_fp32)
    else:
        block = block_cls(d_model, mixer_cls, norm_cls=norm_cls,
                          fused_add_norm=fused_add_norm, residual_in_fp32=residual_in_fp32)
    block.layer_idx = layer_idx
    return block


class CaduceusEmbeddings(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        if config.rcps:
            self.word_embeddings = RCPSEmbedding(
                config.vocab_size, config.d_model, config.complement_map, **factory_kwargs
            )
        else:
            self.word_embeddings = nn.Embedding(config.vocab_size, config.d_model, **factory_kwargs)

    def forward(self, input_ids):
        return self.word_embeddings(input_ids)


class CaduceusMixerModel(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.fused_add_norm   = config.fused_add_norm
        self.rcps             = config.rcps
        self.residual_in_fp32 = config.residual_in_fp32
        self.embeddings = CaduceusEmbeddings(config, **factory_kwargs)
        self.layers = nn.ModuleList([
            create_block(
                config.d_model, ssm_cfg=config.ssm_cfg, norm_epsilon=config.norm_epsilon,
                rms_norm=config.rms_norm, residual_in_fp32=config.residual_in_fp32,
                fused_add_norm=config.fused_add_norm, layer_idx=i,
                bidirectional=config.bidirectional, bidirectional_strategy=config.bidirectional_strategy,
                bidirectional_weight_tie=config.bidirectional_weight_tie, rcps=config.rcps,
                **factory_kwargs
            )
            for i in range(config.n_layer)
        ])
        norm_f = (nn.LayerNorm if not config.rms_norm else RMSNorm)(
            config.d_model, eps=config.norm_epsilon, **factory_kwargs
        )
        self.norm_f = norm_f if (config.fused_add_norm or not config.rcps) else RCPSAddNormWrapper(norm_f)

    def forward(self, input_ids, inputs_embeds=None, output_hidden_states=False):
        all_hidden_states = []
        hidden_states = inputs_embeds if inputs_embeds is not None else self.embeddings(input_ids)
        residual = None
        for layer in self.layers:
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            hidden_states, residual = layer(hidden_states, residual, inference_params=None)
        if not self.fused_add_norm:
            if self.rcps:
                hidden_states = self.norm_f(hidden_states, residual=residual, prenorm=False)
            else:
                residual = (hidden_states + residual) if residual is not None else hidden_states
                hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            if self.rcps:
                h_fwd = fused_add_norm_fn(
                    hidden_states[..., :hidden_states.shape[-1] // 2], self.norm_f.weight, self.norm_f.bias,
                    eps=self.norm_f.eps, residual=residual[..., :hidden_states.shape[-1] // 2],
                    prenorm=False, residual_in_fp32=self.residual_in_fp32
                )
                h_rc = fused_add_norm_fn(
                    hidden_states[..., hidden_states.shape[-1] // 2:].flip(dims=[-2, -1]),
                    self.norm_f.weight, self.norm_f.bias, eps=self.norm_f.eps,
                    residual=residual[..., hidden_states.shape[-1] // 2:].flip(dims=[-2, -1]),
                    prenorm=False, residual_in_fp32=self.residual_in_fp32
                )
                hidden_states = torch.cat([h_fwd, h_rc.flip(dims=[-2, -1])], dim=-1)
            else:
                hidden_states = fused_add_norm_fn(
                    hidden_states, self.norm_f.weight, self.norm_f.bias,
                    eps=self.norm_f.eps, residual=residual, prenorm=False,
                    residual_in_fp32=self.residual_in_fp32
                )
        if output_hidden_states:
            all_hidden_states.append(hidden_states)
        return hidden_states, all_hidden_states


# ── Simple output container (replaces BaseModelOutputWithNoAttention) ──────────

class _CaduceusOutput:
    """Minimal output object so internal models don't depend on HF output classes."""
    def __init__(self, last_hidden_state, hidden_states=None):
        self.last_hidden_state = last_hidden_state
        self.hidden_states = hidden_states

    def __getitem__(self, i):
        if i == 0:
            return self.last_hidden_state
        return self.hidden_states


# ── Internal model classes (plain nn.Module, no PreTrainedModel dependency) ────

class _Caduceus(nn.Module):

    @property
    def device(self):
        return next(self.parameters()).device

    def __init__(self, config, device=None, dtype=None, **kwargs):
        super().__init__()
        if config.rcps:
            assert config.complement_map is not None, "complement_map required for RCPS"
        if config.vocab_size % config.pad_vocab_size_multiple != 0:
            config.vocab_size += config.pad_vocab_size_multiple - (
                config.vocab_size % config.pad_vocab_size_multiple
            )
        if config.complement_map is not None and config.vocab_size > len(config.complement_map):
            for i in range(len(config.complement_map), config.vocab_size):
                config.complement_map[i] = i
        self.config = config
        self.backbone = CaduceusMixerModel(config, device=device, dtype=dtype, **kwargs)

    def forward(self, input_ids=None, inputs_embeds=None, output_hidden_states=None, return_dict=None):
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        hidden_states, all_hidden_states = self.backbone(
            input_ids, inputs_embeds=inputs_embeds, output_hidden_states=output_hidden_states
        )
        return _CaduceusOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states if output_hidden_states else None,
        )


class _CaduceusForMaskedLM(nn.Module):

    @property
    def device(self):
        return next(self.parameters()).device

    def __init__(self, config, device=None, dtype=None, **kwargs):
        super().__init__()
        fk = {"device": device, "dtype": dtype}
        self.caduceus = _Caduceus(config, **fk, **kwargs)
        if config.rcps:
            self.lm_head = RCPSLMHead(
                complement_map=config.complement_map, vocab_size=config.vocab_size,
                true_dim=config.d_model, dtype=dtype
            )
        else:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False, **fk)

    def forward(self, input_ids=None, inputs_embeds=None, labels=None, loss_weights=None,
                output_hidden_states=None, return_dict=None):
        outputs = self.caduceus(
            input_ids=input_ids, inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states, return_dict=True
        )
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states).float()
        loss = accuracy = n_processed = None
        if labels is not None:
            loss = (weighted_cross_entropy(logits, labels, loss_weights)
                    if loss_weights is not None else cross_entropy(logits, labels))
            preds = logits.argmax(dim=-1)
            masked = labels != -100
            if masked.sum().item() > 0:
                accuracy = ((preds == labels) & masked).sum().float() / masked.sum().float()
                n_processed = masked.sum()
            else:
                accuracy = torch.tensor(0.0, device=logits.device)
        return {
            "loss": loss, "cross_entropy_loss": loss, "logits": logits,
            "representation": hidden_states, "hidden_states": outputs.hidden_states,
            "n_processed": n_processed,
            "n_seqs": torch.tensor(input_ids.size(0), device=logits.device),
            "accuracy": accuracy,
        }


class _CaduceusConservationForMaskedLM(nn.Module):

    @property
    def device(self):
        return next(self.parameters()).device
    
    def __init__(self, config, device=None, dtype=None, **kwargs):
        super().__init__()
        fk = {"device": device, "dtype": dtype}
        self.caduceus = _Caduceus(config, **fk, **kwargs)
        self.lm_head = (
            RCPSLMHead(complement_map=config.complement_map, vocab_size=config.vocab_size,
                       true_dim=config.d_model, **fk)
            if config.rcps else nn.Linear(config.d_model, config.vocab_size, bias=False, **fk)
        )
        self.conservation_head = (
            RCPSConservationHead(true_dim=config.d_model, complement_map=config.complement_map, **fk)
            if config.rcps else nn.Linear(config.d_model, 2, **fk)
        )
        self.cons_loss_func = nn.GaussianNLLLoss(reduction="mean")

    def forward(self, input_ids=None, inputs_embeds=None, labels=None, conservation_labels=None,
                loss_weights=None, output_hidden_states=None, return_dict=None):
        outputs = self.caduceus(
            input_ids=input_ids, inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states, return_dict=True
        )
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states).float()
        scaling = self.conservation_head(hidden_states).float()
        ce_loss = gaussian_loss = mse_loss = None
        if labels is not None:
            ce_loss = (weighted_cross_entropy(logits, labels, loss_weights)
                       if loss_weights is not None else cross_entropy(logits, labels))
        if conservation_labels is not None:
            mask = conservation_labels != -100
            mean = scaling[..., 0][mask].float()
            var = F.softplus(scaling[..., 1][mask]).float()
            target = conservation_labels[mask].float()
            gaussian_loss = self.cons_loss_func(mean, target, var)
            mse_loss = F.mse_loss(mean, target)
        loss = (ce_loss or 0) + (mse_loss or 0)
        accuracy = n_processed = None
        if labels is not None:
            preds = logits.argmax(dim=-1)
            masked = labels != -100
            accuracy = ((preds == labels) & masked).sum().float() / masked.sum().float()
            n_processed = masked.sum()
        return {
            "loss": loss, "cross_entropy_loss": ce_loss, "gaussian_loss": gaussian_loss,
            "mse_loss": mse_loss, "logits": logits, "scaling": scaling,
            "representation": hidden_states, "scaling_logits": scaling,
            "hidden_states": outputs.hidden_states, "n_processed": n_processed,
            "n_seqs": torch.tensor(input_ids.size(0), device=logits.device),
            "accuracy": accuracy,
        }


class _CaduceusConservation(nn.Module):

    @property
    def device(self):
        return next(self.parameters()).device
    
    def __init__(self, config, device=None, dtype=None, **kwargs):
        super().__init__()
        fk = {"device": device, "dtype": dtype}
        self.caduceus = _Caduceus(config, **fk, **kwargs)
        self.conservation_head = (
            RCPSConservationHead(true_dim=config.d_model, complement_map=config.complement_map, **fk)
            if config.rcps else nn.Linear(config.d_model, 2, **fk)
        )
        self.cons_loss_func = nn.GaussianNLLLoss(reduction="mean")

    def forward(self, input_ids=None, inputs_embeds=None, labels=None, conservation_labels=None,
                output_hidden_states=None, return_dict=None):
        outputs = self.caduceus(
            input_ids=input_ids, inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states, return_dict=True
        )
        hidden_states = outputs[0]
        scaling = self.conservation_head(hidden_states).float()
        gaussian_loss = mse_loss = None
        if conservation_labels is not None:
            mask = conservation_labels != -100
            mean = scaling[..., 0][mask].float()
            var = torch.exp(scaling[..., 1][mask]).float()
            target = conservation_labels[mask].float()
            gaussian_loss = self.cons_loss_func(mean, target, var)
            mse_loss = F.mse_loss(mean, target)
        return {
            "loss": gaussian_loss or 0, "gaussian_loss": gaussian_loss, "mse_loss": mse_loss,
            "scaling": scaling, "representation": hidden_states, "scaling_logits": scaling,
            "hidden_states": outputs.hidden_states,
            "n_seqs": torch.tensor(input_ids.size(0), device=scaling.device),
        }


# ── HF wrapper ─────────────────────────────────────────────────────────────────

class CaduceusHFModel(PreTrainedModel):
    config_class = CaduceusHFConfig
    base_model_prefix = "model"
    _tied_weights_keys = []

    @property
    def all_tied_weights_keys(self):
        return {}

    @property
    def device(self):
        return next(self.parameters()).device

    def __init__(self, config: CaduceusHFConfig):
        super().__init__(config)
        cfg = config.to_dict()
        training_task = cfg.get("training_task", "seq_only")

        cadu_cfg = CaduceusConfig(
            d_model=cfg.get("d_model", 256),
            n_layer=cfg.get("n_layer", 8),
            vocab_size=cfg.get("vocab_size", 40),
        )

        if training_task == "dual":
            self.model = _CaduceusConservationForMaskedLM(cadu_cfg)
        elif training_task == "seq_only":
            self.model = _CaduceusForMaskedLM(cadu_cfg)
        elif training_task == "cons_only":
            self.model = _CaduceusConservation(cadu_cfg)
        else:
            raise ValueError(f"Unknown training_task: {training_task!r}")

        self.model.eval()

    def forward(
        self,
        input_ids: torch.Tensor,
        conservation_labels=None,
        return_loss: bool = False,
        **kwargs,
    ):
        """
        input_ids:            [B, T]  token ids
        conservation_labels:  [B, T]  floats with -100 for masked positions (optional)
        return_loss:          if True, passes labels through for loss computation
        """
        inner = self.model

        if return_loss:
            return inner(
                input_ids=input_ids,
                labels=input_ids,
                conservation_labels=conservation_labels,
                **kwargs,
            )

        # inference: representations and logits only, no loss
        outputs = inner.caduceus(input_ids=input_ids, return_dict=True)
        hidden_states = outputs[0]

        out = {"representation": hidden_states}
        if hasattr(inner, "lm_head"):
            out["logits"] = inner.lm_head(hidden_states).float()
        if hasattr(inner, "conservation_head"):
            out["scaling_logits"] = inner.conservation_head(hidden_states).float()

        return out