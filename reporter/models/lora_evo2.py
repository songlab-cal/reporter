"""
Paper use: LoRA adapters for the Evo 2 models in `evo2.py`

LoRA for Evo 2 (single-GPU, vortex runtime).

Two adapter wrappers + one walker + save/load + merge/unmerge. Standalone;
no peft dependency. Peft's LoRA path expects an HF-style `config.to_dict()`
on the base module, which the vortex `StripedHyena` runtime does not
expose, so we roll our own.

Design lifted from Arc/Zymrael Savanna (`savanna/lora.py`):
- Two adapter classes (one for `nn.Linear`, one for TransformerEngine `Linear`).
- Kaiming-uniform `lora_A` (a = sqrt(5)) + zero `lora_B` init.
- Scaling factor `alpha / r`.
- `_is_lora_param = True` sentinel on adapter tensors for downstream
  filtering (state-dict save, weight-decay grouping).
- `get/load_lora_state_dict` for adapter-only checkpoints.
- `merge/unmerge` operators for inference deployment (bit-exact via a
  saved copy of the base weight -- avoids bf16 subtraction round-off).

Diverges from Savanna:
- No Megatron tensor-parallel comm hooks (single-GPU pipeline).
- Adds a plain `LoRALinear` for stock `nn.Linear`, which Savanna's own
  `apply_lora_to_model` walker skips by default.
- Target-module matching is by regex (`re.fullmatch` on the full dotted
  module path), not Savanna's leaf-name-list.

Hyperparameter defaults and target-module set come from NVIDIA BioNeMo's
Evo 2 fine-tuning recipe:
https://docs.nvidia.com/bionemo-recipes/latest/main/recipes/recipes/evo2_megatron/#lora-fine-tuning
See `glm_lora_worklog/savanna_lora.md` for the vortex <-> BioNeMo module
name mapping and the trainable-parameter budget across `_base` sizes.

References:
- Hu et al., LoRA (ICLR 2022): https://arxiv.org/abs/2106.09685
- Dettmers et al., QLoRA (NeurIPS 2023): https://arxiv.org/abs/2305.14314
"""

from __future__ import annotations

import logging
import math
import re

import torch
import torch.nn.functional as F
from torch import Tensor, nn


logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Adapter classes
# ----------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """LoRA wrapper for `torch.nn.Linear`.

    y = base(x) + (alpha/r) * (B @ A) @ dropout(x)

    Shapes: `lora_A` is `(r, in_features)`, `lora_B` is `(out_features, r)`.
    `lora_B` is zero-initialized so the adapter is exactly the identity at
    step 0 (Hu et al., 2021). Both parameters carry an `_is_lora_param`
    marker so the state-dict filter and freeze-loop can find them without
    walking module types.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        d_in = base.in_features
        d_out = base.out_features
        device = base.weight.device
        dtype = base.weight.dtype

        self.lora_A = nn.Parameter(torch.empty(r, d_in, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.lora_A._is_lora_param = True
        self.lora_B._is_lora_param = True

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        lora_delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base_out + lora_delta.to(base_out.dtype) * self.scaling


class LoRATELinear(nn.Module):
    """LoRA wrapper for `transformer_engine.pytorch.Linear`.

    Same math as `LoRALinear` with two differences that follow Savanna's
    `LoRATELinear`:
    1. LoRA parameters are kept in bf16 (compute dtype) regardless of the
       base's FP8/quantized weights.
    2. The base may return either a `Tensor` (older TE) or a `(Tensor, bias)`
       tuple (some TE Linear subclasses); we handle both.

    The lora delta is cast to the base output's dtype before the additive
    combine so autocast semantics are preserved.
    """

    def __init__(
        self,
        base: nn.Module,
        *,
        r: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        d_in = base.in_features
        d_out = base.out_features
        device = base.weight.device
        # bf16 LoRA params regardless of base dtype (Savanna convention;
        # keeps FP8 base + bf16 adapter interop well-defined).
        dtype = torch.bfloat16

        self.lora_A = nn.Parameter(torch.empty(r, d_in, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.lora_A._is_lora_param = True
        self.lora_B._is_lora_param = True

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor):
        base_out = self.base(x)
        # Some TE Linear subclasses return (out, bias); stock TE Linear returns
        # a plain Tensor. Handle both.
        base_bias = None
        if isinstance(base_out, tuple):
            base_out, base_bias = base_out

        lora_input = self.dropout(x.to(self.lora_A.dtype))
        lora_delta = F.linear(F.linear(lora_input, self.lora_A), self.lora_B) * self.scaling
        combined = base_out + lora_delta.to(base_out.dtype)

        if base_bias is not None:
            return combined, base_bias
        return combined


# ----------------------------------------------------------------------------
# Injection walker
# ----------------------------------------------------------------------------


def _get_parent_and_attr(root: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    """Split 'a.b.c' into (root.a.b, 'c') so we can do `setattr(parent, attr, ...)`."""
    parts = dotted_name.rsplit(".", 1)
    if len(parts) == 1:
        return root, parts[0]
    parent_name, attr_name = parts
    parent = root
    for p in parent_name.split("."):
        parent = getattr(parent, p)
    return parent, attr_name


def _is_te_linear(module: nn.Module) -> bool:
    """True if `module` is a TransformerEngine `Linear` (or subclass)."""
    cls_name = type(module).__name__
    module_path = type(module).__module__
    return (
        (cls_name == "Linear" and "transformer_engine" in module_path)
        or "TELinear" in cls_name
    )


def apply_lora(
    root: nn.Module,
    *,
    r: int,
    alpha: float,
    dropout: float,
    target_regex: str,
) -> list[str]:
    """Wrap every module in `root` whose full dotted path matches `target_regex`.

    Matching uses `re.fullmatch` on the full path (e.g. `blocks.3.mlp.l1`).
    Matches of type `nn.Linear` -> `LoRALinear`; TransformerEngine `Linear`
    -> `LoRATELinear`; any other type is logged and skipped (defensive: the
    regex could over-match if hand-written poorly).

    Raises `ValueError` if any of `r`, `alpha`, `dropout` fall outside their
    valid ranges. Mirrors Savanna's `GlobalConfigLoRA.__post_init__` checks.

    Returns the list of wrapped module paths (for downstream logging /
    trainable-param sanity checks).
    """
    if not isinstance(r, int) or isinstance(r, bool) or r < 1:
        raise ValueError(f"LoRA `r` must be a positive integer, got {r!r}")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or alpha <= 0:
        raise ValueError(f"LoRA `alpha` must be a positive number, got {alpha!r}")
    if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) or not (0.0 <= dropout < 1.0):
        raise ValueError(f"LoRA `dropout` must be a float in [0, 1), got {dropout!r}")

    pattern = re.compile(target_regex)
    wrapped: list[str] = []
    matched_but_skipped: list[str] = []

    # Snapshot before mutation -- setattr during named_modules() iteration is
    # unsafe (would resurface the freshly-inserted wrapper as a new descendant).
    named = list(root.named_modules())

    for name, mod in named:
        if not pattern.fullmatch(name):
            continue

        if isinstance(mod, nn.Linear):
            wrapped_mod = LoRALinear(mod, r=r, alpha=alpha, dropout=dropout)
        elif _is_te_linear(mod):
            wrapped_mod = LoRATELinear(mod, r=r, alpha=alpha, dropout=dropout)
        else:
            matched_but_skipped.append(f"{name}::{type(mod).__name__}")
            continue

        parent, attr = _get_parent_and_attr(root, name)
        setattr(parent, attr, wrapped_mod)
        wrapped.append(name)

    if matched_but_skipped:
        logger.warning(
            "apply_lora: %d modules matched the regex but were skipped for non-linear class "
            "(first few: %s)",
            len(matched_but_skipped), matched_but_skipped[:5],
        )
    logger.info("apply_lora: wrapped %d modules with LoRA (r=%d, alpha=%s, dropout=%s)",
                len(wrapped), r, alpha, dropout)
    return wrapped


# ----------------------------------------------------------------------------
# State dict helpers (adapter-only save/load)
# ----------------------------------------------------------------------------


def get_lora_state_dict(root: nn.Module) -> dict[str, Tensor]:
    """Return a state dict containing only LoRA parameters.

    Keys look like `<path.to.wrapper>.lora_A` / `.lora_B`. Adapter-only
    checkpoints are on the order of megabytes even for evo2_7b_base.
    """
    return {
        k: v.detach().clone()
        for k, v in root.state_dict().items()
        if k.endswith(".lora_A") or k.endswith(".lora_B")
    }


def load_lora_state_dict(root: nn.Module, sd: dict[str, Tensor]) -> None:
    """Non-strict load of a LoRA-only state dict.

    Missing base-model keys are expected and silent. Missing LoRA keys are
    warned (adapter checkpoint trained with a wider target-module set than
    the current model wraps). ANY unexpected key -- lora or otherwise --
    is warned, because a stray `.lora_A` / `.lora_B` in the state dict
    means it was trained against modules our model doesn't wrap, i.e.
    the adapter and the current wrapper's target regexes disagree.
    Silently dropping those keys leaves the user with a partially-loaded
    adapter and no signal.
    """
    missing, unexpected = root.load_state_dict(sd, strict=False)

    if unexpected:
        logger.warning(
            "load_lora_state_dict: %d unexpected keys (target-module set mismatch?): %s",
            len(unexpected), unexpected[:5],
        )

    lora_missing = [k for k in missing if k.endswith(".lora_A") or k.endswith(".lora_B")]
    if lora_missing:
        logger.warning("load_lora_state_dict: %d LoRA keys missing from state dict "
                       "(target-module set mismatch?): %s", len(lora_missing), lora_missing[:5])


# ----------------------------------------------------------------------------
# Merge / unmerge (for inference deployment)
# ----------------------------------------------------------------------------


def merge_lora_weights(root: nn.Module) -> None:
    """Fold LoRA delta into base weights, in place.

    `base.weight <- base.weight + (alpha/r) * B @ A`. The pre-merge weight
    is saved on the wrapper (as a registered buffer, so it survives
    `state_dict()` / `torch.save` round-trips) and `unmerge_lora_weights`
    restores it exactly -- avoids the bf16 round-off you'd get from
    subtraction.

    Idempotent: modules already merged are skipped.
    """
    for _name, m in root.named_modules():
        if not isinstance(m, (LoRALinear, LoRATELinear)):
            continue
        if getattr(m, "_lora_merged", False):
            continue
        with torch.no_grad():
            base = m.base
            # Registered buffer so save/load can round-trip through a
            # merged checkpoint and still unmerge afterwards.
            m.register_buffer("_original_weight", base.weight.data.clone())
            delta = (m.lora_B @ m.lora_A) * m.scaling
            base.weight.data += delta.to(base.weight.dtype)
        m._lora_merged = True


def unmerge_lora_weights(root: nn.Module) -> None:
    """Reverse `merge_lora_weights` by restoring the saved pre-merge weight."""
    for _name, m in root.named_modules():
        if not isinstance(m, (LoRALinear, LoRATELinear)):
            continue
        if not getattr(m, "_lora_merged", False):
            continue
        with torch.no_grad():
            m.base.weight.data.copy_(m._original_weight)
            # `del m._original_weight` also drops the buffer registration
            # (nn.Module.__delattr__ walks _parameters / _buffers / _modules).
            del m._original_weight
        m._lora_merged = False
