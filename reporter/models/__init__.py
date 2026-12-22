"""
Core `models` package: `Backbone` ABC + heads + `S2FModel` test fixture,
plus the per-family registry and factory. Concrete backbone subclasses
sit as sibling modules (`models.ntv3`, `models.cnn`, `models.baseline`, ...).

Adding a new backbone family:
1. Drop a new file under `reporter/models/<name>.py` defining a `Backbone`
   subclass with `FAMILY = "<family-string>"`, decorated with `@register_backbone`.
2. Import it in the concrete-backbones block at the bottom of this module.
3. Add `configs/backbones/<name>.yaml` with `family: <family-string>`.
"""

from __future__ import annotations

# Apply the mamba_ssm <-> transformers-5 compatibility shim before ANY backbone module is
# imported below, so that a mamba_ssm import triggered anywhere in the package (Caduceus,
# Gamba) always sees the aliased generation-output names. Ordering matters: importing a
# mamba_ssm submodule before the shim leaves a half-broken module cached and nulls Block/RMSNorm.
from . import _mamba_compat  # noqa: F401,E402

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


def resolve_backbone(name: str, config: dict | None = None) -> dict:
    """
    Resolve an alias to its `configs/backbones/<name>.yaml` block.

    Returns the block (dict with at least `huggingface_id`). If `name` isn't
    an alias in the config, treat `name` as a full HF model_id with empty
    per-model overrides -- so callers can still pass arbitrary HF ids.
    """

    if config is None:
        from reporter.config import load_config

        config = load_config()

    backbones = config.get("backbones", {}) or {}

    if name in backbones:
        block = dict(backbones[name])
        block.setdefault("huggingface_id", name)
        return block

    return {"huggingface_id": name}


@dataclass
class LoRAConfig:
    """
    LoRA hyperparameters. By default alpha equals rank and dropout is zero.
    The resolved experiment records any explicit overrides; bias stays frozen.
    """

    adapter_size: int = 8
    alpha: float | None = None
    dropout: float | None = None
    target_modules: tuple[str, ...] | str = ("query", "value")


def default_extract_hidden(
    module: nn.Module, input_ids: Tensor, attention_mask: Tensor,
) -> Tensor:
    """
    Extract per-position hidden states `(B, L, D)` from an HF-style module.

    Prefers `last_hidden_state`, falls back to `hidden_states[-1]` (MLM-head
    models expose only the tuple). The single source for `Backbone.hidden_states`
    and the trainer's default extractor.
    """

    out = module(
        input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True,
    )

    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state

    if getattr(out, "hidden_states", None) is not None:
        return out.hidden_states[-1]

    raise AttributeError(
        f"backbone output has no last_hidden_state or hidden_states: {type(out).__name__}"
    )


class Backbone:
    """
    Backbone-family handler for one way of producing the
    `(module, tokenizer, embedding_dim)` triple the trainer consumes. The
    underlying module can come from anywhere -- HF, a dynamic import, a
    fresh one-hot embedding from a seed -- the ABC makes no source assumption.

    Subclasses declare `FAMILY` (matching `configs/backbones/<alias>.yaml.family`)
    and set the three instance attributes in `__init__`:

    - `module`: an `nn.Module` taking `(input_ids, attention_mask)` and
      returning an object with `.last_hidden_state` of shape `(B, L, D)`.
    - `tokenizer`: a callable `(seqs, *, max_length=None) -> LongTensor[B, L]`
      with a `pad_token_idx: int` attribute.
    - `embedding_dim`: int, the `D` of `last_hidden_state`.

    `hidden_states` MUST return per-position states at NUCLEOTIDE resolution so
    the head (and the collator's `central_mask`) are uniform across backbones.
    1-nucleotide-per-token backbones (NTv3, CNN, Baseline) get this for free; a
    k-mer or framed tokenizer (Carbon, future BPE) overrides `hidden_states` to
    upsample its k-mer embeddings and `tokens_to_nucleotides` to report the
    resulting length.

    Not an `nn.Module` itself. Paired with a `Head` (see `MeanPoolHead` /
    `CNNHead`) to form the full model assembled by the trainer.

    `quantize=True` selects the QLoRA path (NF4 4-bit weights, bf16 compute
    dtype, double quantization) where supported; subclasses that don't need
    quantization can ignore the flag. `random_init=True` builds the
    backbone without loading pretrained weights.
    """

    FAMILY: str = ""

    module: nn.Module
    tokenizer: Any  # callable; not necessarily a transformers tokenizer
    embedding_dim: int

    # Token-length padding multiple the model requires (e.g. NTv3's U-Net needs
    # 128). Subclasses set this from `configs/backbones/<alias>.yaml`; the
    # collator pads the token axis to a multiple of it.
    pad_to_multiple_of: int = 1

    # Whether this backbone takes the study's reporter construct (adapter, promoter,
    # barcode) as its context instead of genomic flank -- see `src/constructs.py`. Only
    # AlphaGenome sets it, following Murphy et al.; every other backbone keeps the
    # genomic-flank convention and is unaffected by a study's `construct` block.

    # Tokens trimmed from EACH side of the output relative to the input. Valid-conv
    # models (CNN with reduce_window) emit only central positions, so output length
    # = input length - 2 * crop_offset. Same-length models (NTv3, baseline) use 0.
    # The collator builds `central_mask` in output coordinates using this.
    crop_offset: int = 0

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        raise NotImplementedError("subclasses must implement `Backbone.__init__`")

    def nucleotides_to_tokens(self, nucleotide_length: int) -> int:
        """
        The token budget a window of `nucleotide_length` bp needs, i.e. the
        `max_length` the collator must allow.

        The inverse of `tokens_to_nucleotides`, and the identity by default:
        one token per nucleotide, correct for NTv3, the CNNs and the baseline.
        A backbone whose tokenization adds non-nucleotide tokens (gLM2's `<+>`
        element marker) must override this, or the collator truncates the window.
        """

        return nucleotide_length

    def tokens_to_nucleotides(self, token_length: int) -> int:
        """
        Nucleotide length of this backbone's per-position hidden states for an
        input of `token_length` tokens.

        The head pools at nucleotide resolution and is identical across
        backbones, so `hidden_states` MUST return this many positions. Identity
        for 1-nucleotide-per-token backbones (NTv3, the CNNs, baseline). A k-mer
        backbone overrides this AND `hidden_states` -- the latter upsampling its
        k-mer embeddings back to nucleotide resolution -- so the head and the
        collator's `central_mask` stay uniform (see `CarbonBackbone`).
        """

        return token_length

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        """
        The genomic flank `(left, right)` in bp the pipeline splices around the
        tested oligo by default, so the central positions are fully contextualized.

        Returned as a `(left, right)` pair so window models can fill their context
        window exactly (asymmetric by 1 bp when `window - oligo` is odd) with no
        padding. Valid-conv models return their receptive-field radius on each
        side. The base default is `(0, 0)` (no flank). `--flank-size` overrides
        this with a symmetric value.
        """

        del oligo_length

        return (0, 0)

    def hidden_states(
        self, module: nn.Module, input_ids: Tensor, attention_mask: Tensor,
    ) -> Tensor:
        """
        Run `module` and return per-position hidden states of shape `(B, L, D)`.

        Delegates to the module-level `default_extract_hidden`. Non-HF runtimes
        (e.g. Evo2/vortex) override this method to surface their own states.
        """

        return default_extract_hidden(module, input_ids, attention_mask)

    def apply_lora(self, config: LoRAConfig) -> None:
        """ Wrap `self.module` with PEFT in-place """

        self.module = apply_lora(self.module, config)


# Family-string -> Backbone subclass, populated by `@register_backbone` at each
# concrete subclass definition (imported at the bottom of this module).
FAMILY_TO_BACKBONE: dict[str, type[Backbone]] = {}


def register_backbone(cls: type[Backbone]) -> type[Backbone]:
    """ Register a `Backbone` subclass under its `FAMILY` for alias dispatch """

    FAMILY_TO_BACKBONE[cls.FAMILY] = cls

    return cls


def reset_backbone_weights(model: nn.Module) -> None:
    """
    Re-randomize every parameter via each submodule's `reset_parameters`.

    Standard `nn.Linear` / `nn.Embedding` / `nn.LayerNorm` all expose
    a `reset_parameters()` method that performs the layer's default
    initialization (Kaiming-uniform for Linear weights, N(0, 1) for
    Embeddings, ones+zeros for LayerNorm, etc.). Walking every module is
    enough to cover the whole backbone -- custom NTv3 modules typically
    wrap stock layers, and those get reset when we descend through them.
    """

    num_layers = 0

    for module in model.modules():
        if hasattr(module, "reset_parameters") and callable(module.reset_parameters):
            module.reset_parameters()
            num_layers += 1

    logging.getLogger(__name__).info(
        "randomized backbone weights -- %d submodules had reset_parameters", num_layers
    )


def apply_lora(model: nn.Module, config: LoRAConfig) -> nn.Module:
    """
    Inject LoRA adapters into `model` via peft. Returns the PeftModel handle.

    `peft.get_peft_model` freezes the base parameters and replaces target
    modules in place; callers should reassign their handle to the returned
    object so adapter save/load goes through the correct wrapper.
    """

    import peft

    if isinstance(config.target_modules, str):
        target = config.target_modules
    else:
        target = list(config.target_modules)

    peft_config = peft.LoraConfig(
        r=config.adapter_size,
        lora_alpha=config.alpha if config.alpha is not None else config.adapter_size,  # scaling = alpha / r = 1
        lora_dropout=config.dropout if config.dropout is not None else 0.0,
        target_modules=target,
        bias="none",
    )

    peft_model = peft.get_peft_model(model, peft_config)
    _sync_lora_conv_dilation(peft_model)
    _sync_lora_conv_self_padding(peft_model)

    return peft_model


def _sync_lora_conv_self_padding(peft_model: nn.Module) -> None:
    """
    Copy a conv's own `pad_mode` onto its LoRA branch when the conv pads inside `forward`

    The sibling of `_sync_lora_conv_dilation`, and the same class of bug. AlphaGenome's
    `StandardizedConv1d` constructs itself with `padding=0` and then applies SAME padding
    by hand in `forward` -- it has to, because weight standardization happens between the
    two -- reading `self.pad_mode` and ignoring `self.padding` entirely.

    peft builds the adapter with `type(base_layer)`, so `lora_A` is another
    `StandardizedConv1d`, but constructs it with `padding=base_layer.padding`, which is 0.
    That lands in the subclass's `padding` argument and hence in its `pad_mode`, so the
    branch does not pad: it emits `L - (k - 1)` against the base layer's `L` and the
    residual add raises `The size of tensor a (384) must match the size of tensor b (380)`.

    Setting `.padding` would not help -- the subclass never reads it. Detected by the
    `pad_mode` attribute rather than by class, so it is a no-op for every other backbone.
    """

    for module in peft_model.modules():
        base_layer = getattr(module, "base_layer", None)
        lora_A = getattr(module, "lora_A", None)

        if base_layer is None or lora_A is None:
            continue

        pad_mode = getattr(base_layer, "pad_mode", None)

        if pad_mode is None:
            continue

        for adapter_module in lora_A.values():
            if getattr(adapter_module, "pad_mode", pad_mode) != pad_mode:
                adapter_module.pad_mode = pad_mode


def _sync_lora_conv_dilation(peft_model: nn.Module) -> None:
    """
    Copy each wrapped conv's `dilation` onto its LoRA `lora_A` projection

    peft's `_ConvNd.update_layer` builds `lora_A` from the base layer's kernel_size,
    stride, padding and groups but NOT its dilation (checked against peft 0.19.1), so a
    dilated base conv and its LoRA branch emit different lengths and the residual add
    raises `The size of tensor a (N) must match the size of tensor b (M)`.

    Both dilated-conv backbones here hit this -- ChromBPNet's 8 blocks (dilation 2..256)
    and Sei's `dconv1`-`dconv5` (2, 4, 8, 16, 25). Copying dilation restores the match for
    valid and same padding alike, since peft already copied the padding: a base conv emits
    `L + 2*pad - dilation*(kernel - 1)`, and the branch now computes the same expression.
    """

    for module in peft_model.modules():
        base_layer = getattr(module, "base_layer", None)
        lora_A = getattr(module, "lora_A", None)

        if base_layer is None or lora_A is None:
            continue

        dilation = getattr(base_layer, "dilation", None)

        if dilation is None or set(dilation) == {1}:
            continue

        for adapter_module in lora_A.values():
            if hasattr(adapter_module, "dilation"):
                adapter_module.dilation = dilation


# ----------------------------------------------------------------------------
# Heads
# ----------------------------------------------------------------------------


class MeanPoolHead(nn.Module):
    """
    Mask-aware mean over the sequence axis, then a single linear projection
    to `output_dim`. The downstream task (NB log-rate, regression, etc.)
    determines how the projected vector is interpreted -- the head itself
    is task-agnostic.
    """

    def __init__(self, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, hidden: Tensor, mask: Tensor) -> Tensor:
        mask = mask.unsqueeze(-1).to(hidden.dtype)
        denom = mask.sum(dim=-2).clamp_min(1.0)
        pooled = (hidden * mask).sum(dim=-2) / denom

        return self.output_layer(pooled.to(self.output_layer.weight.dtype))


class CNNHead(nn.Module):
    """
    Position-aware head: extract the central oligo region from the input
    `hidden` via `mask`, then `Conv1d(input_dim, hidden_dim, kernel_size=L)
    -> MLP -> Linear(hidden_dim, output_dim)`. Returns `(B, output_dim)`.

    `mask` carries exactly `kernel_size` contiguous 1s per row, marking
    the tested-oligo positions. The first 1 in each row is the start; the
    next `kernel_size` positions are gathered and convolved. With a kernel
    that spans the entire extracted region, the conv collapses to a single
    summary vector per row -- equivalent to a position-specific
    `Linear(L*input_dim, hidden_dim)` but with the spatial structure made
    explicit. Strictly more expressive than mean-pool: positions don't get
    averaged away.

    A single `hidden_dim` controls the conv output channels and the MLP
    width throughout. Mirrors the `MultiHeadCNNProbe` head used for
    probing on `main`, with the per-cell `ModuleDict` of `Linear(_, 1)`s
    collapsed into a single `Linear(hidden_dim, output_dim)` so all
    output channels are produced in one forward.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        kernel_size: int,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(input_dim, hidden_dim, kernel_size=kernel_size)
        self.mlp = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, hidden: Tensor, mask: Tensor) -> Tensor:
        central = gather_central(hidden, mask, self.kernel_size)
        # Cast to conv weight dtype: under bf16 autocast `hidden` may be bf16
        # while the conv weight stays fp32 (head is unquantized).
        features = central.to(self.conv.weight.dtype).transpose(1, 2)  # (B, input_dim, L)
        features = self.conv(features).squeeze(-1)  # (B, hidden_dim)
        features = self.mlp(features)

        return self.output_layer(features)


def gather_central(hidden: Tensor, mask: Tensor, kernel_size: int) -> Tensor:
    """
    Extract a (B, kernel_size, D) slice from `hidden` using the first 1 in
    each row of `mask` as the starting position. `mask` is expected to
    have `kernel_size` contiguous 1s per row -- the tested-oligo positions.
    """

    starts = mask.argmax(dim=1)  # (B,), first index where mask is 1
    offsets = torch.arange(kernel_size, device=hidden.device)
    positions = starts.unsqueeze(1) + offsets.unsqueeze(0)  # (B, kernel_size)
    positions = positions.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])

    return hidden.gather(dim=1, index=positions)


# ----------------------------------------------------------------------------
# Head registry: map a `--head` name to a factory with a uniform keyword
# signature `(input_dim, output_dim, kernel_size, hidden_dim)`. Each factory
# uses only the arguments its head needs.
# ----------------------------------------------------------------------------

HEAD_REGISTRY: dict[str, Callable[..., nn.Module]] = {}


def register_head(name: str) -> Callable[[Callable[..., nn.Module]], Callable[..., nn.Module]]:
    """ Register a head factory under `name` for `--head` selection """

    def decorator(factory: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
        HEAD_REGISTRY[name] = factory

        return factory

    return decorator


@register_head("cnn")
def build_cnn_head(
    *, input_dim: int, output_dim: int, kernel_size: int, hidden_dim: int | None = None,
) -> nn.Module:
    head_kwargs = {} if hidden_dim is None else {"hidden_dim": hidden_dim}

    return CNNHead(input_dim=input_dim, output_dim=output_dim, kernel_size=kernel_size, **head_kwargs)


@register_head("meanpool")
def build_meanpool_head(
    *, input_dim: int, output_dim: int, kernel_size: int | None = None, hidden_dim: int | None = None,
) -> nn.Module:
    del kernel_size, hidden_dim  # mean-pool is position-agnostic and un-tunable

    return MeanPoolHead(hidden_dim=input_dim, output_dim=output_dim)


# ----------------------------------------------------------------------------
# Sequence-to-function model (test fixture; production wrapper is
# `NBSequenceModel` in `src/training.py`)
# ----------------------------------------------------------------------------


class S2FModel(nn.Module):
    """ Encoder backbone + pooled head; tokenizer attached for collate-side use """

    def __init__(
        self,
        backbone: nn.Module,
        tokenizer: Any,
        head: nn.Module,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        # Stored as a plain attribute (not an nn.Module), so state_dict / .to()
        # ignore it. Callers reach it via `model.tokenize(...)` in their
        # collate_fn.
        self.tokenizer = tokenizer

    def tokenize(self, seqs: Iterable[str]) -> dict[str, Tensor]:
        return self.tokenizer(
            list(seqs), padding=True, truncation=True, return_tensors="pt"
        )

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.head(out.last_hidden_state, attention_mask)


# ----------------------------------------------------------------------------
# Concrete backbones (subpackage; imports below depend on the names above
# being already bound in this module -- keep the order)
# ----------------------------------------------------------------------------


from reporter.models.alphagenome import AlphaGenomeBackbone
from reporter.models.baseline import (
    BASELINE_ALPHABET,
    BASELINE_PAD_TOKEN_IDX,
    BaselineEmbedding,
    EmbeddingModule,
    baseline_tokenizer,
)
from reporter.models.baseline_cnn import Baseline, BaselineCNN, baseline_cnn_tokenizer
from reporter.models.caduceus import CaduceusBackbone
from reporter.models.carbon import CarbonBackbone
from reporter.models.cnn import (
    GatedCNNBackboneAdapter,
    GatedCNNConfig,
    GatedCNNTokenizer,
    CNNBackbone,
    load_gated_cnn,
    quantize_gated_ffn,
)
from reporter.models.evo2 import Evo2Backbone
from reporter.models.dnabert2 import DNABERT2Backbone
from reporter.models.jepa_dnabert2 import JEPADNABERT2Backbone
from reporter.models.example_dna import ExampleDNABackbone
from reporter.models.gamba import ArGambaBackbone, GambaBackbone
from reporter.models.glm2 import GLM2Backbone
from reporter.models.gpn import GPNBackbone
from reporter.models.marindna import MarinDNABackbone
from reporter.models.ntv3 import NTV3Backbone, wrap_huggingface_tokenizer
from reporter.models.phylogpn import PhyloGPN1Backbone
from reporter.models.specieslm import SpeciesLMBackbone


def backbone_for_alias(alias: str) -> type[Backbone]:
    """ Return the `Backbone` subclass registered for the alias's family """

    family = resolve_backbone(alias).get("family", "hf-transformers")

    try:
        return FAMILY_TO_BACKBONE[family]
    except KeyError:
        raise KeyError(
            f"no Backbone subclass registered for family {family!r} (alias {alias!r})"
        ) from None


__all__ = [
    # ABC + helpers
    "Backbone",
    "LoRAConfig",
    "default_extract_hidden",
    "apply_lora",
    "reset_backbone_weights",
    "resolve_backbone",
    "backbone_for_alias",
    "register_backbone",
    "FAMILY_TO_BACKBONE",
    # Concrete backbones
    "NTV3Backbone",
    "CNNBackbone",
    "PhyloGPN1Backbone",
    "BaselineEmbedding",
    "CarbonBackbone",
    "MarinDNABackbone",
    "Evo2Backbone",
    "DNABERT2Backbone",
    "ExampleDNABackbone",
    "GPNBackbone",
    "CaduceusBackbone",
    "SpeciesLMBackbone",
    "AlphaGenomeBackbone",
    # Heads
    "MeanPoolHead",
    "CNNHead",
    "gather_central",
    "HEAD_REGISTRY",
    "register_head",
    "build_cnn_head",
    "build_meanpool_head",
    # Sequence-to-function fixture
    "S2FModel",
    # Tokenizers / adapters
    "GatedCNNTokenizer",
    "GatedCNNBackboneAdapter",
    "GatedCNNConfig",
    "baseline_tokenizer",
    "BASELINE_ALPHABET",
    "BASELINE_PAD_TOKEN_IDX",
    "EmbeddingModule",
    "wrap_huggingface_tokenizer",
    "load_gated_cnn",
    "quantize_gated_ffn",
]
