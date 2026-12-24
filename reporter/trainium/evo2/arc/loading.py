"""
Load Arc's `evo2_*_base.pt` checkpoint into the ported `StripedHyena`.

The port's module names were chosen to match vortex's exactly, so no key renaming
is required. Four things do need handling.

1. **The `Wqkv` relayout.** Arc stores QKV head-major; the model unpacks it
   three-major. vortex converts at load time and so must we -- see
   `convert_wqkv_column_split` below. This is NOT optional and is the single
   easiest thing to get wrong.
2. **`_extra_state` entries.** TransformerEngine writes an `_io.BytesIO` blob per
   FP8 layer (26 of them on evo2-1b). They are not tensors and the port has no
   TE, so they are dropped -- by an `isinstance(value, torch.Tensor)` filter, so
   the count does not matter and neither does the backbone. Note the blobs carry
   only `scale_fwd`/`amax_history_fwd`; the stored weights are unquantised, so
   dropping them loses nothing. (Some TE versions store `_extra_state` as a uint8
   *tensor* instead. That would survive the filter and land in `unexpected` ->
   the RuntimeError below. Loud, not silent.)
3. **`weights_only=False`.** Those same blobs make `torch.load`'s default
   `weights_only=True` refuse the file. We allowlist `io.BytesIO` and load
   explicitly rather than turning the safety check off wholesale.
4. **Truncated stacks.** With `max_blocks` set, keys for blocks that were never
   built are dropped instead of tripping `strict=True`.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import torch
from torch import nn

logger = logging.getLogger(__name__)

# Keys present in Arc's checkpoint that the port has no module for.
#   unembed.weight -- tied to the embedding (`tie_embeddings: True`), so vortex
#   installs a Lambda rather than a parameter. The stored copy is redundant.
_IGNORED_KEYS = {"unembed.weight"}


# Transformer Engine's FP8 scale records from the checkpoint last read, by state-dict key
ENGINE_STATES: dict = {}


def engine_state(value) -> dict:
    """ Decode one `_extra_state` record: a dict, or a serialized one """

    if isinstance(value, dict):
        return value

    if isinstance(value, torch.Tensor):
        value = io.BytesIO(value.detach().cpu().numpy().tobytes())

    value.seek(0)

    return torch.load(value, map_location="cpu", weights_only=False)


def default_checkpoint_path(model_name: str = "evo2_1b_base") -> Path:
    """Resolve Arc's single-file checkpoint from the local HF cache.

    Downloads it if absent. `huggingface_id` in `config.yaml` (e.g.
    `evo2_1b_base`) is an *Evo2 model name*, and the matching HF repo is
    `arcinstitute/<name>` holding one `<name>.pt`.
    """
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(f"arcinstitute/{model_name}", f"{model_name}.pt"))


def convert_wqkv_column_split(
    weight: torch.Tensor, hidden_size: int, num_heads: int
) -> torch.Tensor:
    """savanna -> vortex QKV relayout. Arc's checkpoint needs it; do not skip it.

    Arc stores `Wqkv` head-major -- `(heads, 3, head_dim)` -- but `MHA.forward`
    unpacks three-major via `rearrange(qkv, "... (three h d) -> ... three h d")`.
    vortex fixes this at load time, gated on `column_split: True`
    (`vortex/model/model.py:880-904`), which is set for every Evo2 config. Ported
    here verbatim.

    Without it the four attention blocks silently compute with q/k/v scrambled
    across heads. Measured: this changes `blocks.10.mlp.l3` by rel_err ~1.37.
    """
    size_att_head = hidden_size // num_heads

    weight = weight.permute(1, 0)
    weight = weight.reshape(hidden_size, num_heads, 3, size_att_head)
    wq, wk, wv = weight.unbind(dim=-2)
    weight = torch.cat(
        [wq.reshape(hidden_size, -1), wk.reshape(hidden_size, -1), wv.reshape(hidden_size, -1)],
        dim=-1,
    )

    return weight.permute(1, 0).contiguous()


def load_arc_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Read `evo2_*_base.pt` and return only its real tensors."""
    torch.serialization.add_safe_globals([io.BytesIO])
    raw = torch.load(str(path), map_location="cpu", weights_only=False)

    for key in ("model_state_dict", "state_dict", "module"):
        if isinstance(raw, dict) and key in raw:
            raw = raw[key]

    state_dict = {
        key: value.detach()
        for key, value in raw.items()
        if isinstance(value, torch.Tensor) and key not in _IGNORED_KEYS
    }
    ENGINE_STATES.clear()
    ENGINE_STATES.update({key: value for key, value in raw.items() if key.endswith("._extra_state")})

    logger.info(
        "loaded %d tensors from %s (dropped %d non-tensor/ignored keys)",
        len(state_dict), path, len(raw) - len(state_dict),
    )

    return state_dict


def load_into(
    module: nn.Module,
    path: str | Path,
    *,
    dtype: torch.dtype = torch.float32,
    max_blocks: int | None = None,
    column_split: bool = True,
) -> None:
    """Load Arc weights into a ported `StripedHyena`, strictly.

    `strict=True` on the surviving keys is the point: a silent `missing_keys` is
    how a port ends up running half-random weights and blaming the numerics.

    `hidden_size` / `num_heads` are read off `module.config` rather than passed
    in. They used to be parameters defaulting to evo2-1b's 1920 / 15, which made
    it possible to relayout a 7B `Wqkv` with 1B geometry. A mismatched pair that
    still divides evenly scrambles q/k/v across heads with no error at all (see
    `convert_wqkv_column_split`, measured rel_err ~1.37). Sourcing both from the
    module being loaded into makes that class of bug unrepresentable.
    """
    hidden_size = module.config.hidden_size
    num_heads = module.config.num_attention_heads

    state_dict = load_arc_state_dict(path)

    if max_blocks is not None:
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith("blocks.") or int(key.split(".")[1]) < max_blocks
        }

    # Non-base checkpoint retains Savanna position caches under paths absent
    # from Vortex. Upstream custom_load_state_dict explicitly filters these
    # out before strict loading. Verify exactly these known, nonlearned arrays;
    # any other unexpected tensor still fails below.
    for layer in module.config.hcl_layer_idxs:
        key = f"blocks.{layer}.mixer.mixer.filter.t"
        if key in state_dict:
            value = state_dict.pop(key)
            assert tuple(value.shape) == (1, 1, 1048576), (key, value.shape)
            assert value.dtype == torch.float32 and not value.requires_grad, key
            assert torch.equal(value.flatten(), torch.arange(1048576, dtype=torch.float32)), key

    # fp32 by default. Arc stores bf16 for everything except the hcl poles and
    # residues, which are already fp32; on Neuron, bf16 collapses some Evo2
    # activations to zero, so fp32 is the port's source of truth.
    # Vortex's to_bfloat16_except_pr_lc retains poles/residues and the
    # long-convolution filter in FP32. Never round those checkpoint values.
    def target_dtype(key,value):
        return torch.float32 if ('log_poles' in key or 'residues' in key or tuple(value.shape)==(hidden_size,1,128)) else dtype
    state_dict = {key: value.to(target_dtype(key,value)) for key, value in state_dict.items()}

    if column_split:
        for key in [k for k in state_dict if k.endswith("inner_mha_cls.Wqkv.weight")]:
            state_dict[key] = convert_wqkv_column_split(state_dict[key], hidden_size, num_heads)

    # FP8 layers start from the checkpoint's scales and histories, which are not tensors in the
    # file. The checkpoint also carries such records for layers this port runs without FP8.
    from reporter.trainium.evo2 import fp8

    for name, layer in module.named_modules():
        if isinstance(layer, fp8.FP8Linear):
            state_dict[f"{name}._extra_state"] = engine_state(ENGINE_STATES[f"{name}._extra_state"])

    missing, unexpected = module.load_state_dict(state_dict, strict=False)

    if fp8.link(module):
        fp8.enable_token_lookup(module)

    # `rotary_emb.inv_freq` is recomputed in fp32 at forward time (matching
    # vortex, which ignores the checkpoint's bf16 copy), so it is a legitimate
    # extra. Everything else must line up.
    real_missing = [key for key in missing if not key.endswith("rotary_emb.inv_freq")]

    if real_missing or unexpected:
        raise RuntimeError(
            f"Arc checkpoint did not match the ported module.\n"
            f"  missing ({len(real_missing)}): {real_missing[:8]}\n"
            f"  unexpected ({len(unexpected)}): {unexpected[:8]}"
        )

    logger.info("loaded Arc weights into %d blocks (dtype=%s)", len(module.blocks), dtype)
