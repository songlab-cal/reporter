"""
Inference-only rebuild of ArGamba (`micanonsens/argamba-*-step44000`)

ArGamba is the autoregressive half of the Gamba family: a Jamba trunk (interleaved Mamba,
attention and mixture-of-experts blocks) trained on the human genome with next-token
prediction plus current-evolutionary-rate prediction over Zoonomia 241-mammal PhyloP.

The upstream `modeling_gamba.py` is not usable as shipped. It rebuilds the trunk through
`AutoConfig.from_pretrained("ai21labs/Jamba-v0.1", trust_remote_code=True)`, which needs
network access and executes third-party code at load time, and it imports
`evodiff.utils.Tokenizer` solely to compute a `pad_id` that its callee then ignores. Both are
avoided here: `JAMBA_BASE_CONFIG` pins the exact Jamba-v0.1 field set the upstream loader
merges over, and the trunk is built from the transformers-native `JambaForCausalLM`. That
reconstruction is verified rather than assumed -- `tests/test_argamba_config.py` checks the
rebuilt parameter set against the published checkpoint's 319 tensors, names and shapes both.

Only the inference path is reproduced. Upstream's training-time forward returns cross-entropy
and Gaussian-NLL losses over packed `(B, 2, T)` source/target tensors; the benchmark reads the
trunk hidden state and discards every pretraining head, so those losses are omitted. Parameter
names still mirror the checkpoint exactly, so the state dict loads without remapping.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from transformers import AutoModelForCausalLM
from transformers.models.jamba import JambaConfig

# ai21labs/Jamba-v0.1 config.json, pinned. Upstream reads this from the Hub and overlays the
# checkpoint's `model_config` on top; the fields ArGamba does not override (the mixture-of-experts
# and attention layer periods above all) decide the block layout, so they must not drift with
# whatever the Hub serves. `auto_map` and `architectures` are dropped -- they only exist to route
# the remote-code loader we are replacing.
JAMBA_BASE_CONFIG: dict[str, Any] = {
    "attention_dropout": 0.0,
    "attn_layer_offset": 4,
    "attn_layer_period": 8,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "expert_layer_offset": 1,
    "expert_layer_period": 2,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 14336,
    "mamba_conv_bias": True,
    "mamba_d_conv": 4,
    "mamba_d_state": 16,
    "mamba_dt_rank": 256,
    "mamba_expand": 2,
    "mamba_proj_bias": False,
    "max_position_embeddings": 262144,
    "model_type": "jamba",
    "num_attention_heads": 32,
    "num_experts": 16,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "num_logits_to_keep": 1,
    "output_router_logits": False,
    "pad_token_id": 0,
    "rms_norm_eps": 1e-06,
    "router_aux_loss_coef": 0.001,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "use_cache": True,
    "use_mamba_kernels": True,
    "vocab_size": 65536,
}

# Which heads each training task carries. `dual` trains both, so both tensors are in its
# checkpoint; loading the wrong pair would leave randomly initialised weights in place.
TRAINING_TASK_TO_HEADS: dict[str, tuple[str, ...]] = {
    "dual": ("lm_head", "scaling_head"),
    "seq_only": ("lm_head",),
    "cons_only": ("scaling_head",),
}


def mamba_kernels_are_available() -> bool:
    """ Whether both fused-kernel packages transformers' Jamba requires can actually be imported """

    try:
        from transformers.utils.import_utils import (
            is_causal_conv1d_available,
            is_mamba_ssm_available,
        )
    except ImportError:
        return False

    return bool(is_mamba_ssm_available() and is_causal_conv1d_available())


def build_jamba_config(model_config: dict[str, Any], *,
        use_mamba_kernels: bool | None = None) -> JambaConfig:
    """ Jamba trunk config: the pinned Jamba-v0.1 fields with the checkpoint's overrides on top """

    merged_dict = {**JAMBA_BASE_CONFIG, **{key: value for key, value in model_config.items()
        if key != "pretrained"}}

    # The checkpoint asks for the fused Mamba kernels, and transformers' Jamba RAISES rather than
    # degrading when they are missing. Keying the default on CUDA alone would therefore kill every
    # job on a GPU node whose environment lacks mamba_ssm / causal_conv1d, so probe for the kernels
    # themselves; without them we take the naive scan, which is equivalent and only slower.
    if use_mamba_kernels is None:
        use_mamba_kernels = torch.cuda.is_available() and mamba_kernels_are_available()

    merged_dict["use_mamba_kernels"] = use_mamba_kernels

    return JambaConfig.from_dict(merged_dict)


class ArGambaModel(nn.Module):
    """
    ArGamba trunk plus its pretraining heads, named to match the published state dict

    `forward` returns the per-position hidden state under `representation`, alongside whichever
    pretraining logits the checkpoint's training task defines. Attention masking is not applied:
    the trunk is causal and the benchmark's collator masks padding downstream.
    """

    def __init__(self, config: dict[str, Any], *, use_mamba_kernels: bool | None = None) -> None:
        super().__init__()

        training_task = config.get("training_task", "dual")
        assert training_task in TRAINING_TASK_TO_HEADS, f"unknown training_task {training_task!r}"

        jamba_config = build_jamba_config(config["model_config"], use_mamba_kernels=use_mamba_kernels)
        hidden_size = jamba_config.hidden_size
        vocab_size = jamba_config.vocab_size

        self.training_task = training_task
        self.hidden_size = hidden_size
        # `.model` is the Jamba body; upstream discards the causal-LM wrapper's own head and
        # keeps a separately trained `lm_head`, so we take the body only.
        self.embedder = AutoModelForCausalLM.from_config(jamba_config).model
        self.seq_embedding = nn.Embedding(vocab_size, hidden_size)
        head_name_tuple = TRAINING_TASK_TO_HEADS[training_task]

        if "lm_head" in head_name_tuple:
            self.lm_head = nn.Linear(hidden_size, vocab_size)

        if "scaling_head" in head_name_tuple:
            self.scaling_head = nn.Linear(hidden_size, 2)

    def forward(self, input_ids: Tensor) -> dict[str, Tensor]:

        hidden_state = self.embedder(inputs_embeds=self.seq_embedding(input_ids))["last_hidden_state"]
        output_dict = {"representation": hidden_state}

        if hasattr(self, "lm_head"):
            output_dict["seq_logits"] = self.lm_head(hidden_state)

        if hasattr(self, "scaling_head"):
            output_dict["scaling_logits"] = self.scaling_head(hidden_state)

        return output_dict


def fuse_expert_tensors(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """
    Stack per-expert mixture-of-experts weights into the 3D layout transformers 5 expects

    transformers 4.x gave each expert its own `experts.<i>.{gate,up,down}_proj` modules; from 5.x
    `JambaExperts` holds one `gate_up_proj` of `(num_experts, 2 * intermediate, hidden)` and one
    `down_proj` of `(num_experts, hidden, intermediate)`. ArGamba's checkpoint predates the change,
    so it ships the per-expert form and loads as-is only under the older layout.

    The concatenation order is not arbitrary: the forward does `linear(x, gate_up_proj[e])` and
    then `.chunk(2, dim=-1)`, taking the first half as the gate, so gate rows must precede up rows.
    Swapping them loads cleanly and silently computes the wrong activation.
    """

    import re

    expert_key_pattern = re.compile(r"^(?P<prefix>.*\.experts)\.(?P<index>\d+)\.(?P<proj>\w+)\.weight$")
    prefix_to_expert_dict: dict[str, dict[int, dict[str, Tensor]]] = {}
    fused_state_dict: dict[str, Tensor] = {}

    for key, tensor in state_dict.items():
        match = expert_key_pattern.match(key)

        if match is None:
            fused_state_dict[key] = tensor
            continue

        index_to_proj_dict = prefix_to_expert_dict.setdefault(match["prefix"], {})
        index_to_proj_dict.setdefault(int(match["index"]), {})[match["proj"]] = tensor

    for prefix, index_to_proj_dict in prefix_to_expert_dict.items():
        index_list = sorted(index_to_proj_dict)

        assert index_list == list(range(len(index_list))), f"{prefix}: expert indices {index_list}"

        fused_state_dict[f"{prefix}.gate_up_proj"] = torch.stack([
            torch.concat([index_to_proj_dict[index]["gate_proj"],
                index_to_proj_dict[index]["up_proj"]], dim=0)
            for index in index_list])
        fused_state_dict[f"{prefix}.down_proj"] = torch.stack([
            index_to_proj_dict[index]["down_proj"] for index in index_list])

    return fused_state_dict


def load_argamba(huggingface_id: str, *, revision: str | None = None,
        dtype: torch.dtype | None = None, use_mamba_kernels: bool | None = None) -> ArGambaModel:
    """ Build the trunk from the checkpoint's config.json and load its safetensors weights """

    import json
    from pathlib import Path

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    config_path = hf_hub_download(huggingface_id, "config.json", revision=revision)
    config = json.loads(Path(config_path).read_text())
    model = ArGambaModel(config, use_mamba_kernels=use_mamba_kernels)

    weights_path = hf_hub_download(huggingface_id, "model.safetensors", revision=revision)
    state_dict = load_file(weights_path)

    # Which mixture-of-experts layout this transformers version builds decides which form of the
    # checkpoint loads. Detect it from the model rather than pinning a version.
    if any(key.endswith("experts.gate_up_proj") for key in model.state_dict()):
        state_dict = fuse_expert_tensors(state_dict)

    missing_key_list, unexpected_key_list = model.load_state_dict(state_dict, strict=False)

    assert not missing_key_list, f"{huggingface_id}: uninitialised weights {missing_key_list[:5]}"
    assert not unexpected_key_list, f"{huggingface_id}: unused checkpoint tensors {unexpected_key_list[:5]}"

    if dtype is not None:
        model = model.to(dtype)

    return model
