"""
Contract for the vendored ArGamba rebuild

The risk this file covers is specific. ArGamba's published loader reconstructs its Jamba trunk
from `ai21labs/Jamba-v0.1` over the network with `trust_remote_code=True`; we replaced that with
a pinned config dict, so the architecture is now ours to get wrong. A drifted mixture-of-experts
or attention period still builds a model and still loads most tensors -- it just silently is not
the pretrained network. The slow tests therefore compare the rebuilt parameter set against the
published checkpoint tensor by tensor, and check that token ids mean what we assume.

The weight-dependent tests are `slow`: they download a 266 MB checkpoint.
"""

from __future__ import annotations

import pytest
import torch

from reporter.config import load_config
from reporter.models.vendored.argamba.modeling_argamba import (
    JAMBA_BASE_CONFIG,
    TRAINING_TASK_TO_HEADS,
    build_jamba_config,
)

ARGAMBA_ALIAS = "argamba_dual"
ARGAMBA_REPO = "micanonsens/argamba-dual-step44000"

# The checkpoint's own `model_config`, restated so a config test needs no network.
ARGAMBA_MODEL_CONFIG = {
    "hidden_size": 512,
    "intermediate_size": 512,
    "num_hidden_layers": 8,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "use_mamba_kernels": True,
    "mamba_d_state": 16,
    "mamba_d_conv": 4,
    "mamba_expand": 2,
    "mamba_dt_rank": "auto",
    "output_router_logits": True,
    "use_cache": False,
    "vocab_size": 40,
    "pad_token_id": 30,
    "bos_token_id": 29,
    "eos_token_id": 27,
}


def test_alias_has_pinned_model_settings():
    """ A backbone with no batch profile dies ~40s into every sweep job, looking like a fast pass """

    config = load_config()
    block = config["backbones"][ARGAMBA_ALIAS]

    assert block["family"] == "argamba"
    assert block["huggingface_id"] == ARGAMBA_REPO
    assert block["context_size"] == 2048


def test_jamba_base_config_pins_the_layer_periods():
    """
    The periods decide which of the 8 blocks are attention and which are mixture-of-experts

    ArGamba's `model_config` overrides neither, so they come from the pinned Jamba-v0.1 fields.
    Wrong values shift the block layout and the checkpoint no longer describes the same network.
    """

    assert JAMBA_BASE_CONFIG["attn_layer_period"] == 8
    assert JAMBA_BASE_CONFIG["attn_layer_offset"] == 4
    assert JAMBA_BASE_CONFIG["expert_layer_period"] == 2
    assert JAMBA_BASE_CONFIG["expert_layer_offset"] == 1
    assert JAMBA_BASE_CONFIG["num_experts"] == 16
    assert JAMBA_BASE_CONFIG["num_experts_per_tok"] == 2


def test_checkpoint_overrides_win_over_the_pinned_base():
    config = build_jamba_config(ARGAMBA_MODEL_CONFIG)

    assert config.hidden_size == 512
    assert config.num_hidden_layers == 8
    assert config.vocab_size == 40
    # `auto` resolves to ceil(hidden_size / 16); the checkpoint's dt_proj is built at that width.
    assert config.mamba_dt_rank == 32
    # Untouched by the checkpoint, so inherited from the pinned base.
    assert config.num_experts == 16


def test_mamba_kernels_default_to_what_is_actually_importable():
    """
    Jamba raises rather than degrading when the fused kernels are absent

    So the default cannot key on CUDA alone: a GPU node without `mamba_ssm` would fail every job
    at forward time. It must require the packages to import as well.
    """

    from reporter.models.vendored.argamba.modeling_argamba import mamba_kernels_are_available

    assert build_jamba_config(ARGAMBA_MODEL_CONFIG,
        use_mamba_kernels=False).use_mamba_kernels is False
    assert build_jamba_config(ARGAMBA_MODEL_CONFIG,
        use_mamba_kernels=True).use_mamba_kernels is True

    expected = torch.cuda.is_available() and mamba_kernels_are_available()
    assert build_jamba_config(ARGAMBA_MODEL_CONFIG).use_mamba_kernels == expected


def test_lora_targets_match_real_module_names():
    """
    The configured regex must hit the trunk's projections and miss the expert FFNs

    A LoRA pattern that matches nothing trains the head alone, which still produces a run and a
    number -- so this is checked against the checkpoint's real module names, not eyeballed.
    """

    import re

    config = load_config()
    pattern = re.compile(config["backbones"][ARGAMBA_ALIAS]["lora_target_modules"])

    should_match_list = [
        "embedder.layers.0.mamba.in_proj", "embedder.layers.3.mamba.x_proj",
        "embedder.layers.5.mamba.dt_proj", "embedder.layers.7.mamba.out_proj",
        "embedder.layers.4.self_attn.q_proj", "embedder.layers.4.self_attn.k_proj",
        "embedder.layers.4.self_attn.v_proj", "embedder.layers.4.self_attn.o_proj",
    ]
    should_miss_list = [
        "embedder.layers.1.feed_forward.experts.0.gate_proj",
        "embedder.layers.1.feed_forward.experts.15.down_proj",
        "embedder.layers.1.feed_forward.router",
        "embedder.layers.0.mamba.conv1d", "lm_head", "scaling_head", "seq_embedding",
    ]

    for name in should_match_list:
        assert pattern.match(name), name

    for name in should_miss_list:
        assert not pattern.match(name), name


def test_expert_fusion_stacks_gate_before_up():
    """
    The fused `gate_up_proj` must carry gate rows first, then up rows

    `JambaExperts.forward` chunks the projection output in half and treats the first half as the
    gate. Reversing the concatenation still produces correctly shaped tensors that load without
    complaint -- the model just computes `act(up) * gate` forever after.
    """

    from reporter.models.vendored.argamba.modeling_argamba import fuse_expert_tensors

    hidden, intermediate, num_experts = 4, 3, 2
    prefix = "embedder.layers.1.feed_forward.experts"
    state_dict = {"embedder.layers.1.feed_forward.router.weight": torch.zeros(num_experts, hidden)}

    for index in range(num_experts):
        state_dict[f"{prefix}.{index}.gate_proj.weight"] = torch.full((intermediate, hidden), float(index))
        state_dict[f"{prefix}.{index}.up_proj.weight"] = torch.full((intermediate, hidden), 10.0 + index)
        state_dict[f"{prefix}.{index}.down_proj.weight"] = torch.full((hidden, intermediate), 20.0 + index)

    fused_dict = fuse_expert_tensors(state_dict)

    assert fused_dict[f"{prefix}.gate_up_proj"].shape == (num_experts, 2 * intermediate, hidden)
    assert fused_dict[f"{prefix}.down_proj"].shape == (num_experts, hidden, intermediate)
    # Untouched tensors pass through, and the per-expert keys are consumed.
    assert "embedder.layers.1.feed_forward.router.weight" in fused_dict
    assert not [key for key in fused_dict if key.startswith(f"{prefix}.0.")]

    for index in range(num_experts):
        gate_up = fused_dict[f"{prefix}.gate_up_proj"][index]

        assert torch.equal(gate_up[:intermediate], torch.full((intermediate, hidden), float(index)))
        assert torch.equal(gate_up[intermediate:], torch.full((intermediate, hidden), 10.0 + index))


def test_training_task_decides_which_heads_exist():
    assert TRAINING_TASK_TO_HEADS["dual"] == ("lm_head", "scaling_head")
    assert TRAINING_TASK_TO_HEADS["seq_only"] == ("lm_head",)
    assert TRAINING_TASK_TO_HEADS["cons_only"] == ("scaling_head",)


@pytest.mark.slow
def test_rebuild_covers_every_checkpoint_tensor():
    """
    Every published tensor is consumed and none is left at random init

    `load_argamba` asserts this internally; the point here is that it holds for the real
    checkpoint, which is the only evidence that the pinned config rebuilds the true architecture.
    """

    from reporter.models.vendored.argamba import load_argamba

    model = load_argamba(ARGAMBA_REPO, dtype=torch.float32, use_mamba_kernels=False)
    num_params = sum(param.numel() for param in model.parameters())

    assert model.hidden_size == 512
    assert model.training_task == "dual"
    assert 66_000_000 < num_params < 67_000_000, num_params

    # Whichever mixture-of-experts layout this transformers version builds, every expert weight
    # must have come from the checkpoint. A fusion that silently no-ops leaves these at init.
    for name, param in model.named_parameters():
        if "experts" in name:
            assert param.abs().sum() > 0, name


@pytest.mark.slow
def test_forward_returns_nucleotide_resolution_hidden_states():
    from reporter.models.vendored.argamba import load_argamba

    model = load_argamba(ARGAMBA_REPO, dtype=torch.float32, use_mamba_kernels=False).eval()
    input_ids = torch.randint(0, 4, (2, 64))

    with torch.no_grad():
        output_dict = model(input_ids)

    assert output_dict["representation"].shape == (2, 64, 512)
    assert output_dict["seq_logits"].shape == (2, 64, 40)
    assert output_dict["scaling_logits"].shape == (2, 64, 2)


@pytest.mark.slow
def test_token_ids_mean_what_the_shared_tokenizer_says():
    """
    Each homopolymer's next-token prediction is its own base

    ArGamba ships an alphabet list but no id map, and its config quotes pad/bos/eos ids from the
    training harness's larger vocabulary, so `id = index in the 12-symbol alphabet` is an
    inference. Under a shifted map the model would confidently predict the wrong base here.
    """

    from reporter.models.gamba import GAMBA_CHAR_TO_ID, make_gamba_tokenizer
    from reporter.models.vendored.argamba import load_argamba

    model = load_argamba(ARGAMBA_REPO, dtype=torch.float32, use_mamba_kernels=False).eval()
    tokenize = make_gamba_tokenizer()

    for base in "ACGT":
        input_ids = tokenize([base * 64])

        with torch.no_grad():
            predicted_id = model(input_ids)["seq_logits"][0, -1].argmax().item()

        assert predicted_id == GAMBA_CHAR_TO_ID[base], base
