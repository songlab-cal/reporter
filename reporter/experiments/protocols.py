"""Explicit adaptation and persistence shared by experiments and examples."""

from __future__ import annotations

import copy
import hashlib
import io
from pathlib import Path

import torch


def configure(backbone, head, protocol):
    """Return the exact trainable parameter inventory; fail on no-op adapters."""
    name = protocol["name"]
    if name not in {"frozen", "lora", "full", "scratch"}:
        raise ValueError(f"Unknown adaptation protocol {name}")
    if protocol.get("quantize", False) and name != "lora":
        raise ValueError("Quantized training requires LoRA")
    backbone.module.requires_grad_(name in {"full", "scratch"})
    if name == "lora":
        from reporter.models import LoRAConfig

        targets = protocol.get("target_modules")
        if not targets:
            raise ValueError("LoRA target modules must be declared explicitly")
        backbone.apply_lora(
            LoRAConfig(
                adapter_size=protocol["lora_rank"],
                alpha=protocol.get("lora_alpha", protocol["lora_rank"]),
                dropout=protocol.get("lora_dropout", 0.0),
                target_modules=targets if isinstance(targets, str) else tuple(targets),
            )
        )
        trainable = [n for n, p in backbone.module.named_parameters() if p.requires_grad]
        if not trainable or not any("lora_" in n for n in trainable):
            raise ValueError("Backbone did not create trainable LoRA adapters")
        if any("lora_" not in n for n in trainable):
            raise ValueError("Unexpected trainable base parameter in LoRA protocol")
    head.requires_grad_(True)
    inventory = {
        "backbone." + n: p.numel() for n, p in backbone.module.named_parameters() if p.requires_grad
    }
    inventory.update(
        {"head." + n: p.numel() for n, p in head.named_parameters() if p.requires_grad}
    )
    return inventory


def state_digest(module):
    """Hash actual initialization, including model buffers, without one giant copy."""
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if name == "_extra_state" or name.endswith("._extra_state"):
            owner = module.get_submodule(name.rpartition(".")[0])
            if hasattr(owner, "fp8_meta"):
                from reporter.experiments.state_fingerprint import transformer_engine_state_digest

                h.update(f"{name}:transformer_engine_content_v1:".encode())
                h.update(transformer_engine_state_digest(value).encode())
                continue
        if not isinstance(value, torch.Tensor):
            buffer = io.BytesIO()
            torch.save(value, buffer)
            h.update(name.encode())
            h.update(buffer.getvalue())
            continue
        value = value.detach().cpu().contiguous()
        h.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def model_state(model, protocol):
    """Save adapters/head/buffers for LoRA, head/buffers for frozen, all for full/scratch."""
    state = model.state_dict()
    if protocol in {"full", "scratch"}:
        names = set(state)
    elif protocol in {"frozen", "lora"}:
        names = {n for n, p in model.named_parameters() if p.requires_grad}
        # Derived buffers (e.g. rotary frequencies) can be registered with
        # persistent=False and are deliberately absent from state_dict().
        names.update(n for n, _ in model.named_buffers() if n in state)
        # Transformer Engine persists mutable FP8 scaling metadata through
        # get_extra_state(), not named_buffers(). Exact resume needs it too.
        names.update(n for n in state if n == "_extra_state" or n.endswith("._extra_state"))
    else:
        raise ValueError(protocol)
    return {
        n: state[n].detach().cpu().clone()
        if isinstance(state[n], torch.Tensor)
        else copy.deepcopy(state[n])
        for n in sorted(names)
    }


def restore_model(model, state, protocol):
    expected = set(model_state(model, protocol))
    # Some backbones register persistent caches as None and populate them on
    # their first forward. PyTorch omits None buffers from state_dict(), so a
    # fresh model needs those registered buffers materialized before loading a
    # checkpoint written after training (for example NTv3's rotary caches).
    lazy_buffers = {}
    for name in set(state) - expected:
        module_name, _, buffer_name = name.rpartition(".")
        try:
            module = model.get_submodule(module_name)
        except AttributeError:
            continue
        if (
            buffer_name in module._buffers
            and module._buffers[buffer_name] is None
            and buffer_name not in module._non_persistent_buffers_set
            and isinstance(state[name], torch.Tensor)
        ):
            lazy_buffers[name] = (module, buffer_name)
    missing = expected - set(state)
    unexpected = set(state) - expected - lazy_buffers.keys()
    if missing or unexpected:
        raise ValueError(
            "Saved state does not match the declared adaptation protocol: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    for name, (module, buffer_name) in lazy_buffers.items():
        reference = next(module.parameters(), None)
        if reference is None:
            reference = next(module.buffers(), None)
        if reference is None:
            reference = next(model.parameters(), None)
        device = reference.device if reference is not None else state[name].device
        module.register_buffer(buffer_name, torch.empty_like(state[name], device=device))
    model.load_state_dict(state, strict=protocol in {"full", "scratch"})


def save_torch(path: Path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)
