"""Small training/validation-only adapter check; does not create a benchmark run."""

import gc
import tempfile
from pathlib import Path

import torch

from reporter.config import use_config
from reporter.experiments.configuration import validate_resolved
from reporter.experiments.engine import _autocast, build
from reporter.experiments.protocols import model_state, restore_model, save_torch


def validate_model(spec):
    validate_resolved(spec)
    protocol = spec["protocol"]["name"]
    with use_config(spec["settings"]), tempfile.TemporaryDirectory(prefix="reporter-model-check-") as tmp:
        model, schema, collate, dataset, device, inventory = build(spec)
        count = min(4, spec["training"]["batch_size"])

        def batch_for(split):
            rows = dataset(split)
            return {
                key: value.to(device)
                for key, value in collate([rows[i] for i in range(min(count, len(rows)))]).items()
            }

        training = batch_for("training")
        validation = batch_for("validation")
        for batch in (training, validation):
            if not (batch["central_mask"].sum(1) == schema.oligo_length).all():
                raise ValueError("Central mask does not cover the assayed sequence")
        model.train()
        if protocol == "frozen":
            model.backbone.eval()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=spec["training"]["lr"]
        )
        with _autocast(spec, device):
            loss = model(**training)["loss"]
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        gradients = {}
        for name, parameter in model.named_parameters():
            grad = parameter.grad
            if not parameter.requires_grad and grad is not None:
                raise ValueError(f"Frozen parameter received a gradient: {name}")
            if grad is not None:
                if not torch.isfinite(grad).all():
                    raise ValueError(f"Nonfinite gradient: {name}")
                gradients[name] = bool(torch.count_nonzero(grad))
            elif parameter.requires_grad and "lora_" in name:
                raise ValueError(f"LoRA parameter bypassed by forward: {name}")
        for prefix in (["head."] if protocol == "frozen" else ["head.", "backbone."]):
            if not any(nonzero for name, nonzero in gradients.items() if name.startswith(prefix)):
                raise ValueError(f"No nonzero gradient for {prefix.rstrip('.')}")
        optimizer.step()
        model.eval()
        with torch.no_grad(), _autocast(spec, device):
            before = model(**validation)["log_rate"].detach().float().cpu()
        expected_shape = (validation["input_ids"].shape[0], schema.num_outputs)
        if tuple(before.shape) != expected_shape or not torch.isfinite(before).all():
            raise ValueError("Invalid validation prediction shape or values")
        checkpoint = Path(tmp) / "model.pt"
        save_torch(checkpoint, model_state(model, protocol))
        del optimizer, model, loss
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        restored, _, _, _, _, _ = build(spec)
        restore_model(restored, torch.load(checkpoint, map_location="cpu", weights_only=False), protocol)
        restored.eval()
        with torch.no_grad(), _autocast(spec, device):
            after = restored(**validation)["log_rate"].detach().float().cpu()
        torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)
    return {
        "status": "passed", "run_id": spec["run_id"], "code_id": spec["code_id"],
        "dataset_id": spec["dataset_id"], "task": spec["task"], "backbone": spec["backbone"],
        "kind": schema.kind, "protocol": protocol, "device": device,
        "training_examples": training["input_ids"].shape[0],
        "validation_examples": before.shape[0], "prediction_shape": list(before.shape),
        "checkpoint_reload_matches": True, "trainable_count": inventory["trainable_count"],
        "nonzero_gradients": [name for name, nonzero in gradients.items() if nonzero],
        "scope": "One diagnostic optimizer step; training and validation only; not a benchmark result.",
    }
