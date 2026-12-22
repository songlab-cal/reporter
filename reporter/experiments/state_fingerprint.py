"""Content fingerprints for Transformer Engine's serialized tensor metadata."""

import dataclasses
import enum
import hashlib
import io
import json
import pickle

import torch


def _content(value):
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        return {"tensor": str(tensor.dtype), "shape": list(tensor.shape),
                "sha256": hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    if isinstance(value, enum.Enum):
        return {"enum": type(value).__module__ + "." + type(value).__qualname__, "name": value.name}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"class": type(value).__module__ + "." + type(value).__qualname__,
                "fields": {field.name: _content(getattr(value, field.name)) for field in dataclasses.fields(value)}}
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Extra-state dictionary keys must be strings")
        return {"dict": {key: _content(item) for key, item in value.items()}}
    if isinstance(value, (tuple, list)):
        return {type(value).__name__: [_content(item) for item in value]}
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return {"float": value.hex()}
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    raise TypeError(f"Unsupported extra-state value: {type(value).__module__}.{type(value).__qualname__}")


def transformer_engine_state_digest(value):
    """Hash metadata values, not pickle's transient tensor-storage identities.

    This accepts the trusted output of a loaded module's get_extra_state(),
    not an arbitrary externally supplied pickle. No saved metadata is dropped.
    """
    if isinstance(value, torch.Tensor):
        if value.dtype != torch.uint8 or value.ndim != 1:
            raise TypeError("Transformer Engine extra state must be a byte vector")
        value = pickle.loads(value.detach().cpu().numpy().tobytes())
    elif isinstance(value, io.BytesIO):
        value = torch.load(io.BytesIO(value.getvalue()), map_location="cpu", weights_only=False)
    payload = json.dumps(_content(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
