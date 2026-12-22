"""Load the modular config tree or the settings of an active resolved run."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import yaml

PROJECT_ROOT = Path(os.environ.get("REPORTER_ROOT", Path(__file__).resolve().parents[1]))
_ACTIVE_CONFIG = ContextVar("reporter_config", default=None)


@contextmanager
def use_config(config):
    """Scope model and dataset settings to one resolved experiment."""
    token = _ACTIVE_CONFIG.set(config)
    try:
        yield
    finally:
        _ACTIVE_CONFIG.reset(token)


def load_config(configs: str | Path | None = None) -> dict:
    """Read task schemas and model definitions from the single config directory.

    Resolved runs supply their own settings with ``use_config``. Standalone
    callers can pass a config directory; no historical config file is loaded.
    """
    if configs is None and _ACTIVE_CONFIG.get() is not None:
        return _ACTIVE_CONFIG.get()
    root = Path(configs) if configs is not None else PROJECT_ROOT / "configs"
    if not (root / "tasks").is_dir() or not (root / "backbones").is_dir():
        raise FileNotFoundError(f"Expected tasks/ and backbones/ under config directory: {root}")
    return {
        "studies": {path.stem: yaml.safe_load(path.read_text()) for path in sorted((root / "tasks").glob("*.yaml"))},
        "backbones": {path.stem: yaml.safe_load(path.read_text()) for path in sorted((root / "backbones").glob("*.yaml"))},
        "paths": {
            "dataset_bundle": str(PROJECT_ROOT / "data/splits"),
            "reference_dir": str(PROJECT_ROOT / "data/raw/genomes"),
        },
        "training_set": "full",
    }
