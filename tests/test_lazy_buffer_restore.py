"""Checkpoint restoration across the first forward of a lazy-buffer model."""

import pytest
import torch
from torch import nn

from reporter.experiments.protocols import model_state, restore_model


class LazyCache(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(3))
        self.register_buffer("frequencies", torch.arange(3, dtype=torch.float32))
        self.register_buffer("cache", None)
        self.register_buffer("transient", None, persistent=False)

    def forward(self, value):
        if self.cache is None:
            self.cache = self.frequencies.cos()
        return value * self.weight + self.cache


@pytest.mark.parametrize("protocol", ["lora", "frozen", "full", "scratch"])
def test_restore_materializes_saved_persistent_buffer(protocol):
    source = nn.Sequential(LazyCache())
    with torch.no_grad():
        source[0].weight.fill_(2)
    value = torch.tensor([1., 2., 3.])
    expected = source(value)
    saved = model_state(source, protocol)
    restored = nn.Sequential(LazyCache())
    assert "0.cache" not in restored.state_dict()
    restore_model(restored, saved, protocol)
    assert torch.equal(restored(value), expected)
    assert torch.equal(restored[0].cache, source[0].cache)


@pytest.mark.parametrize("bad_key", ["0.transient", "0.unknown", "unknown.cache"])
def test_restore_rejects_unregistered_or_nonpersistent_extra_state(bad_key):
    model = nn.Sequential(LazyCache())
    saved = model_state(model, "lora")
    saved[bad_key] = torch.ones(3)
    with pytest.raises(ValueError, match="unexpected="):
        restore_model(model, saved, "lora")
    assert model[0].cache is None


def test_restore_rejects_missing_weights_before_materializing_buffers():
    source = nn.Sequential(LazyCache())
    source(torch.ones(3))
    saved = model_state(source, "lora")
    del saved["0.weight"]
    target = nn.Sequential(LazyCache())
    with pytest.raises(ValueError, match="missing="):
        restore_model(target, saved, "lora")
    assert target[0].cache is None
