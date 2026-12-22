import dataclasses
import enum
import pickle

import torch
from torch import nn

from reporter.experiments.protocols import state_digest


class Format(enum.Enum):
    BF16 = "bf16"


@dataclasses.dataclass
class Recipe:
    margin: int = 0
    format: Format = Format.BF16


class SerializedExtraState(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))
        self.fp8_meta = {}
        self.scale = torch.tensor([1., 2.])
        self.recipe = Recipe()
        self.payloads = []
        self.states = []

    def get_extra_state(self):
        # Fresh CPU tensor storage, as allocated by TE on each state_dict().
        state = {"scale": self.scale.clone(), "recipe": self.recipe, "flags": {"enabled": False}}
        self.states.append(state)
        raw = pickle.dumps(state)
        self.payloads.append(raw)
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


def test_initialization_hash_ignores_only_pickle_storage_identity():
    model = SerializedExtraState()
    first = state_digest(model)
    second = state_digest(model)
    assert first == second
    assert model.payloads[-1] != model.payloads[-2]
    assert state_digest(SerializedExtraState()) == first
    model.scale.add_(1)
    assert state_digest(model) != first


def test_initialization_hash_retains_recipe_and_base_weight_values():
    model = SerializedExtraState()
    original = state_digest(model)
    model.recipe.margin = 1
    assert state_digest(model) != original
    model.recipe.margin = 0
    with torch.no_grad():
        model.weight.add_(1)
    assert state_digest(model) != original
