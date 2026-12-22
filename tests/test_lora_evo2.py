"""
CPU-only tests for `models.lora_evo2`.

Mirrors the shape / init / merge / bf16 unmerge coverage of
`savanna/tests/unit/test_lora.py`, plus the review-outcome checks:
- F1: `load_lora_state_dict` warns on any unexpected key.
- F2: `apply_lora` rejects out-of-range `r` / `alpha` / `dropout`.
- F4: merge stores `_original_weight` as a buffer that round-trips
  through `state_dict()` / `torch.save`.

Runs in the project's plain `.venv` (no evo2 / vortex / CUDA needed).
"""

from __future__ import annotations

import logging
import math

import pytest
import torch
from torch import nn

from reporter.models.lora_evo2 import (
    LoRALinear,
    LoRATELinear,
    apply_lora,
    get_lora_state_dict,
    load_lora_state_dict,
    merge_lora_weights,
    unmerge_lora_weights,
)


# ---------------------------------------------------------------------------
# Mock TELinear for CPU testing without transformer_engine installed.
# The `_is_te_linear` walker matches on class name / module path.
# ---------------------------------------------------------------------------


class MockTELinear(nn.Module):
    """Stand-in for `transformer_engine.pytorch.Linear`.

    Matched by `_is_te_linear` via the "TELinear" substring in the class
    name. Exposes `.weight`, `.in_features`, `.out_features` -- the three
    attributes `LoRATELinear.__init__` reads.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))

    def forward(self, x):  # noqa: D401 -- shim, not user API
        return nn.functional.linear(x, self.weight, self.bias)


# ---------------------------------------------------------------------------
# LoRALinear shape / init / forward / backward
# ---------------------------------------------------------------------------


class TestLoRALinear:
    def test_shapes(self):
        base = nn.Linear(64, 128)
        lora = LoRALinear(base, r=8, alpha=16.0)
        assert lora.lora_A.shape == (8, 64)
        assert lora.lora_B.shape == (128, 8)

    def test_scaling(self):
        lora = LoRALinear(nn.Linear(32, 64), r=4, alpha=16.0)
        assert lora.scaling == 4.0  # 16 / 4

    def test_zero_init_b(self):
        lora = LoRALinear(nn.Linear(64, 128), r=8, alpha=16.0)
        assert torch.all(lora.lora_B == 0)

    def test_kaiming_init_a(self):
        # Kaiming-uniform with a=sqrt(5) is non-zero; the population std matches
        # PyTorch's default nn.Linear.weight init since a=sqrt(5) is what
        # nn.Linear.reset_parameters uses under the hood.
        lora = LoRALinear(nn.Linear(64, 128), r=8, alpha=16.0)
        assert lora.lora_A.abs().mean() > 0

    def test_forward_identity_at_init(self):
        base = nn.Linear(32, 64)
        lora = LoRALinear(base, r=4, alpha=8.0)
        x = torch.randn(2, 10, 32)
        assert torch.allclose(lora(x), base(x))

    def test_forward_differs_when_b_nonzero(self):
        base = nn.Linear(32, 64)
        lora = LoRALinear(base, r=4, alpha=8.0)
        lora.lora_B.data.fill_(0.1)
        x = torch.randn(2, 10, 32)
        assert not torch.allclose(lora(x), base(x))

    def test_is_lora_param_marker(self):
        lora = LoRALinear(nn.Linear(32, 64), r=4, alpha=8.0)
        assert lora.lora_A._is_lora_param is True
        assert lora.lora_B._is_lora_param is True

    def test_backward_populates_grad(self):
        lora = LoRALinear(nn.Linear(32, 64), r=4, alpha=8.0)
        lora.lora_B.data.fill_(0.1)
        x = torch.randn(2, 10, 32, requires_grad=True)
        lora(x).sum().backward()
        assert lora.lora_A.grad is not None
        assert lora.lora_B.grad is not None

    def test_dropout_identity_when_zero(self):
        lora = LoRALinear(nn.Linear(32, 64), r=4, alpha=8.0, dropout=0.0)
        assert isinstance(lora.dropout, nn.Identity)

    def test_dropout_module_when_positive(self):
        lora = LoRALinear(nn.Linear(32, 64), r=4, alpha=8.0, dropout=0.05)
        assert isinstance(lora.dropout, nn.Dropout)
        assert lora.dropout.p == 0.05


# ---------------------------------------------------------------------------
# LoRATELinear -- same set of checks against the mock TE base
# ---------------------------------------------------------------------------


class TestLoRATELinear:
    def test_shapes(self):
        base = MockTELinear(64, 128)
        lora = LoRATELinear(base, r=8, alpha=16.0)
        assert lora.lora_A.shape == (8, 64)
        assert lora.lora_B.shape == (128, 8)

    def test_lora_params_bf16_regardless_of_base(self):
        base = MockTELinear(64, 128)
        base.weight.data = base.weight.data.to(torch.float32)
        lora = LoRATELinear(base, r=4, alpha=8.0)
        assert lora.lora_A.dtype == torch.bfloat16
        assert lora.lora_B.dtype == torch.bfloat16

    def test_forward_identity_at_init(self):
        base = MockTELinear(32, 64)
        lora = LoRATELinear(base, r=4, alpha=8.0)
        x = torch.randn(2, 10, 32)
        assert torch.allclose(lora(x), base(x), atol=1e-5)

    def test_forward_differs_when_b_nonzero(self):
        base = MockTELinear(32, 64)
        lora = LoRATELinear(base, r=4, alpha=8.0)
        lora.lora_B.data.fill_(0.1)
        x = torch.randn(2, 10, 32)
        assert not torch.allclose(lora(x), base(x), atol=1e-4)

    def test_backward_populates_grad(self):
        base = MockTELinear(32, 64)
        lora = LoRATELinear(base, r=4, alpha=8.0)
        lora.lora_B.data.fill_(0.1)
        x = torch.randn(2, 10, 32, requires_grad=True)
        lora(x).sum().backward()
        assert lora.lora_A.grad is not None
        assert lora.lora_B.grad is not None


# ---------------------------------------------------------------------------
# apply_lora walker
# ---------------------------------------------------------------------------


class TestApplyLora:
    def _model(self):
        root = nn.Module()
        root.a = nn.Linear(4, 4)
        root.b = nn.Linear(4, 4)
        root.te = MockTELinear(4, 4)
        root.ln = nn.LayerNorm(4)
        return root

    def test_wraps_matched_linears(self):
        root = self._model()
        wrapped = apply_lora(root, r=2, alpha=4, dropout=0.0, target_regex=r"a|b")
        assert set(wrapped) == {"a", "b"}
        assert isinstance(root.a, LoRALinear)
        assert isinstance(root.b, LoRALinear)

    def test_wraps_te_linear(self):
        root = self._model()
        wrapped = apply_lora(root, r=2, alpha=4, dropout=0.0, target_regex=r"te")
        assert wrapped == ["te"]
        assert isinstance(root.te, LoRATELinear)

    def test_skips_non_matches(self):
        root = self._model()
        apply_lora(root, r=2, alpha=4, dropout=0.0, target_regex=r"a")
        assert isinstance(root.a, LoRALinear)
        assert isinstance(root.b, nn.Linear)          # not wrapped
        assert isinstance(root.te, MockTELinear)      # not wrapped
        assert isinstance(root.ln, nn.LayerNorm)      # not wrapped

    def test_regex_over_match_on_non_linear_is_skipped_with_warning(self, caplog):
        root = self._model()
        with caplog.at_level(logging.WARNING):
            apply_lora(root, r=2, alpha=4, dropout=0.0, target_regex=r"a|ln")
        assert any("matched the regex but were skipped" in rec.message for rec in caplog.records)
        assert isinstance(root.a, LoRALinear)
        assert isinstance(root.ln, nn.LayerNorm)


# ---------------------------------------------------------------------------
# F2: config validation
# ---------------------------------------------------------------------------


class TestConfigValidation:
    @pytest.mark.parametrize("r", [0, -1, 8.5])
    def test_rejects_bad_r(self, r):
        root = nn.Module()
        root.a = nn.Linear(4, 4)
        with pytest.raises(ValueError, match="`r` must be a positive integer"):
            apply_lora(root, r=r, alpha=4, dropout=0.0, target_regex="a")

    def test_rejects_bool_r(self):
        # bool is a subclass of int in Python; the guard must exclude it.
        root = nn.Module()
        root.a = nn.Linear(4, 4)
        with pytest.raises(ValueError, match="`r` must be a positive integer"):
            apply_lora(root, r=True, alpha=4, dropout=0.0, target_regex="a")

    @pytest.mark.parametrize("alpha", [0, -1, -0.5])
    def test_rejects_bad_alpha(self, alpha):
        root = nn.Module()
        root.a = nn.Linear(4, 4)
        with pytest.raises(ValueError, match="`alpha` must be a positive"):
            apply_lora(root, r=4, alpha=alpha, dropout=0.0, target_regex="a")

    @pytest.mark.parametrize("dropout", [1.0, -0.1, 2.0])
    def test_rejects_bad_dropout(self, dropout):
        root = nn.Module()
        root.a = nn.Linear(4, 4)
        with pytest.raises(ValueError, match=r"`dropout` must be a float in \[0, 1\)"):
            apply_lora(root, r=4, alpha=4, dropout=dropout, target_regex="a")

    def test_rejects_string_dropout(self):
        root = nn.Module()
        root.a = nn.Linear(4, 4)
        with pytest.raises(ValueError, match=r"`dropout` must be a float"):
            apply_lora(root, r=4, alpha=4, dropout="x", target_regex="a")


# ---------------------------------------------------------------------------
# State-dict save / load
# ---------------------------------------------------------------------------


class TestStateDict:
    def test_get_only_returns_lora(self):
        root = nn.Module()
        root.a = nn.Linear(4, 4)
        apply_lora(root, r=2, alpha=4, dropout=0.0, target_regex="a")
        sd = get_lora_state_dict(root)
        assert sorted(sd.keys()) == ["a.lora_A", "a.lora_B"]

    def test_load_restores_values(self):
        root = nn.Module()
        root.a = nn.Linear(4, 4)
        apply_lora(root, r=2, alpha=4, dropout=0.0, target_regex="a")
        root.a.lora_A.data.fill_(0.5)
        sd = get_lora_state_dict(root)

        # Corrupt the values, then reload.
        root.a.lora_A.data.fill_(42.0)
        load_lora_state_dict(root, sd)
        assert torch.all(root.a.lora_A == 0.5)

    def test_f1_unexpected_lora_key_warns(self, caplog):
        """
        F1 review finding: adapter trained with a wider target regex loaded
        into a model with a narrower one must warn, not silently drop the
        extra `lora_A`/`lora_B` keys.
        """

        wide = nn.Module()
        wide.a = nn.Linear(4, 4)
        wide.b = nn.Linear(4, 4)
        apply_lora(wide, r=2, alpha=4, dropout=0.0, target_regex=r"a|b")

        narrow = nn.Module()
        narrow.a = nn.Linear(4, 4)
        narrow.b = nn.Linear(4, 4)
        apply_lora(narrow, r=2, alpha=4, dropout=0.0, target_regex=r"a")

        with caplog.at_level(logging.WARNING):
            load_lora_state_dict(narrow, get_lora_state_dict(wide))

        joined = "\n".join(rec.message for rec in caplog.records)
        assert "unexpected keys" in joined
        assert "b.lora_A" in joined or "b.lora_B" in joined


# ---------------------------------------------------------------------------
# Merge / unmerge
# ---------------------------------------------------------------------------


class TestMergeUnmerge:
    def _model_with_nonzero_lora(self, dtype=torch.float32):
        root = nn.Module()
        root.a = nn.Linear(4, 4)
        root.a.weight.data = root.a.weight.data.to(dtype)
        apply_lora(root, r=2, alpha=4, dropout=0.0, target_regex="a")
        root.a.lora_A.data.normal_()
        root.a.lora_B.data.normal_()
        # Match the base's dtype for the merge math.
        root.a.lora_A.data = root.a.lora_A.data.to(dtype)
        root.a.lora_B.data = root.a.lora_B.data.to(dtype)
        return root

    def test_merge_changes_base_weight(self):
        root = self._model_with_nonzero_lora()
        before = root.a.base.weight.data.clone()
        merge_lora_weights(root)
        assert not torch.allclose(root.a.base.weight.data, before)

    def test_unmerge_restores_base_weight_fp32(self):
        root = self._model_with_nonzero_lora()
        before = root.a.base.weight.data.clone()
        merge_lora_weights(root)
        unmerge_lora_weights(root)
        assert torch.allclose(root.a.base.weight.data, before)

    def test_unmerge_bit_exact_bf16(self):
        """
        Saving `_original_weight` (rather than subtracting the delta) makes
        unmerge bit-exact even in bf16 -- see `lora_evo2.merge_lora_weights`
        docstring.
        """
        root = self._model_with_nonzero_lora(dtype=torch.bfloat16)
        before = root.a.base.weight.data.clone()
        merge_lora_weights(root)
        unmerge_lora_weights(root)
        assert torch.equal(root.a.base.weight.data, before)

    def test_double_merge_is_noop(self):
        root = self._model_with_nonzero_lora()
        merge_lora_weights(root)
        w1 = root.a.base.weight.data.clone()
        merge_lora_weights(root)  # should skip
        assert torch.equal(root.a.base.weight.data, w1)

    def test_merged_flag(self):
        root = self._model_with_nonzero_lora()
        assert not getattr(root.a, "_lora_merged", False)
        merge_lora_weights(root)
        assert root.a._lora_merged is True
        unmerge_lora_weights(root)
        assert root.a._lora_merged is False

    def test_f4_original_weight_is_a_buffer_and_round_trips(self):
        """
        F4 review finding: `_original_weight` is registered as a buffer so
        `state_dict()` includes it. That means torch.save(state_dict) of a
        merged model -> torch.load -> unmerge still restores the pre-merge
        weight; the alternative (plain attribute) silently loses the ability
        to unmerge after any save/load cycle.
        """
        root = self._model_with_nonzero_lora()
        pre = root.a.base.weight.data.clone()

        merge_lora_weights(root)
        sd = root.state_dict()
        assert any(k.endswith("._original_weight") for k in sd)

        # Simulate save/load into a fresh model.
        fresh = self._model_with_nonzero_lora()
        merge_lora_weights(fresh)  # register the buffer slot so load_state_dict has a target
        fresh.load_state_dict(sd)
        # After load, the merged base weight AND the saved _original_weight
        # transferred; unmerge should return the pre-merge value.
        unmerge_lora_weights(fresh)
        assert torch.allclose(fresh.a.base.weight.data, pre, atol=1e-6)

    def test_unmerge_removes_original_weight_buffer(self):
        root = self._model_with_nonzero_lora()
        merge_lora_weights(root)
        assert hasattr(root.a, "_original_weight")
        unmerge_lora_weights(root)
        assert not hasattr(root.a, "_original_weight")
        assert "_original_weight" not in root.a._buffers
