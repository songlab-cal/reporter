"""
Compatibility shims to load Caduceus checkpoints on modern transformers.

The Kuleshov-lab Caduceus repos ship `trust_remote_code` modeling code and depend
on `mamba_ssm`, both written against transformers ~4.x. Two mismatches break
loading under transformers >= 5, patched here:

1. `mamba_ssm` 2.2.x (`utils/generation.py`) imports generation-output classes
   (`GreedySearchDecoderOnlyOutput`, ...) removed in transformers >= 5, so a bare
   `import mamba_ssm` raises ImportError. We alias the removed names to the modern
   equivalent in `transformers.generation`.
2. Caduceus overrides `tie_weights(self)` with the old (no-kwarg) signature, but
   modern `PreTrainedModel.init_weights` calls `self.tie_weights(recompute_mapping
   =False)`. We wrap `init_weights` so an old-signature `tie_weights` transparently
   swallows the unknown kwarg.

Both patches are safe for our use -- Caduceus is loaded only for feature
extraction, never generation, and `tie_weights` still runs, just called
compatibly. Import this module before importing `mamba_ssm` or loading a Caduceus
checkpoint.
"""

from __future__ import annotations

import inspect

import transformers.generation as _generation
from transformers.modeling_utils import PreTrainedModel


_REMOVED_NAMES = (
    "GreedySearchDecoderOnlyOutput",
    "SampleDecoderOnlyOutput",
    "BeamSearchDecoderOnlyOutput",
    "BeamSampleDecoderOnlyOutput",
    "GreedySearchEncoderDecoderOutput",
    "SampleEncoderDecoderOutput",
    "BeamSearchEncoderDecoderOutput",
    "BeamSampleEncoderDecoderOutput",
    "ContrastiveSearchDecoderOnlyOutput",
    "ContrastiveSearchEncoderDecoderOutput",
)

_fallback = getattr(_generation, "GenerateDecoderOnlyOutput", object)

for _name in _REMOVED_NAMES:
    if not hasattr(_generation, _name):
        setattr(_generation, _name, _fallback)


def _takes_arbitrary_kwargs(func: object) -> bool:
    """ True if `func` declares a **kwargs catch-all (so any keyword is accepted) """

    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in inspect.signature(func).parameters.values()
    )


def _make_tolerant(func: object) -> object:
    """
    Wrap `func` to drop any keyword it does not explicitly declare.

    Modern transformers calls `tie_weights(recompute_mapping=..., missing_keys=...)`;
    the old Caduceus override is `tie_weights(self)`, accepting none of these. Rather
    than track each new kwarg, pass through only the keywords the callee names.
    """

    accepted = {
        name for name, parameter in inspect.signature(func).parameters.items()
        if parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }

    def _tolerant(*args: object, **kwargs: object) -> object:
        return func(*args, **{k: v for k, v in kwargs.items() if k in accepted})

    return _tolerant


_original_init_weights = PreTrainedModel.init_weights


def _compat_init_weights(self: PreTrainedModel, *args: object, **kwargs: object) -> object:
    if not _takes_arbitrary_kwargs(self.tie_weights):
        self.tie_weights = _make_tolerant(self.tie_weights)

    return _original_init_weights(self, *args, **kwargs)


if getattr(PreTrainedModel.init_weights, "__name__", "") != "_compat_init_weights":
    PreTrainedModel.init_weights = _compat_init_weights
