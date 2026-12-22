"""
`SequenceActivityModel`: backbone + head + a `Task` (keyed on the study kind) that
computes the per-row binomial / multinomial excess NLL in `forward`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import Tensor, nn

from reporter.training.tasks import make_task


class SequenceActivityModel(nn.Module):
    """Backbone + head with the task loss computed in `forward`.

    HF Trainer reads `outputs["loss"]` and calls `.backward()` on it, so
    wrapping the loss in the forward keeps the Trainer call site standard.
    The head sits next to (not inside) the peft-wrapped backbone, so its
    parameters land in `model.parameters()` and remain trainable.
    """

    def __init__(
        self,
        backbone: nn.Module,
        head: nn.Module,
        kind: str = "count",
        extract_hidden: Callable[[nn.Module, Tensor, Tensor], Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.kind = kind
        # Loss is delegated to a `Task` keyed on the study kind.
        self.task = make_task(kind)

        # How to pull `(B, L, D)` states out of the backbone. `build_model` passes
        # the backbone's own `Backbone.hidden_states`; the lazy default keeps
        # `import training` cheap (importing `models` pulls transformers).
        if extract_hidden is None:
            from reporter.models import default_extract_hidden

            extract_hidden = default_extract_hidden

        self._extract_hidden = extract_hidden

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        central_mask: Tensor | None = None,
        input_count: Tensor | None = None,
        output_count: Tensor | None = None,
        bin_counts: Tensor | None = None,
        weights: Tensor | None = None,
        **__: Any,
    ) -> dict[str, Tensor]:
        hidden = self._extract_hidden(self.backbone, input_ids, attention_mask)

        # The head pools at nucleotide resolution, so hidden states and the
        # central mask must share a length. A k-mer backbone that forgot to
        # upsample (see Backbone.hidden_states / tokens_to_nucleotides) would
        # arrive here at token resolution -- fail loudly rather than misregister.
        if central_mask is not None and hidden.shape[1] != central_mask.shape[1]:
            raise ValueError(
                f"backbone hidden length {hidden.shape[1]} != central_mask length "
                f"{central_mask.shape[1]}; the head pools at nucleotide resolution, so a "
                f"k-mer backbone must upsample its hidden states to nucleotide resolution."
            )

        # Pool over the tested-oligo positions only when they're known; this
        # is what keeps the head from averaging signal across the surrounding
        # flank genome. Falls back to attention_mask for callers that didn't
        # build a central_mask (no-flank runs and older smoke tests).
        pool_mask = central_mask if central_mask is not None else attention_mask
        log_rate = self.head(hidden, pool_mask)

        return self.task.compute(
            log_rate,
            input_count=input_count,
            output_count=output_count,
            bin_counts=bin_counts,
            weights=weights,
            training=self.training,
        )
