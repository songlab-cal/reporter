"""
Task objects: turn a head's `log_rate` output + count tensors into a loss.

The loss is a property of the data schema (`schema.kind`), not the model, so it
lives here rather than in `NBSequenceModel`. Each `Task.compute` returns the same
dict contract the trainer consumes: `log_rate`, `loss`, `per_cell_loss_sum`,
`per_cell_valid_sum`, `per_cell_count_sum` (the sum(x+y) nll_per_read denominator).
"""

from __future__ import annotations

from typing import Any, Protocol

import torch
from torch import Tensor


class Task(Protocol):

    def compute(self, log_rate: Tensor, *, training: bool, **batch: Any) -> dict[str, Tensor]:
        """ Map `log_rate` + batch count tensors to the trainer's output dict """


class BinnedTask:
    """ Multinomial (ordered-bin) deviance for `kind: binned` studies """

    def compute(
        self,
        log_rate: Tensor,
        *,
        bin_counts: Tensor | None = None,
        weights: Tensor | None = None,
        training: bool = False,
        **__: Any,
    ) -> dict[str, Tensor]:
        result: dict[str, Tensor] = {"log_rate": log_rate}

        if bin_counts is not None:
            from reporter.losses import get_weighted_loss, multinomial_loss

            # log_rate is K per-bin logits; softmax to the predicted categorical.
            # One categorical deviance per row (the single binned subtask).
            log_p = log_rate.log_softmax(dim=-1)
            counts_f = bin_counts.to(log_p.dtype)
            per_row = multinomial_loss(counts_f, log_p)
            valid_row = (counts_f.sum(dim=-1) > 0).to(per_row.dtype)
            # Perplexity denominator: total count N_i per row (METHODS).
            count_row = counts_f.sum(dim=-1) * valid_row

            if training and weights is not None:
                inv_w = 1.0 / weights.to(per_row.dtype).clamp_min(1e-8)
                result["per_cell_loss_sum"] = (per_row * inv_w).sum().reshape(1)
                result["per_cell_valid_sum"] = (valid_row * inv_w).sum().reshape(1)
                result["per_cell_count_sum"] = (count_row * inv_w).sum().reshape(1)
                result["loss"] = get_weighted_loss(per_row, weights.to(per_row.dtype))
            else:
                result["per_cell_loss_sum"] = per_row.sum().reshape(1)
                result["per_cell_valid_sum"] = valid_row.sum().reshape(1)
                result["per_cell_count_sum"] = count_row.sum().reshape(1)
                result["loss"] = per_row.mean()

        return result


class CountTask:
    """Per-subtask binomial excess NLL for paired `kind: count` measurements."""

    def compute(
        self,
        log_rate: Tensor,
        *,
        input_count: Tensor | None = None,
        output_count: Tensor | None = None,
        weights: Tensor | None = None,
        training: bool = False,
        **__: Any,
    ) -> dict[str, Tensor]:
        result: dict[str, Tensor] = {"log_rate": log_rate}

        if input_count is not None and output_count is not None:
            from reporter.losses import binomial_loss

            loss_dtype = torch.float32 if log_rate.dtype in (torch.float16, torch.bfloat16) else log_rate.dtype
            input_f = input_count.to(loss_dtype)
            output_f = output_count.to(loss_dtype)

            # Either count may be a genuine sampling zero. Missing readouts
            # (e.g. Voichek NaNs) and pairs with no counts carry no information.
            # Sanitize before evaluating the loss to keep masked NaNs out of
            # the gradient graph and the reporting denominators.
            total = input_f + output_f
            valid = (
                torch.isfinite(input_f) & torch.isfinite(output_f)
                & (input_f >= 0) & (output_f >= 0)
                & torch.isfinite(total) & (total > 0)
            )
            input_f = input_f.where(valid, 0.0)
            output_f = output_f.where(valid, 0.0)
            per_cell_per_row = binomial_loss(
                input_f, output_f, log_rate.where(valid, 0.0)
            )

            valid_f = valid.to(per_cell_per_row.dtype)

            # Per-cell total count sum(x_i + y_i) over valid rows -- the nll_per_read
            # denominator (nll_per_read = sum excess NLL / sum(x+y)), including
            # both zero-count boundaries among the observed pairs.
            count_per_row = input_f + output_f

            # Per-cell ratio-of-sums aggregation: return the batch's
            # *unnormalized* sums (numerator + denominator) per cell so the
            # epoch-level Trainer accumulator can compute a clean
            # ratio-of-sums across batches. This handles cells that are
            # *absent* from a given batch (the satmut library only assays
            # 1-2 cell lines per oligo) -- those just contribute zero to
            # both numerator and denominator, so they don't drag the
            # running mean toward zero.
            #
            # In train mode the row's contribution is reweighted by 1/w
            # so the IS estimator is unbiased for the uniform-mean loss.
            if training and weights is not None:
                w_f = weights.to(per_cell_per_row.dtype).clamp_min(1e-8)
                inv_w = (1.0 / w_f).unsqueeze(-1)
                per_cell_loss_sum = (per_cell_per_row * inv_w).sum(dim=0)
                per_cell_valid_sum = (valid_f * inv_w).sum(dim=0)
                per_cell_count_sum = (count_per_row * inv_w).sum(dim=0)
            else:
                per_cell_loss_sum = per_cell_per_row.sum(dim=0)
                per_cell_valid_sum = valid_f.sum(dim=0)
                per_cell_count_sum = count_per_row.sum(dim=0)

            # Per-row scalar (mean across valid cells in that row).
            valid_per_row = valid_f.sum(dim=-1).clamp_min(1.0)
            per_row = per_cell_per_row.sum(dim=-1) / valid_per_row

            # Aggregate loss: IS-corrected in train mode, uniform mean in eval.
            if training and weights is not None:
                from reporter.losses import get_weighted_loss

                result["loss"] = get_weighted_loss(per_row, weights.to(per_row.dtype))
            else:
                result["loss"] = per_row.mean()

            result["per_cell_loss_sum"] = per_cell_loss_sum
            result["per_cell_valid_sum"] = per_cell_valid_sum
            result["per_cell_count_sum"] = per_cell_count_sum

        return result


TASK_REGISTRY: dict[str, type[Task]] = {"count": CountTask, "binned": BinnedTask}


def make_task(kind: str) -> Task:
    """ Instantiate the `Task` registered for a schema `kind` """

    return TASK_REGISTRY[kind]()
