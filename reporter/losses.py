from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor


def binomial_loss(x: Tensor, y: Tensor, log_odds: Tensor) -> Tensor:
    """Two-count excess NLL (half the binomial deviance), without reduction.

    ``log_odds`` predicts log(output/input); sigmoid(log_odds) is the output
    fraction. Counts may be nonnegative fractional pseudocounts. For x > 0,
    this equals negative_binomial_loss(x, y, log(x) + log_odds), but it also
    handles x = 0. Both-zero pairs contribute zero. Callers mask missing or
    invalid counts before calling this function.

    Evaluate in at least float32 so mixed-precision heads do not overflow
    ordinary sequencing depths. Zero-count categories use the 0 log 0 = 0
    convention and contribute zero even at saturated infinite logits.
    """
    dtype = torch.float32 if log_odds.dtype in (torch.float16, torch.bfloat16) else log_odds.dtype
    x = x.to(dtype)
    y = y.to(dtype)
    log_odds = log_odds.to(dtype)
    total = x + y
    safe_total = total.where(total > 0, torch.ones_like(total))
    input_log_odds = log_odds.where(x > 0, 0.0)
    output_log_odds = log_odds.where(y > 0, 0.0)
    return (
        torch.xlogy(x, x / safe_total) + x * functional.softplus(input_log_odds)
        + torch.xlogy(y, y / safe_total) + y * functional.softplus(-output_log_odds)
    )


def negative_binomial_loss(x: Tensor, y: Tensor, log_p: Tensor) -> Tensor:
    """Legacy NB excess NLL with positive size x and predicted log mean log_p.

    Training uses binomial_loss directly on the head's log ratio so either
    observed count can be zero; retain this interface for existing callers.
    """
    x = x.to(log_p.dtype)
    y = y.to(log_p.dtype)
    log_x = x.log()
    log_y = y.log()
    log_x_plus_p = log_x.logaddexp(log_p)
    log_x_plus_y = log_x.logaddexp(log_y)
    log_y = log_y.where(y > 0, 0.)
    log_p = log_p.where(y > 0, 0.)
    return y * (log_y - log_p) + (y + x) * (log_x_plus_p - log_x_plus_y)


def get_weighted_loss(losses_per_example: Tensor, importance_weights: Tensor) -> Tensor:
    return (losses_per_example / importance_weights.to(losses_per_example.dtype)).mean()


def multinomial_loss(x: Tensor, log_p: Tensor) -> Tensor:
    x = x.to(log_p.dtype)
    log_x = x.log()
    mask = x > 0
    row_has_nonzero_count = mask.any(dim=-1, keepdim=True)
    log_x = log_x.where(row_has_nonzero_count, 0.0)
    log_x_sums = log_x.logsumexp(dim=-1, keepdim=True)
    log_x = log_x.where(mask, 0.0)
    log_x_sums = log_x_sums.where(mask, 0.0)
    log_p = log_p.where(mask, 0.0)
    return (x * (log_x - log_x_sums - log_p)).sum(dim=-1)
