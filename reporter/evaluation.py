"""
Final per-METHODS benchmark metrics on a held-out test split.

What remains here are the array-level helpers the scorers share: the Fisher-z average of a
set of correlations, and the binned-assay activity correlation. The reported metrics
themselves -- `nll_per_read` and the precision-weighted Pearson correlations -- are computed
in `training/trainer.py` against a model's per-oligo per-cell predictions. The count
perplexity and the within-group Spearman that this module once owned are both gone; see the
tombstones below before reintroducing either.

Each metric here is a pure function of arrays so it can be unit-tested without a
model; the model-running harness and CLI sit on top.
"""

from __future__ import annotations

import numpy as np


def _group_rows_by_key(keys: np.ndarray) -> dict[object, list[int]]:
    """ Map each grouping key to the list of oligo row indices sharing it """

    groups: dict[object, list[int]] = {}

    for row_idx, key in enumerate(keys):
        groups.setdefault(key, []).append(row_idx)

    return groups


def fisher_z_mean(correlations: np.ndarray) -> float:
    """
    Average correlations through the Fisher z-transform: mean of arctanh, then tanh back.

    Correlations are not additive, so METHODS averages them in z-space. Used for
    both the across-subtask and within-group Pearson correlations. NaNs are
    dropped; each value is clipped just inside (-1, 1) so a perfect correlation
    does not send arctanh to infinity.
    """

    mask = np.isfinite(correlations)

    if not mask.any():
        return float("nan")

    return float(np.tanh(np.mean(np.arctanh(np.clip(correlations[mask], -0.999999, 0.999999)))))


def _mean_bin(distribution: np.ndarray) -> np.ndarray:
    """ Per-oligo read-weighted mean bin index, sum_k k * p_ik, over a (num_oligos, num_bins) array """

    bin_index = np.arange(distribution.shape[1], dtype=np.float64)
    total = distribution.sum(axis=1)

    return (distribution @ bin_index) / total


def multinomial_activity_corr(bin_counts: np.ndarray, predicted_logits: np.ndarray) -> float:
    """
    Across-oligo activity correlation for a binned assay (global_corr).

    Collapse each oligo's ordered-bin distribution to a scalar expected bin sum_k k * p_ik -- de
    Boer's expression estimate (bins 0-17 by log fluorescence) and Sample's mean ribosome load
    (polysome fractions 0-13) are exactly this read-weighted mean bin, so the bin index is each
    study's own weight. Correlate the predicted expected bin (softmax over logits) with the observed
    one (read fractions) across all oligos with reads, as a Pearson correlation weighted by each
    oligo's total reads N_i (the binned analogue of the input--output precision weight; METHODS).
    Oligos with zero reads are dropped; returns NaN if fewer than two oligos are scorable or either
    side is constant.
    """

    total_reads = bin_counts.sum(axis=1)
    scored = total_reads > 0

    if scored.sum() < 2:
        return float("nan")

    predicted_prob = np.exp(predicted_logits - np.logaddexp.reduce(predicted_logits, axis=1, keepdims=True))
    predicted_mean_bin = _mean_bin(predicted_prob[scored])
    observed_mean_bin = _mean_bin(bin_counts[scored])
    weights = total_reads[scored]

    weight_sum = weights.sum()
    predicted_dev = predicted_mean_bin - (weights * predicted_mean_bin).sum() / weight_sum
    observed_dev = observed_mean_bin - (weights * observed_mean_bin).sum() / weight_sum
    denominator = np.sqrt((weights * predicted_dev**2).sum() * (weights * observed_dev**2).sum())

    if denominator == 0:
        return float("nan")

    return float((weights * predicted_dev * observed_dev).sum() / denominator)
