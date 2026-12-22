"""Cell-line differentiation metrics on an explicitly named complete-case cohort.

Column centering gives each sequence cluster equal total weight, distributing its
weight among oligos by precision. Correlate each oligo's centered activities across
cells using marginal precision, then average eligible correlations on Fisher z.
"""

from __future__ import annotations

import numpy as np

from reporter.evaluation import fisher_z_mean
from reporter.metrics import _weighted_pearson, activity_scale_arrays


def cell_line_metrics(logits, x, y, clusters, *, scale="log_ratio"):
    if logits.ndim != 2 or logits.shape[1] < 3:
        raise ValueError("r_CellLine requires at least three explicitly selected cell lines")
    predicted, observed, precision, exposure = activity_scale_arrays(logits, x, y, scale)
    complete = (
        exposure
        & np.isfinite(observed)
        & np.isfinite(predicted)
        & np.isfinite(precision)
        & (precision > 0)
    ).all(axis=1)
    predicted, observed, precision = predicted[complete], observed[complete], precision[complete]
    if len(observed) == 0:
        return {"r_CellLine": None, "f_CellLine": None, "n_complete": 0, "n_scorable": 0}
    _, labels, counts = np.unique(
        np.asarray(clusters)[complete], return_inverse=True, return_counts=True
    )
    totals = np.stack(
        [np.bincount(labels, weights=precision[:, c]) for c in range(precision.shape[1])], axis=1
    )
    trend_weight = precision / totals[labels]

    def center(values):
        return values - (values * trend_weight).sum(axis=0) / trend_weight.sum(axis=0)

    p, o = center(predicted), center(observed)
    correlations = np.asarray([_weighted_pearson(a, b, w) for a, b, w in zip(p, o, precision)])
    correlation = fisher_z_mean(correlations)
    # The task-level fraction uses equal cluster and member weights, without precision.
    row_weight = 1.0 / counts[labels]
    centered = observed - np.average(observed, axis=0, weights=row_weight)
    deviations = centered - centered.mean(axis=1, keepdims=True)
    denominator = (row_weight[:, None] * centered**2).sum()
    fraction = (
        (row_weight[:, None] * deviations**2).sum() / denominator if denominator > 0 else np.nan
    )
    return {
        "r_CellLine": float(correlation) if np.isfinite(correlation) else None,
        "f_CellLine": float(fraction) if np.isfinite(fraction) else None,
        "n_complete": len(observed),
        "n_scorable": int(np.isfinite(correlations).sum()),
    }
