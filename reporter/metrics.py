"""Canonical array-level activity and perturbation correlations."""
from __future__ import annotations

import numpy as np
from reporter.evaluation import fisher_z_mean

METRIC_VERSION = "activity-precision-fisher-v2"

# The across-oligo activity correlation (`<cell>_element`, global_corr) is a weighted
# Pearson that weights each oligo by the precision of its measured activity, so shallow
# oligos near the sampling-noise floor stop dragging it down. This is the default metric;
# the unweighted Pearson is recovered only for offline comparison via
# `recompute_activity_corr`.
ACTIVITY_CORR_PRECISION_WEIGHTED: bool = True


# The allelic-skew correlation (`<cell>_variant`, variant_corr) is a weighted Pearson
# between each ref/alt pair's predicted and observed skew, weighting each pair by the
# inverse variance of its observed skew -- a coin-flip pair near the noise floor barely
# moves it. This is the default metric; the unweighted Pearson is recovered only for
# offline comparison via `recompute_allelic_skew`.
ACC_PRECISION_WEIGHTED: bool = True


def _precision_weights(input_count: np.ndarray, output_count: np.ndarray) -> np.ndarray:
    """
    Shared count-based weights, including for unsmoothed pseudocount activities.

    For measured counts, the Beta(1, 1) posterior gives a Laplace approximation
    to log-activity variance of 1/(x+1) + 1/(y+1), with precision

        w = (x+1)(y+1) / (x+y+2)

    i.e. (half) the harmonic mean of the DNA and RNA counts -- small when either
    depth is low, large only when both are deep. Equal weights (w == 1) are never
    produced; the unweighted metric is recovered by not calling this.
    For reconstructed counts these are weighting conventions, not recovered
    experimental precisions. Their +1 terms are independent of activity smoothing.
    """

    import numpy as np

    input_count_smoothed = input_count.astype(np.float64) + 1.0
    output_count_smoothed = output_count.astype(np.float64) + 1.0

    return input_count_smoothed * output_count_smoothed / (input_count_smoothed + output_count_smoothed)


def _weighted_pearson(predicted: np.ndarray, observed: np.ndarray, weights: np.ndarray) -> float:
    """
    Weighted Pearson correlation on the values themselves

    The weights are the precisions (inverse variances) of the observed activities, so an
    oligo contributes in proportion to how well its activity is resolved -- the weighting
    METHODS derives from the delta-method expansion, applied on the scale it was derived
    for. Uniform weights recover the ordinary Pearson correlation.
    """

    import numpy as np

    weight_sum = weights.sum()
    predicted_mean = (weights * predicted).sum() / weight_sum
    observed_mean = (weights * observed).sum() / weight_sum

    predicted_dev = predicted - predicted_mean
    observed_dev = observed - observed_mean

    covariance = (weights * predicted_dev * observed_dev).sum()
    predicted_var = (weights * predicted_dev**2).sum()
    observed_var = (weights * observed_dev**2).sum()
    denominator = np.sqrt(predicted_var * observed_var)

    if denominator == 0:
        return float("nan")

    return float(covariance / denominator)


ACTIVITY_SCALE_DEFAULT = "log_ratio"


def activity_scale_arrays(log_rate, input_count, output_count, scale: str = ACTIVITY_SCALE_DEFAULT):
    """
    Predicted, observed and precision weights on a schema's activity scale.

    The schema selects the activity target; precision weights always retain +1.

    `log_ratio` (the default for measured DNA -> RNA counts). Output over input is an unbounded rate,
    observed as log((y+1)/(x+1)) with the local posterior-precision weight
    (x+1)(y+1)/(x+y+2).

    `log_ratio_unsmoothed` (reconstructed pseudocounts) uses log(y/x), preserving
    the published activity regardless of the cluster-balancing count scale.
    Both counts must be positive. The weights remain (x+1)(y+1)/(x+y+2),
    the same weighting convention as measured counts, not recovered uncertainty.

    `log_odds` (koplik_2025). Input and output are the EXCLUDED and INCLUDED isoforms of one
    cassette exon, so they form a binomial split rather than an exposure and outcome. The same
    Beta(1, 1) weak regularizing prior used for rate assays gives the finite measured log odds
    log((y+1)/(x+1)); the model already predicts the corresponding unsmoothed log odds. The
    weight (x+1)(y+1)/(x+y+2) is the local posterior precision on this scale.

    The scale also fixes which oligos are measurable. A rate needs exposure, `x > 0`. A proportion
    needs reads on either side, `x + y > 0`, which additionally admits the fully-included exons the
    rate mask drops -- 92 to 902 per cell in koplik.
    """

    import numpy as np

    if scale == "log_ratio_unsmoothed":
        with np.errstate(divide="ignore", invalid="ignore"):
            observed = np.log(output_count.astype(np.float64)) - np.log(
                input_count.astype(np.float64)
            )
        return (
            log_rate, observed, _precision_weights(input_count, output_count),
            (input_count > 0) & (output_count > 0),
        )

    if scale == "log_odds":
        total = input_count.astype(np.float64) + output_count.astype(np.float64)
        excluded = input_count.astype(np.float64) + 1.0
        included = output_count.astype(np.float64) + 1.0
        observed = np.log(included) - np.log(excluded)
        precision = excluded * included / (total + 2.0)

        return log_rate.astype(np.float64), observed, precision, total > 0

    if scale != ACTIVITY_SCALE_DEFAULT:
        raise ValueError(f"unknown activity scale {scale!r}")

    with np.errstate(divide="ignore"):
        observed = np.log(output_count + 1.0) - np.log(input_count + 1.0)

    return log_rate, observed, _precision_weights(input_count, output_count), input_count > 0


def recompute_activity_corr(
    log_rate: np.ndarray, input_count: np.ndarray, output_count: np.ndarray, num_subtasks: int,
    correlation_fn=None, scale: str = ACTIVITY_SCALE_DEFAULT,
) -> tuple[list[float | None], list[float | None]]:
    """
    Per-cell across-oligo activity correlation from persisted eval predictions,
    both unweighted and precision-weighted, for offline comparison.

    Mirrors `_PerCellTrainer._compute_activity_corr_per_cell` (same mask and
    schema-selected observed activities) but returns both variants so a metric change can be
    evaluated without touching the live training path. Arrays are (N, num_subtasks).
    `correlation_fn` defaults to the reported weighted Pearson; pass another correlation function
    to reproduce the values the pipeline stored before the metric change.
    """

    import numpy as np

    correlation_fn = correlation_fn or _weighted_pearson
    predicted_all, obs, weight_all, exposure = activity_scale_arrays(
        log_rate, input_count, output_count, scale)

    # Finiteness as well as positive exposure. A study may carry a missing output count for some
    # oligo x condition pair, and one NaN poisons the weighted sums, so the whole subtask returns
    # nan instead of dropping a row: voichek_2024_op1 lost the correlation in all 18 subtasks to a
    # NaN rate of 0.1-6.3%, where masking recovers r = 0.56 over 3,228 of 3,231 rows.
    # `recompute_allelic_skew` already guards this way.
    measured = exposure & np.isfinite(obs)

    unweighted_per_cell: list[float | None] = []
    weighted_per_cell: list[float | None] = []

    for subtask_idx in range(num_subtasks):
        mask = measured[:, subtask_idx]

        if mask.sum() < 2:
            unweighted_per_cell.append(None)
            weighted_per_cell.append(None)
            continue

        predicted = predicted_all[mask, subtask_idx]
        observed = obs[mask, subtask_idx]

        if predicted.std() == 0 or observed.std() == 0:
            unweighted_per_cell.append(None)
            weighted_per_cell.append(None)
            continue

        unweighted_corr = correlation_fn(predicted, observed, np.ones(len(observed)))
        unweighted_per_cell.append(unweighted_corr if np.isfinite(unweighted_corr) else None)

        weighted_corr = correlation_fn(predicted, observed, weight_all[mask, subtask_idx])
        weighted_per_cell.append(weighted_corr if np.isfinite(weighted_corr) else None)

    return unweighted_per_cell, weighted_per_cell


def recompute_within_group_corr(
    log_rate: np.ndarray, input_count: np.ndarray, output_count: np.ndarray,
    subset: np.ndarray, num_subtasks: int, correlation_fn=None, min_group_size: int = 2,
    scale: str = ACTIVITY_SCALE_DEFAULT,
) -> tuple[list[float | None], list[float | None]]:
    """
    Per-cell within-group activity correlation (rho_group) from persisted eval
    predictions, both unweighted and precision-weighted. Mirrors
    `_PerCellTrainer._compute_within_group_corr_per_cell`: a correlation within each
    perturbation group (subset), Fisher-z averaged over groups with >= `min_group_size` measured
    members. Arrays are (N, num_subtasks); `subset` is (N,). `correlation_fn` defaults to
    the reported weighted Pearson.

    `min_group_size` defaults to 2, the smallest group a correlation is defined on. Raise it
    per study (config.yaml `schema.min_group_size`) where the group-size distribution makes
    that floor meaningless: a Pearson over exactly two points is always +/-1, so a study whose
    groups are mostly pairs reports an average of coin-flip signs rather than of fits. The
    outer Fisher-z mean over groups is equal-weighted, so each degenerate group counts as much as a real
    one. See scratch/audit_window_degeneracy.py.
    """

    import numpy as np

    correlation_fn = correlation_fn or _weighted_pearson
    # Same scale as the across-oligo metric: within an exon koplik_2025 is still a proportion, and
    # a group whose members sit near PSI = 0 would otherwise be ranked on a near-degenerate axis.
    predicted_all, obs, weight_all, measurable = activity_scale_arrays(
        log_rate, input_count, output_count, scale)

    # `np.isfinite(obs)` for the reason given in `recompute_activity_corr`: a NaN output count
    # passes the `input_count > 0` arm of this disjunction and then poisons the group's sums.
    valid_mask = measurable & np.isfinite(obs) & np.isfinite(predicted_all) & np.isfinite(weight_all) & (weight_all > 0)
    unique_subsets = np.unique(subset)

    unweighted_per_cell: list[float | None] = []
    weighted_per_cell: list[float | None] = []

    for subtask_idx in range(num_subtasks):
        cell_valid = valid_mask[:, subtask_idx]
        unweighted_corrs: list[float] = []
        weighted_corrs: list[float] = []

        for subset_id in unique_subsets:
            mask = cell_valid & (subset == subset_id)

            if mask.sum() < min_group_size:
                continue

            predicted = predicted_all[mask, subtask_idx]
            observed = obs[mask, subtask_idx]

            if predicted.std() == 0 or observed.std() == 0:
                continue

            unweighted_corr = correlation_fn(predicted, observed, np.ones(len(observed)))

            if np.isfinite(unweighted_corr):
                unweighted_corrs.append(float(unweighted_corr))

            weighted_corr = correlation_fn(predicted, observed, weight_all[mask, subtask_idx])

            if np.isfinite(weighted_corr):
                weighted_corrs.append(weighted_corr)

        unweighted_per_cell.append(fisher_z_mean(np.asarray(unweighted_corrs)) if unweighted_corrs else None)
        weighted_per_cell.append(fisher_z_mean(np.asarray(weighted_corrs)) if weighted_corrs else None)

    return unweighted_per_cell, weighted_per_cell



def recompute_allelic_skew(
    log_rate: np.ndarray, input_count: np.ndarray, output_count: np.ndarray,
    subset: np.ndarray, allele: np.ndarray, num_subtasks: int, correlation_fn=None,
    scale: str = ACTIVITY_SCALE_DEFAULT,
) -> tuple[list[float | None], list[float | None]]:
    """
    Per-cell allelic-skew correlation, both unweighted and precision-weighted (METHODS
    variant_corr), from eval predictions -- the variant_corr analogue of
    `recompute_activity_corr`.

    Collapse each subset's rows to alleles (summing counts) and, for every measured
    allele pair, form the observed skew `Delta = obs_a - obs_b` and the predicted skew
    `theta_a - theta_b`. Pool the pairs across all of a cell's subsets and correlate
    predicted against observed skew, in a single pairing pass: unweighted, and
    precision-weighted by the inverse variance of the observed skew (so coin-flip pairs
    near the noise floor barely move the correlation). This is the across-pairs twin of
    the within-locus `recompute_within_group_corr`. `correlation_fn` defaults to the
    reported weighted Pearson.
    """

    import numpy as np

    correlation_fn = correlation_fn or _weighted_pearson

    measured = (input_count > 0) & np.isfinite(output_count)
    unique_subsets = np.unique(subset)
    unweighted_per_cell: list[float | None] = []
    weighted_per_cell: list[float | None] = []

    for subtask_idx in range(num_subtasks):
        cell_measured = measured[:, subtask_idx]
        observed_skew_list: list[float] = []
        predicted_skew_list: list[float] = []
        precision_list: list[float] = []

        for subset_id in unique_subsets:
            row_indices = np.nonzero(cell_measured & (subset == subset_id))[0]

            if row_indices.size < 2:
                continue

            pred: dict[int, float] = {}
            in_sum: dict[int, float] = {}
            out_sum: dict[int, float] = {}

            for i in row_indices:
                a = int(allele[i])
                pred[a] = float(log_rate[i, subtask_idx])
                in_sum[a] = in_sum.get(a, 0.0) + float(input_count[i, subtask_idx])
                out_sum[a] = out_sum.get(a, 0.0) + float(output_count[i, subtask_idx])

            alleles = list(pred)

            if len(alleles) < 2:
                continue

            _, activities, _, eligible = activity_scale_arrays(
                np.asarray([pred[a] for a in alleles]),
                np.asarray([in_sum[a] for a in alleles]),
                np.asarray([out_sum[a] for a in alleles]),
                scale,
            )
            obs = {
                a: value for a, value, valid in zip(alleles, activities, eligible)
                if valid and np.isfinite(value)
            }
            alleles = list(obs)

            for j in range(len(alleles)):
                for k in range(j + 1, len(alleles)):
                    a, b = alleles[j], alleles[k]
                    observed_skew = obs[a] - obs[b]

                    if observed_skew == 0.0:
                        continue

                    variance = (1.0 / (in_sum[a] + 1.0) + 1.0 / (out_sum[a] + 1.0)
                        + 1.0 / (in_sum[b] + 1.0) + 1.0 / (out_sum[b] + 1.0))
                    observed_skew_list.append(observed_skew)
                    predicted_skew_list.append(pred[a] - pred[b])
                    precision_list.append(1.0 / variance)

        if len(observed_skew_list) >= 2:
            predicted = np.asarray(predicted_skew_list)
            observed = np.asarray(observed_skew_list)
            unweighted_per_cell.append(correlation_fn(predicted, observed, np.ones(len(observed))))
            weighted_per_cell.append(correlation_fn(predicted, observed, np.asarray(precision_list)))
        else:
            unweighted_per_cell.append(None)
            weighted_per_cell.append(None)

    return unweighted_per_cell, weighted_per_cell
