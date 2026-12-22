"""One prediction-array scoring path for validation, evaluation and exports."""

from __future__ import annotations

import numpy as np
import torch

from reporter.evaluation import fisher_z_mean, multinomial_activity_corr
from reporter.metrics import (
    METRIC_VERSION,
    activity_scale_arrays,
    recompute_activity_corr,
    recompute_allelic_skew,
    recompute_within_group_corr,
)
from reporter.training.tasks import make_task


def finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def mean_correlation(values):
    return finite(fisher_z_mean(np.array([np.nan if v is None else v for v in values])))


def score(arrays, schema):
    logits = arrays["log_rate"]
    if len(logits) == 0 or not np.isfinite(logits).all():
        raise ValueError("Missing or nonfinite predictions")
    batch = {
        k: torch.as_tensor(arrays[k], dtype=torch.float64)
        for k in ("input_count", "output_count", "bin_counts")
        if k in arrays
    }
    result = make_task(schema.kind).compute(
        torch.as_tensor(logits, dtype=torch.float64), training=False, **batch
    )
    numerator = result["per_cell_loss_sum"].numpy()
    denominator = result["per_cell_count_sum"].numpy()
    per_read = np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0
    )
    metrics = {
        "metric_version": METRIC_VERSION,
        "activity_scale": schema.activity_scale,
        "n_observations": len(logits),
        "loss": float(result["loss"]),
        "nll_per_read": finite(np.nanmean(per_read)),
        "subtasks": {
            name: {
                "excess_nll_sum": float(n),
                "read_count_sum": float(d),
                "nll_per_read": finite(r),
            }
            for name, n, d, r in zip(
                schema.subtask_names, numerator, denominator, per_read, strict=False
            )
        },
    }
    if schema.kind == "binned":
        metrics["r_Global"] = finite(multinomial_activity_corr(arrays["bin_counts"], logits))
    else:
        x, y = arrays["input_count"], arrays["output_count"]
        _, values = recompute_activity_corr(
            logits, x, y, schema.num_subtasks, scale=schema.activity_scale
        )
        metrics["r_Global"] = mean_correlation(values)
        for name, value in zip(schema.subtask_names, values, strict=False):
            metrics["subtasks"][name]["r_Global"] = finite(value)
        if schema.variant_metric == "locus":
            _, values = recompute_within_group_corr(
                logits,
                x,
                y,
                arrays["subset_ids"],
                schema.num_subtasks,
                min_group_size=schema.min_group_size,
                scale=schema.activity_scale,
            )
            metrics["r_MeanWindow"] = mean_correlation(values)
        elif schema.variant_metric == "variant":
            _, values = recompute_allelic_skew(
                logits, x, y, arrays["subset_ids"], arrays["allele_ids"], schema.num_subtasks,
                scale=schema.activity_scale,
            )
            metrics["r_Variant"] = mean_correlation(values)
    if "cell_line_columns" in arrays:
        from reporter.cell_line import cell_line_metrics

        columns = arrays["cell_line_columns"]
        values = cell_line_metrics(
            logits[:, columns],
            arrays["input_count"][:, columns],
            arrays["output_count"][:, columns],
            arrays["cluster_ids"],
            scale=schema.activity_scale,
        )
        metrics.update({key: values[key] for key in ("r_CellLine", "f_CellLine")})
        metrics["cell_line_cohort"] = {
            "names": arrays["cell_line_names"].tolist(),
            "n_complete": values["n_complete"],
            "n_scorable": values["n_scorable"],
        }
    if not np.isfinite(metrics["loss"]) or metrics["nll_per_read"] is None:
        raise ValueError("No finite loss/read-count normalization")
    return metrics


def collapse_diagnostics(arrays, schema):
    """Only exact prediction collapse on eligible validation observations triggers recovery."""
    logits = arrays["log_rate"]
    if len(logits) == 0 or not np.isfinite(logits).all():
        raise ValueError("Missing/nonfinite predictions are failures, not collapse")
    if schema.kind == "binned":
        counts = arrays["bin_counts"]
        total = counts.sum(axis=1)
        valid = np.isfinite(counts).all(axis=1) & (counts >= 0).all(axis=1) & (total > 0)
        prediction = np.exp(logits - logits.max(axis=1, keepdims=True))
        prediction /= prediction.sum(axis=1, keepdims=True)
        observation = np.divide(
            counts, total[:, None], out=np.zeros_like(counts, dtype=float), where=total[:, None] > 0
        )
        pairs = [(schema.subtask_names[0], prediction[valid], observation[valid])]
    else:
        # Test raw scalar outputs, not a nonlinear transform that can saturate.
        _, observed, _, exposure = activity_scale_arrays(
            logits, arrays["input_count"], arrays["output_count"], schema.activity_scale
        )
        valid = exposure & np.isfinite(observed)
        pairs = [
            (name, logits[valid[:, c], c], observed[valid[:, c], c])
            for c, name in enumerate(schema.subtask_names)
        ]
    detail = {}
    for name, predicted, observed in pairs:
        eligible = len(predicted) >= 2 and not np.all(observed == observed[0])
        exact = bool(eligible and np.all(predicted == predicted[0]))
        spread = float(np.max(np.ptp(predicted, axis=0))) if len(predicted) else None
        detail[name] = {
            "eligible_rows": len(predicted),
            "eligible": bool(eligible),
            "exactly_constant": exact,
            "prediction_range": spread,
            "near_constant": bool(eligible and not exact and spread <= 1e-8),
        }
    return {"collapsed": any(d["exactly_constant"] for d in detail.values()), "subtasks": detail}
