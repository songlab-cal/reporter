import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reporter.evaluation import fisher_z_mean  # noqa: E402
from reporter.metrics import (recompute_allelic_skew, recompute_within_group_corr,
                              activity_scale_arrays, _weighted_pearson)  # noqa: E402


def _skew_fixture():
    # Three ref/alt pairs (subsets A, B, C), one cell, all deeply measured. Each pair's
    # allele 1 has progressively less RNA, so the observed skews are ordered A > B > C.
    subset = np.array(["A", "A", "B", "B", "C", "C"])
    allele = np.array([0, 1, 0, 1, 0, 1])
    input_count = np.full((6, 1), 1000.0)
    output_count = np.array([[1000.0], [100.0], [1000.0], [500.0], [1000.0], [900.0]])

    return subset, allele, input_count, output_count


def _observed_log_ratio(input_count, output_count):
    """ The per-row observed activity the scorer correlates against: log(y + 1) - log(x + 1) """

    return np.log(output_count + 1.0) - np.log(input_count + 1.0)


def test_allelic_skew_corr_perfect() -> None:
    subset, allele, input_count, output_count = _skew_fixture()
    # The metric is a PEARSON correlation of predicted against observed skew, so a perfect score
    # needs the two to be exactly linear -- correct ranking alone is not enough (that was true of
    # the Spearman this replaced). Predicting each allele's own observed activity makes every
    # predicted skew equal its observed skew, which is the only construction that pins r to +1.
    log_rate = _observed_log_ratio(input_count, output_count)

    unweighted, weighted = recompute_allelic_skew(log_rate, input_count, output_count, subset, allele,
        num_subtasks=1)
    assert unweighted[0] == pytest.approx(1.0)
    assert weighted[0] == pytest.approx(1.0)


def test_allelic_skew_corr_anticorrelated() -> None:
    subset, allele, input_count, output_count = _skew_fixture()
    # Negating the predictions flips every skew's sign while keeping the relationship linear.
    log_rate = -_observed_log_ratio(input_count, output_count)

    unweighted, weighted = recompute_allelic_skew(log_rate, input_count, output_count, subset, allele,
        num_subtasks=1)
    assert unweighted[0] == pytest.approx(-1.0)
    assert weighted[0] == pytest.approx(-1.0)


def test_allelic_skew_corr_monotonic_but_nonlinear_is_below_one() -> None:
    # Guards the Spearman -> Pearson migration: these predictions rank the three pairs correctly, so
    # the old rank correlation scored exactly 1.0, but they are not a linear function of the observed
    # skews. Pearson must land just short of 1 rather than saturating.
    subset, allele, input_count, output_count = _skew_fixture()
    log_rate = np.array([[0.0], [-1.0], [0.0], [-0.3], [0.0], [-0.05]])

    unweighted, __ = recompute_allelic_skew(log_rate, input_count, output_count, subset, allele,
        num_subtasks=1)
    assert 0.9 < unweighted[0] < 1.0


def test_allelic_skew_corr_too_few_pairs_is_none() -> None:
    # A single scorable pair cannot yield a correlation.
    subset = np.array(["A", "A"])
    allele = np.array([0, 1])
    input_count = np.full((2, 1), 100.0)
    output_count = np.array([[100.0], [10.0]])
    log_rate = np.array([[0.0], [-1.0]])
    unweighted, weighted = recompute_allelic_skew(log_rate, input_count, output_count, subset, allele,
        num_subtasks=1)
    assert unweighted[0] is None
    assert weighted[0] is None


def test_fisher_z_mean() -> None:
    assert abs(fisher_z_mean(np.array([0.5, 0.5, 0.5])) - 0.5) < 1e-9
    assert np.isnan(fisher_z_mean(np.array([np.nan, np.nan])))
    # z-space average differs from the arithmetic mean for spread correlations
    assert fisher_z_mean(np.array([0.9, 0.0])) != 0.45


def test_within_group_uses_equal_weight_fisher_mean():
    x = np.full((8, 1), 100.0)
    y = np.array([10, 30, 90, 10, 20, 40, 80, 160], dtype=float)[:, None]
    pred = np.array([0, 1, 1.5, 0, 3, 1, 4, 2], dtype=float)[:, None]
    groups = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    actual_unweighted, actual_weighted = recompute_within_group_corr(pred, x, y, groups, 1)
    p, obs, w, _ = activity_scale_arrays(pred, x, y)
    for weights, actual in [(np.ones_like(w), actual_unweighted), (w, actual_weighted)]:
        rs = np.array([_weighted_pearson(p[groups == g, 0], obs[groups == g, 0],
                                        weights[groups == g, 0]) for g in [0, 1]])
        assert actual[0] == pytest.approx(fisher_z_mean(rs))
        assert not np.isclose(actual[0], rs.mean())


def test_within_group_uses_scale_specific_eligibility():
    x = np.array([0, 100, 100, 100.0])[:, None]
    y = np.array([200, 10, 40, 90.0])[:, None]
    pred = np.array([-5, 0, 1, 1.2])[:, None]
    groups = np.zeros(4)
    for scale in ["log_ratio", "log_odds"]:
        _, actual = recompute_within_group_corr(pred, x, y, groups, 1, scale=scale)
        p, obs, w, valid = activity_scale_arrays(pred, x, y, scale)
        m = valid[:, 0]
        expected = _weighted_pearson(p[m, 0], obs[m, 0], w[m, 0])
        assert actual[0] == pytest.approx(fisher_z_mean(np.array([expected])))
        assert int(m.sum()) == (4 if scale == "log_odds" else 3)


def test_splicing_log_odds_uses_shared_beta_curvature_weight():
    x = np.array([0.0, 3.0, 10.0])[:, None]
    y = np.array([8.0, 2.0, 0.0])[:, None]
    theta = np.array([1.0, -0.5, -2.0])[:, None]
    predicted, observed, weight, valid = activity_scale_arrays(theta, x, y, "log_odds")
    assert np.array_equal(predicted, theta)
    assert np.allclose(observed[:, 0], np.log((y[:, 0] + 1) / (x[:, 0] + 1)))
    assert np.allclose(weight[:, 0], (x[:, 0] + 1) * (y[:, 0] + 1) / (x[:, 0] + y[:, 0] + 2))
    assert valid[:, 0].tolist() == [True, True, True]


def test_within_group_empty_constant_and_perfect_groups():
    x = np.full((4, 1), 100.0)
    y = np.array([10, 20, 10, 20.0])[:, None]
    pred = np.log(y + 1) - np.log(x + 1)
    groups = np.array([0, 0, 1, 1])
    _, actual = recompute_within_group_corr(pred, x, y, groups, 1)
    assert actual[0] == pytest.approx(0.999999)
    assert recompute_within_group_corr(pred, x, y, groups, 1, min_group_size=3) == ([None], [None])
    assert recompute_within_group_corr(np.zeros_like(pred), x, y, groups, 1) == ([None], [None])
