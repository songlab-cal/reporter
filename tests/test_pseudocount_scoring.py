from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from reporter.data import StudySchema
from reporter.experiments.scoring import score
from reporter.metrics import activity_scale_arrays, recompute_allelic_skew

ROOT = Path(__file__).resolve().parents[1]
PSEUDOCOUNT_TASKS = {
    "human_tx_a25", "drosophila_enhancer", "at_enhancer", "sorghum_enhancer",
    "tomato_enhancer", "maize_enhancer", "at_promoter_v24_native",
    "at_promoter_v24_gatc", "ecoli_promoter_tss", "ecoli_promoter_scanmut",
}


def test_only_pseudocount_tasks_use_unsmoothed_activity():
    tasks = {
        path.stem: yaml.safe_load(path.read_text())
        for path in (ROOT / "configs/tasks").glob("*.yaml")
    }
    selected = {
        name for name, task in tasks.items()
        if task["schema"].get("activity_scale") == "log_ratio_unsmoothed"
    }
    assert selected == PSEUDOCOUNT_TASKS


def test_pseudocount_activity_preserves_ratios_and_existing_weights():
    x = np.array([1.0, 8.0, 0.5, 3.0])
    activity = np.array([4.0, 4.0, 0.1, 2.0])
    y = x * activity
    prediction = np.log(activity)
    _, original_activity, original_weights, _ = activity_scale_arrays(prediction, x, y)
    for factor in [0.1, 1.0, 100.0]:
        p, observed, weights, valid = activity_scale_arrays(
            prediction, factor * x, factor * y, "log_ratio_unsmoothed"
        )
        np.testing.assert_array_equal(p, prediction)
        np.testing.assert_allclose(observed, prediction, atol=1e-14)
        expected_weights = (factor*x+1) * (factor*y+1) / (factor*x+factor*y+2)
        np.testing.assert_allclose(weights, expected_weights)
        assert valid.all()
        if factor == 1:
            np.testing.assert_array_equal(weights, original_weights)
    assert original_activity[0] != original_activity[1]


def test_raw_count_zeros_keep_their_existing_activity_and_weight():
    x = np.array([2.0, 0.0, 2.0, 0.0, np.nan])
    y = np.array([0.0, 3.0, 4.0, 0.0, 2.0])
    for scale, expected in [
        ("log_ratio", [True, False, True, False, False]),
        ("log_odds", [True, True, True, False, False]),
        ("log_ratio_unsmoothed", [False, False, True, False, False]),
    ]:
        _, observed, weights, valid = activity_scale_arrays(np.zeros_like(x), x, y, scale)
        assert valid.tolist() == expected
        np.testing.assert_allclose(weights, (x+1)*(y+1)/(x+y+2), equal_nan=True)
        if scale != "log_ratio_unsmoothed":
            np.testing.assert_allclose(observed, np.log(y+1)-np.log(x+1), equal_nan=True)


@pytest.mark.parametrize("variant_metric", ["locus", "variant"])
def test_full_scorer_uses_published_activities_without_changing_nll(variant_metric):
    rng = np.random.default_rng(42)
    x = np.exp(rng.uniform(-2, 3, (12, 3)))
    activity = rng.normal(size=(12, 3))
    arrays = {
        "log_rate": activity,
        "input_count": x,
        "output_count": x * np.exp(activity),
        "subset_ids": np.repeat(np.arange(3), 4),
        "allele_ids": np.tile(np.arange(4), 3),
        "cluster_ids": np.repeat(np.arange(3), 4),
        "cell_line_columns": np.arange(3),
        "cell_line_names": np.array(["a", "b", "c"]),
    }
    schema = StudySchema(
        study="synthetic", kind="count", subtasks=("a", "b", "c"),
        variant_metric=variant_metric, activity_scale="log_ratio_unsmoothed",
    )
    actual = score(arrays, schema)
    old = score(arrays, replace(schema, activity_scale="log_ratio"))
    assert actual["loss"] == old["loss"]
    assert actual["nll_per_read"] == old["nll_per_read"]
    assert old["r_Global"] < 0.99
    assert actual["activity_scale"] == "log_ratio_unsmoothed"
    auxiliary = "r_MeanWindow" if variant_metric == "locus" else "r_Variant"
    for key in ["r_Global", auxiliary, "r_CellLine"]:
        assert actual[key] == pytest.approx(0.999999)
    for subtask in schema.subtasks:
        assert actual["subtasks"][subtask]["r_Global"] == pytest.approx(1.0)


def test_allele_pair_weights_are_unchanged_after_count_pooling():
    x = np.array([1.0, 2.0, 8.0, 0.5, 4.0, 2.0, 16.0])[:, None]
    activity = np.array([1.0, 1.0, 4.0, 2.0, 0.25, 0.75, 3.0])[:, None]
    y, prediction = x * activity, np.log(activity)
    groups, alleles = np.array([0, 0, 0, 1, 1, 2, 2]), np.array([0, 0, 1, 0, 1, 0, 1])
    captured = {}
    for scale in ["log_ratio", "log_ratio_unsmoothed"]:
        def capture(predicted, observed, weights, scale=scale):
            captured[scale] = (observed.copy(), weights.copy())
            return 0.0

        recompute_allelic_skew(
            prediction, x, y, groups, alleles, 1, correlation_fn=capture, scale=scale,
        )
    original, updated = captured["log_ratio"], captured["log_ratio_unsmoothed"]
    np.testing.assert_array_equal(original[1], updated[1])
    np.testing.assert_allclose(updated[0], np.log([1/4, 2/0.25, 0.75/3]))
    assert not np.allclose(original[0], updated[0])
