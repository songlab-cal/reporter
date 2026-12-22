"""Row targets alone must not produce holdouts dominated by one source cluster."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from reporter.datasets.prepare import (
    PARTITIONS,
    _reduce_holdout_overshoot,
    _small_holdout_assignment,
    prepare,
    verify,
)
from reporter.experiments.artifacts import digest, write_completion, write_json


def source(tmp_path, *, clusters=12, rows_per_cluster=40):
    path = tmp_path / "raw" / "fixture.parquet"
    path.parent.mkdir(parents=True)
    n = clusters * rows_per_cluster
    pd.DataFrame(
        {
            "seq": [format(i, "024b").translate(str.maketrans("01", "AC")) for i in range(n)],
            "shard": np.repeat(np.arange(clusters), rows_per_cluster),
            "cluster90": np.repeat(np.arange(clusters), rows_per_cluster),
        }
    ).to_parquet(path, index=False)
    return {"task": {"path": path}}


def test_cluster_floor_overrides_satisfied_row_target(tmp_path):
    sources = source(tmp_path)
    manifest = prepare(
        sources,
        tmp_path / "splits",
        task_holdout_sizes={"task": 1},
        minimum_holdout_clusters=3,
        processing_version="fixture",
    )
    spec = manifest["tasks"]["task"]
    assert spec["diversity_column"] == "cluster90"
    assert spec["cluster_counts"] == {"training": 6, "validation": 3, "test": 3}
    assert spec["counts"] == {"training": 240, "validation": 120, "test": 120}
    assert verify(tmp_path / "splits") == manifest["dataset_id"]


def test_insufficient_cluster_diversity_never_publishes(tmp_path):
    sources = source(tmp_path, clusters=4)
    with pytest.raises(ValueError, match="source clusters cannot supply"):
        prepare(
            sources,
            tmp_path / "splits",
            task_holdout_sizes={"task": 1},
            minimum_holdout_clusters=2,
            processing_version="fixture",
        )
    assert not (tmp_path / "splits").exists()


def test_verify_rechecks_cluster_floor_from_original_rows(tmp_path):
    sources = source(tmp_path)
    root = tmp_path / "splits"
    manifest = prepare(
        sources,
        root,
        task_holdout_sizes={"task": 1},
        minimum_holdout_clusters=3,
        processing_version="fixture",
    )
    manifest["minimum_holdout_clusters"] = 4
    manifest.pop("dataset_id")
    manifest["dataset_id"] = digest(manifest)
    write_json(root / "metadata.json", manifest)
    write_completion(
        root,
        dependencies={"source:task": manifest["tasks"]["task"]["source_sha256"]},
        outputs=["metadata.json", "task.parquet"],
    )
    with pytest.raises(ValueError, match="cluster diversity"):
        verify(root)


def test_missing_cluster_labels_rejected(tmp_path):
    sources = source(tmp_path)
    path = sources["task"]["path"]
    frame = pd.read_parquet(path)
    frame["cluster90"] = frame.cluster90.astype(float)
    frame.loc[0, "cluster90"] = np.nan
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing source clusters"):
        prepare(
            sources,
            tmp_path / "splits",
            task_holdout_sizes={"task": 1},
            minimum_holdout_clusters=3,
            processing_version="fixture",
        )
    assert not (tmp_path / "splits").exists()


@pytest.mark.parametrize("cluster_floor,expected_test", [(2, (10, 8)), (3, (11, 9))])
def test_refinement_retains_shared_groups_and_diversity(cluster_floor, expected_test):
    rows = {
        "big": {"a": 12, "b": 7},
        "fill": {"a": 4, "b": 3},
        "val": {"a": 6, "b": 6},
        "near": {"a": 6, "b": 5},
        "tiny": {"a": 1, "b": 1},
    }
    clusters = {unit: dict.fromkeys(("a", "b"), {"big": 2, "val": 3}.get(unit, 1)) for unit in rows}
    assigned = dict(zip(rows, ("test", "test", "validation", "training", "training"), strict=True))
    targets = {"a": {"validation": 5, "test": 10}, "b": {"validation": 5, "test": 8}}

    def refine(assignments, counts, diversity):
        return _reduce_holdout_overshoot(
            assignments,
            counts,
            diversity,
            targets,
            seed=42,
            minimum_training_rows=6,
            minimum_holdout_clusters=cluster_floor,
        )

    result = refine(assigned, rows, clusters)

    def reverse(values):
        return dict(reversed(list(values.items())))

    assert result == refine(reverse(assigned), reverse(rows), reverse(clusters))
    assert set(result) == set(rows)
    test_counts = tuple(sum(rows[u][t] for u in rows if result[u] == "test") for t in ("a", "b"))
    assert test_counts == expected_test
    for task in targets:
        for split in PARTITIONS:
            units = [u for u in rows if result[u] == split]
            assert sum(rows[u][task] for u in units) >= (
                6 if split == "training" else targets[task][split]
            )
            assert sum(clusters[u][task] for u in units) >= (
                1 if split == "training" else cluster_floor
            )


def test_small_pool_search_matches_exhaustive_partition_oracle():
    rows = np.asarray([[8, 2], [3, 7], [4, 4], [2, 5], [5, 3], [1, 1]])
    clusters = np.ones_like(rows)
    row_minima = np.asarray([[3, 3], [5, 5], [5, 5]])
    cluster_minima = np.ones_like(row_minima)
    initial = np.asarray([2, 2, 1, 1, 0, 0])
    feasible_costs = []
    for assignment in product(range(3), repeat=len(rows)):
        labels = np.asarray(assignment)
        if all(
            np.all(rows[labels == split].sum(axis=0) >= row_minima[split])
            and np.all(clusters[labels == split].sum(axis=0) >= cluster_minima[split])
            for split in range(3)
        ):
            feasible_costs.append(rows[labels != 0].sum())
    result = _small_holdout_assignment(initial, rows, clusters, row_minima, cluster_minima)
    assert rows[result != 0].sum() == min(feasible_costs)
    assert rows[result != 0].sum() < rows[initial != 0].sum()
    for split in range(3):
        assert np.all(rows[result == split].sum(axis=0) >= row_minima[split])
        assert np.all(clusters[result == split].sum(axis=0) >= cluster_minima[split])
