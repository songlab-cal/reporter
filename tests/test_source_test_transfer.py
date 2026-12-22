"""Ordinary-shard transfer follows source test shards without changing source splits."""

import numpy as np
import pandas as pd
import pytest

from reporter.datasets.prepare import load_partition, prepare, verify
from reporter.experiments.artifacts import digest, file_digest, write_completion, write_json


def paired_bundle(root, cluster_column="cluster90"):
    raw = root / "raw"
    raw.mkdir(parents=True)
    source = pd.DataFrame({
        "oligo_id": [f"parent-{i}" for i in range(36)],
        "seq": [format(i, "016b").translate(str.maketrans("01", "AC")) for i in range(36)],
        "shard": np.repeat(np.arange(18), 2), cluster_column: np.arange(36),
    })
    source.to_parquet(raw / "source.parquet", index=False)
    sources = {"source": {"path": raw / "source.parquet", "cluster_pool": "paired"}}
    options = {"task_holdout_sizes": {"source": 5}, "processing_version": "fixture",
               "minimum_holdout_clusters": 2}
    prepare(sources, root / "source_only", **options)
    source_members = pd.read_parquet(root / "source_only/source.parquet")
    test_shard = int(source.loc[source_members.split.eq("test"), "shard"].iloc[0])
    target = source.loc[source.index.repeat(2)].reset_index(drop=True)
    target["oligo_id"] = [f"mutant-{i}" for i in range(len(target))]
    target["seq"] = [format(i + 1000, "016b").translate(str.maketrans("01", "AC")) for i in range(len(target))]
    target.loc[len(target)] = ["orphan", "T" * 16, test_shard, 10000]
    target.to_parquet(raw / "target.parquet", index=False)
    sources["target"] = {"path": raw / "target.parquet", "cluster_pool": "paired",
                         "role": "transfer", "transfer_source": "source",
                         "transfer_partition_policy": "source_test_parent"}
    return source, target, sources, options


@pytest.mark.parametrize("cluster_column", ["cluster60", "cluster65", "cluster90"])
def test_test_shards_parent_eligibility_and_reproducibility(tmp_path, cluster_column):
    source, target, sources, options = paired_bundle(tmp_path, cluster_column)
    manifest = prepare(sources, tmp_path / "splits", **options)
    repeated = prepare(sources, tmp_path / "repeat", **options)
    assert manifest == repeated
    assert verify(tmp_path / "splits") == manifest["dataset_id"]
    assert file_digest(tmp_path / "source_only/source.parquet") == file_digest(tmp_path / "splits/source.parquet")
    source_members = pd.read_parquet(tmp_path / "splits/source.parquet")
    held = source.loc[source_members.split.eq("test")]
    expected = target.loc[target.shard.isin(held.shard) & target[cluster_column].isin(held[cluster_column])]
    assert manifest["tasks"]["source"]["diversity_column"] == cluster_column
    assert manifest["tasks"]["target"]["diversity_column"] == cluster_column
    actual = load_partition(tmp_path / "splits", "target", "test")
    assert actual.oligo_id.tolist() == expected.oligo_id.tolist()
    assert "orphan" not in actual.oligo_id.tolist()
    audit = manifest["tasks"]["target"]["transfer_eligibility"]
    assert audit["eligible_rows"] == 2 * len(held)
    assert audit["excluded_by_parent_split"]["orphan"] == 1
    assert audit["eligible_rows"] + audit["excluded_rows"] == len(target)
    assert manifest["tasks"]["target"]["counts"]["training"] == 0
    assert manifest["tasks"]["target"]["counts"]["validation"] == 0
    for split in ("training", "validation"):
        with pytest.raises(ValueError, match="test-only"):
            load_partition(tmp_path / "splits", "target", split)


def resign(splits, manifest):
    manifest.pop("dataset_id")
    manifest["dataset_id"] = digest(manifest)
    write_json(splits / "metadata.json", manifest)
    write_completion(splits, dependencies={f"source:{name}": spec["source_sha256"]
                                           for name, spec in manifest["tasks"].items()},
                     outputs=["metadata.json", "source.parquet", "target.parquet"])


@pytest.mark.parametrize("row_kind", ["training_parent", "orphan"])
def test_verify_and_loader_reject_scoring_ineligible_rows_even_when_resigned(tmp_path, row_kind):
    source, target, sources, options = paired_bundle(tmp_path)
    splits = tmp_path / "splits"
    manifest = prepare(sources, splits, **options)
    members = pd.read_parquet(splits / "target.parquet")
    source_members = pd.read_parquet(splits / "source.parquet")
    if row_kind == "orphan":
        index = target.index[target.oligo_id.eq("orphan")][0]
    else:
        cluster = source.loc[source_members.split.eq("training"), "cluster90"].iloc[0]
        index = target.index[target.cluster90.eq(cluster)][0]
    members.loc[index, "split"] = "test"
    members.to_parquet(splits / "target.parquet", index=False)
    entry = manifest["tasks"]["target"]
    entry["split_sha256"] = file_digest(splits / "target.parquet")
    entry["counts"]["test"] += 1
    entry["excluded_rows"] -= 1
    resign(splits, manifest)
    with pytest.raises(ValueError, match="source-test parents"):
        verify(splits)
    with pytest.raises(ValueError, match="source-test parents"):
        load_partition(splits, "target", "test")


@pytest.mark.parametrize("defect", ["different_parent_shard", "sequence_crosses_shards", "reserved", "missing_parent_column", "wrong_pool", "missing_source"])
def test_bad_upstream_linkage_is_rejected(tmp_path, defect):
    source, target, sources, options = paired_bundle(tmp_path)
    if defect == "different_parent_shard":
        target.loc[0, "shard"] = 1
    elif defect == "sequence_crosses_shards":
        target.loc[0, "seq"] = source.loc[2, "seq"]
    elif defect == "reserved":
        target.loc[0, "shard"] = -1
    elif defect == "missing_parent_column":
        target = target.drop(columns="cluster90")
    elif defect == "wrong_pool":
        sources["target"]["cluster_pool"] = "unrelated"
    else:
        sources["target"]["transfer_source"] = "absent"
    target.to_parquet(sources["target"]["path"], index=False)
    with pytest.raises(ValueError, match="spans shards|nonnegative integers|training source"):
        prepare(sources, tmp_path / "splits", **options)
    assert not (tmp_path / "splits").exists()


@pytest.mark.parametrize("defect", ["threshold_mismatch", "ambiguous_columns", "wrong_pin", "cluster_crosses_shards"])
def test_threshold_cluster_contract_is_enforced(tmp_path, defect):
    source, target, sources, options = paired_bundle(tmp_path, "cluster65")
    if defect == "threshold_mismatch":
        target = target.rename(columns={"cluster65": "cluster60"})
        expected = "paired cluster columns differ"
    elif defect == "ambiguous_columns":
        target["cluster90"] = target.cluster65
        expected = "exactly one cluster"
    elif defect == "wrong_pin":
        sources["source"]["cluster_column"] = "cluster60"
        expected = "pinned source protocol"
    else:
        source.loc[2, "cluster65"] = source.loc[0, "cluster65"]
        source.to_parquet(sources["source"]["path"], index=False)
        expected = "Split leakage for cluster65"
    target.to_parquet(sources["target"]["path"], index=False)
    with pytest.raises(ValueError, match=expected):
        prepare(sources, tmp_path / "splits", **options)
    assert not (tmp_path / "splits").exists()


def test_reserved_v7_bundle_remains_readable(tmp_path):
    _, _, sources, options = paired_bundle(tmp_path)
    sources.pop("target")
    manifest = prepare(sources, tmp_path / "splits", **options)
    manifest["schema_version"] = 7
    manifest["algorithm"] = "reserved-test-transfer-v7"
    for entry in manifest["tasks"].values():
        entry.pop("excluded_rows")
        entry.pop("transfer_partition_policy")
    manifest.pop("dataset_id")
    manifest["dataset_id"] = digest(manifest)
    write_json(tmp_path / "splits/metadata.json", manifest)
    write_completion(tmp_path / "splits", dependencies={}, outputs=["metadata.json", "source.parquet"])
    assert verify(tmp_path / "splits") == manifest["dataset_id"]


@pytest.mark.parametrize("task", ["ecoli_promoter_tss", "at_promoter_v24_native"])
def test_retired_promoter_splits_cannot_be_trained(task):
    from reporter.experiments.task_roles import require_training_dataset

    for manifest in ({"schema_version": 7}, {"schema_version": 8, "tasks": {}}):
        with pytest.raises(ValueError, match="source-balanced"):
            require_training_dataset(task, manifest)
