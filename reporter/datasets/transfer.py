"""Eligibility of perturbations whose measured source parents are held out."""

import re

import numpy as np
import pandas as pd

SOURCE_TEST_PARENT = "source_test_parent"
RESERVED_TEST = "reserved_test"


def cluster_column(frame, *, required=False):
    """Read the task's explicit threshold column without assuming its metric."""
    columns = [column for column in frame if re.fullmatch(r"cluster\d+", column)]
    if len(columns) > 1 or (required and not columns):
        raise ValueError("Require exactly one cluster<NN> column containing nonnegative integers")
    return columns[0] if columns else None


def source_test_membership(source, source_membership, target, *, task):
    """Return test/excluded labels and an audit; never allocate source partitions.

    Parent identity uses the shared cluster<NN> column within this pair. An orphan is
    excluded even when its ordinary shard happens to be a source test shard.
    Validate upstream linkage before using it, including excluded target rows.
    """
    cluster = cluster_column(source, required=True)
    if cluster_column(target, required=True) != cluster:
        raise ValueError(f"{task}: paired cluster columns differ")
    for name, frame in (("source", source), ("target", target)):
        for column in ("shard", cluster):
            if (column not in frame or not pd.api.types.is_integer_dtype(frame[column])
                    or frame[column].isna().any() or frame[column].lt(0).any()):
                raise ValueError(f"{task}: {name} {column} must contain nonnegative integers")
    if len(source) != len(source_membership) or set(source_membership.split) - {
        "training", "validation", "test"
    }:
        raise ValueError(f"{task}: invalid source partitions")
    for key in ("shard", cluster):
        labeled = pd.DataFrame({"key": source[key].to_numpy(),
                                "split": source_membership.split.to_numpy()})
        if labeled.groupby("key").split.nunique().gt(1).any():
            raise ValueError(f"{task}: source {key} spans partitions")
    joint = pd.concat([source[["shard", cluster, "seq"]],
                       target[["shard", cluster, "seq"]]], ignore_index=True)
    joint["seq"] = joint.seq.str.upper()
    for key in (cluster, "seq"):
        if joint.groupby(key).shard.nunique().gt(1).any():
            raise ValueError(f"{task}: paired {key} spans shards")
    parents = pd.Series(source_membership.split.to_numpy(), index=source[cluster])
    parents = parents.loc[~parents.index.duplicated()]
    parent_split = target[cluster].map(parents).fillna("orphan")
    labels = np.where(parent_split.eq("test"), "test", "excluded")
    if not np.any(labels == "test"):
        raise ValueError(f"{task}: no mutations have a source-test parent")
    audit = {
        "policy": SOURCE_TEST_PARENT,
        "eligible_rows": int((labels == "test").sum()),
        "eligible_parent_clusters": int(target.loc[labels == "test", cluster].nunique()),
        "excluded_rows": int((labels == "excluded").sum()),
        "excluded_by_parent_split": {
            split: int(parent_split.eq(split).sum())
            for split in ("training", "validation", "orphan")
        },
    }
    return labels, audit


def source_test_components(source, membership, target, *, pool):
    """Use the already allocated source components without adding target leakage units."""
    units = pd.Series(membership.cluster.to_numpy(), index=source.shard)
    units = units.loc[~units.index.duplicated()]
    # Orphan shards cannot contribute eligible rows; their labels remain auditable.
    return [units.get(shard, f"transfer-orphan-shard:{pool}:{shard}") for shard in target.shard]
