"""Fixed holdout targets using whole leakage units; all remaining rows train.

The input is the study's processed, clustered parquet, not an old capped split.
All studies sharing a cluster pool must be prepared in the same invocation.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from reporter.datasets.transfer import (
    RESERVED_TEST,
    SOURCE_TEST_PARENT,
    cluster_column,
    source_test_components,
    source_test_membership,
)
from reporter.experiments.artifacts import (
    digest,
    file_digest,
    publish_directory,
    verify_completion,
    write_completion,
    write_json,
)

SPLIT_VERSION = "source-test-transfer-v8"
READABLE_VERSIONS = {SPLIT_VERSION: 8, "reserved-test-transfer-v7": 7,
                     "joint-equal-holdouts-diversity-v6": 6}
PARTITIONS = ("training", "validation", "test")
HOLDOUTS = ("test", "validation")


class Components:
    """Union leakage constraints; canonical roots are independent of row order."""

    def __init__(self):
        self.parent = {}

    def root(self, node):
        self.parent.setdefault(node, node)
        trail = []
        while self.parent[node] != node:
            trail.append(node)
            node = self.parent[node]
        for child in trail:
            self.parent[child] = node
        return node

    def join(self, first, second):
        a, b = sorted((self.root(first), self.root(second)))
        self.parent[b] = a


def _key(*parts):
    return json.dumps(parts, separators=(",", ":"), ensure_ascii=True)


def _group_keys(frame, column="subset"):
    if column is None or column not in frame:
        return ["seq:" + str(s).upper() for s in frame.seq]
    return [
        ("subset:" + str(group)) if pd.notna(group) else "seq:" + str(seq).upper()
        for group, seq in zip(frame[column], frame.seq, strict=False)
    ]


def _normalize_identifiers(frame, task, source_hash):
    """Return rows with a stable, unique string ``oligo_id`` without changing source bytes."""
    frame = frame.copy()
    if "oligo_id" in frame and (
        frame.oligo_id.isna().any() or frame.oligo_id.astype(str).duplicated().any()
    ):
        frame = frame.rename(columns={"oligo_id": "source_oligo_id"})
    if "oligo_id" not in frame:
        frame["oligo_id"] = [digest([task, source_hash, row]) for row in range(len(frame))]
    frame["oligo_id"] = frame.oligo_id.astype(str)
    if frame.oligo_id.duplicated().any():
        raise ValueError(f"{task}: duplicate oligo_id")
    return frame


def _holdout_targets(sources, task_holdout_sizes):
    def checked(size):
        if type(size) is not int or size <= 0:
            raise ValueError("holdout_size must be a positive integer for both validation and test")
        return size

    if not isinstance(task_holdout_sizes, dict):
        raise ValueError("task_holdout_sizes must map task IDs to positive integer sizes")
    if set(task_holdout_sizes) - set(sources):
        raise ValueError("task_holdout_sizes contains tasks absent from the preparation bundle")
    training_sources = {task for task, spec in sources.items() if spec.get("role") != "transfer"}
    if set(task_holdout_sizes) - training_sources:
        raise ValueError("Transfer tasks must not have validation/test holdout-size targets")
    missing = sorted(training_sources - set(task_holdout_sizes))
    if missing:
        raise ValueError(f"Missing explicit task_holdout_sizes for: {', '.join(missing)}")
    return {
        task: dict.fromkeys(HOLDOUTS, checked(task_holdout_sizes[task])) for task in sorted(training_sources)
    }


def _allocate_holdouts(
    unit_counts,
    targets,
    *,
    seed,
    minimum_training_rows,
    unit_cluster_counts,
    minimum_holdout_clusters,
):
    """Seeded whole-component holdouts meet each task's target, then retain the rest.

    Targets are minimum row counts, not caps: the last indivisible component and
    shared-task constraints can overshoot. A task override is required when targets
    cannot be met while preserving training rows. No rows are silently discarded.
    Allocation continues until both row and source-cluster targets are met.
    """
    task_units = defaultdict(set)
    remaining_rows = Counter()
    remaining_clusters = Counter()
    for unit, counts in unit_counts.items():
        for task, count in counts.items():
            task_units[task].add(unit)
            remaining_rows[task] += count
            remaining_clusters[task] += unit_cluster_counts[unit][task]
    remaining_units = {task: len(units) for task, units in task_units.items()}
    for task in targets:
        if remaining_units.get(task, 0) < 3:
            raise ValueError(f"{task}: no complete group allocation can supply three partitions")
        required = sum(targets[task].values()) + minimum_training_rows
        if remaining_rows[task] < required:
            raise ValueError(
                f"{task}: {remaining_rows[task]} rows cannot supply holdouts {targets[task]} "
                f"and {minimum_training_rows} training rows; set smaller task_holdout_sizes"
            )
        if remaining_clusters[task] < 2 * minimum_holdout_clusters + 1:
            raise ValueError(
                f"{task}: {remaining_clusters[task]} source clusters cannot supply "
                f"{minimum_holdout_clusters} clusters per holdout and a training cluster"
            )
    assigned = {}
    # Prioritize tasks with few units: paired assays may have very different sizes.
    task_order = sorted(targets, key=lambda task: (len(task_units[task]), task))
    for split_index, split in enumerate(HOLDOUTS):
        counts = Counter()
        cluster_counts = Counter()
        reserve_partitions = len(HOLDOUTS) - split_index
        for task in task_order:
            ordered = sorted(task_units[task], key=lambda unit: (digest([seed, split, unit]), unit))
            for unit in ordered:
                if (
                    counts[task] >= targets[task][split]
                    and cluster_counts[task] >= minimum_holdout_clusters
                ):
                    break
                if unit in assigned:
                    continue
                members = unit_counts[unit]
                if any(
                    remaining_units[other] <= reserve_partitions
                    or remaining_rows[other] - count
                    < minimum_training_rows
                    + sum(targets[other][later] for later in HOLDOUTS[split_index + 1 :])
                    or remaining_clusters[other] - unit_cluster_counts[unit][other]
                    < 1 + (reserve_partitions - 1) * minimum_holdout_clusters
                    for other, count in members.items()
                ):
                    continue
                assigned[unit] = split
                for other, count in members.items():
                    counts[other] += count
                    remaining_rows[other] -= count
                    remaining_units[other] -= 1
                    cluster_counts[other] += unit_cluster_counts[unit][other]
                    remaining_clusters[other] -= unit_cluster_counts[unit][other]
            if (
                counts[task] < targets[task][split]
                or cluster_counts[task] < minimum_holdout_clusters
            ):
                raise ValueError(
                    f"{task}/{split}: cannot reach target {targets[task][split]} with complete "
                    f"leakage groups, {minimum_holdout_clusters} source clusters, and reserved "
                    "training/holdout rows; review task_holdout_sizes and minimum_holdout_clusters"
                )
    assigned = {unit: assigned.get(unit, "training") for unit in unit_counts}
    return _reduce_holdout_overshoot(
        assigned,
        unit_counts,
        unit_cluster_counts,
        targets,
        seed=seed,
        minimum_training_rows=minimum_training_rows,
        minimum_holdout_clusters=minimum_holdout_clusters,
    )


def _reduce_holdout_overshoot(
    assigned,
    unit_counts,
    unit_cluster_counts,
    targets,
    *,
    seed,
    minimum_training_rows,
    minimum_holdout_clusters,
):
    """Return surplus whole components to training, without relaxing any constraint.

    In four deterministic passes, remove a holdout component when possible, or
    exchange it for a smaller training component. Consider row counts and source
    cluster counts only; never assay measurements or model performance. Strictly
    reduce held-out rows at each move. This is bounded refinement, not a claim of
    globally optimal packing. Independent task groups with at most 12 components
    are then searched exhaustively. Seeded order breaks equal-size ties.
    """
    tasks = sorted(targets)
    units = sorted(assigned, key=lambda unit: (digest([seed, "refine", unit]), unit))
    rows = np.asarray([[unit_counts[u].get(t, 0) for t in tasks] for u in units], dtype=np.int64)
    clusters = np.asarray(
        [[unit_cluster_counts[u].get(t, 0) for t in tasks] for u in units], dtype=np.int64
    )
    labels = np.asarray([PARTITIONS.index(assigned[u]) for u in units])
    row_totals = np.asarray([rows[labels == i].sum(axis=0) for i in range(3)])
    cluster_totals = np.asarray([clusters[labels == i].sum(axis=0) for i in range(3)])
    row_minima = np.asarray(
        [
            [minimum_training_rows] * len(tasks),
            [targets[t]["validation"] for t in tasks],
            [targets[t]["test"] for t in tasks],
        ]
    )
    cluster_minima = np.asarray(
        [
            [1] * len(tasks),
            [minimum_holdout_clusters] * len(tasks),
            [minimum_holdout_clusters] * len(tasks),
        ]
    )
    sizes = rows.sum(axis=1)
    smallest_size = sizes.min()
    for _ in range(4):
        changed = False
        for split in (2, 1):
            if row_totals[split].sum() == row_minima[split].sum():
                continue
            held = sorted(np.flatnonzero(labels == split), key=lambda i: (-sizes[i], i))
            for old in held:
                if np.all(row_totals[split] - rows[old] >= row_minima[split]) and np.all(
                    cluster_totals[split] - clusters[old] >= cluster_minima[split]
                ):
                    replacement = None
                    row_delta, cluster_delta = -rows[old], -clusters[old]
                else:
                    if sizes[old] == smallest_size:
                        continue
                    candidates = np.flatnonzero((labels == 0) & (sizes < sizes[old]))
                    if not len(candidates):
                        continue
                    row_deltas = rows[candidates] - rows[old]
                    cluster_deltas = clusters[candidates] - clusters[old]
                    valid = (
                        np.all(row_totals[split] + row_deltas >= row_minima[split], axis=1)
                        & np.all(row_totals[0] - row_deltas >= row_minima[0], axis=1)
                        & np.all(
                            cluster_totals[split] + cluster_deltas >= cluster_minima[split], axis=1
                        )
                        & np.all(cluster_totals[0] - cluster_deltas >= cluster_minima[0], axis=1)
                    )
                    candidates = candidates[valid]
                    if not len(candidates):
                        continue
                    replacement = candidates[np.argmin(sizes[candidates])]
                    row_delta = rows[replacement] - rows[old]
                    cluster_delta = clusters[replacement] - clusters[old]
                labels[old] = 0
                if replacement is not None:
                    labels[replacement] = split
                row_totals[split] += row_delta
                row_totals[0] -= row_delta
                cluster_totals[split] += cluster_delta
                cluster_totals[0] -= cluster_delta
                changed = True
        if not changed:
            break
    # Small coupled pools can be trapped by single-component swaps. Search all
    # assignments there, minimizing total held-out rows across the entire pool.
    task_components = Components()
    for counts in unit_counts.values():
        members = sorted(counts)
        for task in members:
            task_components.join(members[0], task)
    task_groups = defaultdict(list)
    for i, task in enumerate(tasks):
        task_groups[task_components.root(task)].append(i)
    for columns in task_groups.values():
        indices = np.flatnonzero(rows[:, columns].any(axis=1))
        if len(indices) <= 12:
            labels[indices] = _small_holdout_assignment(
                labels[indices],
                rows[np.ix_(indices, columns)],
                clusters[np.ix_(indices, columns)],
                row_minima[:, columns],
                cluster_minima[:, columns],
            )
    return {unit: PARTITIONS[label] for unit, label in zip(units, labels, strict=True)}


def _small_holdout_assignment(labels, rows, clusters, row_minima, cluster_minima):
    """Exact, bounded search over disjoint validation/test subsets of <=12 units."""
    subset_rows = np.zeros((1, rows.shape[1]), dtype=np.int64)
    subset_clusters = np.zeros_like(subset_rows)
    for row, cluster in zip(rows, clusters, strict=True):
        subset_rows = np.concatenate((subset_rows, subset_rows + row))
        subset_clusters = np.concatenate((subset_clusters, subset_clusters + cluster))
    costs = subset_rows.sum(axis=1)
    valid = {
        split: np.flatnonzero(
            np.all(subset_rows >= row_minima[split], axis=1)
            & np.all(subset_clusters >= cluster_minima[split], axis=1)
        )
        for split in (1, 2)
    }
    best_cost = rows[labels != 0].sum()
    best = labels.copy()
    for test in valid[2]:
        candidates = valid[1][(valid[1] & test) == 0]
        feasible = np.all(
            subset_rows[-1] - subset_rows[test] - subset_rows[candidates] >= row_minima[0],
            axis=1,
        ) & np.all(
            subset_clusters[-1] - subset_clusters[test] - subset_clusters[candidates]
            >= cluster_minima[0],
            axis=1,
        )
        candidates = candidates[feasible]
        if not len(candidates):
            continue
        validation = candidates[np.argmin(costs[candidates])]
        cost = costs[test] + costs[validation]
        if cost < best_cost:
            best_cost = cost
            bits = 1 << np.arange(len(labels))
            best = np.where(bits & test, 2, np.where(bits & validation, 1, 0))
    return best


def _cluster_labels(frame, column, components):
    """Use biological components for reserved rows when no cluster IDs exist."""
    labels = frame[column].str.upper() if column == "seq" else frame[column].astype(str)
    if column == "shard":
        # -1 reserves rows; it does not assert that unrelated parents form one cluster.
        labels = labels.mask(frame.shard.eq(-1), np.asarray(components))
    return labels


def _check_reserved_membership(frame, membership, task):
    reserved = frame.shard.eq(-1) if "shard" in frame else pd.Series(False, index=frame.index)
    if not membership.loc[reserved, "split"].eq("test").all():
        raise ValueError(f"{task}: reserved rows must be test-only")
    return reserved


def _check_joint_assignment(seen, frame, membership, spec, task):
    """Check original leakage keys across all tasks, including uncapped training rows."""
    pool = spec["cluster_pool"]
    keys = [
        (("sequence", None), frame.seq.str.upper()),
        (("component", None), membership.cluster),
        (("group", pool), _group_keys(frame, spec["group_column"])),
    ]
    # A shard should contain complete source clusters. Check their column as well
    # so a broken upstream shard map cannot silently split a cluster.
    for column in dict.fromkeys([spec["unit_col"], cluster_column(frame)]):
        if column in frame:
            values = frame[column].astype(str)
            # -1 is a role sentinel, never a biological linkage key.
            if column == "shard":
                values = values.mask(frame[column].eq(-1), membership.cluster)
            keys.append(((column, pool), values))
    partitions = membership.split.to_numpy()
    for namespace, values in keys:
        assignments = seen.setdefault(namespace, {})
        pairs = pd.DataFrame({"key": np.asarray(values), "split": partitions}).drop_duplicates()
        for key, split in pairs.itertuples(index=False, name=None):
            previous = assignments.setdefault(key, split)
            if previous != split:
                raise ValueError(
                    f"Split leakage for {namespace[0]} in {namespace[1] or 'all tasks'} "
                    f"while checking {task}: {previous} versus {split}"
                )


def prepare(
    sources: dict,
    destination: Path,
    *,
    task_holdout_sizes: dict,
    seed=42,
    minimum_training_rows=1,
    minimum_holdout_clusters=1,
    processing_version: str,
    preserve_from: Path | None = None,
):
    """Publish task split membership and provenance atomically.

    ``sources`` maps task IDs to source paths and grouping metadata. Supply every
    member of a shared cluster pool together; adding a task creates a new version.
    """
    if not sources or not processing_version:
        raise ValueError("sources and processing_version are required")
    targets = _holdout_targets(sources, task_holdout_sizes)
    if type(minimum_training_rows) is not int or minimum_training_rows < 1:
        raise ValueError("minimum_training_rows must be a positive integer")
    if type(minimum_holdout_clusters) is not int or minimum_holdout_clusters < 1:
        raise ValueError("minimum_holdout_clusters must be a positive integer")
    components = Components()
    frames, nodes, metadata = {}, {}, {}
    deferred = set()
    reserved_nodes = set()
    for study, spec in sorted(sources.items()):
        if not study or Path(study).name != study or study in {".", ".."}:
            raise ValueError(f"Invalid study ID: {study}")
        path = Path(spec["path"]).resolve()
        frame = pd.read_parquet(path).reset_index(drop=True)
        if "shard" in frame and (not pd.api.types.is_integer_dtype(frame.shard) or frame.shard.isna().any() or frame.shard.lt(-1).any()):
            raise ValueError(f"{study}: shards must be integers >= -1")
        if "seq" not in frame or frame.seq.isna().any() or (frame.seq.str.len() == 0).any():
            raise ValueError(f"{study}: nonempty seq is required for every row")
        cluster = cluster_column(frame)
        if spec.get("cluster_column") and cluster != spec["cluster_column"]:
            raise ValueError(f"{study}: cluster column differs from the pinned source protocol")
        unit = spec.get("unit_col") or ("shard" if "shard" in frame else cluster or "seq")
        if unit not in frame or frame[unit].isna().any():
            raise ValueError(f"{study}: missing leakage unit {unit}")
        pool = spec.get("cluster_pool", study)
        source_hash = file_digest(path)
        expected_hash = spec.get("sha256")
        if expected_hash and source_hash != expected_hash:
            raise ValueError(f"{study}: source SHA-256 is {source_hash}, expected {expected_hash}")
        frame = _normalize_identifiers(frame, study, source_hash)
        role = spec.get("role", "training")
        if role not in {"training", "transfer"}:
            raise ValueError(f"{study}: unknown task role {role}")
        reserved = frame["shard"].eq(-1) if "shard" in frame else pd.Series(False, index=frame.index)
        policy = None
        if role == "transfer":
            if frame.empty:
                raise ValueError(f"{study}: empty transfer task")
            policy = spec.get("transfer_partition_policy") or (
                RESERVED_TEST if reserved.all() else SOURCE_TEST_PARENT
            )
            if policy not in {RESERVED_TEST, SOURCE_TEST_PARENT}:
                raise ValueError(f"{study}: unknown transfer partition policy {policy}")
            if policy == RESERVED_TEST and not reserved.all():
                raise ValueError(f"{study}: reserved transfer tasks require shard=-1 on every row")
            if policy == SOURCE_TEST_PARENT:
                deferred.add(study)
        group_keys = _group_keys(frame, spec.get("group_column", "subset"))
        reserved_flags = reserved.to_numpy()
        biological_ids = frame[cluster].astype(str).tolist() if cluster else group_keys
        study_nodes = []
        for index, (seq, value, group) in enumerate(zip(frame.seq, frame[unit], group_keys, strict=False)):
            if study in deferred:
                # Target rows must not change source allocation or its canonical roots.
                continue
            if unit == "shard" and value == -1:
                node = _key("reserved-unit", pool, biological_ids[index])
            else:
                node = _key("unit", pool, str(value))
            components.join(node, _key("seq", str(seq).upper()))
            components.join(node, _key("group", pool, group))
            if reserved_flags[index]:
                reserved_nodes.add(node)
            study_nodes.append(node)
        frames[study], nodes[study] = frame, study_nodes
        metadata[study] = {
            "study_id": spec.get("study_id", study),
            "source_sha256": source_hash,
            "source_name": path.name,
            "rows": len(frame),
            "role": role,
            "transfer_source": spec.get("transfer_source"),
            "transfer_partition_policy": policy,
            "reserved_rows": int(reserved.sum()),
            "unit_col": unit,
            "diversity_column": cluster or unit,
            "cluster_pool": pool,
            "group_column": spec.get("group_column", "subset")
            if spec.get("group_column", "subset") in frame
            else None,
        }
    for study in deferred:
        source = metadata[study]["transfer_source"]
        if (source not in metadata or metadata[source]["role"] != "training"
                or metadata[source]["cluster_pool"] != metadata[study]["cluster_pool"]):
            raise ValueError(f"{study}: transfer requires its training source in the same cluster pool")
    reserved_pools = {m["cluster_pool"] for m in metadata.values() if m["reserved_rows"]}
    for study, frame in frames.items():
        if study in deferred:
            continue
        pool = metadata[study]["cluster_pool"]
        column = cluster_column(frame)
        if pool in reserved_pools and column:
            for node, cluster in zip(nodes[study], frame[column].astype(str), strict=True):
                # Keep existing canonical group/sequence roots stable for unaffected tasks.
                components.join(node, _key("unit-" + column, pool, cluster))
    unit_counts = defaultdict(Counter)
    unit_cluster_counts = defaultdict(dict)
    for study in frames:
        if study in deferred:
            continue
        units = [components.root(node) for node in nodes[study]]
        for unit in units:
            unit_counts[unit][study] += 1
        column = metadata[study]["diversity_column"]
        labels = frames[study][column]
        if labels.isna().any():
            raise ValueError(f"{study}: missing source clusters in {column}")
        labels = _cluster_labels(frames[study], column, units)
        unique = pd.DataFrame({"unit": units, "source_cluster": labels}).drop_duplicates()
        # Counts are additive only when each source cluster stays in one component.
        if unique.source_cluster.duplicated().any():
            raise ValueError(
                f"Split leakage for {column}: source cluster spans components in {study}"
            )
        for unit, count in unique.groupby("unit").size().items():
            unit_cluster_counts[unit][study] = int(count)
    forced = {components.root(node) for node in reserved_nodes}
    frozen_tasks, frozen_assignment = {}, {}
    previous = None
    if preserve_from is not None:
        preserve_from = Path(preserve_from)
        verify_completion(preserve_from)
        previous = json.loads((preserve_from / "metadata.json").read_text())
        for study, spec in metadata.items():
            prior = previous["tasks"].get(study, {})
            # Reserved components are checked below: a preserved one must already be test.
            if spec["role"] == "transfer" or prior.get("source_sha256") != spec["source_sha256"]:
                continue
            path = preserve_from / f"{study}.parquet"
            if file_digest(path) != prior["split_sha256"]:
                raise ValueError(f"{study}: prior membership checksum differs")
            membership = pd.read_parquet(path)
            units = [components.root(node) for node in nodes[study]]
            if not frames[study].oligo_id.equals(membership.oligo_id) or units != membership.cluster.tolist():
                raise ValueError(f"{study}: cannot preserve changed row identities or components")
            for unit, split in zip(units, membership.split, strict=True):
                if unit in forced and split != "test":
                    raise ValueError(f"{study}: reserved component conflicts with preserved membership")
                if frozen_assignment.setdefault(unit, split) != split:
                    raise ValueError(f"{study}: inconsistent prior membership")
            frozen_tasks[study] = path
        # Shared ordinary components inherit the preserved task's assignment,
        # including their rows in a changed companion task.
    ordinary_counts = {unit: counts for unit, counts in unit_counts.items() if unit not in forced and unit not in frozen_assignment}
    assigned = _allocate_holdouts(
        ordinary_counts,
        {task: value for task, value in targets.items() if task not in frozen_tasks},
        seed=seed,
        minimum_training_rows=minimum_training_rows,
        unit_cluster_counts={unit: unit_cluster_counts[unit] for unit in ordinary_counts},
        minimum_holdout_clusters=minimum_holdout_clusters,
    ) if ordinary_counts else {}
    assigned.update({unit: "test" for unit in forced})
    assigned.update(frozen_assignment)
    manifest = {
        "schema_version": 8,
        "algorithm": SPLIT_VERSION,
        "seed": seed,
        "processing_version": processing_version,
        "allocation": (
            "seeded whole components, equal validation/test targets per task, "
            "four passes of whole-component removal/swap to reduce overshoot, "
            "exact minimum-held-out-row search for independent pools of <=12 components, "
            "all remainder training; reserved components are additional test rows, "
            "excluded before ordinary holdout allocation; ordinary-shard transfer rows "
            "are evaluated only in source-test shards with measured source-test parents"
        ),
        "task_holdout_sizes": dict(task_holdout_sizes),
        "minimum_training_rows": minimum_training_rows,
        "minimum_holdout_clusters": minimum_holdout_clusters,
        "tasks": metadata,
        "preserved_tasks": sorted(frozen_tasks),
        "previous_dataset_id": previous["dataset_id"] if previous else None,
    }
    with publish_directory(destination) as output:
        seen = {}
        memberships = {}
        for study in sorted(frames, key=lambda name: (name in deferred, name)):
            frame = frames[study]
            if study in deferred:
                source = metadata[study]["transfer_source"]
                source_frame, source_members = frames[source], memberships[source]
                partition, eligibility = source_test_membership(
                    source_frame, source_members, frame, task=study
                )
                units = source_test_components(source_frame, source_members, frame,
                                               pool=metadata[study]["cluster_pool"])
                metadata[study]["transfer_eligibility"] = {
                    **eligibility, "source_task": source,
                    "source_split_sha256": metadata[source]["split_sha256"],
                }
            else:
                units = [components.root(node) for node in nodes[study]]
                partition = np.asarray([assigned[unit] for unit in units])
            groups = np.asarray(_group_keys(frame, metadata[study]["group_column"]))
            counts = {split: int((partition == split).sum()) for split in PARTITIONS}
            column = metadata[study]["diversity_column"]
            labels = _cluster_labels(frame, column, units)
            cluster_counts = {
                split: int(labels[partition == split].nunique()) for split in PARTITIONS
            }
            component_counts = {
                split: len(set(np.asarray(units)[partition == split])) for split in PARTITIONS
            }
            if metadata[study]["role"] != "transfer" and any(cluster_counts[split] < minimum_holdout_clusters for split in HOLDOUTS):
                raise ValueError(f"{study}: minimum holdout cluster diversity not met")
            membership = pd.DataFrame(
                {
                    "oligo_id": frame.oligo_id,
                    "split": partition,
                    "cluster": units,
                    "group": groups,
                }
            )
            memberships[study] = membership
            eligible = membership.split.ne("excluded")
            _check_joint_assignment(seen, frame.loc[eligible], membership.loc[eligible], metadata[study], study)
            target = output / f"{study}.parquet"
            if study in frozen_tasks:
                shutil.copyfile(frozen_tasks[study], target)
            else:
                membership.to_parquet(target, index=False, compression="zstd")
            metadata[study].update(
                counts=counts,
                excluded_rows=int((partition == "excluded").sum()),
                cluster_counts=cluster_counts,
                component_counts=component_counts,
                holdout_size=targets[study]["validation"] if study in targets else None,
                split_sha256=file_digest(target),
            )
        manifest["dataset_id"] = digest(manifest)
        write_json(output / "metadata.json", manifest)
        output_names = [
            str(path.relative_to(output)) for path in sorted(output.rglob("*")) if path.is_file()
        ]
        write_completion(
            output,
            dependencies={
                f"source:{study}": spec["source_sha256"]
                for study, spec in manifest["tasks"].items()
            },
            outputs=output_names,
        )
    return manifest


def load_partition(splits: Path, task: str, split: str, training_set="full", *, columns=None):
    """Join a task's immutable MPRA rows to its split membership by ``oligo_id``."""
    splits = Path(splits)
    if split not in PARTITIONS or training_set != "full":
        raise ValueError("Unknown split or obsolete training subset; training_set must be full")
    metadata = json.loads((splits / "metadata.json").read_text())
    if metadata["algorithm"] not in READABLE_VERSIONS:
        raise ValueError("Re-prepare the dataset using equal validation/test holdout sizes")
    spec = metadata["tasks"][task]
    if spec.get("role") == "transfer" and split != "test":
        raise ValueError(f"{task}: transfer task is test-only; it has no training/validation partition")
    source = splits.parent / "raw" / spec["source_name"]
    rows = pd.read_parquet(source).reset_index(drop=True)
    rows = _normalize_identifiers(rows, task, spec["source_sha256"])
    membership = pd.read_parquet(splits / f"{task}.parquet")
    if not rows.oligo_id.equals(membership.oligo_id):
        raise ValueError(f"{task}: MPRA and split row identities differ")
    _check_reserved_membership(rows, membership, task)
    if spec.get("transfer_partition_policy") == SOURCE_TEST_PARENT:
        _check_source_test_transfer(splits, metadata, task, rows, membership)
    keep = membership.split.eq(split)
    selected = rows.loc[keep.to_numpy()]
    return selected.loc[:, columns] if columns is not None else selected.reset_index(drop=True)


def source_path(splits: Path, task: str) -> Path:
    metadata = json.loads((Path(splits) / "metadata.json").read_text())
    return Path(splits).parent / "raw" / metadata["tasks"][task]["source_name"]


def _check_source_test_transfer(dataset, manifest, task, rows, membership):
    spec = manifest["tasks"][task]
    source_task = spec["transfer_source"]
    source_spec = manifest["tasks"].get(source_task)
    if (source_spec is None or source_spec.get("role") != "training"
            or source_spec["cluster_pool"] != spec["cluster_pool"]):
        raise ValueError(f"{task}: transfer requires its training source in the same cluster pool")
    path = dataset.parent / "raw" / source_spec["source_name"]
    source_members_path = dataset / f"{source_task}.parquet"
    if file_digest(path) != source_spec["source_sha256"] or file_digest(source_members_path) != source_spec["split_sha256"]:
        raise ValueError(f"{task}: changed source parent data or partitions")
    source = _normalize_identifiers(pd.read_parquet(path).reset_index(drop=True),
                                    source_task, source_spec["source_sha256"])
    source_members = pd.read_parquet(source_members_path)
    if not source.oligo_id.equals(source_members.oligo_id):
        raise ValueError(f"{task}: source parent row identities differ")
    expected, audit = source_test_membership(source, source_members, rows, task=task)
    audit.update(source_task=source_task, source_split_sha256=source_spec["split_sha256"])
    if not np.array_equal(membership.split.to_numpy(), expected):
        raise ValueError(f"{task}: test-only transfer membership differs from source-test parents")
    if spec.get("transfer_eligibility") != audit:
        raise ValueError(f"{task}: transfer eligibility audit differs from source-test parents")
    if membership.cluster.tolist() != source_test_components(source, source_members, rows,
                                                              pool=spec["cluster_pool"]):
        raise ValueError(f"{task}: transfer components differ from source shards")


def verify(dataset: Path):
    dataset = Path(dataset)
    verify_completion(dataset)
    manifest = json.loads((dataset / "metadata.json").read_text())
    expected_id = manifest.pop("dataset_id")
    if (
        digest(manifest) != expected_id
        or READABLE_VERSIONS.get(manifest["algorithm"]) != manifest["schema_version"]
    ):
        raise ValueError("Dataset manifest version or identity mismatch")
    targets = _holdout_targets(manifest["tasks"], manifest["task_holdout_sizes"])
    seen = {}
    for study, spec in manifest["tasks"].items():
        transfer = spec.get("role") == "transfer"
        if manifest["schema_version"] >= 8:
            allowed_policies = {RESERVED_TEST, SOURCE_TEST_PARENT} if transfer else {None}
            if spec.get("transfer_partition_policy") not in allowed_policies:
                raise ValueError(f"{study}: invalid transfer partition policy")
        if spec["holdout_size"] != (None if transfer else targets[study]["validation"]):
            raise ValueError(f"Inconsistent holdout size: {study}")
        source = dataset.parent / "raw" / spec["source_name"]
        if not source.is_file() or file_digest(source) != spec["source_sha256"]:
            raise ValueError(f"Changed or missing MPRA source: {study}")
        expected = spec["split_sha256"]
        split_path = dataset / f"{study}.parquet"
        if file_digest(split_path) != expected:
            raise ValueError(f"Changed split artifact: {study}")
        membership = pd.read_parquet(split_path)
        expected_columns = {"oligo_id", "split", "cluster", "group"}
        if set(membership.columns) != expected_columns or membership.oligo_id.duplicated().any():
            raise ValueError(f"Invalid split schema or duplicate oligo IDs: {study}")
        strict_transfer = (transfer and manifest["schema_version"] >= 8
                           and spec.get("transfer_partition_policy") == SOURCE_TEST_PARENT)
        allowed = {*PARTITIONS, "excluded"} if strict_transfer else set(PARTITIONS)
        if set(membership.split) - allowed:
            raise ValueError(f"Invalid split labels: {study}")
        rows = _normalize_identifiers(
            pd.read_parquet(source).reset_index(drop=True), study, spec["source_sha256"]
        )
        if not rows.oligo_id.equals(membership.oligo_id):
            raise ValueError(f"{study}: MPRA and split row identities differ")
        reserved = _check_reserved_membership(rows, membership, study)
        if manifest["schema_version"] >= 7:
            if int(reserved.sum()) != spec["reserved_rows"]:
                raise ValueError(f"{study}: reserved row count changed")
            if strict_transfer:
                _check_source_test_transfer(dataset, manifest, study, rows, membership)
            elif transfer and (not reserved.all() or not membership.split.eq("test").all()):
                raise ValueError(f"{study}: transfer task must be entirely test-only")
        if membership.group.tolist() != _group_keys(rows, spec["group_column"]):
            raise ValueError(f"Changed source groups: {study}")
        eligible = membership.split.ne("excluded")
        _check_joint_assignment(seen, rows.loc[eligible], membership.loc[eligible], spec, study)
        column = spec["diversity_column"]
        labels = _cluster_labels(rows, column, membership.cluster)
        cluster_counts = {
            split: int(labels[membership.split.eq(split)].nunique()) for split in PARTITIONS
        }
        if cluster_counts != spec["cluster_counts"] or (not transfer and any(
            cluster_counts[split] < manifest["minimum_holdout_clusters"] for split in HOLDOUTS
        )):
            raise ValueError(f"Invalid holdout cluster diversity: {study}")
        component_counts = {
            split: int(membership.loc[membership.split.eq(split), "cluster"].nunique())
            for split in PARTITIONS
        }
        if component_counts != spec["component_counts"]:
            raise ValueError(f"Invalid split component counts: {study}")
        counts = {split: int(membership.split.eq(split).sum()) for split in PARTITIONS}
        if counts != spec["counts"] or len(membership) != spec["rows"]:
            raise ValueError(f"Invalid split row counts: {study}")
        if manifest["schema_version"] >= 8 and spec.get("excluded_rows") != int((~eligible).sum()):
            raise ValueError(f"Invalid excluded row count: {study}")
        if not transfer and (counts["training"] < manifest["minimum_training_rows"] or any(
            counts[split] < spec["holdout_size"] for split in HOLDOUTS
        )):
            raise ValueError(f"Split targets not met: {study}")
    return expected_id
