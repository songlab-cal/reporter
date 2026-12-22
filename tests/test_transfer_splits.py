"""The three transfer pairs must share holdouts even without identical sequences."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from reporter.datasets.prepare import prepare, verify
from reporter.experiments.artifacts import digest, file_digest, write_completion, write_json
from reporter.cli import main

REPOSITORY = Path(__file__).resolve().parents[1]
TRANSFER_PAIRS = [
    (
        "siraj_2026",
        [
            ("human_tx_s26_snp", "siraj_2026_snp"),
            ("human_tx_s26_satmut", "siraj_2026_satmut"),
        ],
    ),
    (
        "voichek_2024",
        [
            ("at_promoter_v24_native", "voichek_2024_op1"),
            ("at_promoter_v24_gatc", "voichek_2024_op2"),
        ],
    ),
    (
        "urtecho_2023",
        [
            ("ecoli_promoter_tss", "urtecho_2023_tss"),
            ("ecoli_promoter_scanmut", "urtecho_2023_scanmut"),
        ],
    ),
]


def prepare_pair(tmp_path, pair, *, ordinary=False):
    configs = tmp_path / "configs"
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    (configs / "tasks").mkdir(parents=True)
    dataset = yaml.safe_load((REPOSITORY / "configs/dataset.yaml").read_text())
    dataset.update(
        tasks=[task for task, _ in pair],
        minimum_training_rows=1,
        minimum_holdout_clusters=2,
        task_holdout_sizes={pair[0][0]: 5},
    )
    (configs / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    studies = yaml.safe_load((REPOSITORY / "configs/sources.yaml").read_text())["studies"]
    source_specs = {}
    frames = {}
    for task_index, (task, study) in enumerate(pair):
        cluster = studies[study]["cluster_column"]
        # Shared biological units, unequal task sizes, and no identical sequences:
        # exact-sequence union cannot mask a missing shared-pool configuration.
        units = np.repeat(np.arange(12), [1 + (unit * (task_index + 1)) % 5 for unit in range(12)])
        frame = pd.DataFrame(
            {
                "seq": [
                    format(task_index * 1000 + i, "016b").translate(str.maketrans("01", "AC"))
                    for i in range(len(units))
                ],
                "shard": units,
                cluster: units,
                "subset": [f"locus-{unit}" for unit in units],
                "x": np.ones(len(units)),
                "y": np.ones(len(units)),
            }
        )
        if not ordinary:
            if task_index == 1:
                frame = frame.loc[frame[cluster] < 2].reset_index(drop=True)
            frame.loc[frame[cluster] < 2, "shard"] = -1
        source_spec = studies[study]
        source = data / "raw" / source_spec["file"]
        frame.to_parquet(source, index=False)
        source_spec.update(sha256=file_digest(source), size_bytes=source.stat().st_size)
        source_specs[study] = source_spec
        task_config = yaml.safe_load((REPOSITORY / "configs/tasks" / f"{task}.yaml").read_text())
        if not ordinary:
            # These fixtures exercise the earlier reserved-parent protocol.
            task_config.pop("transfer_partition_policy", None)
        (configs / "tasks" / f"{task}.yaml").write_text(yaml.safe_dump(task_config))
        frames[task] = frame
    (configs / "sources.yaml").write_text(yaml.safe_dump({"studies": source_specs}))
    main(["prepare", "--configs", str(configs), "--data-root", str(data)])
    return data / "splits", frames


@pytest.mark.parametrize("pool,pair", TRANSFER_PAIRS[1:])
def test_cli_prepares_current_promoter_test_shards(tmp_path, pool, pair):
    splits, frames = prepare_pair(tmp_path, pair, ordinary=True)
    manifest = json.loads((splits / "metadata.json").read_text())
    assert verify(splits) == manifest["dataset_id"]
    source, target = (task for task, _ in pair)
    source_members = pd.read_parquet(splits / f"{source}.parquet")
    target_members = pd.read_parquet(splits / f"{target}.parquet")
    shards = frames[source].loc[source_members.split.eq("test"), "shard"]
    assert target_members.split.eq("test").equals(frames[target].shard.isin(shards))
    assert manifest["tasks"][target]["transfer_partition_policy"] == "source_test_parent"


@pytest.mark.parametrize("pool,pair", TRANSFER_PAIRS, ids=[pool for pool, _ in TRANSFER_PAIRS])
def test_transfer_pairs_use_one_joint_allocation(tmp_path, pool, pair):
    splits, frames = prepare_pair(tmp_path, pair)
    manifest = json.loads((splits / "metadata.json").read_text())
    assert verify(splits) == manifest["dataset_id"]
    assert not set(frames[pair[0][0]].seq) & set(frames[pair[1][0]].seq)
    combined = []
    for task, _ in pair:
        assert manifest["tasks"][task]["cluster_pool"] == pool
        membership = pd.read_parquet(splits / f"{task}.parquet")
        if task == pair[1][0]:
            assert set(membership.split) == {"test"}
            assert membership.cluster.nunique() == 2
        else:
            assert set(membership.split) == {"training", "validation", "test"}
            assert all(
                manifest["tasks"][task]["cluster_counts"][split] >= 2
                for split in ("validation", "test")
            )
        combined.append(frames[task].assign(split=membership.split))
    combined = pd.concat(combined, ignore_index=True)
    cluster = manifest["tasks"][pair[0][0]]["diversity_column"]
    for key in ["shard", cluster, "subset", "seq"]:
        assert combined.groupby(key).split.nunique().eq(1).all(), key


def test_prepare_rejects_clusters_spanning_different_split_shards(tmp_path):
    source = tmp_path / "bad.parquet"
    pd.DataFrame(
        {
            "seq": [format(i, "016b").translate(str.maketrans("01", "AC")) for i in range(12)],
            "shard": np.arange(12),
            "cluster90": np.zeros(12, dtype=int),
        }
    ).to_parquet(source, index=False)
    destination = tmp_path / "splits"
    with pytest.raises(ValueError, match="Split leakage for cluster90"):
        prepare(
            {"task": {"path": source}},
            destination,
            task_holdout_sizes={"task": 2},
            processing_version="fixture",
        )
    assert not destination.exists()


def test_cli_requires_both_members_of_transfer_pool(tmp_path):
    _, pair = TRANSFER_PAIRS[0]
    prepare_pair(tmp_path, pair)
    config = tmp_path / "configs/dataset.yaml"
    spec = yaml.safe_load(config.read_text())
    spec["tasks"] = [pair[0][0]]
    config.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="requires task"):
        main(
            [
                "prepare",
                "--configs",
                str(tmp_path / "configs"),
                "--data-root",
                str(tmp_path / "data"),
            ]
        )


def test_verify_rejects_individually_valid_but_inconsistent_task_splits(tmp_path):
    _, pair = TRANSFER_PAIRS[1]
    splits, _ = prepare_pair(tmp_path, pair)
    task = pair[1][0]
    target = splits / f"{task}.parquet"
    membership = pd.read_parquet(target)
    relabel = {"training": "validation", "validation": "test", "test": "training"}
    membership["split"] = membership.split.map(relabel)
    membership.to_parquet(target, index=False)
    # Re-sign a bundle that passes per-task integrity and grouping checks.
    # The remaining defect is disagreement with the paired task's partitions.
    manifest = json.loads((splits / "metadata.json").read_text())
    spec = manifest["tasks"][task]
    spec["split_sha256"] = file_digest(target)
    spec["counts"] = {
        split: int(count) for split, count in membership.groupby("split").size().items()
    }
    for field in ("cluster_counts", "component_counts"):
        spec[field] = {relabel[split]: count for split, count in spec[field].items()}
    manifest.pop("dataset_id")
    manifest["dataset_id"] = digest(manifest)
    write_json(splits / "metadata.json", manifest)
    write_completion(
        splits,
        dependencies={
            f"source:{name}": spec["source_sha256"] for name, spec in manifest["tasks"].items()
        },
        outputs=["metadata.json", *[f"{name}.parquet" for name in manifest["tasks"]]],
    )
    with pytest.raises(ValueError, match="test-only"):
        verify(splits)


def test_preserve_unaffected_membership_and_shared_ordinary_components(tmp_path):
    import shutil

    old, new = tmp_path / "old", tmp_path / "new"
    (old / "raw").mkdir(parents=True)
    (new / "raw").mkdir(parents=True)
    seq = [format(i, "016b").translate(str.maketrans("01", "AC")) for i in range(100)]
    frames = {
        "source": pd.DataFrame({"seq": seq[:40], "shard": range(40), "cluster90": range(40)}),
        "target": pd.DataFrame({"seq": seq[:4], "shard": range(4), "cluster90": range(4)}),
        "unaffected": pd.DataFrame({"seq": [seq[12], *seq[50:70]], "shard": range(21), "cluster90": range(21)}),
    }
    sources = {}
    for task, frame in frames.items():
        path = old / "raw" / f"{task}.parquet"
        frame.to_parquet(path, index=False)
        sources[task] = {"path": path, "cluster_pool": "pair" if task != "unaffected" else task}
    prepare(sources, old / "splits", task_holdout_sizes={t: 1 for t in frames}, processing_version="old")
    for task, frame in frames.items():
        path = new / "raw" / f"{task}.parquet"
        if task == "unaffected":
            shutil.copyfile(sources[task]["path"], path)
        else:
            frame.loc[frame.cluster90 < 4, "shard"] = -1
            frame.to_parquet(path, index=False)
        sources[task]["path"] = path
    sources["target"].update(role="transfer", transfer_source="source")
    manifest = prepare(sources, new / "splits", task_holdout_sizes={"source": 1, "unaffected": 1},
                       processing_version="new", preserve_from=old / "splits")
    assert manifest["preserved_tasks"] == ["unaffected"]
    assert (old / "splits/unaffected.parquet").read_bytes() == (new / "splits/unaffected.parquet").read_bytes()
    assert verify(new / "splits") == manifest["dataset_id"]


@pytest.mark.parametrize("all_reserved", [False, True])
@pytest.mark.parametrize("with_parent_groups", [False, True])
def test_reserved_shards_without_cluster90(tmp_path, all_reserved, with_parent_groups):
    raw = tmp_path / "raw"
    raw.mkdir()
    frame = pd.DataFrame({
        "seq": [format(i, "016b").translate(str.maketrans("01", "AC")) for i in range(12)],
        "shard": [-1, -1, *range(2, 12)],
    })
    if all_reserved:
        frame["shard"] = -1
    if with_parent_groups:
        frame["subset"] = ["a", "b", "a", *[str(i) for i in range(3, 12)]]
    frame.to_parquet(raw / "task.parquet", index=False)
    role = "transfer" if all_reserved else "training"
    manifest = prepare({"task": {"path": raw / "task.parquet", "role": role}},
                       tmp_path / "splits", task_holdout_sizes={} if all_reserved else {"task": 1},
                       processing_version="fixture")
    assert verify(tmp_path / "splits") == manifest["dataset_id"]
    membership = pd.read_parquet(tmp_path / "splits/task.parquet")
    assert membership.loc[frame.shard.eq(-1), "split"].eq("test").all()
    assert membership.loc[0, "cluster"] != membership.loc[1, "cluster"]
    if with_parent_groups:
        assert membership.loc[2, "split"] == "test"
    if all_reserved:
        assert set(membership.split) == {"test"}
    else:
        assert set(membership.split) == {"training", "validation", "test"}


def test_partition_loader_rejects_training_reserved_rows_even_in_readable_legacy_bundle(tmp_path):
    from reporter.datasets.prepare import load_partition

    raw, splits = tmp_path / "raw", tmp_path / "splits"
    raw.mkdir()
    splits.mkdir()
    frame = pd.DataFrame({"seq": ["AAAA", "CCCC"], "shard": [-1, 0], "oligo_id": ["a", "b"]})
    frame.to_parquet(raw / "task.parquet", index=False)
    write_json(splits / "metadata.json", {"algorithm": "joint-equal-holdouts-diversity-v6", "tasks": {
        "task": {"source_name": "task.parquet", "source_sha256": file_digest(raw / "task.parquet")}}})
    pd.DataFrame({"oligo_id": ["a", "b"], "split": ["training", "test"]}).to_parquet(splits / "task.parquet", index=False)
    with pytest.raises(ValueError, match="reserved rows must be test-only"):
        load_partition(splits, "task", "training")
