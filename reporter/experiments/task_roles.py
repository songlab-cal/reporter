"""Scientific roles of the three held-out perturbation libraries."""

import json
from pathlib import Path

TRANSFER_SOURCES = {
    "human_tx_s26_satmut": "human_tx_s26_snp",
    "at_promoter_v24_gatc": "at_promoter_v24_native",
    "ecoli_promoter_scanmut": "ecoli_promoter_tss",
}
SOURCE_BALANCED_TASKS = {
    "ecoli_promoter_tss", "ecoli_promoter_scanmut",
    "at_promoter_v24_native", "at_promoter_v24_gatc",
}


def require_current_transfer_protocol(task, manifest):
    if task in SOURCE_BALANCED_TASKS:
        target = task if task in TRANSFER_SOURCES else next(
            target for target, source in TRANSFER_SOURCES.items() if source == task
        )
        if (manifest.get("schema_version", 0) < 8
                or manifest.get("tasks", {}).get(target, {}).get("transfer_partition_policy")
                != "source_test_parent"):
            raise ValueError("Promoter pairs require source-balanced splits and source-test-shard transfer")
    elif (task in TRANSFER_SOURCES or task in TRANSFER_SOURCES.values()) and manifest.get("schema_version", 0) < 7:
        raise ValueError("Affected source tasks require the reserved-test split protocol")


def require_training_task(task, spec=None):
    if task in TRANSFER_SOURCES or (spec or {}).get("role") == "transfer":
        source = TRANSFER_SOURCES.get(task, (spec or {}).get("transfer_source"))
        raise ValueError(f"{task} is a transfer task; train and select on {source} instead")


def require_training_dataset(task, manifest):
    """Reject old companion splits even when a saved recipe bypasses resolution."""
    require_training_task(task, manifest.get("tasks", {}).get(task))
    require_current_transfer_protocol(task, manifest)


def require_training_run(spec):
    task = spec["task"]
    require_training_task(task, spec)
    require_training_task(task, spec.get("settings", {}).get("studies", {}).get(task))
    if task in TRANSFER_SOURCES.values():
        require_training_dataset(task, json.loads((Path(spec["dataset"]) / "metadata.json").read_text()))
