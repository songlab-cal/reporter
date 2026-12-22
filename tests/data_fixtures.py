"""Small source/membership fixtures for dataset unit tests."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from reporter.datasets.prepare import SPLIT_VERSION
from reporter.experiments.artifacts import file_digest


def write_partition(table, root, task, split="training"):
    root = Path(root)
    raw, splits = root / "raw", root / "splits"
    raw.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)
    ids = [str(i) for i in range(len(table))]
    table = table.append_column("oligo_id", pa.array(ids))
    source = raw / f"{task}.parquet"
    pq.write_table(table, source)
    pq.write_table(pa.table({"oligo_id": ids, "split": [split] * len(ids)}), splits / f"{task}.parquet")
    path = splits / "metadata.json"
    metadata = json.loads(path.read_text()) if path.exists() else {"algorithm": SPLIT_VERSION, "tasks": {}}
    metadata["tasks"][task] = {"source_name": source.name, "source_sha256": file_digest(source)}
    path.write_text(json.dumps(metadata))
    return source
