from __future__ import annotations

import json

import pytest

from reporter.experiments.artifacts import verify_completion, write_completion


def test_completion_records_time_dependencies_and_output_hashes(tmp_path):
    (tmp_path / "result.txt").write_text("finished\n")
    record = write_completion(
        tmp_path,
        dependencies={"input": "abc123"},
        outputs=["result.txt"],
    )

    assert record["created_at"].endswith("+00:00")
    assert json.loads((tmp_path / ".complete").read_text()) == record
    assert verify_completion(tmp_path, dependencies={"input": "abc123"}) == record


def test_completion_rejects_changed_output_or_dependencies(tmp_path):
    output = tmp_path / "result.txt"
    output.write_text("finished\n")
    write_completion(tmp_path, dependencies={"input": "abc123"}, outputs=["result.txt"])

    with pytest.raises(ValueError, match="Stale artifact dependencies"):
        verify_completion(tmp_path, dependencies={"input": "different"})
    output.write_text("changed\n")
    with pytest.raises(ValueError, match="Changed completed output"):
        verify_completion(tmp_path)


def test_completion_is_written_only_when_outputs_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing outputs"):
        write_completion(tmp_path, dependencies={}, outputs=["missing.txt"])
    assert not (tmp_path / ".complete").exists()
