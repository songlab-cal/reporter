"""
`reporter run` trains, evaluates and transfer-scores a pair in one call, and the
listing commands point at every paper model's implementation
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from reporter.cli import list_models, list_tasks, main
from reporter.experiments.task_roles import TRANSFER_SOURCES
from reporter.run import collect_results, run_pair

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
MODEL = "from_scratch_baseline"
TASK = "synthetic_promoter"
OUT_OF_PAPER = {"genos_10b_v2", "genos_1_2b", "gpn_star_distill", "jepa_hyenadna", "phylogpn2_apes",
    "specieslm_5prime_agnostic"}


def load_quickstart():
    module_spec = importlib.util.spec_from_file_location("quickstart_for_run", ROOT / "examples/quickstart.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


@pytest.fixture
def example(tmp_path):
    torch.set_num_threads(1)
    root = tmp_path / "example"
    load_quickstart().create_example(root)
    return {"configs": root / "configs", "data_root": root / "data", "output": tmp_path / "runs"}


def test_dry_run_resolves_without_writing(example):
    plan = run_pair(TASK, MODEL, device="cpu", dry_run=True, **example)
    assert plan["dry_run"]
    assert plan["resolved"]["execution"]["precision"] == "float32"
    assert plan["summary_path"].endswith(f"summaries/{TASK}/{MODEL}/seed-42.json")
    assert not example["output"].exists()


def test_run_writes_a_summary_and_a_rerun_reuses_it(example):
    summary = run_pair(TASK, MODEL, device="cpu", **example)
    path = example["output"] / "summaries" / TASK / MODEL / "seed-42.json"
    assert json.loads(path.read_text()) == summary
    assert summary["precision_matches_paper"]
    assert summary["batch_size"] * summary["grad_accum"] == 64
    assert summary["test_metrics"]["r_Global"] is not None
    status_path = Path(summary["run_dir"]) / "status.json"
    status_time = status_path.stat().st_mtime_ns
    assert run_pair(TASK, MODEL, device="cpu", **example) == summary
    assert status_path.stat().st_mtime_ns == status_time
    row_list = collect_results(example["output"])
    assert [(row["task"], row["model"], row["seed"]) for row in row_list] == [(TASK, MODEL, 42)]


def test_other_seed_precision_and_smoke_runs_get_their_own_summaries(example):
    run_pair(TASK, MODEL, device="cpu", seed=43, smoke=True, **example)
    run_pair(TASK, MODEL, device="cpu", precision="bfloat16", smoke=True, **example)
    names = sorted(path.name for path in (example["output"] / "summaries" / TASK / MODEL).iterdir())
    assert names == ["seed-42-bfloat16-smoke.json", "seed-43-smoke.json"]
    deviating = json.loads((example["output"] / "summaries" / TASK / MODEL / names[0]).read_text())
    assert not deviating["precision_matches_paper"]


def test_cli_run_prints_the_summary_and_results_lists_it(example, capsys):
    option_list = ["--configs", str(example["configs"]), "--data-root", str(example["data_root"]),
        "--output", str(example["output"])]
    assert main(["run", "--task", TASK, "--model", MODEL, "--device", "cpu", "--smoke", *option_list]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["smoke"] and summary["model"] == MODEL
    assert main(["results", "--output", str(example["output"]), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["smoke"]


def test_transfer_only_task_names_its_source():
    with pytest.raises(ValueError, match="Run its source task human_tx_s26_snp"):
        run_pair("human_tx_s26_satmut", MODEL)


def test_run_scores_the_paired_transfer_task(tmp_path, monkeypatch):
    from reporter.datasets.prepare import prepare

    torch.set_num_threads(1)
    root = tmp_path / "fixture"
    load_quickstart().create_example(root)
    target = "synthetic_transfer"
    monkeypatch.setitem(TRANSFER_SOURCES, target, TASK)
    configs, data = root / "configs", root / "transferdata"
    (data / "raw").mkdir(parents=True)
    frame = pd.read_parquet(root / "data/raw/fixture_study.parquet")
    frame["shard"] = np.arange(len(frame))
    frame["cluster90"] = np.arange(len(frame))
    frame.to_parquet(data / "raw/source.parquet", index=False)
    frame.rename(columns={"x": "dna", "y": "rna"}).to_parquet(data / "raw/target.parquet", index=False)
    prepare({TASK: {"path": data / "raw/source.parquet", "cluster_pool": "paired"},
             target: {"path": data / "raw/target.parquet", "cluster_pool": "paired", "role": "transfer",
                      "transfer_source": TASK}},
            data / "splits", task_holdout_sizes={TASK: 25}, processing_version="fixture")
    source_task = yaml.safe_load((configs / f"tasks/{TASK}.yaml").read_text())
    target_task = {**source_task, "role": "transfer", "transfer_source": TASK,
        "transfer_partition_policy": "source_test_parent", "transfer_outputs": {"target_readout": "reporter"},
        "schema": {**source_task["schema"], "subtasks": ["target_readout"], "input": ["dna"], "output": ["rna"]}}
    (configs / f"tasks/{target}.yaml").write_text(yaml.safe_dump(target_task))

    with pytest.raises(ValueError, match=f"Run its source task {TASK}"):
        run_pair(target, MODEL, configs=configs, data_root=data, output=tmp_path / "runs", device="cpu")

    summary = run_pair(TASK, MODEL, configs=configs, data_root=data, output=tmp_path / "runs", device="cpu")
    transfer = summary["transfers"][target]
    assert Path(transfer["run_dir"], "test_metrics.json").is_file()
    assert transfer["test_metrics"]["r_Global"] is not None
    assert {row["task"] for row in collect_results(tmp_path / "runs")} == {TASK, target}


def test_every_model_lists_an_existing_implementation_and_paper_precision():
    row_list = list_models(CONFIGS)
    assert {row["model"] for row in row_list} == {path.stem for path in (CONFIGS / "backbones").glob("*.yaml")}
    assert not OUT_OF_PAPER & {row["model"] for row in row_list}

    for row in row_list:
        implementation_file, class_name = row["implementation"].split(":")
        assert (ROOT / implementation_file).is_file(), row
        assert f"class {class_name}" in (ROOT / implementation_file).read_text()
        assert (ROOT / row["config"]).is_file()
        assert row["precision"] in {"float32", "bfloat16"}
        assert row["tasks"] > 0, row["model"]


def test_tasks_list_names_every_transfer_source():
    row_list = list_tasks(CONFIGS)
    assert len(row_list) == 22
    transfer_dict = {row["task"]: row["transfer_source"] for row in row_list if row["role"] == "transfer"}
    assert transfer_dict == dict(TRANSFER_SOURCES)


def test_every_leaderboard_result_is_runnable():
    eligible = {row["task"]: set(row["models"]) for row in list_tasks(CONFIGS)}
    frame = pd.read_csv(ROOT / "leaderboards/global.csv").set_index("model")
    task_configs = {path.stem: yaml.safe_load(path.read_text()) for path in (CONFIGS / "tasks").glob("*.yaml")}

    for model, row in frame.iterrows():
        for task in row.dropna().index:
            configured = task_configs[task]["species_specific_mlm_backbone"] if model == "mlm_baseline" else model
            assert configured in eligible[task], (model, task)


def test_specific_mlm_baseline_ids_select_the_shared_alias():
    from reporter.run import configured_model

    assert configured_model(CONFIGS, "human_tx_a25", "mlm_baseline_hg38") == "species_specific_mlm_baseline"
    assert configured_model(CONFIGS, "human_tx_a25", "species_specific_mlm_baseline") == "species_specific_mlm_baseline"
    assert configured_model(CONFIGS, "human_tx_a25", "ntv3_650m") == "ntv3_650m"

    with pytest.raises(ValueError, match="use mlm_baseline_hg38"):
        configured_model(CONFIGS, "human_tx_a25", "mlm_baseline_mm39")

    with pytest.raises(ValueError, match="Unknown task"):
        configured_model(CONFIGS, "no_such_task", "ntv3_650m")


def test_a_precision_override_is_a_separate_run(example):
    paper = run_pair(TASK, MODEL, device="cpu", smoke=True, **example)
    override = run_pair(TASK, MODEL, device="cpu", smoke=True, precision="bfloat16", **example)
    assert override["run_id"] != paper["run_id"]
    assert json.loads((Path(override["run_dir"]) / "resolved.json").read_text())["execution"]["precision"] == "bfloat16"
    assert json.loads((Path(paper["run_dir"]) / "resolved.json").read_text())["execution"]["precision"] == "float32"


def test_rerun_reuses_the_micro_batch_of_an_earlier_attempt(example):
    first = run_pair(TASK, MODEL, device="cpu", smoke=True, batch_size=4, **example)
    (example["output"] / "summaries" / TASK / MODEL / "seed-42-smoke.json").unlink()
    again = run_pair(TASK, MODEL, device="cpu", smoke=True, **example)
    assert (again["run_id"], again["batch_size"]) == (first["run_id"], 4)


def test_interrupted_evaluation_is_redone(example):
    summary = run_pair(TASK, MODEL, device="cpu", smoke=True, **example)
    run_dir = Path(summary["run_dir"])
    status = json.loads((run_dir / "status.json").read_text())
    (run_dir / "status.json").write_text(json.dumps({"status": "selected", "attempt": status["attempt"]}))
    (run_dir / ".complete").unlink(missing_ok=True)
    (example["output"] / "summaries" / TASK / MODEL / "seed-42-smoke.json").unlink()
    again = run_pair(TASK, MODEL, device="cpu", smoke=True, **example)
    assert again["test_metrics"] == summary["test_metrics"]


def test_quantized_models_need_cuda(example):
    backbone = example["configs"] / f"backbones/{MODEL}.yaml"
    spec = yaml.safe_load(backbone.read_text())
    experiment = yaml.safe_load((example["configs"] / "experiment.yaml").read_text())
    experiment["scratch_backbones"] = []
    experiment["protocol"] = "lora"
    (example["configs"] / "experiment.yaml").write_text(yaml.safe_dump(experiment))
    spec.update(supported_protocols=["lora"], quantization="nf4")
    backbone.write_text(yaml.safe_dump(spec))
    protocols = yaml.safe_load((example["configs"] / "protocols.yaml").read_text())
    protocols["lora"] = {"name": "lora", "quantize": False, "lora_rank": 16}
    (example["configs"] / "protocols.yaml").write_text(yaml.safe_dump(protocols))

    with pytest.raises(RuntimeError, match="needs a CUDA GPU"):
        run_pair(TASK, MODEL, device="cpu", **example)


def test_cli_rejects_out_of_range_seeds(capsys):
    with pytest.raises(SystemExit):
        main(["run", "--task", TASK, "--model", MODEL, "--seed", "-1"])

    assert "seed must be" in capsys.readouterr().err
