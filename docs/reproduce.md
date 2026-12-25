# Reproduce the benchmark

## Tasks

REPORTER has 22 tasks. 19 are trained directly. The other three are transfer tasks: they are test-only and are scored with the checkpoint selected on their source task. The command `reporter list tasks` prints this list with each task's eligible models.

| Task | Study | Prediction target |
| --- | --- | --- |
| `human_tx_s26_snp` | [Siraj et al. 2026](https://doi.org/10.1038/s41586-026-10121-6) | Transcriptional effects of fine-mapped complex-trait and eQTL variants |
| `human_tx_s26_satmut` (transfer) | [Siraj et al. 2026](https://doi.org/10.1038/s41586-026-10121-6) | Transcriptional effects of saturation mutagenesis across 128 elements |
| `human_tx_a25` | [Agarwal et al. 2025](https://doi.org/10.1038/s41586-024-08430-9) | Transcription driven by ENCODE cCREs in three human cell lines |
| `human_tx_l25` | [Lee et al. 2025](https://doi.org/10.1016/j.cell.2024.12.022) | Transcriptional effects of psychiatric GWAS variants in neural progenitors |
| `human_5utr` | [Sample et al. 2019](https://doi.org/10.1038/s41587-019-0164-5) | Ribosome loading of native human 5' UTRs and their natural variants |
| `human_splicing` | [Koplik et al. 2025](https://doi.org/10.1101/2025.10.12.681955) | Exon inclusion of splice-site variants in five human cell lines |
| `human_3utr` | [Griesemer et al. 2021](https://doi.org/10.1016/j.cell.2021.08.025) | Post-transcriptional effects of human 3' UTR variants across six cell lines |
| `mouse_tx` | [Friedman et al. 2021](https://doi.org/10.7554/eLife.67403) | Activation and repression by mouse CRX-bound loci and motif perturbations |
| `drosophila_enhancer` | [de Almeida et al. 2022](https://doi.org/10.1038/s41588-022-01048-5) | Transcription driven by genome-tiling *Drosophila* fragments |
| `yeast_promoter` | [de Boer et al. 2020](https://doi.org/10.1038/s41587-019-0315-8) | Transcription driven by native *S. cerevisiae* promoters across 18 bins |
| `at_promoter_j21` | [Jores et al. 2021](https://doi.org/10.1038/s41477-021-00932-y) | Transcription driven by native *Arabidopsis* promoters |
| `sorghum_promoter`, `maize_promoter` | [Jores et al. 2021](https://doi.org/10.1038/s41477-021-00932-y) | Transcription driven by native sorghum and maize promoters |
| `at_enhancer`, `sorghum_enhancer`, `tomato_enhancer`, `maize_enhancer` | [Jores et al. 2026](https://doi.org/10.64898/2026.04.26.720828) | Activity of accessible regions from *Arabidopsis*, sorghum, tomato and maize |
| `at_promoter_v24_native` | [Voichek et al. 2024](https://doi.org/10.1038/s41588-024-01907-3) | Transcriptional effects of sequences flanking *Arabidopsis* core promoters |
| `at_promoter_v24_gatc` (transfer) | [Voichek et al. 2024](https://doi.org/10.1038/s41588-024-01907-3) | Transcriptional effects of GATC-motif mutations in *Arabidopsis* |
| `ecoli_promoter_tss` | [Urtecho et al. 2023](https://doi.org/10.7554/eLife.92558) | Transcription driven by candidate *E. coli* transcription start sites |
| `ecoli_promoter_scanmut` (transfer) | [Urtecho et al. 2023](https://doi.org/10.7554/eLife.92558) | Transcriptional effects of scanning mutagenesis in *E. coli* promoters |
| `prokaryote_promoter` | [Johns et al. 2018](https://doi.org/10.1038/nmeth.4633) | Transcription driven by DNA from 184 prokaryotic genomes in three hosts |

## Data and splits

```bash
reporter download assays              # from the published Zenodo record
reporter prepare
reporter download genomes            # all reference genomes, 13 GiB
```

Passing `--check` to `reporter download assays` verifies the files offline. The `reporter prepare` command builds `data/splits/` deterministically from the checksum-pinned assays and [dataset.yaml](../configs/dataset.yaml) with seed 42. Prepare all 22 tasks together, because identical sequences link tasks and change one another's splits.

Splits keep whole sequence clusters together. Each task uses a pinned global-edit similarity cluster column (60 to 85% similarity) recorded in [sources.yaml](../configs/sources.yaml). Validation and test each target a fixed size (2,000, 5,000 or 20,000 rows, see `dataset.yaml`) and hold at least 10 clusters. Every remaining row trains. Allocation uses only row and cluster counts, never measurements or model results.

## Transfer tasks

| Transfer task | Source task | Output mapping |
| --- | --- | --- |
| `human_tx_s26_satmut` | `human_tx_s26_snp` | HepG2 to HepG2, K562 to K562 |
| `at_promoter_v24_gatc` | `at_promoter_v24_native` | 35s to at_35s_down, ptrp1 to at_ptrp1_down |
| `ecoli_promoter_scanmut` | `ecoli_promoter_tss` | lb to lb |

A run on a source task scores its transfer task automatically. Only the source task's validation split selects the checkpoint. For the GATC and scanmut tasks, only mutations whose measured parent sequence is in the source task's test split are scored. Satmut rows are reserved for testing, along with every source row that shares a cluster, parent or exact sequence with them.

## Running every task and model

```bash
reporter list tasks --json | python -c '
import json, sys
for task in json.load(sys.stdin):
    if task["role"] == "training":
        for model in task["models"]:
            print(task["task"], model)' |
while read -r task model; do
    reporter run --task "$task" --model "$model"
done
```

Each `reporter run` is a single command, so the loop can be split across machines or handed to any job scheduler. Each model needs its runtime ([docs/models.md](models.md)). The paper trained every pair with seed 42, and AlphaGenome, the From-Scratch Baseline and the MLM baselines also with seed 43 (`--seed 43`). The leaderboards average those two seeds with a Fisher-z mean for the correlations and an arithmetic mean for NLL.

## Model weights and the Hugging Face cache

Every pretrained backbone is pulled from Hugging Face at a pinned commit the first time it runs,
so a machine with no outbound network needs those repositories cached beforehand.

Point the cache with `HF_HUB_CACHE`, not `HF_HOME`. In `huggingface_hub` 1.x, `HF_HUB_CACHE`
overrides the cache that `HF_HOME` implies, and clusters commonly export it to a shared,
read-only tree. A run against a cache that `HF_HOME` alone selected then fails with
`LocalEntryNotFoundError`, or with a message about not reaching `huggingface.co`, naming files
that are sitting in the directory you expected it to read.

```bash
export HF_HUB_CACHE=/your/cache/hub      # the directory holding models--<owner>--<name>
export HF_HUB_OFFLINE=1                  # optional: fail fast instead of reaching out
```

## Training recipe

These settings live in [training.yaml](../configs/training.yaml), [experiment.yaml](../configs/experiment.yaml) and each model's `training_overrides`. The code rejects changes to the effective batch, the example budget and the recovery rule.

| Setting | Value |
| --- | --- |
| Adaptation | LoRA (rank 16, alpha 16, dropout 0) for pretrained models; full training for the From-Scratch Baseline |
| Optimizer | AdamW, zero weight decay, cosine schedule, warmup ratio 0.0333 |
| Learning rate | `1e-4` for pretrained models and `1e-3` for the From-Scratch Baseline. One fresh retry at `1e-5` if validation predictions collapse to a constant. |
| Effective batch | 64 examples drawn with replacement, weighted by read counts |
| Budget | Up to 3,072,000 examples, validating every 20,480 |
| Early stopping | 5 validation checks without improvement for tasks with 20,000-row holdouts, 10 otherwise |
| Input | Assayed sequence plus genomic flanks, capped at 2,048 bp for NTv3, JEPA-NTv3, PlantCAD2, Evo 2, Carbon and AlphaGenome |
| Head | Convolution over the assayed sequence, then two hidden layers of width 64 |

The test split is never read until the validation-selected checkpoint is final. Run IDs hash the code, configs and dataset, so a changed source tree starts new runs instead of resuming old ones.

## Metrics

The metric $r_{\mathsf{Global}}$ is the correlation between predicted and measured activity on the test split, averaged across conditions with a Fisher-z mean. The metrics $r_{\mathsf{Variant}}$ and $r_{\mathsf{MeanWindow}}$ score variant effects and local windows on tasks that define them, and $r_{\mathsf{CellLine}}$ scores cell-line-specific effects. The metric `nll_per_read` is the excess negative log-likelihood per read, the model's negative log-likelihood minus that of the saturated fit, macro-averaged over a task's subtasks rather than pooled across them. Lower is better. The definitions are in [metrics.py](../reporter/metrics.py), [scoring.py](../reporter/experiments/scoring.py) and [cell_line.py](../reporter/cell_line.py).

## Outputs

```text
outputs/
├── summaries/<task>/<model>/seed-<seed>.json   # what `reporter run` prints; read by `reporter results`
└── runs/main/<run_id>/
    ├── resolved.json            # every setting, including device, precision and batch size
    ├── environment.json         # package versions and GPU
    ├── status.json
    ├── attempt-0/               # logs, resumable state and the selected checkpoint
    ├── test_metrics.json
    └── test_predictions.npz
```

Smoke runs and runs at a precision other than the paper's get their own summary files (`seed-42-smoke.json`, `seed-42-float32.json`).

## Comparing with the paper

The command `reporter results` lists your runs. Published values are in [leaderboards/](../leaderboards/), with one CSV per metric and one row per model; [its README](../leaderboards/README.md) says which of them the paper reports. Retraining can differ slightly across GPUs and library versions.
