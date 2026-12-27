<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/reporter-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/reporter-logo.svg">
    <img src="docs/assets/reporter-logo.svg" alt="REPORTER" width="570">
  </picture>
</p>

REPORTER is a suite of 22 transfer-learning tasks built from data sourced from 14 published massively parallel reporter assay (MPRA) studies. It benchmarks how well pretrained genomic sequence models transfer to predicting the regulatory activity of DNA sequences from human, mouse, fly, yeast, plants and bacteria. You can browse the results at [songlab-cal.github.io/reporter](https://songlab-cal.github.io/reporter/).

This repository contains the data pipeline, the training and evaluation protocol, and the adaptation protocols we used for the paper. Each implementation is our adapter for one model family: it loads the pinned checkpoint, tokenizes the input, extracts per-nucleotide embeddings and attaches LoRA parameters. Each model's config pins the exact checkpoint revision and records the precision the paper used. These adaptation protocols are our own and not the model authors' reference code.

The paper is on [OpenReview](https://openreview.net/forum?id=q1gu1Lfrx0), and the assay tables, partition manifests and reference genomes are on Zenodo ([10.5281/zenodo.20944214](https://doi.org/10.5281/zenodo.20944214)).

Please report problems in a [GitHub issue](https://github.com/songlab-cal/reporter/issues/new) with the task, model, command and error output.

## Models

The command `reporter list models` prints this table with each model's pinned weights. To see how a model is implemented, open its implementation file. The registry that maps a config's `family` to its class is [`reporter/models/__init__.py`](reporter/models/__init__.py).

| Model | ID | Implementation | Config | Paper precision |
| --- | --- | --- | --- | --- |
| From-Scratch Baseline | `from_scratch_baseline` | [`baseline_cnn.py`](reporter/models/baseline_cnn.py) `Baseline` | [`from_scratch_baseline.yaml`](configs/backbones/from_scratch_baseline.yaml) | float32 |
| *Arabidopsis* MLM Baseline | `mlm_baseline_tair10` | [`cnn.py`](reporter/models/cnn.py) `CNNBackbone` | [`mlm_baseline_tair10.yaml`](configs/backbones/mlm_baseline_tair10.yaml) | float32 |
| *Drosophila* MLM Baseline | `mlm_baseline_dm6` | [`cnn.py`](reporter/models/cnn.py) `CNNBackbone` | [`mlm_baseline_dm6.yaml`](configs/backbones/mlm_baseline_dm6.yaml) | float32 |
| *E. coli* MLM Baseline | `mlm_baseline_mg1655` | [`cnn.py`](reporter/models/cnn.py) `CNNBackbone` | [`mlm_baseline_mg1655.yaml`](configs/backbones/mlm_baseline_mg1655.yaml) | float32 |
| Human MLM Baseline | `mlm_baseline_hg38` | [`cnn.py`](reporter/models/cnn.py) `CNNBackbone` | [`mlm_baseline_hg38.yaml`](configs/backbones/mlm_baseline_hg38.yaml) | float32 |
| Mouse MLM Baseline | `mlm_baseline_mm39` | [`cnn.py`](reporter/models/cnn.py) `CNNBackbone` | [`mlm_baseline_mm39.yaml`](configs/backbones/mlm_baseline_mm39.yaml) | float32 |
| *S. cerevisiae* MLM Baseline | `mlm_baseline_scer` | [`cnn.py`](reporter/models/cnn.py) `CNNBackbone` | [`mlm_baseline_scer.yaml`](configs/backbones/mlm_baseline_scer.yaml) | float32 |
| [AlphaGenome](https://doi.org/10.1038/s41586-025-10014-0) | `alphagenome` | [`alphagenome.py`](reporter/models/alphagenome.py) `AlphaGenomeBackbone` | [`alphagenome.yaml`](configs/backbones/alphagenome.yaml) | float32 |
| [ArGamba-dual](https://openreview.net/forum?id=FOIP4Blm4F) | `argamba_dual` | [`gamba.py`](reporter/models/gamba.py) `ArGambaBackbone` | [`argamba_dual.yaml`](configs/backbones/argamba_dual.yaml) | float32 |
| [BiGamba-dual](https://openreview.net/forum?id=FOIP4Blm4F) | `bigamba_dual` | [`gamba.py`](reporter/models/gamba.py) `GambaBackbone` | [`bigamba_dual.yaml`](configs/backbones/bigamba_dual.yaml) | float32 |
| [Caduceus-PS](https://doi.org/10.48550/arXiv.2403.03234) | `caduceus_ps` | [`caduceus.py`](reporter/models/caduceus.py) `CaduceusBackbone` | [`caduceus_ps.yaml`](configs/backbones/caduceus_ps.yaml) | float32 |
| [Carbon-3B](https://doi.org/10.64898/2026.05.22.727119) | `carbon_3b` | [`carbon.py`](reporter/models/carbon.py) `CarbonBackbone` | [`carbon_3b.yaml`](configs/backbones/carbon_3b.yaml) | bfloat16 |
| [Carbon-8B](https://doi.org/10.64898/2026.05.22.727119) | `carbon_8b` | [`carbon.py`](reporter/models/carbon.py) `CarbonBackbone` | [`carbon_8b.yaml`](configs/backbones/carbon_8b.yaml) | bfloat16 |
| [DNABERT-2](https://doi.org/10.48550/arXiv.2306.15006) | `dnabert2` | [`dnabert2.py`](reporter/models/dnabert2.py) `DNABERT2Backbone` | [`dnabert2.yaml`](configs/backbones/dnabert2.yaml) | float32 |
| [Evo 2-1B](https://doi.org/10.1038/s41586-026-10176-5) | `evo2_1b` | [`evo2.py`](reporter/models/evo2.py) `Evo2Backbone` | [`evo2_1b.yaml`](configs/backbones/evo2_1b.yaml) | bfloat16 |
| [Evo 2-7B](https://doi.org/10.1038/s41586-026-10176-5) | `evo2_7b` | [`evo2.py`](reporter/models/evo2.py) `Evo2Backbone` | [`evo2_7b.yaml`](configs/backbones/evo2_7b.yaml) | bfloat16 |
| [Evo 2-7B Base](https://doi.org/10.1038/s41586-026-10176-5) | `evo2_7b_base` | [`evo2.py`](reporter/models/evo2.py) `Evo2Backbone` | [`evo2_7b_base.yaml`](configs/backbones/evo2_7b_base.yaml) | bfloat16 |
| [gLM2-150M](https://doi.org/10.1101/2024.08.14.607850) | `glm2_150m` | [`glm2.py`](reporter/models/glm2.py) `GLM2Backbone` | [`glm2_150m.yaml`](configs/backbones/glm2_150m.yaml) | float32 |
| [gLM2-650M](https://doi.org/10.1101/2024.08.14.607850) | `glm2_650m` | [`glm2.py`](reporter/models/glm2.py) `GLM2Backbone` | [`glm2_650m.yaml`](configs/backbones/glm2_650m.yaml) | float32 |
| [GPN-Brassicales](https://doi.org/10.1073/pnas.2311219120) | `gpn_brassicales` | [`gpn.py`](reporter/models/gpn.py) `GPNBackbone` | [`gpn_brassicales.yaml`](configs/backbones/gpn_brassicales.yaml) | bfloat16 |
| [JEPA-DNABERT2](https://doi.org/10.48550/arXiv.2602.17162) | `jepa_dnabert2` | [`jepa_dnabert2.py`](reporter/models/jepa_dnabert2.py) `JEPADNABERT2Backbone` | [`jepa_dnabert2.yaml`](configs/backbones/jepa_dnabert2.yaml) | float32 |
| [JEPA-NTv3-100M](https://doi.org/10.48550/arXiv.2602.17162) | `jepa_ntv3_100m` | [`ntv3.py`](reporter/models/ntv3.py) `NTV3Backbone` | [`jepa_ntv3_100m.yaml`](configs/backbones/jepa_ntv3_100m.yaml) | bfloat16 |
| [MarinDNA-m5.1](https://openathena.ai/blog/marin-dna/) | `marindna_m5_1` | [`marindna.py`](reporter/models/marindna.py) `MarinDNABackbone` | [`marindna_m5_1.yaml`](configs/backbones/marindna_m5_1.yaml) | float32 |
| [NTv3-100M](https://doi.org/10.64898/2025.12.22.695963) | `ntv3_100m` | [`ntv3.py`](reporter/models/ntv3.py) `NTV3Backbone` | [`ntv3_100m.yaml`](configs/backbones/ntv3_100m.yaml) | bfloat16 |
| [NTv3-650M](https://doi.org/10.64898/2025.12.22.695963) | `ntv3_650m` | [`ntv3.py`](reporter/models/ntv3.py) `NTV3Backbone` | [`ntv3_650m.yaml`](configs/backbones/ntv3_650m.yaml) | bfloat16 |
| [NTv3-650M-Post](https://doi.org/10.64898/2025.12.22.695963) | `ntv3_650m_post` | [`ntv3.py`](reporter/models/ntv3.py) `NTV3Backbone` | [`ntv3_650m_post.yaml`](configs/backbones/ntv3_650m_post.yaml) | bfloat16 |
| [NTv3-8M](https://doi.org/10.64898/2025.12.22.695963) | `ntv3_8m` | [`ntv3.py`](reporter/models/ntv3.py) `NTV3Backbone` | [`ntv3_8m.yaml`](configs/backbones/ntv3_8m.yaml) | bfloat16 |
| [PhyloGPN](https://doi.org/10.1007/978-3-031-90252-9_7) | `phylogpn` | [`phylogpn.py`](reporter/models/phylogpn.py) `PhyloGPN1Backbone` | [`phylogpn.yaml`](configs/backbones/phylogpn.yaml) | float32 |
| [PlantCAD2-Large](https://doi.org/10.1101/2025.08.27.672609) | `plantcad2_large` | [`caduceus.py`](reporter/models/caduceus.py) `CaduceusBackbone` | [`plantcad2_large.yaml`](configs/backbones/plantcad2_large.yaml) | bfloat16 |
| [PlantCAD2-Medium](https://doi.org/10.1101/2025.08.27.672609) | `plantcad2_medium` | [`caduceus.py`](reporter/models/caduceus.py) `CaduceusBackbone` | [`plantcad2_medium.yaml`](configs/backbones/plantcad2_medium.yaml) | bfloat16 |
| [PlantCAD2-Small](https://doi.org/10.1101/2025.08.27.672609) | `plantcad2_small` | [`caduceus.py`](reporter/models/caduceus.py) `CaduceusBackbone` | [`plantcad2_small.yaml`](configs/backbones/plantcad2_small.yaml) | bfloat16 |
| [SpeciesLM 5'](https://doi.org/10.1186/s13059-024-03221-x) | `specieslm_5prime` | [`specieslm.py`](reporter/models/specieslm.py) `SpeciesLMBackbone` | [`specieslm_5prime.yaml`](configs/backbones/specieslm_5prime.yaml) | float32 |

Each model's name links to the publication describing it. The From-Scratch Baseline and the six Species-Specific MLM Baselines are ours, introduced with this benchmark; the MLM baseline weights are on Hugging Face under [`songlab`](https://huggingface.co/songlab), pinned by revision in their configs.

Model-specific setup, such as Evo 2's separate environment and AlphaGenome's checkpoint, is in [docs/models.md](docs/models.md), along with how to add your own model.

## Installation

REPORTER needs Python 3.12 on Linux x86_64, and the pretrained models need a CUDA 12.6 GPU environment. The following commands create one.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/cuda12.6-linux-py312.lock.txt
python -m pip install --no-deps -e .
```

Without a GPU, install `requirements/cpu-linux-py312.lock.txt` instead. That is enough for the From-Scratch Baseline, the examples and the tests. On other platforms or CUDA versions, install a matching PyTorch build and then `pip install -e '.[train]'`.

The following command checks the install offline. It trains a tiny model on synthetic data on the CPU in under a minute.

```bash
python examples/quickstart.py --output /tmp/reporter-quickstart
```

## Evaluating a model

```bash
reporter download assays                       # 22 assay tables into data/raw/
reporter prepare                               # seeded splits into data/splits/
reporter download genomes --genome hg38        # reference flanks; every model except the From-Scratch Baseline needs them
reporter run --task human_tx_a25 --model ntv3_100m --smoke   # two updates, to check the model on this machine
reporter run --task human_tx_a25 --model ntv3_100m           # the full paper protocol
reporter results                               # table of every finished run
```

A run trains on the task's training split, selects the checkpoint on validation, scores the test split and scores any paired transfer task. It prints a JSON summary and writes it to `outputs/summaries/<task>/<model>/seed-<seed>.json`. Running the same command again reuses a finished result or resumes an unfinished one. You can see each task and its eligible models with `reporter list tasks`, and the reference genomes with `reporter download genomes --list`.

## Hardware requirements

Every run adapts to the machine without changing the training protocol:

- **Device.** Uses a CUDA GPU when one is visible, otherwise the CPU. Override with `--device`.
- **Batch size.** Starts at the number of examples per forward pass that the paper used and halves it until a training step fits in GPU memory. Gradient accumulation keeps the effective batch at 64, and no model normalizes with batch statistics, so the optimization is unchanged. Override with `--batch-size`.
- **Precision.** Uses the precision the paper used for that model (table above). If the GPU cannot run it, the run stops and says so. Passing `--precision float32` runs anyway and records the change in the summary.

Pretrained models need a GPU, and the largest need a high-memory data-center GPU. A run that does not fit even at batch size 1 stops with a message naming the model and GPU.

## Evaluation results

You can sort by any column and filter by model in the [results browser](https://songlab-cal.github.io/reporter/), which renders every model and task for each metric. It reads the published tables directly, so it always shows what this repository holds.

Those tables are in [leaderboards/](leaderboards/), one CSV per metric: $r_{\mathsf{Global}}$, $r_{\mathsf{Variant}}$, $r_{\mathsf{MeanWindow}}$, $r_{\mathsf{CellLine}}$ and `nll_per_read`, with the run IDs, the seed and provenance notes in [leaderboards/README.md](leaderboards/README.md). To reproduce the whole benchmark, see [docs/reproduce.md](docs/reproduce.md). It covers every task, the seeds, the split and transfer protocol, the training recipe, the metrics and the output layout.

## For coding agents

The layout, the commands, which settings must not change and how to run the tests are all in [AGENTS.md](AGENTS.md). Every command is non-interactive, and `reporter list ... --json`, `reporter run` and `reporter results --json` print JSON.

## Citation and license

Please cite the [paper](https://openreview.net/forum?id=q1gu1Lfrx0), the dataset ([10.5281/zenodo.20944214](https://doi.org/10.5281/zenodo.20944214)) and, if you use the code, its archive ([10.5281/zenodo.25698830](https://doi.org/10.5281/zenodo.25698830)), along with the original studies and models you use.

```bibtex
@inproceedings{albors2027reporter,
  title     = {{REPORTER} Benchmarks Genomic Representations against Regulatory Activity Experiments},
  author    = {Albors, Carlos and Cao, Yufan and Li, Jianan Canal and Zhou, Fanding and Lu, Stephen X. and
               Moubarak, Michael and Sanno, Kohei and Ye, Chengzhong and Zhu, Kevin and Song, Yun S.},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=q1gu1Lfrx0}
}

@dataset{albors2026reporterdatasets,
  title     = {{REPORTER} Datasets},
  author    = {Albors, Carlos and Cao, Yufan and Li, Jianan Canal and Zhou, Fanding and Lu, Stephen Zhewen and
               Moubarak, Michael and Sanno, Kohei and Ye, Chengzhong and Zhu, Kevin and Song, Yun S.},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20944214},
  url       = {https://doi.org/10.5281/zenodo.20944214}
}

@software{albors2026reportersoftware,
  title     = {{REPORTER}: sequence-to-function benchmarks for genomic foundation models},
  author    = {Albors, Carlos and Cao, Yufan and Li, Jianan Canal and Zhou, Fanding and Lu, Stephen Zhewen and
               Moubarak, Michael and Sanno, Kohei and Ye, Chengzhong and Zhu, Kevin and Song, Yun S.},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25698830},
  url       = {https://doi.org/10.5281/zenodo.25698830}
}
``` Software metadata is in [CITATION.cff](CITATION.cff). REPORTER is [MIT-licensed](LICENSE), and bundled code is covered by the [third-party notices](licenses/README.md). Data and pretrained weights keep their providers' terms.

Authors: Carlos Albors, Yufan Cao, Jianan Canal Li, Fanding Zhou, Stephen X. Lu, Michael Moubarak, Kohei Sanno, Chengzhong Ye, Kevin Zhu and Yun S. Song.
