# Leaderboards

There are 391 model/task results from 501 runs, covering all 22 tasks and 27 models. The 385 results for the 25 models in Figure 2 and its supplementary expansion are the paper's final numbers, snapshotted on 2026-11-17 from dataset `ceca021e768b87c725652f95a2458804dd39f0191a0b94d952c0b17a77d032eb` (split seed 42), except for the 22 Carbon-8B and Evo 2-7B cells described below, which average a third training seed that finished after that snapshot. A blank cell has no published value, either because the model was not run on that task or because the task defines no such metric.

| File | Contents |
| --- | --- |
| [global.csv](global.csv) | $r_{\mathsf{Global}}$ per model and task |
| [variant.csv](variant.csv) | $r_{\mathsf{Variant}}$ |
| [window.csv](window.csv) | $r_{\mathsf{MeanWindow}}$ |
| [cell_line.csv](cell_line.csv) | $r_{\mathsf{CellLine}}$ |
| [nll.csv](nll.csv) | `nll_per_read` on the test split, where **lower is better** -- the opposite of the four tables above |
| [subtasks.csv](subtasks.csv) | $r_{\mathsf{Global}}$ and `nll_per_read` for each condition within a task, for the 369 cells whose every cited run is reachable |
| [models.csv](models.csv) | Each model's display name and publication; no results |
| [figure2a_points.csv](figure2a_points.csv) | $r_{\mathsf{Global}}$ per model and task with its seeds, run IDs and the build it came from; `source_figure` names the build each row came from: `paper_figure2_20261114`, `reporter_seeds_20261222` for the 22 three-seed cells, or `reporter_glm2_20261210` for gLM2 |
| [vep/plotted_values.csv](vep/plotted_values.csv) | Figure 3: each model's zero-shot variant-effect prediction (ClinVar, TraitGym Mendelian and Complex) and its balanced Human and Mouse gain over the From-Scratch Baseline |
| [vep/panel_statistics.csv](vep/panel_statistics.csv) | Figure 3: Spearman correlation across models for each panel |

AlphaGenome, the From-Scratch Baseline and the MLM baselines (`mlm_baseline`, one row for the six species-specific models) average training seeds 42 and 43, with a Fisher-z mean for the four correlation tables and an arithmetic mean for [nll.csv](nll.csv). Carbon-8B, Evo 2-7B and Evo 2-7B Base average seeds 42, 43 and 44 on the seven human tasks, and Carbon-8B does so on `mouse_tx` as well: 22 cells, whose replicate runs finished between 2026-11-18 and 2026-11-21, after the figure build. All other models use seed 42. The six gLM2 results were produced later, in December 2026, from dataset `ddcf6d49c271ae52049ed8632af0d6ad2e26445f380e98daa0bef9ef36800e7f`, which differs from the snapshot above in `human_3utr` alone -- a task neither gLM2 model is run on, so their three tasks are byte-identical across the two. `human_3utr` uses the corrected Griesemer table, which keeps only reference-background variant pairs.

A task scores several conditions -- cell lines, tissues, promoters, induction states -- and the four correlation tables report one number per task. [subtasks.csv](subtasks.csv) publishes the 1,556 values behind them: 91 conditions across all 22 tasks, averaged over the same seeds as their cell. A Fisher-z mean of a cell's conditions returns its $r_{\mathsf{Global}}$ and an arithmetic mean returns its `nll_per_read`, which is what the results browser expands a column into. Twenty-two cells are absent, their runs no longer being reachable, and 33 of the 1,556 rows carry no correlation because the condition had too few complete pairs to score one.

The NLL table reports the same runs as the four correlation tables, so the seeds and run IDs in [figure2a_points.csv](figure2a_points.csv) cover it too. Two properties of the metric constrain how the table reads. You can only compare down a column, not across one: `nll_per_read` spans roughly 200-fold between tasks (0.0042 on `at_promoter_v24_native` to 0.836 on `human_splicing`) while the spread within a task is 1.25-fold to 6.3-fold, so a row says nothing about which task a model handles best. The columns `human_tx_s26_satmut`, `at_promoter_v24_gatc` and `ecoli_promoter_scanmut` are transfer evaluations, where the checkpoint was selected on another task's validation NLL rather than on the evaluated task's, so those 54 cells are not the quantity their models were selected on.

Figure 3 scores zero-shot variant effects with the likelihood ratio of the reference and alternate alleles (14 models) or with the cosine distance between their embeddings, averaged over both strands (19 models). ClinVar is scored by AUROC (chance 0.5) and TraitGym by AUPRC (chance 0.1).
