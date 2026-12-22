"""
Importance-weighted training data plumbing.

Sample minibatches with replacement from q(i) proportional to w_i; the per-example loss is
corrected by 1 / w_i at training time (see `losses.weighted_loss`) to give an
unbiased estimator of the uniform-mean loss L = (1/N) sum_i l_i.

Weight sources, in order of preference:

1. A literal `weight` column in the parquet (set `weight_column=...`).
2. A list of count columns whose row-wise sum *is* the importance weight
   (set `weight_column=None` and pass `count_columns=[...]`). This is the
   intended path for MPRA-style studies whose splits ship per-cell-line DNA
   and RNA counts but no committed `weight` column -- total count is the
   right proposal distribution for an NB fit (high-coverage rows carry the
   most signal).

Either way the dataset rescales weights to have `mean == 1` at init, which
(i) does not change the sampling distribution (`torch.multinomial` only
uses ratios) and (ii) lets the loss-side correction collapse to a plain
`(l/w).mean()` with no extra dataset-level scalar.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler, WeightedRandomSampler

from reporter.fasta_utils import FlankFetcher
from pathlib import Path

import pyarrow as pa

from reporter.config import load_config
from reporter.datasets import load_partition


@dataclass(frozen=True)
class StudySchema:
    """
    Per-study dataset/eval schema, loaded from the task config `schema` block.

    kind == "count":  paired-count binomial excess NLL; one `subtasks` entry per measurement axis
                      (cell line, condition, host, backbone, or readout), each with an
                      `input_columns` (x_i) and `output_columns` (y_i).
    kind == "binned": multinomial over the ordered `bins` columns.
    """

    study: str
    kind: str
    oligo_length: int = 0  # tested-oligo length in bp (== tokens for our 1-bp tokenizers)
    subtasks: tuple[str, ...] = ()
    input_columns: tuple[str, ...] = ()
    output_columns: tuple[str, ...] = ()
    bins: tuple[str, ...] = ()
    # Variant-effect eval metric (METHODS): "acc" (ref/alt pair studies), "rho"
    # (mutagenesis/tiling families), or None (nll_per_read only). These are the internal
    # carrier values; the pipeline surfaces "acc" as variant_corr (an allelic-skew
    # Spearman) and "rho" as mean_window_corr in DEV_RESULTS (see build_dev_results.METRICS).
    variant_metric: str | None = None
    # Smallest group the within-group ("locus") correlation will score. A Pearson over two points is
    # always +/-1, so on a study whose groups are mostly pairs the reported mean is dominated by
    # signs rather than fit. Default 2 keeps the historical behaviour; raise it per study.
    min_group_size: int = 2
    # Scale the across-oligo activity correlation is computed on. "log_ratio" (default) treats
    # output/input as an unbounded rate; "log_odds" treats them as the two outcomes of a
    # binomial observation. "log_ratio_unsmoothed" preserves activities reconstructed
    # as pseudocounts. All three use the same +1 precision weights; see
    # `metrics.activity_scale_arrays`.
    activity_scale: str = "log_ratio"

    @property
    def num_outputs(self) -> int:
        """ Model head width: one logit per bin (binned) or per subtask (count) """

        return len(self.bins) if self.kind == "binned" else len(self.subtasks)

    @property
    def num_subtasks(self) -> int:
        """ Eval subtasks: one per measurement axis (count), or a single categorical (binned) """

        return 1 if self.kind == "binned" else len(self.subtasks)

    @property
    def subtask_names(self) -> tuple[str, ...]:
        """ Per-subtask labels for eval/CSV: the `subtasks` (count) or a single `ppl` (binned) """

        return ("ppl",) if self.kind == "binned" else self.subtasks

    @property
    def data_columns(self) -> tuple[str, ...]:
        """ Every parquet count column the dataset loads (bins, or size + count deduped) """

        if self.kind == "binned":
            return self.bins

        seen: dict[str, None] = {}

        for col in (*self.input_columns, *self.output_columns):
            seen.setdefault(col, None)

        return tuple(seen)


SEQ_COL: str = "seq"
SUBSET_COL: str = "subset"
SRC_COL: str = "src"
CHROM_COL: str = "chrom"
START_COL: str = "start"
END_COL: str = "end"
STRAND_COL: str = "strand"
CENTRAL_START_COL: str = "central_start"  # offset of the tested oligo within a flanked seq
CENTRAL_LENGTH_COL: str = "central_length"  # length of the tested oligo (pre-flank)


class MPRADataset(Dataset):
    """Map-style dataset joining raw assay rows to immutable split membership.

    Each row carries an importance weight (column name configurable). Weights
    may be supplied in any positive scaling -- they are normalized at init so
    `self.weights.mean() == 1`. The original scale is preserved in
    `self.weight_scale` (so `raw = weights * weight_scale`) for diagnostics.
    """

    def __init__(
        self,
        study: str,
        split: str,
        *,
        feature_columns: Sequence[str],
        label_column: str | None = None,
        weight_column: str | None = "weight",
        count_columns: Sequence[str] | None = None,
        drop_zero_weight: bool = False,
        config: dict[str, Any] | None = None,
    ) -> None:

        if weight_column is None and not count_columns:
            raise ValueError(
                "weight_column=None requires count_columns to compute row weights"
            )

        required_columns: list[str] = list(feature_columns)

        if label_column is not None and label_column not in required_columns:
            required_columns.append(label_column)

        if weight_column is not None and weight_column not in required_columns:
            required_columns.append(weight_column)

        if count_columns is not None:
            for col in count_columns:
                if col not in required_columns:
                    required_columns.append(col)

        settings = config if config is not None else load_config()
        table = pa.Table.from_pandas(load_partition(
            Path(settings["paths"]["dataset_bundle"]), study, split,
            settings["training_set"], columns=required_columns,
        ), preserve_index=False)

        self._features: dict[str, np.ndarray] = {
            col: np.asarray(table.column(col).to_numpy(zero_copy_only=False))
            for col in feature_columns
        }
        self._labels: np.ndarray | None = None

        if label_column is not None:
            self._labels = np.asarray(
                table.column(label_column).to_numpy(zero_copy_only=False)
            )

        if weight_column is not None:
            weights = np.asarray(
                table.column(weight_column).to_numpy(zero_copy_only=False),
                dtype=np.float64,
            )
        else:
            stacked = np.stack(
                [
                    np.asarray(
                        table.column(col).to_numpy(zero_copy_only=False),
                        dtype=np.float64,
                    )
                    for col in count_columns
                ],
                axis=1,
            )
            # nansum: voichek_2024_op1 stores NaN for readouts a fragment was not
            # assayed in; they are masked per-readout in the loss, so they must
            # not poison the per-row weight (a row with all readouts missing sums
            # to 0 and is dropped by drop_zero_weight).
            weights = np.nansum(stacked, axis=1)

        if weights.ndim != 1:
            raise ValueError(f"weight must be 1-D; got shape {weights.shape}")

        if not np.isfinite(weights).all():
            raise ValueError("weights must be finite")

        if drop_zero_weight:
            keep = weights > 0
            num_dropped_rows = int((~keep).sum())

            if num_dropped_rows > 0:
                self._features = {col: values[keep] for col, values in self._features.items()}

                if self._labels is not None:
                    self._labels = self._labels[keep]

                weights = weights[keep]

        if (weights <= 0).any():
            raise ValueError(
                "weights must be strictly positive (pass drop_zero_weight=True "
                "to filter zero-weight rows before normalization)"
            )

        # Normalize to mean(weights) == 1: makes the loss-side correction a clean
        # mean(l/weights) and removes the footgun of tracking a dataset scalar at
        # training time. Sampling is unaffected (multinomial uses ratios).
        scale = float(weights.mean())
        normalized_weights = weights / scale

        self._weight_column = weight_column
        self._feature_columns = tuple(feature_columns)
        self._label_column = label_column
        self.weights: torch.Tensor = torch.from_numpy(normalized_weights.copy())  # double
        self.weight_scale: float = scale  # raw = weights * weight_scale

    def __len__(self) -> int:
        return self.weights.numel()

    def __getitem__(self, i: int) -> dict[str, Any]:
        item: dict[str, Any] = {col: self._features[col][i] for col in self._feature_columns}

        if self._labels is not None:
            item["y"] = self._labels[i]

        item["weight"] = float(self.weights[i].item())

        return item


class DistributedWeightedSampler(Sampler[int]):
    """Per-rank weighted-with-replacement sampler for DDP.

    Because draws are with replacement, the union of `world_size` independent
    per-rank streams is statistically equivalent to a single-rank draw of
    `num_samples`. Each rank just needs a distinct deterministic seed --
    no all-reduce or shared shuffle is required.

    Args:
        weights: 1-D tensor of strictly positive importance weights of length N.
        num_samples: total samples per epoch across all ranks. Defaults to N.
            Per-rank draws = num_samples // num_replicas (truncated, not padded;
            extra samples for the last rank would bias the estimator).
        num_replicas: world size. Defaults to `dist.get_world_size()`.
        rank: this process's rank. Defaults to `dist.get_rank()`.
        seed: base seed; combined with epoch and rank to derive the RNG.
    """

    def __init__(
        self,
        weights: torch.Tensor,
        *,
        num_samples: int | None = None,
        num_replicas: int | None = None,
        rank: int | None = None,
        seed: int = 0,
    ) -> None:
        if weights.ndim != 1:
            raise ValueError(f"weights must be 1-D; got shape {tuple(weights.shape)}")

        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1

        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0

        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank {rank} not in [0, {num_replicas})")

        total = int(num_samples) if num_samples is not None else int(weights.numel())
        per_rank = total // num_replicas

        if per_rank <= 0:
            raise ValueError(
                f"num_samples ({total}) must be >= num_replicas ({num_replicas})"
            )

        self.weights = weights.to(dtype=torch.double).cpu()
        self.num_samples = total
        self.num_replicas = num_replicas
        self.rank = rank
        self.per_rank = per_rank
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        # Mix (seed, epoch, rank) into a uint64 RNG seed deterministically.
        mix = (self.seed * 0x9E3779B97F4A7C15) ^ (self.epoch * 0xBF58476D1CE4E5B9) ^ self.rank
        generator = torch.Generator()
        generator.manual_seed(mix & ((1 << 63) - 1))
        idx = torch.multinomial(
            self.weights, self.per_rank, replacement=True, generator=generator
        )
        return iter(idx.tolist())

    def __len__(self) -> int:
        return self.per_rank


def make_sampler(
    dataset: MPRADataset,
    *,
    distributed: bool,
    seed: int,
    num_samples: int | None = None,
) -> Sampler[int]:
    """Return the appropriate weighted-with-replacement sampler.

    `set_epoch(epoch)` should be called before each epoch in DDP; it's a no-op
    for the single-rank `WeightedRandomSampler`, which already reseeds every
    `__iter__`.
    """
    num_samples = num_samples if num_samples is not None else len(dataset)
    if distributed:
        return DistributedWeightedSampler(
            dataset.weights, num_samples=num_samples, seed=seed
        )
    # WeightedRandomSampler reseeds on each __iter__ from torch's global RNG;
    # callers who want determinism should set torch.manual_seed once at start.
    return WeightedRandomSampler(
        weights=dataset.weights, num_samples=num_samples, replacement=True
    )


def get_study_schema(study: str, config: dict[str, Any] | None = None) -> StudySchema:
    """ Build the `StudySchema` for `study` from its task config `schema` block """

    if config is None:
        from reporter.config import load_config
        config = load_config()

    study_config = config["studies"].get(study)

    if study_config is None:
        raise KeyError(f"study {study!r} not in config studies")

    if "schema" not in study_config:
        raise KeyError(f"study {study!r} has no `schema` block in config")

    schema = study_config["schema"]

    if schema["kind"] == "binned":
        return StudySchema(
            study=study,
            kind="binned",
            oligo_length=schema["oligo_length"],
            bins=tuple(schema["bins"]),
            variant_metric=schema.get("variant_metric"),
            min_group_size=schema.get("min_group_size", 2),
            activity_scale=schema.get("activity_scale", "log_ratio"),
        )

    return StudySchema(
        study=study,
        kind="count",
        oligo_length=schema["oligo_length"],
        subtasks=tuple(schema["subtasks"]),
        input_columns=tuple(schema["input"]),
        output_columns=tuple(schema["output"]),
        variant_metric=schema.get("variant_metric"),
        min_group_size=schema.get("min_group_size", 2),
        activity_scale=schema.get("activity_scale", "log_ratio"),
    )


class StudyDataset(MPRADataset):
    """
    Config-driven dataset for any study; the schema comes from configs/tasks/.

    The importance weight is the per-row sum of all count columns -- the total
    sequencing evidence (x_i + y_i for count assays, N_i for binned) -- matching
    the nll_per_read normalization. `self.schema` carries the dataset/eval schema.
    """

    def __init__(
        self,
        study: str,
        split: str,
        *,
        with_locus: bool = False,
        left_flank: int = 0,
        right_flank: int = 0,
        flank_content: str = "genome",
        config: dict[str, Any] | None = None,
    ) -> None:
        if config is None:
            from reporter.config import load_config
            config = load_config()

        schema = get_study_schema(study, config)
        data_columns = schema.data_columns

        # `subset` only feeds the diagnostic per-(cell, subset) Spearman; studies scored
        # on nll_per_read alone (e.g. agarwal, johns, urtecho_tss) may omit it. Request it only
        # when the split actually carries it; the collator defaults it otherwise.
        import pyarrow.parquet as pq
        from reporter.datasets import source_path

        schema_path = source_path(config["paths"]["dataset_bundle"], study)
        available_columns = set(pq.read_schema(schema_path).names)
        subset_columns: tuple[str, ...] = (SUBSET_COL,) if SUBSET_COL in available_columns else ()

        feature_columns: tuple[str, ...] = (SEQ_COL,) + subset_columns + data_columns
        feature_columns += ("oligo_id",)

        # Flanking splices reference context around the oligo (left_flank/right_flank
        # bp on the oligo's read-frame 5'/3' sides), which needs the locus columns.
        needs_locus = with_locus or left_flank > 0 or right_flank > 0

        if needs_locus:
            feature_columns = feature_columns + (
                SRC_COL, CHROM_COL, START_COL, END_COL, STRAND_COL,
            )

        super().__init__(
            study=study,
            split=split,
            feature_columns=feature_columns,
            label_column=None,
            weight_column=None,
            count_columns=data_columns,
            drop_zero_weight=True,
            config=config,
        )
        self.schema = schema
        self.left_flank = left_flank
        self.right_flank = right_flank
        self.flank_content = flank_content
        self._flank_fetcher = (
            FlankFetcher(left_flank, right_flank, raw_dir=config["paths"]["reference_dir"], content=flank_content)
            if (left_flank > 0 or right_flank > 0) else None
        )

        # The pad-content ablation fills flanks with the pad token and never reads the genome, so
        # the anchor check (which requires resolvable loci) does not apply. Both genome and
        # shuffled content read it and must be fully anchored -- shuffled additionally needs a
        # contig with room to displace into, which `can_flank` folds into the same check.
        if self._flank_fetcher is not None and self._flank_fetcher.requires_anchoring:
            self._require_all_flankable(study, split)

    def _require_all_flankable(self, study: str, split: str) -> None:
        """
        Assert every flanked row resolves to a real genome flank.

        The raw data is anchored by design, so a row that can't be flanked (no
        genome file, no matching contig, or invalid coords) is a data bug -- we
        fail loudly rather than silently drop or N-pad it. The genome + contig
        resolves once per distinct `(src, chrom)`; the per-row coord check is cheap.
        """

        src = self._features[SRC_COL]
        chrom = self._features[CHROM_COL]
        start = self._features[START_COL]
        end = self._features[END_COL]

        resolvable_by_locus: dict[tuple[str, str], bool] = {}
        num_unanchored = 0
        example_locus: tuple[str, str] | None = None

        for i in range(len(src)):
            locus = (str(src[i]), str(chrom[i]))

            if locus not in resolvable_by_locus:
                resolvable_by_locus[locus] = self._flank_fetcher.can_flank(
                    src=locus[0], chrom=locus[1], start=0, end=1
                )

            if not (resolvable_by_locus[locus] and int(start[i]) >= 0 and int(end[i]) >= 0):
                num_unanchored += 1

                if example_locus is None:
                    example_locus = locus

        if num_unanchored > 0:
            raise ValueError(
                f"{study}/{split}: {num_unanchored}/{len(src)} rows cannot be anchored to a "
                f"genome flank (e.g. src={example_locus[0]!r} chrom={example_locus[1]!r}); the "
                f"raw data should be fully anchored -- fix the coords / contig names upstream"
            )

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = super().__getitem__(i)
        central_seq = str(item[SEQ_COL])
        central_start = 0

        if self._flank_fetcher is not None:
            flanked, central_start = self._flank_fetcher(
                central_seq,
                src=str(item[SRC_COL]),
                chrom=str(item[CHROM_COL]),
                start=int(item[START_COL]),
                end=int(item[END_COL]),
                strand=str(item[STRAND_COL]),
            )
            item[SEQ_COL] = flanked

        # The collator pools the head over [central_start, central_start + central_length)
        # so flank context informs the embedding but not the readout.
        item[CENTRAL_START_COL] = central_start
        item[CENTRAL_LENGTH_COL] = len(central_seq)

        return item


def remap_count_layout(
    source_subtasks: Sequence[str],
    source_values: np.ndarray,
    target_subtasks: Sequence[str],
) -> np.ndarray:
    """
    Place per-cell columns from a source study into a target study's cell layout.

    Cross-study transfer eval: a model trained on the target study expects its
    subtask order, but the loaded counts come from the source study. Columns are
    matched by CELL NAME -- a source cell present in the target keeps its values at
    the target's index; target cells absent from the source are zero-filled. The
    downstream `CountTask` positive-total-count mask scores only the shared cells.

    `source_values` is `(num_rows, len(source_subtasks))`; the return is
    `(num_rows, len(target_subtasks))`.
    """

    source_values = np.asarray(source_values)
    assert source_values.ndim == 2, "source_values must be 2-D (num_rows, num_source_cells)"
    assert source_values.shape[1] == len(source_subtasks), "source_values width must match source_subtasks"

    num_rows = source_values.shape[0]
    remapped = np.zeros((num_rows, len(target_subtasks)), dtype=source_values.dtype)
    source_cell_to_index = {cell: k for k, cell in enumerate(source_subtasks)}

    for target_idx, cell in enumerate(target_subtasks):
        if cell in source_cell_to_index:
            remapped[:, target_idx] = source_values[:, source_cell_to_index[cell]]

    return remapped


def remap_dataset_to_schema(dataset: StudyDataset, target_schema: StudySchema) -> StudyDataset:
    """
    In-place rewrite a loaded count dataset's per-cell columns into `target_schema`.

    Used for cross-study transfer eval: the model head follows the TRAIN study's
    schema (`target_schema`), but the eval data was loaded under the eval study's
    own (`dataset.schema`) layout. This maps the eval cells into the train cell
    order by NAME (via `remap_count_layout`), zero-filling train cells the eval
    study never assays, and updates `dataset.schema` / feature columns so the
    collator (driven by `target_schema`) finds every expected column. Row weights
    are left untouched -- they already reflect the eval study's real counts.
    """

    source_schema = dataset.schema
    assert source_schema.kind == "count" and target_schema.kind == "count", "remap is count-only"

    num_rows = len(dataset)
    input_source = np.stack(
        [dataset._features[col] for col in source_schema.input_columns], axis=1
    ) if source_schema.input_columns else np.zeros((num_rows, 0))
    output_source = np.stack(
        [dataset._features[col] for col in source_schema.output_columns], axis=1
    ) if source_schema.output_columns else np.zeros((num_rows, 0))

    input_remapped = remap_count_layout(source_schema.subtasks, input_source, target_schema.subtasks)
    output_remapped = remap_count_layout(source_schema.subtasks, output_source, target_schema.subtasks)

    non_data_columns = tuple(
        col for col in dataset._feature_columns if col not in source_schema.data_columns
    )
    new_features: dict[str, np.ndarray] = {col: dataset._features[col] for col in non_data_columns}

    for target_idx, input_col in enumerate(target_schema.input_columns):
        new_features[input_col] = input_remapped[:, target_idx]

    for target_idx, output_col in enumerate(target_schema.output_columns):
        new_features[output_col] = output_remapped[:, target_idx]

    dataset._features = new_features
    dataset._feature_columns = non_data_columns + target_schema.data_columns
    dataset.schema = target_schema

    return dataset


def dataset_for_study(study: str, config: dict[str, Any] | None = None) -> type[StudyDataset]:
    """ Return the dataset class for `study`, validating it is configured """

    if config is None:
        from reporter.config import load_config
        config = load_config()

    if study not in config["studies"]:
        raise KeyError(f"study {study!r} not in config studies")

    return StudyDataset
