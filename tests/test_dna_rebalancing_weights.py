"""
Pin the DNA rebalancing weights for the studies whose `*_dna` columns are weights, not counts

Nine studies ship a `*_dna` column that is not sequencing depth but a per-cluster rebalancing
weight, `N_max / N_i`, where `N_i` is the row's `cluster90` group size. That is why those
columns hold only a handful of discrete values (agarwal: 8, 4, 2.67, 2, 1.6, 1.33 for
`N_i = 1..6`) and look nothing like the millions-of-reads columns in lee or griesemer.

The invariant is `dna * N_i == N_max`, constant across every row and every cell column. If a
split is regenerated with different clustering while the weights are carried over, the product
stops being constant, or stays constant at the wrong value -- silently reweighting the
likelihood.

Two things this test gets right that a naive version does not:

1. **`measured` is per ROW, not per column.** An element assayed in only some cell lines has
   structural zeros in the others; that is correct data, not a missing weight. Requiring the
   product to hold for every `*_dna` column on every row false-positives on agarwal, where
   most rows are measured in exactly one of hepg2/k562/wtc11.
2. **`N_max` is GLOBAL, not per split.** A single split need not contain the largest cluster.
   Agarwal's validation split tops out at `N_i = 6` while the weights encode 8, so comparing
   against a per-split maximum reports a false mismatch on a perfectly healthy split.

It runs against `data/splits` (the FULL splits), never `data/splits_dev`. The dev fixture is
downsampled row-wise by a hash of `seq`, which breaks `cluster90` groups apart, so `N_i`
measured there no longer matches the `N_i` the weights were computed from and the invariant
legitimately fails. Skipped when the full splits are absent, as on a fresh checkout.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

REPO = Path(__file__).resolve().parents[1]
FULL_SPLIT_DIR = REPO / "data" / "splits"
SPLIT_NAME_LIST = ("training", "validation", "test")

# study -> N_max encoded in its DNA weights, verified 2026-08-06 against the full splits.
# A study absent from this map carries real counts, where `dna * N_i` is meaningless.
REBALANCED_STUDY_WEIGHT: dict[str, float] = {
    "agarwal_2025": 8.0,
    "dealmeida_2022": 6.0,
    "jores_2026_at": 16.0,
    "jores_2026_sb": 4.0,
    "jores_2026_sl": 46.0,
    "jores_2026_zm": 8.0,
    "urtecho_2023_scanmut": 56.0,
    "urtecho_2023_tss": 11.0,
    "voichek_2024_op1": 16.0,
    "voichek_2024_op2": 491.0,
}

# A hand-maintained allowlist is the wrong shape for this check: the study it omits is exactly
# the study that goes unverified. urtecho_2023_tss was missing from the map above and carried
# stale weights the whole time, because "absent from the map" silently means "not checked"
# rather than "no weights". So the membership itself is derived from the data and cross-checked
# against the map below.
#
# A weight column is `N_max / N_i` over small integer cluster sizes, so it holds only a handful
# of distinct values; a real depth column holds thousands. Measured over the training splits the
# populations are 3-20 distinct values against 379-43457, so the threshold sits in a wide empty
# gap. Deliberately NOT keyed on the values being fractional: jores_2026_sb has N_max 4 and only
# cluster sizes that divide it, so every one of its weights is a whole number.
MAX_WEIGHT_COLUMN_DISTINCT_VALUES = 200

pytestmark = pytest.mark.skipif(not FULL_SPLIT_DIR.exists(),
    reason="full splits (data/splits) absent; the dev fixture is downsampled and breaks cluster90")


def collect_products_and_max(study: str) -> tuple[set[float], int]:
    """ ({dna * N_i} over every measured row and non-zero cell, global max N_i) for `study` """

    product_set: set[float] = set()
    global_max = 0

    for split in SPLIT_NAME_LIST:
        path = FULL_SPLIT_DIR / study / f"{split}.parquet"

        if not path.exists():
            continue

        table = pq.read_table(path).to_pandas()
        dna_column_list = [c for c in table.columns if c.endswith("_dna")] or ["dna"]

        # Per-ROW: a row counts as measured when ANY cell has a positive weight.
        measured = table[dna_column_list].sum(axis=1) > 0
        subset = table[measured]

        if subset.empty:
            continue

        group_size = subset.groupby("cluster90")["cluster90"].transform("size")
        global_max = max(global_max, int(group_size.max()))

        for column in dna_column_list:
            non_zero = subset[column] > 0  # skip structurally-absent cells
            product_set.update((subset.loc[non_zero, column] * group_size[non_zero]).round(4).unique().tolist())

    return product_set, global_max


def looks_like_weight_column(study: str) -> bool:
    """ Whether `study`'s DNA columns hold rebalancing weights rather than sequencing depth """

    for split in SPLIT_NAME_LIST:
        path = FULL_SPLIT_DIR / study / f"{split}.parquet"

        if not path.exists():
            continue

        table = pq.read_table(path).to_pandas()
        dna_column_list = [c for c in table.columns if c.endswith("_dna")]

        if not dna_column_list and "dna" in table.columns:
            dna_column_list = ["dna"]

        if not dna_column_list:
            return False

        value_array = table[dna_column_list[0]]
        non_zero = value_array[value_array > 0]

        if non_zero.empty:
            continue

        return bool(non_zero.nunique() <= MAX_WEIGHT_COLUMN_DISTINCT_VALUES)

    return False


def discover_rebalanced_studies() -> list[str]:
    if not FULL_SPLIT_DIR.exists():
        return []

    return sorted(study_dir.name for study_dir in FULL_SPLIT_DIR.iterdir()
        if study_dir.is_dir() and looks_like_weight_column(study_dir.name))


def test_every_rebalanced_study_is_pinned() -> None:
    """
    The map must cover every study that actually carries weights

    This is the check that would have caught urtecho_2023_tss: it was a weight-bearing study
    absent from the map, so both invariant tests below skipped it entirely while its weights
    drifted out of sync with the clustering.
    """

    discovered_study_list = discover_rebalanced_studies()

    if not discovered_study_list:
        pytest.skip("no full splits on disk")

    unpinned_study_list = sorted(set(discovered_study_list) - set(REBALANCED_STUDY_WEIGHT))

    assert not unpinned_study_list, (
        f"studies carry DNA weights but are absent from REBALANCED_STUDY_WEIGHT, so nothing "
        f"verifies them: {unpinned_study_list}"
    )


@pytest.mark.parametrize("study", sorted(REBALANCED_STUDY_WEIGHT))
def test_dna_weight_times_cluster_size_is_constant(study: str) -> None:
    if not (FULL_SPLIT_DIR / study).exists():
        pytest.skip(f"{study} has no full splits on disk")

    product_set, __ = collect_products_and_max(study)

    assert product_set, f"{study}: no measured rows with a positive DNA weight"
    assert len(product_set) == 1, (
        f"{study}: STALE WEIGHTS -- dna * N_i is not constant, got {sorted(product_set)[:5]}. "
        "The splits were regenerated with different clustering while the weights were carried over."
    )


@pytest.mark.parametrize("study", sorted(REBALANCED_STUDY_WEIGHT))
def test_dna_weight_matches_pinned_global_max(study: str) -> None:
    if not (FULL_SPLIT_DIR / study).exists():
        pytest.skip(f"{study} has no full splits on disk")

    product_set, global_max = collect_products_and_max(study)
    weight = next(iter(product_set))
    expected = REBALANCED_STUDY_WEIGHT[study]

    assert abs(weight - expected) < 1e-4, (
        f"{study}: weights imply N_max={weight}, pinned value is {expected}"
    )
    assert abs(weight - global_max) < 1e-4, (
        f"{study}: N_max MISMATCH -- weights imply {weight}, clusters across all splits say "
        f"{global_max}"
    )
