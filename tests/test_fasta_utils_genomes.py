"""End-to-end checks against real hg19 / hg38 FASTAs in ``data/raw/genomes/``.

Skipped automatically if the genome FASTAs are not present, so CI / fresh clones
still pass without the multi-GB downloads.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reporter.config import PROJECT_ROOT
from reporter.fasta_utils import GenomeReader

# UCSC-published reference lengths. If these ever change, our FASTAs are stale.
HG38_CHROM_LENGTHS = {
    "chr1": 248_956_422,
    "chr22": 50_818_468,
    "chrX": 156_040_895,
    "chrY": 57_227_415,
    "chrM": 16_569,
}
HG19_CHROM_LENGTHS = {
    "chr1": 249_250_621,
    "chr22": 51_304_566,
    "chrX": 155_270_560,
    "chrY": 59_373_566,
    "chrM": 16_571,
}

DNA_CHARS = set("ACGTNacgtn")

def _genome_path(name):
    raw = PROJECT_ROOT / "data/raw/genomes"
    return next((p for p in [raw / f"{name}.fa", raw / f"{name}.fa.gz"] if p.exists()), raw / f"{name}.fa")


GENOMES = {
    "hg38": (_genome_path("hg38"), HG38_CHROM_LENGTHS),
    "hg19": (_genome_path("hg19"), HG19_CHROM_LENGTHS),
}


def _available_genomes() -> list[str]:
    return [name for name, (path, _) in GENOMES.items() if path.exists()]


@pytest.fixture(scope="module", params=_available_genomes())
def genome(request: pytest.FixtureRequest) -> tuple[str, GenomeReader, dict[str, int]]:
    name = request.param
    path, expected_lengths = GENOMES[name]
    with GenomeReader(path) as g:
        yield name, g, expected_lengths


def test_at_least_one_genome_present() -> None:
    if not _available_genomes():
        pytest.skip(
            "No hg38/hg19 .fa or indexed .fa.gz is present in data/raw/genomes; "
            "install a reference to run real-genome tests."
        )


def test_expected_chroms_present(
    genome: tuple[str, GenomeReader, dict[str, int]],
) -> None:
    _, g, expected = genome
    for chrom in expected:
        assert chrom in g, f"missing {chrom}"


def test_chrom_lengths_match_ucsc(
    genome: tuple[str, GenomeReader, dict[str, int]],
) -> None:
    _, g, expected = genome
    for chrom, length in expected.items():
        assert len(g[chrom]) == length, f"{chrom}: got {len(g[chrom])}, expected {length}"


def test_chrM_full_sequence_is_dna(
    genome: tuple[str, GenomeReader, dict[str, int]],
) -> None:
    _, g, expected = genome
    seq = g["chrM"][:]
    assert len(seq) == expected["chrM"]
    assert set(seq) <= DNA_CHARS


def test_chr1_centromeric_padding_is_n(
    genome: tuple[str, GenomeReader, dict[str, int]],
) -> None:
    """First 1 kb of chr1 is the canonical N-padding gap in both hg19 and hg38."""
    _, g, _ = genome
    head = g["chr1"][0:1000]
    assert len(head) == 1000
    assert set(head.upper()) == {"N"}


def test_end_of_chrom_slice(
    genome: tuple[str, GenomeReader, dict[str, int]],
) -> None:
    _, g, expected = genome
    n = expected["chrM"]
    tail = g["chrM"][n - 50 : n]
    assert len(tail) == 50
    assert set(tail) <= DNA_CHARS


def test_open_slice_full_chrom_matches_length(
    genome: tuple[str, GenomeReader, dict[str, int]],
) -> None:
    _, g, expected = genome
    assert len(g["chrM"][:]) == expected["chrM"]


def test_oob_past_end_raises(
    genome: tuple[str, GenomeReader, dict[str, int]],
) -> None:
    _, g, expected = genome
    n = expected["chrM"]
    with pytest.raises(IndexError):
        g["chrM"][0 : n + 1]
    with pytest.raises(IndexError):
        g["chrM"][n]


def test_oob_negative_raises(
    genome: tuple[str, GenomeReader, dict[str, int]],
) -> None:
    _, g, _ = genome
    with pytest.raises(IndexError):
        g["chrM"][-1:10]
    with pytest.raises(IndexError):
        g["chrM"][-1]


def test_unknown_chrom_raises(
    genome: tuple[str, GenomeReader, dict[str, int]],
) -> None:
    _, g, _ = genome
    with pytest.raises(KeyError):
        g["chrNotARealChromosome"]
