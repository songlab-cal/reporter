from __future__ import annotations

from pathlib import Path

import pytest

from reporter.fasta_utils import GenomeReader, GenomeSequence

CHR1_SEQ = "ACGTACGTAC"
CHR2_SEQ = "TTTTAAAA"


@pytest.fixture
def fasta_path(tmp_path: Path) -> Path:
    p = tmp_path / "tiny.fa"
    p.write_text(f">chr1\n{CHR1_SEQ}\n>chr2\n{CHR2_SEQ}\n")
    return p


@pytest.fixture
def reader(fasta_path: Path) -> GenomeReader:
    with GenomeReader(fasta_path) as g:
        yield g


def test_top_level_dict_protocol(reader: GenomeReader) -> None:
    assert len(reader) == 2
    assert "chr1" in reader
    assert "chr2" in reader
    assert "chrX" not in reader
    assert reader.references == ("chr1", "chr2")
    assert reader.lengths == (len(CHR1_SEQ), len(CHR2_SEQ))


def test_getitem_returns_genome_sequence(reader: GenomeReader) -> None:
    seq = reader["chr1"]
    assert isinstance(seq, GenomeSequence)
    assert len(seq) == len(CHR1_SEQ)


def test_basic_slice(reader: GenomeReader) -> None:
    assert reader["chr1"][0:4] == "ACGT"
    assert reader["chr1"][6:10] == "GTAC"
    assert reader["chr2"][0:4] == "TTTT"


def test_single_int_index(reader: GenomeReader) -> None:
    assert reader["chr1"][3] == "T"
    assert reader["chr1"][0] == "A"
    assert reader["chr1"][9] == "C"


def test_open_slices_resolve_to_chrom_bounds(reader: GenomeReader) -> None:
    assert reader["chr1"][:] == CHR1_SEQ
    assert reader["chr1"][5:] == CHR1_SEQ[5:]
    assert reader["chr1"][:5] == CHR1_SEQ[:5]


def test_empty_slice_is_allowed(reader: GenomeReader) -> None:
    assert reader["chr1"][5:5] == ""
    assert reader["chr1"][0:0] == ""


def test_oob_negative_start_raises(reader: GenomeReader) -> None:
    with pytest.raises(IndexError):
        reader["chr1"][-1:5]


def test_oob_stop_past_end_raises(reader: GenomeReader) -> None:
    with pytest.raises(IndexError):
        reader["chr1"][0:11]


def test_oob_start_greater_than_stop_raises(reader: GenomeReader) -> None:
    with pytest.raises(IndexError):
        reader["chr1"][5:3]


def test_int_index_at_length_raises(reader: GenomeReader) -> None:
    with pytest.raises(IndexError):
        reader["chr1"][10]


def test_negative_int_index_raises(reader: GenomeReader) -> None:
    with pytest.raises(IndexError):
        reader["chr1"][-1]


def test_unknown_chrom_raises_keyerror(reader: GenomeReader) -> None:
    with pytest.raises(KeyError):
        reader["chrX"]


def test_step_not_one_raises(reader: GenomeReader) -> None:
    with pytest.raises(ValueError):
        reader["chr1"][::2]
    with pytest.raises(ValueError):
        reader["chr1"][0:10:2]


def test_step_one_or_none_is_allowed(reader: GenomeReader) -> None:
    assert reader["chr1"][0:4:1] == "ACGT"
    assert reader["chr1"][0:4:None] == "ACGT"


def test_non_int_non_slice_raises_typeerror(reader: GenomeReader) -> None:
    with pytest.raises(TypeError):
        reader["chr1"]["bad"]  # type: ignore[index]


def test_context_manager_closes(fasta_path: Path) -> None:
    with GenomeReader(fasta_path) as g:
        assert g["chr1"][0:4] == "ACGT"
    # Calling close() again after __exit__ should be a no-op / safe.
    g.close()


def test_flank_fetcher_pad_content_pads_without_genome() -> None:
    from reporter.fasta_utils import FlankFetcher

    fetcher = FlankFetcher(left_flank=5, right_flank=3, content="pad")
    flanked, central_start = fetcher(
        "ACGT", src="", chrom="", start=-1, end=-1, strand="+"
    )

    assert flanked == "-----ACGT---"
    assert central_start == 5


def test_flank_fetcher_pad_content_ignores_strand() -> None:
    from reporter.fasta_utils import FlankFetcher

    fetcher = FlankFetcher(left_flank=2, right_flank=2, content="pad")
    flanked, central_start = fetcher(
        "ACGT", src="hg38", chrom="chr1", start=100, end=104, strand="-"
    )

    assert flanked == "--ACGT--"
    assert central_start == 2


def test_flank_fetcher_pad_content_can_flank_is_true() -> None:
    from reporter.fasta_utils import FlankFetcher

    fetcher = FlankFetcher(left_flank=4, right_flank=4, content="pad")

    assert fetcher.can_flank(src="", chrom="", start=-1, end=-1) is True


def test_flank_fetcher_zero_flank_returns_center_unchanged() -> None:
    from reporter.fasta_utils import FlankFetcher

    fetcher = FlankFetcher(left_flank=0, right_flank=0, content="pad")
    flanked, central_start = fetcher(
        "ACGT", src="", chrom="", start=-1, end=-1, strand="+"
    )

    assert flanked == "ACGT"
    assert central_start == 0
