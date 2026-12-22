"""Collation, model/loss, and genomic-flank contracts shared by the benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from reporter.data import get_study_schema
from reporter.training import SequenceActivityModel, make_collator

SIRAJ_SCHEMA = get_study_schema("human_tx_s26_snp")
SIRAJ_CELLS = SIRAJ_SCHEMA.subtasks

class _StubTokenizer:
    pad_token_idx: int = 0

    def __call__(self, seqs: list[str], *, max_length: int | None = None) -> torch.Tensor:
        cap = max_length if max_length is not None else max(len(s) for s in seqs)
        width = min(max(len(s) for s in seqs), cap)
        ids = torch.zeros(len(seqs), width, dtype=torch.long)

        for i, s in enumerate(seqs):
            t = s[:width]

            for j, ch in enumerate(t):
                ids[i, j] = ord(ch) % 16

        return ids

def _build_test_batch(seq_length: int = 12, n: int = 4) -> list[dict]:
    rng = np.random.default_rng(0)
    batch = []
    for __ in range(n):
        item: dict = {"seq": "ACGTACGTACGT"[:seq_length]}

        for c in SIRAJ_SCHEMA.input_columns:
            item[c] = float(rng.integers(1, 100))

        for c in SIRAJ_SCHEMA.output_columns:
            item[c] = float(rng.integers(0, 5000))

        item["weight"] = 1.0
        item["subset"] = f"chrX:{len(batch)}:A:T"
        batch.append(item)

    return batch

def test_collator_shapes_and_keys() -> None:
    tok = _StubTokenizer()
    collate = make_collator(tok, SIRAJ_SCHEMA, pad_to_multiple_of=4)
    out = collate(_build_test_batch(seq_length=12, n=4))
    # siraj_2026_snp is an acc study, so the collator also emits allele_ids.
    assert set(out) == {
        "input_ids",
        "attention_mask",
        "central_mask",
        "input_count",
        "output_count",
        "weights",
        "subset_ids",
        "allele_ids",
    }
    assert out["input_ids"].shape == (4, 12)
    assert out["attention_mask"].shape == (4, 12)
    assert out["central_mask"].shape == (4, 12)
    assert out["input_count"].shape == (4, len(SIRAJ_CELLS))
    assert out["output_count"].shape == (4, len(SIRAJ_CELLS))
    assert out["weights"].shape == (4,)
    assert out["subset_ids"].shape == (4,)
    assert out["allele_ids"].shape == (4,)

def test_collator_defaults_missing_subset() -> None:
    """Items without a `subset` key (studies scored on nll_per_read alone) collate to one group."""

    tok = _StubTokenizer()
    collate = make_collator(tok, SIRAJ_SCHEMA, pad_to_multiple_of=1)
    batch = _build_test_batch(seq_length=12, n=3)

    for item in batch:
        del item["subset"]

    out = collate(batch)
    assert out["subset_ids"].shape == (3,)
    assert len(set(out["subset_ids"].tolist())) == 1

def test_collator_pads_to_multiple_of() -> None:
    tok = _StubTokenizer()
    collate = make_collator(tok, SIRAJ_SCHEMA, pad_to_multiple_of=8)
    batch = []

    for seq_length in [5, 7]:
        item: dict = {"seq": "A" * seq_length}

        for c in SIRAJ_SCHEMA.input_columns:
            item[c] = 1.0

        for c in SIRAJ_SCHEMA.output_columns:
            item[c] = 1.0

        item["weight"] = 1.0
        item["subset"] = f"chrX:{len(batch)}:A:T"
        batch.append(item)

    out = collate(batch)
    assert out["input_ids"].shape == (2, 8)
    assert out["attention_mask"].shape == (2, 8)

class _StubBackbone(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(64, hidden)

        class _Cfg:
            hidden_size = hidden

        self.config = _Cfg()

    def forward(self, input_ids: torch.Tensor, attention_mask=None, **__) -> object:
        h = self.emb(input_ids)

        class _Out:
            last_hidden_state = h

        return _Out()

def test_default_extract_hidden_prefers_last_hidden_state() -> None:
    from reporter.models import default_extract_hidden

    hidden = torch.randn(2, 5, 8)

    class _M(nn.Module):
        def forward(self, input_ids, attention_mask=None, **__):
            class _Out:
                last_hidden_state = hidden

            return _Out()

    out = default_extract_hidden(
        _M(), torch.zeros(2, 5, dtype=torch.long), torch.ones(2, 5, dtype=torch.long)
    )
    assert out is hidden

def test_default_extract_hidden_falls_back_to_hidden_states() -> None:
    from reporter.models import default_extract_hidden

    last = torch.randn(2, 5, 8)

    class _M(nn.Module):
        def forward(self, input_ids, attention_mask=None, **__):
            class _Out:
                last_hidden_state = None
                hidden_states = (torch.randn(2, 5, 8), last)

            return _Out()

    out = default_extract_hidden(
        _M(), torch.zeros(2, 5, dtype=torch.long), torch.ones(2, 5, dtype=torch.long)
    )
    assert out is last

def test_default_extract_hidden_raises_without_states() -> None:
    from reporter.models import default_extract_hidden

    class _M(nn.Module):
        def forward(self, input_ids, attention_mask=None, **__):
            class _Out:
                pass

            return _Out()

    with pytest.raises(AttributeError):
        default_extract_hidden(
            _M(), torch.zeros(2, 5, dtype=torch.long), torch.ones(2, 5, dtype=torch.long)
        )

def test_task_registry_selects_by_kind() -> None:
    from reporter.training.tasks import BinnedTask, CountTask, TASK_REGISTRY, make_task

    assert TASK_REGISTRY["count"] is CountTask
    assert TASK_REGISTRY["binned"] is BinnedTask
    assert isinstance(make_task("count"), CountTask)
    assert isinstance(make_task("binned"), BinnedTask)

def _per_row_loss(
    input_count: torch.Tensor, output_count: torch.Tensor, log_rate: torch.Tensor
) -> torch.Tensor:
    """Mirror the forward's per-row aggregation for assertion-side math."""

    from reporter.losses import negative_binomial_loss

    valid = input_count > 0
    size = input_count.where(valid, torch.ones_like(input_count))
    log_mu = size.log() + log_rate
    per_cell = negative_binomial_loss(size, output_count, log_mu).where(
        valid, torch.zeros_like(input_count)
    )
    denom = valid.to(per_cell.dtype).sum(dim=-1).clamp_min(1.0)
    return per_cell.sum(dim=-1) / denom

def test_nb_sequence_model_forward_scalar_loss() -> None:
    """Eval-mode loss equals the manual `per_row.mean()` computation."""

    from reporter.models import MeanPoolHead

    torch.manual_seed(0)
    backbone = _StubBackbone(hidden=32)
    head = MeanPoolHead(hidden_dim=32, output_dim=len(SIRAJ_CELLS))
    model = SequenceActivityModel(backbone=backbone, head=head)
    model.eval()

    bsz = 4
    input_ids = torch.randint(0, 16, (bsz, 12))
    attention_mask = torch.ones(bsz, 12, dtype=torch.long)
    input_count = torch.randint(1, 100, (bsz, len(SIRAJ_CELLS))).float()
    output_count = torch.randint(0, 5000, (bsz, len(SIRAJ_CELLS))).float()

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        input_count=input_count,
        output_count=output_count,
    )
    assert {"loss", "log_rate", "per_cell_loss_sum", "per_cell_valid_sum"} <= set(out)
    loss = out["loss"]
    assert loss.dim() == 0
    assert torch.isfinite(loss).item()

    log_rate = out["log_rate"]
    assert log_rate.shape == (bsz, len(SIRAJ_CELLS))
    per_row = _per_row_loss(input_count, output_count, log_rate)
    assert torch.allclose(loss, per_row.mean())

    # Sums (numerator + denominator) shapes + finiteness.
    assert out["per_cell_loss_sum"].shape == (len(SIRAJ_CELLS),)
    assert out["per_cell_valid_sum"].shape == (len(SIRAJ_CELLS),)
    assert torch.isfinite(out["per_cell_loss_sum"]).all()
    # With all `input_count > 0`, every cell is valid -> valid_sum = bsz per cell.
    assert torch.allclose(out["per_cell_valid_sum"], torch.full((len(SIRAJ_CELLS),), float(bsz)))

    loss.backward()
    assert backbone.emb.weight.grad is not None
    assert head.output_layer.weight.grad is not None

def test_nb_sequence_model_training_uses_is_correction() -> None:
    """Train mode: `get_weighted_loss(per_row, weights)`. Eval: `per_row.mean()`.
    Identity weights collapse them to the same value."""

    from reporter.losses import get_weighted_loss
    from reporter.models import MeanPoolHead

    torch.manual_seed(1)
    backbone = _StubBackbone(hidden=32)
    head = MeanPoolHead(hidden_dim=32, output_dim=len(SIRAJ_CELLS))
    model = SequenceActivityModel(backbone=backbone, head=head)

    bsz = 8
    input_ids = torch.randint(0, 16, (bsz, 12))
    attention_mask = torch.ones(bsz, 12, dtype=torch.long)
    input_count = torch.randint(1, 100, (bsz, len(SIRAJ_CELLS))).float()
    output_count = torch.randint(0, 5000, (bsz, len(SIRAJ_CELLS))).float()

    weights = torch.tensor([0.5, 0.5, 1.0, 1.0, 1.5, 1.5, 2.0, 2.0])

    model.eval()
    eval_out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        input_count=input_count,
        output_count=output_count,
        weights=weights,
    )
    model.train()
    train_out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        input_count=input_count,
        output_count=output_count,
        weights=weights,
    )

    per_row = _per_row_loss(input_count, output_count, train_out["log_rate"])
    assert torch.allclose(train_out["loss"], get_weighted_loss(per_row, weights))
    assert torch.allclose(eval_out["loss"], per_row.mean(), atol=1e-5)

    ones = torch.ones(bsz)
    model.train()
    train_ones = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        input_count=input_count,
        output_count=output_count,
        weights=ones,
    )
    model.eval()
    eval_ones = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        input_count=input_count,
        output_count=output_count,
        weights=ones,
    )
    assert torch.allclose(train_ones["loss"], eval_ones["loss"], atol=1e-5)

def test_mean_pool_ignores_padding() -> None:
    """Padded positions (mask=0) must not affect the pooled head output."""

    from reporter.models import MeanPoolHead

    torch.manual_seed(0)
    head = MeanPoolHead(hidden_dim=8, output_dim=len(SIRAJ_CELLS))
    head.eval()

    real_length = 5
    hidden_real = torch.randn(1, real_length, 8)
    mask_real = torch.ones(1, real_length, dtype=torch.long)

    pad_hidden = torch.full((1, 4, 8), 1e3)
    hidden_padded = torch.concat([hidden_real, pad_hidden], dim=1)
    mask_padded = torch.concat([mask_real, torch.zeros(1, 4, dtype=torch.long)], dim=1)

    out_real = head(hidden_real, mask_real)
    out_padded = head(hidden_padded, mask_padded)
    assert torch.allclose(out_real, out_padded, atol=1e-5)

def test_dataset_emits_rows_in_parquet_order_with_correct_values(tmp_path: Path) -> None:
    """Read 3 hand-crafted rows out of a synthetic parquet through the
    dataset and verify each per-row item carries the exact values we wrote,
    in the same order."""

    import pyarrow as pa
    from tests.data_fixtures import write_partition

    from reporter.data import MPRADataset

    split_dir = tmp_path / "splits"

    cells = [
        ("a549_dna", "a549_rna"),
        ("hct116_dna", "hct116_rna"),
        ("hepg2_dna", "hepg2_rna"),
        ("k562_dna", "k562_rna"),
        ("sknsh_dna", "sknsh_rna"),
    ]
    base_dna = [10.0, 20.0, 30.0]

    cols: dict = {"seq": ["ACGT" * 50, "TGCA" * 50, "GGGG" * 50]}
    for j, (dna_col, rna_col) in enumerate(cells):
        cols[dna_col] = [base + j for base in base_dna]
        cols[rna_col] = [10 * (base + j) for base in base_dna]

    table = pa.table(cols)
    write_partition(table, tmp_path, "human_tx_s26_snp")

    config = {"paths": {"dataset_bundle": str(split_dir)}, "training_set": "full"}
    feature_columns = ("seq", *SIRAJ_SCHEMA.input_columns, *SIRAJ_SCHEMA.output_columns)
    ds = MPRADataset(
        "human_tx_s26_snp",
        "training",
        feature_columns=feature_columns,
        label_column=None,
        weight_column=None,
        count_columns=SIRAJ_SCHEMA.data_columns,
        drop_zero_weight=True,
        config=config,
    )

    assert len(ds) == 3

    for i, base in enumerate(base_dna):
        item = ds[i]

        for j, (dna_col, rna_col) in enumerate(cells):
            assert float(item[dna_col]) == base + j
            assert float(item[rna_col]) == 10 * (base + j)

def test_per_cell_sums_skip_missing_cells() -> None:
    """Cells where no row has data must contribute 0 to BOTH numerator
    and denominator -- so the ratio-of-sums aggregator gives the correct
    mean for cells that do have data, and emits None (-> blank CSV)
    for cells that never get measured. This is the satmut case where
    most rows only assay 1-2 cell lines."""

    from reporter.models import MeanPoolHead

    torch.manual_seed(0)
    backbone = _StubBackbone(hidden=16)
    head = MeanPoolHead(hidden_dim=16, output_dim=len(SIRAJ_CELLS))
    model = SequenceActivityModel(backbone=backbone, head=head)
    model.eval()

    bsz = 4
    input_ids = torch.randint(0, 16, (bsz, 8))
    attention_mask = torch.ones_like(input_ids)
    # Only hepg2 (index 2) + k562 (index 3) have data. a549/hct116/sknsh = 0.
    input_count = torch.zeros(bsz, len(SIRAJ_CELLS))
    output_count = torch.zeros(bsz, len(SIRAJ_CELLS))
    input_count[:, 2] = 50.0
    input_count[:, 3] = 100.0
    output_count[:, 2] = 30.0
    output_count[:, 3] = 80.0

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        input_count=input_count,
        output_count=output_count,
    )
    valid_sum = out["per_cell_valid_sum"]
    loss_sum = out["per_cell_loss_sum"]

    # a549, hct116, sknsh: valid_sum = 0 (no row has those cells).
    assert valid_sum[0].item() == 0
    assert valid_sum[1].item() == 0
    assert valid_sum[4].item() == 0
    # hepg2, k562: valid_sum = bsz.
    assert valid_sum[2].item() == bsz
    assert valid_sum[3].item() == bsz
    # And loss_sum is 0 for missing cells (no contribution to running mean).
    assert loss_sum[0].item() == 0
    assert loss_sum[1].item() == 0
    assert loss_sum[4].item() == 0
    # Non-missing cells have non-zero loss.
    assert loss_sum[2].item() > 0
    assert loss_sum[3].item() > 0

def test_reverse_complement() -> None:
    from reporter.fasta_utils import reverse_complement

    assert reverse_complement("ACGT") == "ACGT"  # palindromic
    assert reverse_complement("AAAA") == "TTTT"
    assert reverse_complement("ACCG") == "CGGT"
    assert reverse_complement("NNNNNACGT") == "ACGTNNNNN"

def _write_bgzf_genome(
    tmp_path: Path, contig_seq: str, *, src: str = "ref", chrom: str = "chr1"
) -> None:
    """Write a bgzipped + indexed single-contig genome at <tmp_path>/<src>.fa.gz"""

    import pysam

    fasta = tmp_path / f"{src}.fa"
    fasta.write_text(f">{chrom}\n{contig_seq}\n")
    bgz = tmp_path / f"{src}.fa.gz"
    pysam.tabix_compress(str(fasta), str(bgz), force=True)
    pysam.faidx(str(bgz))

def test_flank_fetcher_plus_strand(tmp_path: Path) -> None:
    """Splice reference flanks around a tested central sequence on + strand."""

    from reporter.fasta_utils import FlankFetcher

    contig_seq = "ACGT" * 25  # 100 bp
    _write_bgzf_genome(tmp_path, contig_seq)

    fetcher = FlankFetcher(5, 5, raw_dir=tmp_path)
    tested = "AAAAAAAAAA"  # 10 bases
    out, central_start = fetcher(tested, src="ref", chrom="chr1", start=40, end=50, strand="+")

    assert central_start == 5
    assert len(out) == 20  # 5 bp left + 10 bp tested + 5 bp right
    assert out[5:15] == tested
    # Flanks should equal the reference bases at [35, 40) and [50, 55).
    assert out[:5] == contig_seq[35:40]
    assert out[15:] == contig_seq[50:55]

def test_flank_fetcher_shuffled_takes_a_real_flank_from_elsewhere(tmp_path: Path) -> None:
    """Shuffled content keeps the oligo and its lengths but moves the flank off-locus."""

    from reporter.fasta_utils import FlankFetcher

    contig_seq = "".join("ACGT"[(i * 7 + i // 4) % 4] for i in range(4000))
    _write_bgzf_genome(tmp_path, contig_seq)
    tested = "AAAAAAAAAA"
    locus = dict(src="ref", chrom="chr1", start=40, end=50, strand="+")

    genome_out, genome_start = FlankFetcher(5, 5, raw_dir=tmp_path)(tested, **locus)
    shuffled_out, shuffled_start = FlankFetcher(5, 5, raw_dir=tmp_path, content="shuffled")(
        tested, **locus
    )

    assert (shuffled_start, len(shuffled_out)) == (genome_start, len(genome_out))
    assert shuffled_out[5:15] == tested
    assert shuffled_out != genome_out
    # The point of the control: still real genomic sequence, no pad token anywhere.
    assert set(shuffled_out[:5] + shuffled_out[15:]) <= set("ACGT")
    assert shuffled_out[:5] in contig_seq and shuffled_out[15:] in contig_seq

def test_flank_fetcher_shuffled_is_deterministic_and_locus_dependent(tmp_path: Path) -> None:
    """The same row shuffles the same way every time; a different row does not."""

    from reporter.fasta_utils import FlankFetcher

    contig_seq = "".join("ACGT"[(i * 7 + i // 4) % 4] for i in range(4000))
    _write_bgzf_genome(tmp_path, contig_seq)
    tested = "AAAAAAAAAA"

    def fetch(start: int) -> str:
        fetcher = FlankFetcher(5, 5, raw_dir=tmp_path, content="shuffled")
        return fetcher(tested, src="ref", chrom="chr1", start=start, end=start + 10, strand="+")[0]

    assert fetch(40) == fetch(40)
    assert fetch(40) != fetch(400)

def test_flank_fetcher_shuffled_never_overlaps_the_true_window(tmp_path: Path) -> None:
    """On a contig with little room the displaced window must still clear the real one."""

    from reporter.fasta_utils import FlankFetcher

    contig_length = 400
    _write_bgzf_genome(tmp_path, "ACGT" * (contig_length // 4))
    fetcher = FlankFetcher(20, 20, raw_dir=tmp_path, content="shuffled")
    span = 20 + 10 + 20

    for start in range(20, contig_length - 30, 7):
        displaced_start, __ = fetcher._displaced_locus("chr1", start, start + 10, contig_length)

        if displaced_start < 0:
            continue

        true_edge = max(0, start - 20)
        displaced_edge = displaced_start - 20
        assert displaced_edge + span <= true_edge or displaced_edge >= true_edge + span, (
            f"displaced window at {displaced_edge} overlaps the true window at {true_edge}"
        )

def test_flank_fetcher_shuffled_rejects_a_contig_with_no_room(tmp_path: Path) -> None:
    """A contig that the flanked window already fills cannot be displaced into."""

    from reporter.fasta_utils import FlankFetcher

    _write_bgzf_genome(tmp_path, "ACGT" * 5)  # 20 bp, exactly the flanked span
    fetcher = FlankFetcher(5, 5, raw_dir=tmp_path, content="shuffled")

    assert fetcher.can_flank(src="ref", chrom="chr1", start=5, end=15) is False

def test_flank_fetcher_shuffled_requires_anchoring(tmp_path: Path) -> None:
    """Shuffled reads the genome, so it is anchored like genome content and unlike pad."""

    from reporter.fasta_utils import FlankFetcher

    assert FlankFetcher(5, 5, raw_dir=tmp_path, content="shuffled").requires_anchoring is True
    assert FlankFetcher(5, 5, raw_dir=tmp_path, content="pad").requires_anchoring is False

def test_flank_fetcher_asymmetric(tmp_path: Path) -> None:
    """Asymmetric flanks (left != right) splice exactly; central_start = left flank."""

    from reporter.fasta_utils import FlankFetcher

    contig_seq = "ACGT" * 25  # 100 bp
    _write_bgzf_genome(tmp_path, contig_seq)

    fetcher = FlankFetcher(6, 4, raw_dir=tmp_path)
    tested = "AAAAAAAAAA"  # 10 bases
    out, central_start = fetcher(tested, src="ref", chrom="chr1", start=40, end=50, strand="+")

    assert central_start == 6
    assert len(out) == 20  # 6 bp left + 10 bp tested + 4 bp right
    assert out[6:16] == tested
    assert out[:6] == contig_seq[34:40]
    assert out[16:] == contig_seq[50:54]

def test_flank_fetcher_minus_strand(tmp_path: Path) -> None:
    """For minus strand, flanks are RC'd and swapped so the row's `seq` is
    flanked in its own (minus-strand) orientation."""

    from reporter.fasta_utils import FlankFetcher, reverse_complement

    contig_seq = "ACGT" * 25  # 100 bp
    _write_bgzf_genome(tmp_path, contig_seq)

    fetcher = FlankFetcher(5, 5, raw_dir=tmp_path)
    tested = "CCCCCCCCCC"  # already in - strand frame
    out, central_start = fetcher(tested, src="ref", chrom="chr1", start=40, end=50, strand="-")

    assert central_start == 5
    assert out[5:15] == tested  # central is unchanged
    # Left of central in - strand frame = RC of + strand right flank [50, 55).
    assert out[:5] == reverse_complement(contig_seq[50:55])
    # Right of central in - strand frame = RC of + strand left flank [35, 40).
    assert out[15:] == reverse_complement(contig_seq[35:40])

def test_flank_fetcher_asymmetric_minus_strand_is_read_frame(tmp_path: Path) -> None:
    """Read-frame (left, right) is consistent across strands: right stays the
    right flank (length right_flank) even on the minus strand."""

    from reporter.fasta_utils import FlankFetcher, reverse_complement

    contig_seq = "ACGT" * 25  # 100 bp
    _write_bgzf_genome(tmp_path, contig_seq)

    fetcher = FlankFetcher(4, 6, raw_dir=tmp_path)  # read-frame: left=4, right=6
    tested = "CCCCCCCCCC"  # 10 bases, already in - frame
    out, central_start = fetcher(tested, src="ref", chrom="chr1", start=40, end=50, strand="-")

    assert central_start == 4
    assert len(out) == 20  # 4 (left) + 10 + 6 (right)
    assert out[4:14] == tested
    # read-left (5', 4 bp) = RC of genomic downstream [50, 54)
    assert out[:4] == reverse_complement(contig_seq[50:54])
    # read-right (3', 6 bp) = RC of genomic upstream [34, 40)
    assert out[14:] == reverse_complement(contig_seq[34:40])

def test_flank_fetcher_matches_chr_prefixed_contig(tmp_path: Path) -> None:
    """A bare chrom (`2L`) resolves to a `chr`-prefixed genome contig (`chr2L`)."""

    from reporter.fasta_utils import FlankFetcher

    contig_seq = "ACGT" * 25  # 100 bp
    _write_bgzf_genome(tmp_path, contig_seq, chrom="chr2L")

    fetcher = FlankFetcher(5, 5, raw_dir=tmp_path)
    out, central_start = fetcher("AAAAAAAAAA", src="ref", chrom="2L", start=40, end=50, strand="+")

    assert central_start == 5
    assert len(out) == 20
    assert out[:5] == contig_seq[35:40]  # real flank -> normalization matched the contig
    assert fetcher.can_flank(src="ref", chrom="2L", start=40, end=50) is True
    assert fetcher.can_flank(src="ref", chrom="nonexistent", start=40, end=50) is False

def test_flank_fetcher_pads_chromosome_edges(tmp_path: Path) -> None:
    """Out-of-range coords get N-padded rather than raising."""

    from reporter.fasta_utils import FlankFetcher

    contig_seq = "ACGT" * 5  # 20 bp
    _write_bgzf_genome(tmp_path, contig_seq)

    fetcher = FlankFetcher(10, 10, raw_dir=tmp_path)
    # Window at the very start -- left flank should be all Ns.
    out, central_start = fetcher("X" * 4, src="ref", chrom="chr1", start=0, end=4, strand="+")

    assert central_start == 10
    assert len(out) == 24
    assert out[:10] == "N" * 10
    assert out[10:14] == "X" * 4
    assert out[14:] == contig_seq[4:14]

def test_oracle_synthetic_training_drives_loss_down() -> None:
    """Toy SGD on a noiseless RNA = (DNA+1)*exp(rate) target -> loss -> 0."""

    from reporter.models import MeanPoolHead

    torch.manual_seed(0)
    num_seq_types = 3
    num_cells = len(SIRAJ_CELLS)

    rates = torch.tensor(
        [
            [1.0, 0.5, -0.2, 0.0, 0.3],
            [-0.5, 0.2, 0.8, -0.3, 0.1],
            [0.0, 0.0, 0.4, 0.6, -0.1],
        ]
    )
    backbone = _StubBackbone(hidden=16)
    head = MeanPoolHead(hidden_dim=16, output_dim=num_cells)
    model = SequenceActivityModel(backbone=backbone, head=head)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-2)

    def sample_batch(batch_size: int) -> dict[str, torch.Tensor]:
        types = torch.randint(0, num_seq_types, (batch_size,))
        input_ids = types.unsqueeze(-1).repeat(1, 8)
        attention_mask = torch.ones_like(input_ids)
        input_count = torch.full((batch_size, num_cells), 50.0)
        log_rate = rates[types]
        output_count = (input_count + 1.0) * log_rate.exp()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "input_count": input_count,
            "output_count": output_count,
            "weights": torch.ones(batch_size),
        }

    initial_loss = None
    final_loss = None

    for step in range(300):
        batch = sample_batch(batch_size=16)
        optimizer.zero_grad()
        out = model(**batch)
        loss = out["loss"]
        loss.backward()
        optimizer.step()

        if step == 0:
            initial_loss = loss.item()

        final_loss = loss.item()

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss / 10, (
        f"loss did not decrease enough: {initial_loss:.4f} -> {final_loss:.4f}"
    )
    assert final_loss < 0.5, f"final loss {final_loss:.4f} too high for noiseless oracle"

def test_nb_sequence_model_works_around_cadd_adapter() -> None:
    """End-to-end forward+backward of SequenceActivityModel wrapped around a gated-CNN-shaped CNN."""

    from copy import deepcopy

    from reporter.models import (
        GatedCNNTokenizer,
        LoRAConfig,
        MeanPoolHead,
        GatedCNNBackboneAdapter,
        apply_lora,
    )
    from reporter.training import SequenceActivityModel

    sys.path.insert(0, str(Path(__file__).parent))
    from test_models import _make_dummy_gated_cnn  # type: ignore[import-not-found]

    cnn = _make_dummy_gated_cnn(model_dim=8, num_stacks=1, num_blocks_per_stack=1)
    adapter = GatedCNNBackboneAdapter(cnn, model_dim=8)
    lora_adapter = apply_lora(
        deepcopy(adapter),
        LoRAConfig(adapter_size=4, target_modules=r".*\.layers\.[02]$"),
    )
    head = MeanPoolHead(hidden_dim=8, output_dim=2)
    model = SequenceActivityModel(backbone=lora_adapter, head=head)

    tokenizer = GatedCNNTokenizer()
    input_ids = tokenizer(["ACGTACGTAC"] * 4, max_length=32)
    attention_mask = (input_ids != tokenizer.pad_token_idx).long()

    input_count = torch.tensor([[10.0, 12.0], [9.0, 11.0], [11.0, 13.0], [10.0, 12.0]])
    output_count = torch.tensor([[3.0, 5.0], [2.0, 4.0], [4.0, 6.0], [3.0, 5.0]])
    weights = torch.ones(4, dtype=torch.float32)

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        input_count=input_count,
        output_count=output_count,
        weights=weights,
    )
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    for n, p in model.named_parameters():
        if "lora_" in n or n.startswith("head."):
            assert p.requires_grad, n
            assert p.grad is not None and torch.isfinite(p.grad).all(), n
        else:
            assert not p.requires_grad, n

def test_collator_central_mask_no_flank_equals_attention_mask() -> None:
    """Without a flanked central span, central_mask matches attention_mask."""

    tok = _StubTokenizer()
    collate = make_collator(tok, SIRAJ_SCHEMA, pad_to_multiple_of=1)
    out = collate(_build_test_batch(seq_length=12, n=3))
    torch.testing.assert_close(out["central_mask"], out["attention_mask"])

def _flanked_item(seq: str, central_start: int, central_length: int) -> dict:
    """A dataset-style item carrying a pre-flanked seq and its central span."""

    item: dict = {
        "seq": seq,
        "subset": "chrX:0:A:T",
        "weight": 1.0,
        "central_start": central_start,
        "central_length": central_length,
    }

    for c in (*SIRAJ_SCHEMA.input_columns, *SIRAJ_SCHEMA.output_columns):
        item[c] = 1.0

    return item

def test_collator_central_mask_with_flank_marks_only_oligo_positions() -> None:
    """A flanked item (central_start / central_length set) masks to the oligo only."""

    tok = _StubTokenizer()
    collate = make_collator(tok, SIRAJ_SCHEMA, pad_to_multiple_of=1, max_length=512)

    # The dataset emits seq = 10 bp flank + 20 bp oligo + 10 bp flank.
    item = _flanked_item("N" * 10 + "A" * 20 + "N" * 10, central_start=10, central_length=20)

    out = collate([item])
    central = out["central_mask"][0].tolist()
    assert central[:10] == [0] * 10
    assert central[10:30] == [1] * 20
    assert central[30:40] == [0] * 10
    assert out["attention_mask"][0].tolist() == [1] * 40

def test_collator_central_mask_output_coords_when_oligo_fills_crop() -> None:
    """crop_offset == flank: cropped output equals the oligo, mask is all ones."""

    tok = _StubTokenizer()
    collate = make_collator(tok, SIRAJ_SCHEMA, pad_to_multiple_of=1, max_length=512, crop_offset=10)
    item = _flanked_item("N" * 10 + "A" * 20 + "N" * 10, central_start=10, central_length=20)

    out = collate([item])
    central = out["central_mask"][0].tolist()
    assert len(central) == 20  # output_len = input(40) - 2*crop(10)
    assert central == [1] * 20  # oligo occupies the whole cropped output
    assert out["attention_mask"].shape[1] == 40  # attention_mask stays input-length

def test_collator_central_mask_output_coords_oligo_interior() -> None:
    """crop_offset < flank: oligo sits in the interior of the cropped output."""

    tok = _StubTokenizer()
    collate = make_collator(tok, SIRAJ_SCHEMA, pad_to_multiple_of=1, max_length=512, crop_offset=5)
    item = _flanked_item("N" * 10 + "A" * 20 + "N" * 10, central_start=10, central_length=20)

    out = collate([item])
    central = out["central_mask"][0].tolist()
    assert len(central) == 30  # 40 - 2*5
    assert central[:5] == [0] * 5
    assert central[5:25] == [1] * 20  # oligo shifted by -crop_offset
    assert central[25:] == [0] * 5

def test_collator_central_mask_length_from_tokens_to_nucleotides() -> None:
    """`tokens_to_nucleotides` sets the mask length; the central range lands at its
    nucleotide position (identity).

    A k-mer backbone that upsamples 2x reports 2x the nucleotide length, so the
    mask is twice as long -- but the central range [10, 30) still lands at its
    own nucleotide positions (the head pools at nucleotide resolution).
    """

    tok = _StubTokenizer()
    collate = make_collator(
        tok,
        SIRAJ_SCHEMA,
        pad_to_multiple_of=1,
        max_length=512,
        tokens_to_nucleotides=lambda token_length: 2 * token_length,
    )

    item = _flanked_item("A" * 40, central_start=10, central_length=20)

    out = collate([item])
    central = out["central_mask"][0].tolist()
    assert len(central) == 80  # 40 tokens -> 80 nucleotide positions
    assert central[:10] == [0] * 10
    assert central[10:30] == [1] * 20  # central range at its nucleotide position
    assert central[30:] == [0] * 50

def test_collator_identity_tokens_to_nucleotides_default_matches_no_arg() -> None:
    """Default (no `tokens_to_nucleotides`) behaves exactly like the explicit identity"""

    tok = _StubTokenizer()
    batch = _build_test_batch(seq_length=12, n=3)

    collate_default = make_collator(tok, SIRAJ_SCHEMA, pad_to_multiple_of=1)
    collate_identity = make_collator(
        tok,
        SIRAJ_SCHEMA,
        pad_to_multiple_of=1,
        tokens_to_nucleotides=lambda token_length: token_length,
    )
    torch.testing.assert_close(
        collate_default(batch)["central_mask"],
        collate_identity(batch)["central_mask"],
    )

def test_nb_sequence_model_uses_central_mask_for_pool() -> None:
    """SequenceActivityModel pools over central_mask when provided."""

    from copy import deepcopy

    from reporter.models import LoRAConfig, MeanPoolHead, GatedCNNBackboneAdapter, apply_lora
    from reporter.training import SequenceActivityModel

    sys.path.insert(0, str(Path(__file__).parent))
    from test_models import _make_dummy_gated_cnn  # type: ignore[import-not-found]

    cnn = _make_dummy_gated_cnn(model_dim=8, num_stacks=1, num_blocks_per_stack=1)
    adapter = GatedCNNBackboneAdapter(cnn, model_dim=8)
    lora_adapter = apply_lora(
        deepcopy(adapter),
        LoRAConfig(adapter_size=4, target_modules=r".*\.layers\.[02]$"),
    )
    head = MeanPoolHead(hidden_dim=8, output_dim=1)
    model = SequenceActivityModel(backbone=lora_adapter, head=head)
    model.eval()  # disable dropout for deterministic comparison

    input_ids = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3]], dtype=torch.long)
    attn = torch.ones(1, 10, dtype=torch.long)
    central_full = torch.ones(1, 10, dtype=torch.long)
    central_partial = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)

    input_count = torch.ones(1, 1)
    output_count = torch.ones(1, 1)
    weights = torch.ones(1)

    with torch.no_grad():
        out_full = model(
            input_ids=input_ids,
            attention_mask=attn,
            central_mask=central_full,
            input_count=input_count,
            output_count=output_count,
            weights=weights,
        )
        out_partial = model(
            input_ids=input_ids,
            attention_mask=attn,
            central_mask=central_partial,
            input_count=input_count,
            output_count=output_count,
            weights=weights,
        )

    assert not torch.allclose(out_full["log_rate"], out_partial["log_rate"])
