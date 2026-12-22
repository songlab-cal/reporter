from __future__ import annotations

import hashlib
from pathlib import Path
from types import TracebackType

import pysam


class GenomeSequence:
    """ Handle to one contig; slice with ``[a:b]`` to fetch a string. """

    def __init__(self, handle: pysam.FastaFile, name: str, length: int) -> None:
        self._handle = handle
        self._name = name
        self._length = length

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, key: int | slice) -> str:

        if isinstance(key, int):
            if key < 0 or key >= self._length:
                raise IndexError(
                    f"index {key} out of range for {self._name!r} (length {self._length})"
                )

            return self._handle.fetch(self._name, key, key + 1)

        if isinstance(key, slice):
            if key.step is not None and key.step != 1:
                raise ValueError(f"slice step must be 1 or None; got {key.step}")

            start = 0 if key.start is None else key.start
            stop = self._length if key.stop is None else key.stop

            if start < 0 or stop > self._length or start > stop:
                raise IndexError(
                    f"slice {start}:{stop} out of range for {self._name!r} "
                    f"(length {self._length})"
                )

            return self._handle.fetch(self._name, start, stop)

        raise TypeError(f"indices must be int or slice; got {type(key).__name__}")


class GenomeReader:
    """ Dict-like reader over a FASTA, backed by ``pysam.FastaFile`` (htslib) """

    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        self._fasta_file = pysam.FastaFile(self._path)
        self._lengths: dict[str, int] = dict(
            zip(self._fasta_file.references, self._fasta_file.lengths, strict=True)
        )

    def __getitem__(self, name: str) -> GenomeSequence:
        if name not in self._lengths:
            raise KeyError(name)

        return GenomeSequence(self._fasta_file, name, self._lengths[name])

    def __contains__(self, name: object) -> bool:
        return name in self._lengths

    def __len__(self) -> int:
        return len(self._lengths)

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(self._lengths)

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(self._lengths.values())

    def close(self) -> None:
        self._fasta_file.close()

    def __enter__(self) -> GenomeReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(seq: str) -> str:
    """ Reverse complement of a DNA string (A<->T, C<->G; N and case preserved) """

    return seq.translate(_COMPLEMENT)[::-1]


def _fetch_window(contig: GenomeSequence, lower_pos: int, upper_pos: int, contig_length: int) -> str:
    """
    Return bases at positions [lower_pos, upper_pos), padding with N outside [0, contig_length).

    Output length is always upper_pos - lower_pos, regardless of how much of the
    window falls outside the contig (off left, off right, or entirely off).
    """

    width = upper_pos - lower_pos
    real_lower_pos = max(0, lower_pos)
    real_upper_pos = min(contig_length, upper_pos)

    if real_upper_pos <= real_lower_pos:
        return "N" * width

    left_pad_size = real_lower_pos - lower_pos
    right_pad_size = upper_pos - real_upper_pos
    return "N" * left_pad_size + contig[real_lower_pos:real_upper_pos] + "N" * right_pad_size


def resolve_genome_path(src: str, chrom: str, raw_dir: Path) -> tuple[Path, str | None] | None:
    """
    Resolve a row's (src, chrom) to (genome_path, contig_name), or None if unanchored.

    The reference root is `data/raw/genomes`: assemblies are `<src>.fa` or
    `<src>.fa.gz`, and single-contig accession files are `<chrom>.fa`.
    Pass the directory containing the FASTAs.
    Accession files are single-contig, so `contig_name` is None there.
    """

    if not src:
        return None

    for name, contig in ((src, chrom), (chrom, None)):
        if not name:
            continue
        for suffix in (".fa", ".fa.gz"):
            path = Path(raw_dir) / f"{name}{suffix}"
            if path.exists():
                return path, contig



def _match_contig(genome: GenomeReader, name: str) -> str | None:
    """ Match `name` to a genome contig, tolerating a `chr` prefix on either side. """

    if name in genome:
        return name

    if name.startswith("chr") and name[3:] in genome:
        return name[3:]

    prefixed = f"chr{name}"

    if prefixed in genome:
        return prefixed

    return None


# Fill character for the pad-content flank ablation. Maps to the GatedCNNTokenizer
# pad id (5); the CNN still convolves over it, so it is a distinct neutral symbol
# occupying the receptive field in place of real genomic context.
PAD_FLANK_CHAR = "-"
# Fixed so the shuffled-flank control is reproducible across runs, processes and dataloader
# workers. Python's own hash() is salted per process and would give a different control each
# time, so the displacement is derived from blake2b instead.
SHUFFLE_FLANK_SEED = 42


class FlankFetcher:
    """
    Splices reference-genome flanks around a tested central sequence.

    `left_flank`/`right_flank` are READ-FRAME (the oligo's own 5'->3' orientation),
    so an asymmetric split (window models filling their context window) lands on
    the same side regardless of strand. Resolves each row's genome from its
    `src`/`chrom` via `resolve_genome_path`, caches one `GenomeReader` per genome
    file, fetches the two flanks (N-padded where the window runs off the contig),
    and for `-` strand rows maps read-left->genomic-downstream and
    read-right->genomic-upstream (both reverse-complemented). A row with no genome
    anchor (empty `src`, unresolved file, or invalid coordinates) is returned
    unflanked.
    """

    def __init__(
        self, left_flank: int, right_flank: int, raw_dir: str | Path = "data/raw/genomes",
        *, content: str = "genome",
    ) -> None:
        assert content in ("genome", "pad", "shuffled"), f"unknown flank content {content!r}"

        self.left_flank = left_flank
        self.right_flank = right_flank
        self.content = content
        self._raw_dir = Path(raw_dir)
        self._readers: dict[str, GenomeReader] = {}

    @property
    def requires_anchoring(self) -> bool:
        """ Whether every row must resolve to a real genome locus (not pad, which reads nothing) """

        return self.content in ("genome", "shuffled")

    def _displaced_locus(self, chrom: str, start: int, end: int, contig_length: int) -> tuple[int, int]:
        """ A deterministic non-overlapping locus on the same contig, for the shuffled control """

        oligo_length = end - start
        span = self.left_flank + oligo_length + self.right_flank
        last_edge = contig_length - span

        # Nowhere else to stand: the flanked window already fills the contig. Falling back to the
        # true locus would silently un-ablate the row, so the caller drops it instead.
        if last_edge < 0:
            return -1, -1

        # Left edges are drawn from everything at least one full span clear of the true window, on
        # either side of it. Without that exclusion a short contig hands some rows a displaced
        # window overlapping the real one, which is the control quietly not being applied.
        true_edge = max(0, start - self.left_flank)
        low_room = max(0, min(true_edge - span, last_edge) + 1)
        high_start = true_edge + span
        high_room = max(0, last_edge - high_start + 1)

        if low_room + high_room <= 0:
            return -1, -1

        digest = hashlib.blake2b(
            f"{SHUFFLE_FLANK_SEED}|{chrom}|{start}|{end}".encode(), digest_size=8).digest()
        draw = int.from_bytes(digest, "big") % (low_room + high_room)
        displaced_edge = draw if draw < low_room else high_start + (draw - low_room)

        return displaced_edge + self.left_flank, displaced_edge + self.left_flank + oligo_length

    def _reader(self, path: Path) -> GenomeReader:
        key = str(path)

        if key not in self._readers:
            self._readers[key] = GenomeReader(path)
        return self._readers[key]

    def __call__(
        self,
        center_seq: str,
        *,
        src: str,
        chrom: str,
        start: int,
        end: int,
        strand: str,
    ) -> tuple[str, int]:
        """ Return (flanked_seq, central_start): the offset of `center_seq` within the result """

        left_flank = self.left_flank
        right_flank = self.right_flank

        if left_flank <= 0 and right_flank <= 0:
            return center_seq, 0

        # Pad-content ablation: fill the flank with the pad token instead of
        # reading the genome, keeping the same length so `central_start` /
        # `central_length` bookkeeping (and thus the head's central mask) is
        # unchanged. Coordinates and strand are irrelevant here.
        if self.content == "pad":
            return PAD_FLANK_CHAR * left_flank + center_seq + PAD_FLANK_CHAR * right_flank, left_flank

        if start < 0 or end < 0:
            return center_seq, 0

        resolved_path = resolve_genome_path(src, chrom, self._raw_dir)

        if resolved_path is None:
            return center_seq, 0

        path, contig_name = resolved_path
        genome = self._reader(path)
        requested = contig_name if contig_name is not None else genome.references[0]
        name = _match_contig(genome, requested)

        if name is None:
            return center_seq, 0

        contig = genome[name]
        contig_length = len(contig)

        # Shuffled-flank control: keep the tested oligo exactly as it is but take its surround
        # from a different locus on the same contig. That holds the flank's distribution fixed --
        # real genomic sequence, same contig, same lengths, no pad token -- while destroying the
        # locus-specific information, which is what separates "the model reads its flank" from
        # "the flank tells the model something about this oligo".
        #
        # Not a perfect match: a uniformly drawn locus is more repetitive than the neighbourhood of
        # an assayed oligo (on griesemer_2021, 48% soft-masked against 16%). Case itself is
        # harmless -- every tokenizer in the panel is case-insensitive and the CNN encoders
        # uppercase -- but the composition difference is real and belongs in the caveats.
        if self.content == "shuffled":
            start, end = self._displaced_locus(chrom, start, end, contig_length)

            if start < 0:
                return center_seq, 0

        # `left_flank`/`right_flank` are READ-FRAME (the oligo's own 5'->3'
        # orientation), so the asymmetry is consistent across strands. `center_seq`
        # is already in the read frame; we assemble `read_left + center + read_right`
        # and central_start is always `left_flank`.
        if strand == "-":
            # In the read frame, the 5' (left) flank is genomic *downstream* and the
            # 3' (right) flank is genomic *upstream*, both reverse-complemented.
            read_left = reverse_complement(
                _fetch_window(contig, end, end + left_flank, contig_length)
            )
            read_right = reverse_complement(
                _fetch_window(contig, start - right_flank, start, contig_length)
            )
        else:
            read_left = _fetch_window(contig, start - left_flank, start, contig_length)
            read_right = _fetch_window(contig, end, end + right_flank, contig_length)

        return read_left + center_seq + read_right, left_flank

    def can_flank(self, *, src: str, chrom: str, start: int, end: int) -> bool:
        """ Whether a row resolves to a real flank: genome file + contig + valid coords. """

        if self.content == "pad":
            return True

        if start < 0 or end < 0:
            return False

        resolved_path = resolve_genome_path(src, chrom, self._raw_dir)

        if resolved_path is None:
            return False

        path, contig_name = resolved_path
        genome = self._reader(path)
        requested = contig_name if contig_name is not None else genome.references[0]
        name = _match_contig(genome, requested)

        if name is None:
            return False

        if self.content == "shuffled":
            return self._displaced_locus(chrom, start, end, len(genome[name]))[0] >= 0

        return True
