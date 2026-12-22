"""The public downloader uses canonical assay names and never publishes corrupt bytes."""

import hashlib
import io
from pathlib import Path

import pytest
import yaml

from reporter.download import assays as download
from reporter.download import genomes as reference_download


@pytest.fixture
def catalog(tmp_path):
    payload = b"fixture assay bytes"
    study = {"file": "human_tx_a25.parquet", "sha256": hashlib.sha256(payload).hexdigest(),
             "size_bytes": len(payload)}
    files = {
        "dataset.yaml": {"tasks": ["human_tx_a25"]},
        "tasks/human_tx_a25.yaml": {"study_id": "agarwal_2025"},
        "sources.yaml": {"studies": {"agarwal_2025": study},
            "zenodo": {"record_id": "1", "base_url": "https://zenodo.org",
            "is_draft": True, "files": {study["file"]: {"study": "agarwal_2025",
            "md5": hashlib.md5(payload).hexdigest(), "size_bytes": len(payload)}}}},
    }
    configs = tmp_path / "configs"
    for name, value in files.items():
        target = configs / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(yaml.safe_dump(value))
    return configs, payload


def test_downloads_task_filename_directly_to_raw(catalog, tmp_path, monkeypatch):
    configs, payload = catalog
    (tmp_path / "config.yaml").write_text("paths: {raw_dir: do-not-use}\n")
    calls = []

    def record_files(source, **kwargs):
        calls.append(kwargs)
        return {"human_tx_a25.parquet": "https://zenodo.org/file", "extra.parquet": "unused"}

    monkeypatch.setattr(download, "record_files", record_files)
    monkeypatch.setattr(download.OPENER, "open", lambda *a, **kw: io.BytesIO(payload))
    args = ["--configs", str(configs), "--data-root", str(tmp_path / "data")]
    assert download.main(args) == 0
    assert (tmp_path / "data/raw/human_tx_a25.parquet").read_bytes() == payload
    assert not (tmp_path / "data/mpra").exists()
    assert not (tmp_path / "data/raw/mpra").exists()
    assert not (tmp_path / "data/raw/agarwal_2025.parquet").exists()
    assert calls == [{"draft": False, "token": None}]
    monkeypatch.setattr(download, "record_files", lambda *a, **kw: pytest.fail("cache should be offline"))
    assert download.main(args) == 0
    assert download.main([*args, "--check"]) == 0


def test_bad_download_preserves_existing_file_and_removes_temporary(catalog, tmp_path, monkeypatch):
    configs, payload = catalog
    _, assays = download.assay_catalog(configs, "main")
    target = tmp_path / "assay.parquet"
    target.write_bytes(payload)
    monkeypatch.setattr(download.OPENER, "open", lambda *a, **kw: io.BytesIO(b"x" * len(payload)))
    with pytest.raises(ValueError, match="checksum"):
        download.download_file(assays[0], "https://zenodo.org/file", target)
    assert target.read_bytes() == payload
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))


def test_missing_record_file_fails_before_downloading(catalog, tmp_path, monkeypatch):
    configs, _ = catalog
    monkeypatch.setattr(download, "record_files", lambda *a, **kw: {})
    monkeypatch.setattr(download, "download_file", lambda *a, **kw: pytest.fail("must fail first"))
    with pytest.raises(ValueError, match="missing required"):
        download.main(["--configs", str(configs), "--data-root", str(tmp_path / "data")])


def test_check_and_list_are_offline_and_unknown_task_is_rejected(catalog, tmp_path, monkeypatch):
    configs, _ = catalog
    monkeypatch.setattr(download, "record_files", lambda *a, **kw: pytest.fail("must stay offline"))
    args = ["--configs", str(configs), "--data-root", str(tmp_path / "data")]
    assert download.main([*args, "--list"]) == 0
    assert download.main([*args, "--check"]) == 1
    with pytest.raises(ValueError, match="Tasks not in dataset"):
        download.main([*args, "--task", "missing"])


def test_draft_requires_explicit_credentials_and_auth_is_not_forwarded(catalog, tmp_path, monkeypatch):
    configs, payload = catalog
    source, assays = download.assay_catalog(configs, "main")
    with pytest.raises(ValueError, match="ZENODO_TOKEN"):
        download.record_files(source, draft=True)
    requests = []

    def open_url(request, **kwargs):
        requests.append(request)
        return io.BytesIO(payload)

    monkeypatch.setattr(download.OPENER, "open", open_url)
    download.download_file(assays[0], "https://storage.example/file", tmp_path / "file.parquet",
                           token="fixture-secret", auth_host="zenodo.org")
    assert requests[0].get_header("Authorization") is None


def test_reference_directory_reads_assemblies_and_single_contig_accessions(tmp_path):
    from reporter.fasta_utils import resolve_genome_path

    (tmp_path / "TAIR10.fa").touch()
    (tmp_path / "hg38.fa.gz").touch()
    (tmp_path / "NC_000908.fa").touch()
    assert resolve_genome_path("TAIR10", "Chr1", tmp_path) == (tmp_path / "TAIR10.fa", "Chr1")
    assert resolve_genome_path("hg38", "chr1", tmp_path) == (tmp_path / "hg38.fa.gz", "chr1")
    assert resolve_genome_path("bacterium", "NC_000908", tmp_path) == (tmp_path / "NC_000908.fa", None)
    assert resolve_genome_path("", "", tmp_path) is None


def test_refseq_download_preserves_accession_and_verifies_sequence(tmp_path, monkeypatch):
    module = reference_download
    sequence = "ACGTACGTTT"
    reference = {
        "url": "https://www.ebi.ac.uk/ena/browser/api/fasta/NC_000908.2?download=true",
        "destination": "johns/NC_000908.fa",
        "contigs": {"saved_name": {"length": len(sequence), "sha256": hashlib.sha256(sequence.encode()).hexdigest()}},
    }
    requests = []

    def response(request, **kwargs):
        requests.append(request.full_url)
        return io.BytesIO(f">NC_000908.2 provider header\n{sequence.lower()}\n".encode())

    monkeypatch.setattr(module, "urlopen", response)
    module.download("fixture", reference, tmp_path)
    assert "id=NC_000908.2" in requests[0]
    assert requests[0].startswith("https://eutils.ncbi.nlm.nih.gov/")
    path = module.verify_reference("fixture", reference, tmp_path)
    assert path == tmp_path / "NC_000908.fa"
    assert not (tmp_path / "johns").exists()
    assert path.read_text().startswith(">saved_name\n")
    monkeypatch.setattr(module, "urlopen", lambda *a, **kw: pytest.fail("verified cache must be offline"))
    assert module.download("fixture", reference, tmp_path)["cached"]
    monkeypatch.setattr(module, "urlopen", lambda *a, **kw: io.BytesIO(b">wrong\nAAAA\n"))
    with pytest.raises(ValueError, match="does not match"):
        module.download("fixture", reference, tmp_path / "bad")
    assert not module.reference_path(reference, tmp_path / "bad").exists()
