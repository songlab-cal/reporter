"""Fetch pinned assay tables into <data-root>/raw

The public record is used by default. --draft enables author-only access through
ZENODO_TOKEN. --list and --check work without network access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from reporter.experiments.configuration import read_dataset, read_yaml

CHUNK_SIZE = 8 * 1024 * 1024
MAX_RETRIES = 3


class StripAuthOnCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and urlsplit(req.full_url).netloc != urlsplit(newurl).netloc:
            redirected.remove_header("Authorization")
        return redirected


OPENER = urllib.request.build_opener(StripAuthOnCrossHostRedirect())


@dataclass(frozen=True)
class Assay:
    task: str
    filename: str
    sha256: str
    size_bytes: int
    md5: str | None


def assay_catalog(configs, dataset, tasks=None):
    """Use the same task -> study -> file mapping as reporter prepare."""
    configs = Path(configs)
    catalog = read_yaml(configs / "sources.yaml")
    sources = catalog["zenodo"]
    selected = read_dataset(configs, dataset)["tasks"]
    if tasks:
        unknown = set(tasks) - set(selected)
        if unknown:
            raise ValueError(f"Tasks not in dataset {dataset}: {sorted(unknown)}")
        selected = [task for task in selected if task in tasks]
    assays = []
    for task in selected:
        study_id = read_yaml(configs / "tasks" / f"{task}.yaml")["study_id"]
        study = catalog["studies"][study_id]
        filename = study["file"]
        if Path(filename).name != filename or not filename.endswith(".parquet"):
            raise ValueError(f"Invalid assay filename: {filename}")
        pinned = sources.get("files", {}).get(filename)
        if pinned is None or pinned.get("study") != study_id:
            raise ValueError(f"Source manifest does not match {task}/{study_id}/{filename}")
        sha256 = study.get("sha256", "")
        if len(sha256) != 64 or any(char not in "0123456789abcdef" for char in sha256):
            raise ValueError(f"{task}: require a pinned SHA-256")
        size = study["size_bytes"]
        if type(size) is not int or size < 1 or pinned.get("size_bytes") != size:
            raise ValueError(f"{task}: inconsistent source size")
        assays.append(Assay(task, filename, sha256, size, pinned.get("md5")))
    if not assays:
        raise ValueError("No assay tasks selected")
    return sources, assays


def verify_file(path, assay):
    if not path.is_file() or path.stat().st_size != assay.size_bytes:
        return False
    sha256, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK_SIZE), b""):
            sha256.update(block)
            md5.update(block)
    return sha256.hexdigest() == assay.sha256 and (
        assay.md5 is None or md5.hexdigest() == assay.md5
    )


def record_files(source, *, draft=False, token=None):
    base = source["base_url"].rstrip("/")
    record = str(source["record_id"])
    if draft and not token:
        raise ValueError("--draft requires ZENODO_TOKEN; public downloads do not require a token")
    endpoint = "deposit/depositions" if draft else "records"
    request = urllib.request.Request(f"{base}/api/{endpoint}/{record}")
    if draft:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with OPENER.open(request, timeout=60) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Zenodo record {record}: HTTP {exc.code}. Verify the pinned record is published; "
            "a deposit that is still a draft needs --draft with ZENODO_TOKEN."
        ) from exc
    files = {}
    for entry in payload.get("files", []):
        name = entry.get("key") or entry.get("filename")
        links = entry.get("links", {})
        url = links.get("content") or links.get("download") or links.get("self")
        if name and url:
            if name in files:
                raise ValueError(f"Duplicate record file: {name}")
            files[name] = url
    return files


def download_file(assay, url, destination, *, token=None, auth_host=None):
    """Publish only verified bytes; failed downloads never replace an existing file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url)
    if token and urlsplit(url).netloc == auth_host:
        request.add_header("Authorization", f"Bearer {token}")
    for attempt in range(MAX_RETRIES):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent, delete=False
            ) as output:
                temporary = Path(output.name)
                with OPENER.open(request, timeout=60) as response:
                    for block in iter(lambda: response.read(CHUNK_SIZE), b""):
                        output.write(block)
            if not verify_file(temporary, assay):
                raise ValueError(f"{assay.task}: downloaded size or checksum differs from the pinned assay")
            temporary.replace(destination)
            print(f"[ok] {assay.task}: {destination} (SHA-256 verified)")
            return
        except (urllib.error.URLError, TimeoutError) as exc:
            if (
                isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500
            ) or attempt == MAX_RETRIES - 1:
                raise
            print(f"[retry] {assay.task}: {type(exc).__name__}", file=sys.stderr)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--dataset", default="main")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--task", action="append", help="Task ID; repeat to select multiple tasks")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--list", action="store_true", help="List pinned assay files without network access")
    modes.add_argument("--check", action="store_true", help="Verify local assay files without downloading")
    parser.add_argument("--draft", action="store_true", help="Access a draft deposit with ZENODO_TOKEN")
    parser.add_argument("--force", action="store_true", help="Fetch again even when the local file verifies")
    args = parser.parse_args(argv)
    source, assays = assay_catalog(args.configs, args.dataset, args.task)
    if args.list:
        for assay in assays:
            print(f"{assay.task}\t{assay.filename}\t{assay.size_bytes}\t{assay.sha256}")
        return 0
    missing = []
    for assay in assays:
        path = args.data_root / "raw" / assay.filename
        valid = verify_file(path, assay)
        if args.check:
            print(f"[{'ok' if valid else 'missing/changed'}] {assay.task}: {path}")
        elif valid and not args.force:
            print(f"[skip] {assay.task}: {path} (checksums match)")
        if not valid or (args.force and not args.check):
            missing.append(assay)
    if args.check:
        return int(bool(missing))
    if not missing:
        return 0
    token = os.environ.get("ZENODO_TOKEN", "").strip() if args.draft else None
    files = record_files(source, draft=args.draft, token=token)
    absent = [assay.filename for assay in missing if assay.filename not in files]
    if absent:
        raise ValueError(f"Pinned record is missing required assay files: {absent}")
    for assay in missing:
        download_file(
            assay, files[assay.filename], args.data_root / "raw" / assay.filename,
            token=token, auth_host=urlsplit(source["base_url"]).netloc,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
