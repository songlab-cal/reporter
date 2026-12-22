"""Fetch a pinned local checkpoint from its provider into <data-root>/assets."""

import argparse
import json
from pathlib import Path

from reporter.download.assays import Assay, download_file, verify_file


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/checkpoints.json"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    assets = json.loads(args.manifest.read_text())["models"]
    if args.model not in assets:
        parser.error(f"Unknown local asset; choose from {', '.join(assets)}")
    spec = assets[args.model]
    relative = Path(spec["destination"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Asset destination must stay inside the asset directory")
    pinned = Assay(args.model, spec["filename"], spec["sha256"], spec["size_bytes"], None)
    destination = args.data_root / "assets" / relative
    valid = verify_file(destination, pinned)
    if args.check or valid:
        print(f"[{'ok' if valid else 'missing/changed'}] {destination}")
        return int(not valid)
    url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{spec['filename']}"
    download_file(pinned, url, destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
