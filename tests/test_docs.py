"""
The documentation stays in step with the configs, links resolve, and the repository
carries no images or scheduler-specific material
"""

import re
import subprocess
from pathlib import Path

import pytest

from reporter.cli import list_models

ROOT = Path(__file__).resolve().parents[1]
DOC_PATHS = [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").glob("*.md")),
    ROOT / "leaderboards/README.md"]
IMAGE_SUFFIXES = {".png", ".pdf", ".svg", ".jpg", ".jpeg", ".gif", ".webp"}
# The rule exists to keep figure images and large binaries out of the tree, not brand
# assets. The logo is vector text, versioned with the README header that renders it.
ALLOWED_IMAGES = {"docs/assets/reporter-logo.svg", "docs/assets/reporter-logo-dark.svg"}
TABLE_ROW = re.compile(r"^\| (?P<name>[^|]+) \| `(?P<model>[a-z0-9_]+)` \| \[`[^`]+`\]\((?P<source>[^)]+)\) "
    r"`(?P<cls>\w+)` \| \[`[^`]+`\]\((?P<config>[^)]+)\) \| (?P<precision>\w+) \|$")
LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def plain_text(markdown: str) -> str:
    """
    A table cell's text with link syntax and emphasis removed

    The README italicizes species names and links models to their publications, while
    the configs -- and so `reporter list models` -- carry plain names. Compare on this.
    """

    return LINK.sub(r"\1", markdown).replace("*", "").strip()


def tracked_files() -> list[Path]:
    output = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)

    if output.returncode != 0:
        pytest.skip("not a git checkout")

    return [ROOT / line for line in output.stdout.splitlines() if (ROOT / line).is_file()]


def test_readme_model_table_matches_the_configs():
    row_dict = {}

    for line in (ROOT / "README.md").read_text().splitlines():
        match = TABLE_ROW.match(line)

        if match:
            row_dict[match["model"]] = match.groupdict()

    listed = {row["model"]: row for row in list_models(ROOT / "configs")}
    assert set(row_dict) == set(listed)

    for model, row in row_dict.items():
        source_file, class_name = listed[model]["implementation"].split(":")
        assert plain_text(row["name"]) == listed[model]["name"]
        assert (row["source"], row["cls"]) == (source_file, class_name)
        assert row["config"] == listed[model]["config"]
        assert row["precision"] == listed[model]["precision"]


@pytest.mark.parametrize("path", DOC_PATHS, ids=lambda path: str(path.relative_to(ROOT)))
def test_relative_links_resolve(path):
    for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue

        assert (path.parent / target.split("#")[0]).exists(), f"{path.name}: broken link {target}"


def test_no_images_in_the_repository():
    assert not [path for path in tracked_files()
        if path.suffix.lower() in IMAGE_SUFFIXES
        and str(path.relative_to(ROOT)) not in ALLOWED_IMAGES]


def test_no_scheduler_specific_material():
    pattern = re.compile(r"slurm|sbatch", re.IGNORECASE)
    hit_list = [str(path.relative_to(ROOT)) for path in tracked_files()
        if path.suffix in {".py", ".md", ".yaml", ".yml", ".json", ".txt", ".in", ".toml", ".cff"}
        and path.name != "test_docs.py" and pattern.search(path.read_text(errors="ignore"))]
    assert hit_list == []
