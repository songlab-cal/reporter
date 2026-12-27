"""
The documentation stays in step with the configs, links resolve, and the repository
carries no images or scheduler-specific material
"""

import csv
import math
import re
import statistics
import subprocess
from pathlib import Path

import pytest

from reporter.cli import list_models

ROOT = Path(__file__).resolve().parents[1]
DOC_PATHS = [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").glob("*.md")),
    ROOT / "leaderboards/README.md", ROOT / "index.html"]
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


def read_models_csv() -> list[dict[str, str]]:
    with (ROOT / "leaderboards/models.csv").open() as handle:
        return list(csv.DictReader(handle))


def leaderboard_models() -> list[str]:
    with (ROOT / "leaderboards/global.csv").open() as handle:
        return [row["model"] for row in csv.DictReader(handle)]


def readme_model_rows() -> dict[str, dict[str, str]]:
    """ The README's model table keyed by config stem """

    row_dict = {}

    for line in (ROOT / "README.md").read_text().splitlines():
        match = TABLE_ROW.match(line)

        if match:
            row_dict[match["model"]] = match.groupdict()

    return row_dict


def readme_publication(cell: str) -> str:
    """ The URL a table cell links to, or the empty string when it is plain text """

    match = re.fullmatch(r"\[[^\]]+\]\(([^)]+)\)", cell.strip())

    return match.group(1) if match else ""


def tracked_files() -> list[Path]:
    output = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)

    if output.returncode != 0:
        pytest.skip("not a git checkout")

    return [ROOT / line for line in output.stdout.splitlines() if (ROOT / line).is_file()]


def test_readme_model_table_matches_the_configs():
    row_dict = readme_model_rows()
    listed = {row["model"]: row for row in list_models(ROOT / "configs")}
    assert set(row_dict) == set(listed)

    for model, row in row_dict.items():
        source_file, class_name = listed[model]["implementation"].split(":")
        assert plain_text(row["name"]) == listed[model]["name"]
        assert (row["source"], row["cls"]) == (source_file, class_name)
        assert row["config"] == listed[model]["config"]
        assert row["precision"] == listed[model]["precision"]


def test_models_csv_covers_the_leaderboard_rows():
    assert [row["model_id"] for row in read_models_csv()] == leaderboard_models()


def test_models_csv_matches_the_readme_model_table():
    readme_row_dict = readme_model_rows()

    for row in read_models_csv():
        if row["model_id"] == "mlm_baseline":
            assert row["display_name"] == "Species-Specific MLM Baseline"
            assert row["publication"] == ""
            continue

        readme_row = readme_row_dict[row["model_id"]]
        assert row["display_name"] == plain_text(readme_row["name"])
        assert row["publication"] == readme_publication(readme_row["name"])


def test_leaderboard_csv_fields_need_no_quoting():
    """ The page splits CSV lines on commas, which is only sound if no field is quoted """

    path_list = sorted((ROOT / "leaderboards").rglob("*.csv"))

    assert len(path_list) > len(list((ROOT / "leaderboards").glob("*.csv"))), "nested tables are not covered"

    for path in path_list:
        for row in csv.reader(path.read_text().splitlines()):
            for field in row:
                assert "," not in field and '"' not in field, f"{path.name}: {field}"


def read_metric_csv(name: str) -> tuple[list[str], list[dict[str, str]]]:
    with (ROOT / f"leaderboards/{name}.csv").open() as handle:
        reader = csv.DictReader(handle)

        return [column for column in reader.fieldnames if column != "model"], list(reader)


def test_nll_table_is_keyed_exactly_like_the_correlations():
    """
    Every published metric covers the same model/task pairs

    A blank that drifts between tables either hides a published result or claims one for a
    pair the release never ran.
    """

    reference_tasks, reference_rows = read_metric_csv("global")
    tasks, rows = read_metric_csv("nll")

    assert tasks == reference_tasks
    assert [row["model"] for row in rows] == [row["model"] for row in reference_rows]

    blank_cells = {(row["model"], task) for row in rows for task in tasks if row[task] == ""}
    reference_blanks = {(row["model"], task) for row in reference_rows for task in reference_tasks
        if row[task] == ""}
    assert blank_cells == reference_blanks


def test_conditions_recompose_the_published_cells():
    """
    Every per-condition value aggregates back to the cell the leaderboards publish

    A condition table that drifted from the tables it expands would let the page show
    numbers that contradict the row they sit under.
    """

    by_cell: dict[tuple[str, str], list[dict[str, str]]] = {}

    with (ROOT / "leaderboards/subtasks.csv").open() as handle:
        for row in csv.DictReader(handle):
            by_cell.setdefault((row["model"], row["task"]), []).append(row)

    assert by_cell, "subtasks.csv holds no rows"

    published = {}

    for name, key in [("global", "r_Global"), ("variant", "r_Variant"), ("window", "r_MeanWindow"),
            ("nll", "nll_per_read")]:
        columns, rows = read_metric_csv(name)

        for row in rows:
            for task in columns:
                if row[task] != "":
                    published[(key, row["model"], task)] = float(row[task])

    checked = 0

    for (model, task), condition_rows in by_cell.items():
        correlations = [row["r_Global"] for row in condition_rows]

        if all(value != "" for value in correlations):
            rebuilt = math.tanh(statistics.fmean(math.atanh(float(value)) for value in correlations))
            assert rebuilt == pytest.approx(published[("r_Global", model, task)], abs=1e-9), (model, task)
            checked += 1

        losses = [float(row["nll_per_read"]) for row in condition_rows]
        assert statistics.fmean(losses) == pytest.approx(published[("nll_per_read", model, task)], abs=1e-9), (
            model, task)
        checked += 1

        for key in ("r_Variant", "r_MeanWindow"):
            values = [row[key] for row in condition_rows if row[key] != ""]

            if not values:
                continue

            rebuilt = math.tanh(statistics.fmean(math.atanh(float(value)) for value in values))
            assert rebuilt == pytest.approx(published[(key, model, task)], abs=1e-6), (key, model, task)
            checked += 1

    assert checked > 700, checked


def test_conditions_name_known_tasks_and_models():
    """ A renamed task or model would leave condition columns the page cannot place """

    columns, rows = read_metric_csv("global")
    models = {row["model"] for row in rows}

    with (ROOT / "leaderboards/subtasks.csv").open() as handle:
        for row in csv.DictReader(handle):
            assert row["task"] in columns, row["task"]
            assert row["model"] in models, row["model"]


def test_leaderboard_readme_cites_the_real_nll_extremes():
    """ The README names two tasks beside two NLL values; both pairs are in the table """

    text = (ROOT / "leaderboards/README.md").read_text()
    cited = re.findall(r"\(([\d.]+) on `(\w+)` to ([\d.]+) on `(\w+)`\)", text)
    assert len(cited) == 1

    low_value, low_task, high_value, high_task = cited[0]
    tasks, rows = read_metric_csv("nll")
    cell_list = sorted((float(row[task]), task) for row in rows for task in tasks if row[task] != "")

    assert (round(cell_list[0][0], len(low_value) - 2), cell_list[0][1]) == (float(low_value), low_task)
    assert (round(cell_list[-1][0], len(high_value) - 2), cell_list[-1][1]) == (float(high_value), high_task)


def test_page_fetch_paths_exist():
    """ Renaming a leaderboard file fails here rather than emptying the page """

    page = (ROOT / "index.html").read_text()
    path_list = sorted(set(re.findall(r"\"(leaderboards/[\w./-]+\.csv)\"", page)))
    assert len(path_list) == 7

    for target in path_list:
        assert (ROOT / target).exists(), f"index.html fetches a missing file: {target}"


@pytest.mark.parametrize("path", DOC_PATHS, ids=lambda path: str(path.relative_to(ROOT)))
def test_relative_links_resolve(path):
    # Attributes built inside a script are JavaScript expressions, not paths
    text = re.sub(r"<script\b.*?</script>", "", path.read_text(), flags=re.DOTALL)
    target_list = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r"(?:href|src)=\"([^\"]+)\"", text)

    for target in target_list:
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue

        assert (path.parent / target.split("#")[0]).exists(), f"{path.name}: broken link {target}"


def test_page_describes_every_task_column():
    """
    Each task column has the prediction target its header shows on hover

    The page is otherwise wordless, so a missing entry leaves a column with nothing to
    say what it measures.
    """

    page = (ROOT / "index.html").read_text()
    block = re.search(r"const TASK_NOTES = \{(.*?)\n\};", page, re.DOTALL)
    assert block, "index.html: no TASK_NOTES definition"

    described = re.findall(r"^  (\w+): \"", block.group(1), re.MULTILINE)
    columns, _ = read_metric_csv("global")

    assert sorted(described) == sorted(columns), "the described tasks are not the leaderboard's columns"


def test_page_defines_both_schemes_for_every_colour():
    """
    Every colour the page declares carries a light and a dark value

    The theme control switches `color-scheme`, so a colour written for one scheme
    only would stay fixed in the other.
    """

    page = (ROOT / "index.html").read_text()
    block = re.search(r":root \{(.*?)\n\}", page, re.DOTALL)
    assert block, "index.html: no :root block"

    declared = re.findall(r"^\s*(--[\w-]+):\s*(.+?);", block.group(1), re.MULTILINE)
    assert declared, "index.html: :root declares no colours"

    single = [name for name, value in declared if "light-dark(" not in value]

    assert not single, f"colours with one scheme only: {single}"


def test_page_names_every_condition():
    """
    Every condition the page can expand has a display name

    Without one the header falls back to the raw key, so a condition renamed in the CSV
    would quietly show as `at_ptrp1_down_5eu` instead of its label.
    """

    page = (ROOT / "index.html").read_text()
    block = re.search(r"const CONDITION_NAMES = \{(.*?)\n\};", page, re.DOTALL)
    assert block, "index.html: no CONDITION_NAMES definition"

    named = set(re.findall(r'(?:^\s*|[{,]\s*)"?([\w|]+)"?:\s*"', block.group(1), re.MULTILINE))
    published = set()

    with (ROOT / "leaderboards/subtasks.csv").open() as handle:
        for row in csv.DictReader(handle):
            published.add((row["task"], row["condition"]))

    missing = sorted({condition for task, condition in published
        if condition not in named and f"{task}|{condition}" not in named})

    assert not missing, f"conditions with no display name: {missing}"


def test_page_describes_every_baseline_row():
    """
    Each baseline's model cell has the note its name shows on hover

    A baseline is the reference every gain is measured against, so a renamed id would
    otherwise leave the row that explains the comparison with nothing to say.
    """

    page = (ROOT / "index.html").read_text()
    block = re.search(r"const MODEL_NOTES = \{(.*?)\n\};", page, re.DOTALL)
    assert block, "index.html: no MODEL_NOTES definition"

    described = re.findall(r"^  (\w+): \"", block.group(1), re.MULTILINE)
    order = re.search(r"const BASELINE_ORDER = \[(.*?)\];", page)
    assert order, "index.html: no BASELINE_ORDER definition"

    baseline_list = re.findall(r"\"(\w+)\"", order.group(1))
    model_list = [row["model_id"] for row in csv.DictReader((ROOT / "leaderboards/models.csv").open())]

    assert sorted(described) == sorted(baseline_list), "the described models are not the pinned baselines"
    assert set(described) <= set(model_list), "a described model is not in models.csv"


def test_page_clades_partition_the_task_columns():
    """
    The page's clade checkboxes cover every task column exactly once

    A task renamed in the leaderboards but not in the page would otherwise vanish from
    the table, since a column outside every clade is never shown.
    """

    page = (ROOT / "index.html").read_text()
    block = re.search(r"const CLADES = \[(.*?)\n\];", page, re.DOTALL)
    assert block, "index.html: no CLADES definition"

    grouped = [re.findall(r'"([a-z0-9_]+)"', entry)
        for entry in re.findall(r"tasks: \[(.*?)\]", block.group(1), re.DOTALL)]
    listed = [task for group in grouped for task in group]
    columns, _ = read_metric_csv("global")

    assert sorted(listed) == sorted(columns), "clade task lists do not match the leaderboard columns"
    assert len(listed) == len(set(listed)), "a task appears in more than one clade"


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


def test_theme_control_offers_light_and_dark_only():
    page = (ROOT / "index.html").read_text()
    block = re.search(r'<select id="theme">(.*?)</select>', page, re.DOTALL)

    assert block, "the page has no theme control"
    assert re.findall(r'value="([a-z]+)"', block.group(1)) == ["light", "dark"]
    assert "prefers-color-scheme: dark" in page, "nothing reads the browser's own setting"
    assert re.search(r"picker\.value = chosen \|\| systemTheme\(\)", page), \
        "the control does not start from the browser's setting"


def test_the_page_guard_accepts_every_published_table():
    """ The page rejects a body whose first line is not a comma-separated header """

    header = re.compile(r"^[\w ().$+-]+(,[\w ().$+-]*)+\r?\n")
    page = (ROOT / "index.html").read_text()

    assert r"^[\w ().$+-]+(,[\w ().$+-]*)+\r?\n" in page, "the page no longer guards on the header"
    assert not header.match("<!DOCTYPE html>\n<html><body>404</body></html>\n")

    for path in sorted((ROOT / "leaderboards").rglob("*.csv")):
        assert header.match(path.read_text()), path.name
