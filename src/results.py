"""Store complete result records as fenced sections in one Markdown file."""

import json
import re
from pathlib import Path
from time import monotonic, sleep


RESULTS_FILE = "RESULTS.md"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
INTRO = "# Evaluation and training results\n"
SECTION = re.compile(r"^## [\x60]([A-Za-z0-9_.-]+)[\x60]\n\n[\x60]{3}json\n(.*?)\n[\x60]{3}$", re.M | re.S)


def result_section(name, payload):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"Invalid result record name: {name}")
    tick = chr(96)
    return f"\n## {tick}{name}{tick}\n\n{tick * 3}json\n{payload}\n{tick * 3}\n"


def load_result_payloads(path):
    # Decode directly so an imported payload retains its original line endings.
    content = path.read_bytes().decode("utf-8")
    return dict(SECTION.findall(content))


def load_results(path):
    return {name: json.loads(payload.lstrip("\ufeff")) for name, payload in load_result_payloads(path).items()}


def table_cell(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    return str(value).replace("|", r"\|").replace("\n", "<br>")


def markdown_table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(table_cell, row)) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def detail_tables(value, path=""):
    """Group scalar fields, then turn nested reports into their own tables."""
    if isinstance(value, list):
        value = {str(index): item for index, item in enumerate(value, 1)}
    if not isinstance(value, dict):
        return markdown_table(["Field", "Value"], [(path or "Value", value)])

    def scalar(item):
        return not isinstance(item, (dict, list))

    if value and all(
        isinstance(item, dict) and item and all(map(scalar, item.values()))
        for item in value.values()
    ):
        columns = list(dict.fromkeys(key for item in value.values() for key in item))
        return markdown_table(
            ["Item", *columns],
            [[name, *(item.get(column, "—") for column in columns)] for name, item in value.items()],
        )

    rows = [(key, item) for key, item in value.items() if scalar(item)]
    sections = [markdown_table(["Field", "Value"], rows)] if rows else []
    for key, item in value.items():
        if not scalar(item):
            label = f"{path} / {key}" if path else key
            if item:
                sections.append(f"**{label}**\n\n{detail_tables(item, label)}")
            else:
                sections.append(markdown_table(["Field", "Value"], [(label, json.dumps(item))]))
    return "\n\n".join(sections) or markdown_table(["Field", "Value"], [(path or "Value", "{}")])


def render_archive(records):
    """Group summaries and detailed tables by dataset or model family."""
    sections = {name: ([], []) for name in ("Laptop", "Restaurant", "Twitter", "All domains", "Other evaluations")}
    source = []

    def add(scope, label, result, metrics=None):
        family = {
            "laptop": "Laptop", "restaurant": "Restaurant", "tweet": "Twitter", "all": "All domains",
        }.get(scope.split("_", 1)[0], "Other evaluations")
        overview, details = sections[family]
        if metrics is not None:
            overview.append([label, f"{metrics['accuracy']:.2%}", f"{metrics['macro_f1']:.2%}"])
        details.append(f"### {label}\n\n{detail_tables(result)}")

    for name, payload in records:
        result = json.loads(payload.lstrip("\ufeff"))
        scope = name.removesuffix(".json").removeprefix("results_").removeprefix("evaluation_")
        title = scope.replace("_", " ")
        source.append(result_section(name, payload))
        if name == "benchmarks_specialists.json":
            for dataset, entry in sorted(result.items()):
                label = "Twitter 3-way" if dataset == "tweet" else dataset.replace("_", " ").replace("way", "-way").capitalize()
                add(dataset, f"{label} (gold test)", entry, entry["overall"])
        elif "checkpoints" in result:
            recipe = "Unified" if scope == "all_domains_unified" else "Sarcasm"
            add(scope, f"{recipe} training and validation", {
                key: value for key, value in result.items() if key != "checkpoints"
            })
            for variant, metrics in sorted(result["checkpoints"].items()):
                add(scope, f"{recipe} {variant.title()} (gold test)", metrics, metrics)
        elif "test_metrics" in result:
            metrics = result["test_metrics"] if scope == "all_domains" else None
            label = "All domains (gold test)" if metrics is not None else f"{title.capitalize()} (training run)"
            add(scope, label, result, metrics)
        else:
            add(scope, title, result, result if "accuracy" in result else None)

    groups = []
    for family, (overview, details) in sections.items():
        if not details:
            continue
        group = f"## {family}"
        if overview:
            group += "\n\n" + markdown_table(["Checkpoint", "Accuracy", "Macro-F1"], overview)
        group += f"\n\n<details>\n<summary>{family} run details and timestamps</summary>\n\n"
        groups.append(group + "\n\n".join(details) + "\n\n</details>")
    return (
        INTRO + "\nGold-test summaries are grouped by dataset. Expand a dataset for run details, "
        "timestamps, and metrics on their original scale. The Laptop 3-way training record dated 2026-09-14 "
        "is a smoke test.\n\n" + "\n\n".join(groups)
        + "\n\n<details>\n<summary>Original records (full precision)</summary>\n\n"
        + "".join(source) + "\n</details>\n"
    )


def save_result(directory, name, result):
    """Append a run without overwriting previous results or exposing partial writes."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / RESULTS_FILE
    lock = directory / ".results.lock"
    temporary = directory / ".results.tmp"
    payload = json.dumps(result, indent=2, allow_nan=False)
    deadline = monotonic() + 10
    while True:
        try:
            lock.touch(exist_ok=False)
            break
        except FileExistsError:
            if monotonic() >= deadline:
                raise TimeoutError(f"Results archive is locked: {lock}")
            sleep(0.05)
    try:
        previous = SECTION.findall(archive.read_bytes().decode("utf-8")) if archive.is_file() else []
        temporary.write_bytes(render_archive([*previous, (name, payload)]).encode("utf-8"))
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
        lock.unlink()
    return archive
