"""Package the submission, and refuse to package a broken one.

The exam names the archive:

    ACCESSNOS_PROGRAM_COURSE&YEAR_COURSE UNIT NAME

That name is derived here from `config.ACCESS`, the constant every output
filename is built from, so the archive cannot be named inconsistently with the
files inside it. The zip is also the last chance to catch the mistakes that
cost marks silently: a notebook whose outputs were never executed, a report
still carrying a `[VERIFY]` placeholder, a missing model pickle, or the access
numbers still set to the scaffolding's placeholders. Each is checked, and each
refuses the build with the command that fixes it.

What goes in is everything needed to re-run the project from nothing: the
collection scripts, the raw downloads they produced, the cleaned panel, every
saved result file, the executed notebooks, the models, the figures, the
prototype and the two submitted documents. The raw data is about 11 MB, and
including it lets a marker verify any number without a network connection.
`__pycache__`, logs and scratch files are excluded.

Run: python src/make_submission.py            (builds the archive)
     python src/make_submission.py --dry-run  (lists it, writes nothing)
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import config

# Directories copied whole, with the exclusions below applied.
INCLUDE_TREES = ("src", "app", "notebooks", "data", "models", "reports", "docs")

# Files at the repository root that belong in the archive.
INCLUDE_FILES = ("README.md", "CONTRIBUTIONS.md", "requirements.txt",
                 "PLAN.md")

EXCLUDE_PARTS = ("__pycache__", ".ipynb_checkpoints", ".git", ".pytest_cache")
EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".log", ".tmp")

# The placeholder the scaffolding ships with. Submitting under it would be
# marked as another group's work, or as nobody's.
PLACEHOLDER_ACCESS = "A12345_A12346"


def required_artefacts() -> list[tuple[Path, str]]:
    """The files whose absence means the submission is incomplete."""
    return [
        (config.REPORTS / f"{config.ACCESS}_report.pdf",
         "python src/make_pdf.py"),
        (config.REPORTS / f"{config.ACCESS}_slides.pptx",
         "python src/make_pdf.py"),
        (config.CLEAN_CSV, "python src/clean.py"),
        (config.DATA_PROCESSED / "eda_results.json", "python src/eda.py"),
        (config.DATA_PROCESSED / "stat_results.json",
         "python src/train_stat.py"),
        (config.DATA_PROCESSED / "ml_results.json", "python src/train_ml.py"),
        (config.DATA_PROCESSED / "nlp_results.json", "python src/nlp.py"),
        (config.RECOMMENDED_MODEL_PKL, "python src/evaluate.py"),
        (config.ROOT / "README.md", "write it"),
        (config.ROOT / "CONTRIBUTIONS.md", "write it"),
    ]


def check_notebooks() -> list[str]:
    """Every notebook must carry executed output and no error output.

    A notebook submitted without outputs asks the marker to run it, and one
    carrying a traceback is worse. Both are cheap to detect here and expensive
    to discover after submission.
    """
    import json

    problems = []
    notebooks = sorted((config.ROOT / "notebooks").glob("*.ipynb"))
    if len(notebooks) < 4:
        problems.append(
            f"only {len(notebooks)} notebook(s) found; the plan has four. "
            f"Run: python src/make_notebooks.py --force --execute")
    for path in notebooks:
        document = json.loads(path.read_text(encoding="utf-8"))
        code = [c for c in document["cells"] if c["cell_type"] == "code"]
        without_output = [c for c in code if not c.get("outputs")]
        errors = [o for c in code for o in c.get("outputs", [])
                  if o.get("output_type") == "error"]
        if without_output:
            problems.append(
                f"{path.name}: {len(without_output)} of {len(code)} code cells "
                f"carry no output. Run: python src/make_notebooks.py "
                f"--force --execute")
        if errors:
            problems.append(
                f"{path.name}: {len(errors)} cell(s) ended in a traceback "
                f"({errors[0].get('ename')}). Fix the cell, then re-execute.")
    return problems


def check_stale_bytecode() -> list[str]:
    """Catch a cached `config` module that no longer matches config.py.

    CPython reuses `__pycache__/config.cpython-*.pyc` when the source's size
    and modification time match what the cache recorded. Replacing the
    placeholder access numbers with real ones substitutes a string of the same
    length, so the size does not change, and if the edit lands inside the same
    timestamp granularity every script here goes on importing the old access
    numbers while config.py shows the new ones. Comparing the two catches it.
    """
    source = (config.ROOT / "src" / "config.py").read_text(encoding="utf-8")
    match = re.search(r'^ACCESS\s*=\s*["\']([^"\']+)["\']', source, re.M)
    if match and match.group(1) != config.ACCESS:
        return [
            f"src/config.py says ACCESS = {match.group(1)!r} but the imported "
            f"module says {config.ACCESS!r} - Python is serving a stale "
            f"__pycache__ entry, because the new string is the same length as "
            f"the old one. Delete src/__pycache__ and re-run the pipeline."]
    return []


def check_placeholders() -> list[str]:
    """The two policy citations must be resolved, not paraphrased."""
    problems = []
    draft = config.REPORTS / "REPORT_DRAFT.md"
    if draft.exists() and "[VERIFY" in draft.read_text(encoding="utf-8"):
        problems.append(
            "reports/REPORT_DRAFT.md still contains [VERIFY] placeholders, so "
            "the typeset PDF contains them too. Resolve the SDG 2.c wording "
            "and the NDP IV programme name against the primary sources, edit "
            "src/make_report.py, then re-run make_report.py and make_pdf.py.")
    return problems


def collect() -> list[tuple[Path, str]]:
    """Every file that goes in, paired with its path inside the archive."""
    items: list[tuple[Path, str]] = []
    for name in INCLUDE_FILES:
        path = config.ROOT / name
        if path.exists():
            items.append((path, name))
    for tree in INCLUDE_TREES:
        root = config.ROOT / tree
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if any(part in EXCLUDE_PARTS for part in path.parts):
                continue
            if path.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            items.append((path, str(path.relative_to(config.ROOT)).replace("\\", "/")))
    return items


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    print(f"\nPACKAGING THE SUBMISSION ({config.ACCESS})")

    problems: list[str] = check_stale_bytecode()
    if config.ACCESS == PLACEHOLDER_ACCESS:
        problems.append(
            f"config.ACCESS is still the placeholder {PLACEHOLDER_ACCESS!r}. "
            f"Set both members' real access numbers in src/config.py and "
            f"re-run the pipeline, because every output filename is derived "
            f"from it.")
    for path, fix in required_artefacts():
        if not path.exists():
            problems.append(f"missing {path.relative_to(config.ROOT)} - run: {fix}")
    problems += check_notebooks()
    problems += check_placeholders()

    items = collect()
    total = sum(path.stat().st_size for path, _ in items)
    print(f"  {len(items)} files, {total / 1024 / 1024:.1f} MB")
    by_tree: dict[str, int] = {}
    for _, arcname in items:
        by_tree[arcname.split("/")[0]] = by_tree.get(arcname.split("/")[0], 0) + 1
    for tree, count in sorted(by_tree.items()):
        print(f"    {tree:14s} {count:4d} files")

    if problems:
        print(f"\n  {len(problems)} problem(s) block the submission:")
        for problem in problems:
            print(f"    - {problem}")
        if not dry_run:
            raise SystemExit(
                "\n  Nothing was written. Fix the items above and re-run, or "
                "use --dry-run to inspect the file list meanwhile.")
        print("\n  (--dry-run: listing only, nothing written)")
        return

    if dry_run:
        print(f"\n  (--dry-run: would write {config.ZIP_NAME}, nothing written)")
        return

    target = config.ROOT / config.ZIP_NAME
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, arcname in items:
            archive.write(path, arcname)
    size = target.stat().st_size / 1024 / 1024
    print(f"\n  wrote {target.name}  ({size:.1f} MB compressed)")
    print(f"  submit this file. The name follows the exam's pattern: "
          f"ACCESSNOS_PROGRAM_COURSE&YEAR_COURSE UNIT NAME")


if __name__ == "__main__":
    main()
