# Name: Isam Zia   Roll no: TRN-2026-000346   Date: 2026-12-20
"""Check the project structure and golden.json without needing the course PDFs.

Used by GitHub Actions (ci.yml and evaluation.yml) and runnable locally:
    python scripts/validate_project.py
Exits with code 1 and a readable message if anything is wrong.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED_FILES = [
    "rag.py", "eval.py", "triage.py", "golden.json", "notes.md", "README.md",
    "requirements.txt", ".gitignore", "LICENSE",
    "tests/__init__.py", "tests/conftest.py", "tests/test_permission.py",
    "tests/test_chunking.py", "tests/test_retrieval.py", "tests/test_cache.py",
    "docs/architecture.md", "docs/pipeline.md", "docs/experiments.md", "docs/demo_guide.md",
    ".github/workflows/ci.yml", ".github/workflows/evaluation.yml",
]
REQUIRED_FIELDS = ["id", "question", "pages", "scope"]
VALID_SOURCES = {"day1.pdf", "day2.pdf", "day3.pdf", "day4.pdf", "day5.pdf"}
EXPECTED_QUESTIONS = 18
MIN_UNANSWERABLE = 4


def check_files(errors: list[str]) -> None:
    for name in REQUIRED_FILES:
        if not os.path.exists(os.path.join(ROOT, name)):
            errors.append(f"missing required file: {name}")


def check_python_headers(errors: list[str]) -> None:
    """Every .py file must start with name, roll number and date (assignment rule 2)."""
    for folder, _, files in os.walk(ROOT):
        if ".venv" in folder or ".git" in folder:
            continue
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(folder, name)
            with open(path, encoding="utf-8") as file:
                first_line = file.readline()
            if not ("Name:" in first_line and "Roll no:" in first_line and "Date:" in first_line):
                errors.append(f"{os.path.relpath(path, ROOT)} does not start with name/roll no/date")


def check_golden(errors: list[str]) -> None:
    path = os.path.join(ROOT, "golden.json")
    try:
        with open(path, encoding="utf-8") as file:
            golden = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"golden.json could not be read: {error}")
        return

    if len(golden) != EXPECTED_QUESTIONS:
        errors.append(f"golden.json has {len(golden)} questions, expected {EXPECTED_QUESTIONS}")

    ids = []
    unanswerable = 0
    for record in golden:
        for field in REQUIRED_FIELDS:
            if field not in record:
                errors.append(f"golden record {record.get('id', '?')} is missing '{field}'")
        ids.append(record.get("id"))
        pages = record.get("pages", [])
        if not pages:
            unanswerable += 1
        for page in pages:
            if len(page) != 2 or page[0] not in VALID_SOURCES or not isinstance(page[1], int) or page[1] < 1:
                errors.append(f"golden record {record.get('id')} has an invalid page reference: {page}")
        if not record.get("scope"):
            errors.append(f"golden record {record.get('id')} has an empty scope")

    if len(ids) != len(set(ids)):
        errors.append("golden.json question ids are not unique")
    if unanswerable < MIN_UNANSWERABLE:
        errors.append(f"only {unanswerable} unanswerable questions, need at least {MIN_UNANSWERABLE}")
    print(f"golden.json: {len(golden)} questions, {len(golden) - unanswerable} answerable, "
          f"{unanswerable} unanswerable, ids unique: {len(ids) == len(set(ids))}")


def main() -> None:
    errors: list[str] = []
    check_files(errors)
    check_python_headers(errors)
    check_golden(errors)
    if errors:
        print("Project validation FAILED:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)
    print("Project validation passed.")


if __name__ == "__main__":
    main()
