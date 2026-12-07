import json
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path

MAX_FAILURES = 10
MAX_MESSAGE_LENGTH = 600
TIMEOUT_SECONDS = 180
PATH_PART_PATTERN = re.compile(r"^[\w./-]+$")
ANSI_PATTERN = re.compile(r"\x1b\[[0-9;]*m")
PROJECTS = ("backend", "frontend", "training")
PYTEST_PROJECTS = ("backend", "training")


def shorten(message: str | None) -> str:
    """Cuts a failure message down to its first part, without terminal colors"""
    text = ANSI_PATTERN.sub("", message or "").strip()

    return text if len(text) <= MAX_MESSAGE_LENGTH else f"{text[:MAX_MESSAGE_LENGTH]}..."


def summary(passed: int, total: int, failures: list[str], extra: str = "") -> str:
    """Puts the counts first, then the first few failures, each message indented under its test"""
    shown = [failure.replace("\n", "\n  ") for failure in failures[:MAX_FAILURES]]
    hidden = len(failures) - len(shown)
    lines = [f"{passed}/{total} tests passed, {total - passed} failed{extra}", *shown]

    if hidden:
        lines.append(f"... and {hidden} more failures")

    return "\n".join(lines)


def summarize_pytest(xml_text: str) -> str:
    """Builds a short pass/fail summary from a pytest JUnit XML report"""
    failures = []
    total = 0
    skipped = 0

    for case in ElementTree.fromstring(xml_text).iter("testcase"):
        problem = next((child for child in case if child.tag in ("failure", "error")), None)
        total += 1

        if problem is not None:
            failures.append(f"FAIL {case.get('classname')}.{case.get('name')}\n{shorten(problem.get('message'))}")
        elif case.find("skipped") is not None:
            skipped += 1

    return summary(total - len(failures), total, failures, f", {skipped} skipped" if skipped else "")


def summarize_vitest(report: dict, root: Path) -> str:
    """Builds a short pass/fail summary from a Vitest JSON report"""
    failures = []

    for file in report["testResults"]:
        path = Path(file["name"])
        name = path.relative_to(root).as_posix() if path.is_relative_to(root) else file["name"]

        for test in file["assertionResults"]:
            if test["status"] == "failed":
                message = shorten("\n".join(test["failureMessages"]))
                failures.append(f"FAIL {name} > {test['fullName']}\n{message}")

        if file["status"] == "failed" and not file["assertionResults"]:
            failures.append(f"FAIL {name} (suite did not run)\n{shorten(file.get('message'))}")

    return summary(report["numPassedTests"], report["numTotalTests"], failures)


def python_test_files(folder: Path, path_part: str) -> list[str]:
    """Lists a Python project's test files whose path contains the given text"""
    files = sorted(path.relative_to(folder).as_posix() for path in (folder / "tests").rglob("test_*.py"))

    return [file for file in files if path_part in file]


def build_command(folder: Path, project: str, path_part: str, report: Path) -> list[str]:
    """Builds the command that runs a project's unit tests and writes a report"""
    if project in PYTEST_PROJECTS:
        files = python_test_files(folder, path_part) if path_part else []
        markers = ["-m", "not db"] if project == "backend" else []

        return [".venv/bin/pytest", *markers, "-q", "-p", "no:cacheprovider", f"--junitxml={report}", *files]

    return [
        "node_modules/.bin/vitest",
        "run",
        "--reporter=json",
        f"--outputFile={report}",
        *([path_part] if path_part else []),
    ]


def run_tests(root: Path, project: str = "backend", path_part: str = "") -> str:
    """Runs a project's unit tests, never the database tests, and returns a short summary"""
    if project not in PROJECTS:
        return f"Unknown project: choose {' or '.join(PROJECTS)}."

    if path_part and (not PATH_PART_PATTERN.match(path_part) or path_part.startswith("-")):
        return "Invalid filter: use a file name or path fragment such as ratelimit."

    folder = root / project

    if project in PYTEST_PROJECTS and path_part and not python_test_files(folder, path_part):
        return f'No {project} test file matches "{path_part}".'

    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report"

        try:
            finished = subprocess.run(
                build_command(folder, project, path_part, report),
                cwd=folder,
                env={name: value for name, value in os.environ.items() if name != "TEST_DATABASE_URL"},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"The tests took longer than {TIMEOUT_SECONDS} seconds."
        except FileNotFoundError:
            return f"Can't start the {project} tests: install the project first (see the README)."

        if not report.is_file():
            return f"Could not read the test report.\n{shorten(finished.stderr or finished.stdout)}"

        if project in PYTEST_PROJECTS:
            return summarize_pytest(report.read_text())

        return summarize_vitest(json.loads(report.read_text()), folder)
