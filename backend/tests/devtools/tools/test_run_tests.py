from pathlib import Path

import pytest

from devtools.tools.run_tests import (
    MAX_FAILURES,
    build_command,
    python_test_files,
    run_tests,
    shorten,
    summarize_pytest,
    summarize_vitest,
    summary,
)

BACKEND = Path(__file__).resolve().parents[3]
JUNIT = """<testsuites><testsuite>
<testcase classname="tests.test_a.TestA" name="test_passes"/>
<testcase classname="tests.test_a.TestA" name="test_fails">
<failure message="assert 1 == 2">long trace</failure>
</testcase>
<testcase classname="tests.test_b" name="test_breaks"><error message="fixture missing"/></testcase>
<testcase classname="tests.test_b" name="test_skips"><skipped message="later"/></testcase>
</testsuite></testsuites>"""
VITEST = {
    "numPassedTests": 1,
    "numTotalTests": 2,
    "testResults": [
        {
            "name": "/repo/frontend/src/lib/__tests__/grid.test.js",
            "status": "failed",
            "assertionResults": [
                {"status": "passed", "fullName": "clamp keeps it", "failureMessages": []},
                {"status": "failed", "fullName": "clamp breaks", "failureMessages": ["\x1b[31mexpected 1\x1b[39m"]},
            ],
        },
        {
            "name": "/repo/frontend/src/App.test.jsx",
            "status": "failed",
            "assertionResults": [],
            "message": "bad import",
        },
    ],
}


class TestShorten:
    def test_strips_colors_and_cuts_long_messages(self):
        text = shorten("\x1b[31m" + "x" * 1000)

        assert text == "x" * 600 + "..."


class TestSummary:
    def test_shows_only_the_first_failures(self):
        text = summary(0, 20, [f"FAIL {i}" for i in range(20)])

        assert text.splitlines()[0] == "0/20 tests passed, 20 failed"
        assert text.count("FAIL") == MAX_FAILURES
        assert text.endswith(f"... and {20 - MAX_FAILURES} more failures")


class TestSummarizePytest:
    def test_counts_and_names_the_failures(self):
        text = summarize_pytest(JUNIT)

        assert text.splitlines()[0] == "2/4 tests passed, 2 failed, 1 skipped"
        assert "FAIL tests.test_a.TestA.test_fails\n  assert 1 == 2" in text
        assert "FAIL tests.test_b.test_breaks\n  fixture missing" in text
        assert "test_passes" not in text


class TestSummarizeVitest:
    def test_names_failed_tests_and_suites_that_did_not_run(self):
        text = summarize_vitest(VITEST, Path("/repo/frontend"))

        assert text.splitlines()[0] == "1/2 tests passed, 1 failed"
        assert "FAIL src/lib/__tests__/grid.test.js > clamp breaks\n  expected 1" in text
        assert "FAIL src/App.test.jsx (suite did not run)\n  bad import" in text


class TestPythonTestFiles:
    def test_lists_the_files_whose_path_contains_the_text(self):
        files = python_test_files(BACKEND, "ratelimit")

        assert files == ["tests/test_ratelimit.py"]


class TestBuildCommand:
    def test_never_runs_the_database_tests(self):
        command = build_command(BACKEND, "backend", "", Path("/tmp/report"))

        assert command[1:3] == ["-m", "not db"]

    def test_runs_pytest_for_the_training_code(self, tmp_path):
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_tokens.py").write_text("")
        command = build_command(tmp_path, "training", "tokens", Path("/tmp/report"))

        assert command[0] == ".venv/bin/pytest"
        assert "not db" not in command
        assert command[-1] == "tests/test_tokens.py"

    def test_passes_the_filter_to_vitest(self):
        command = build_command(BACKEND.parent / "frontend", "frontend", "grid", Path("/tmp/report"))

        assert command[-1] == "grid"


class TestRunTests:
    @pytest.mark.parametrize(
        "project, path_part, message",
        [
            ("docs", "", "Unknown project"),
            ("backend", "-m db", "Invalid filter"),
            ("backend", "--co", "Invalid filter"),
            ("backend", "nothing_like_it", "No backend test file matches"),
            ("training", "nothing_like_it", "No training test file matches"),
        ],
    )
    def test_refuses_a_bad_request_without_running_anything(self, project, path_part, message):
        text = run_tests(BACKEND.parent, project, path_part)

        assert text.startswith(message)
