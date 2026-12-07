import ast

import pytest

from devtools.tools.check_limits import (
    Limit,
    check_limits,
    compare,
    evaluate,
    evaluate_javascript,
    javascript_sources,
    number,
    scan_javascript,
    scan_python,
    unrecorded,
)

PYTHON = """
MAX_LENGTH = 500
MAX_BODY_BYTES = 8 * 1024
NAME = "drew"


class Settings:
    draw_limit_per_minute: int = 20
    draw_concurrency: int = 2
    trust_proxy: int = 0


field = Field(max_length=MAX_LENGTH)
connect(url, connect_timeout=10)
"""
API = "export const MAX_LENGTH = 500;\nconst API_URL = (env.URL || '').trim();\n"
BOX = (
    'import { MAX_LENGTH } from "./api";\n\nconst COUNT_FROM = MAX_LENGTH - 50;\n<textarea maxLength={MAX_LENGTH} />\n'
)


class TestLimit:
    def test_formats_as_a_report_line(self):
        assert (
            str(Limit("drew/routes.py", 14, "max_length", 500, "MAX_LENGTH"))
            == "  drew/routes.py:14 max_length (MAX_LENGTH) = 500"
        )


class TestNumber:
    @pytest.mark.parametrize("value, expected", [(256 * 1024 * 1024, "268435456"), (500.0, "500"), (0.5, "0.5")])
    def test_writes_the_value_in_full(self, value, expected):
        assert number(value) == expected


class TestEvaluate:
    @pytest.mark.parametrize(
        "code, expected", [("8 * 1024", 8192), ("LIMIT - 50", 450), ("-2", -2), ("x.y", None), ("True", None)]
    )
    def test_works_out_simple_arithmetic(self, code, expected):
        assert evaluate(ast.parse(code, mode="eval").body, {"LIMIT": 500}) == expected


class TestScanPython:
    def test_finds_constants_settings_and_keyword_limits(self):
        limits = scan_python(PYTHON, "drew/x.py")

        assert [(limit.name, limit.value, limit.refers_to) for limit in limits] == [
            ("MAX_LENGTH", 500, ""),
            ("MAX_BODY_BYTES", 8192, ""),
            ("Settings.draw_limit_per_minute", 20, ""),
            ("Settings.draw_concurrency", 2, ""),
            ("max_length", 500, "MAX_LENGTH"),
            ("connect_timeout", 10, ""),
        ]


class TestScanJavascript:
    def test_resolves_constants_imported_from_a_module_read_later(self):
        limits = scan_javascript({"components/Box.jsx": BOX, "lib/api.js": API})

        assert [(limit.file, limit.name, limit.value, limit.refers_to) for limit in limits] == [
            ("components/Box.jsx", "COUNT_FROM", 450, ""),
            ("components/Box.jsx", "maxLength", 500, "MAX_LENGTH"),
            ("lib/api.js", "MAX_LENGTH", 500, ""),
        ]


class TestEvaluateJavascript:
    @pytest.mark.parametrize(
        "expression, expected", [("10_000", 10000), ("LIMIT - 50", 450), ("(env.URL || '')", None)]
    )
    def test_reads_arithmetic_and_skips_the_rest(self, expression, expected):
        assert evaluate_javascript(expression, {"LIMIT": 500}) == expected


class TestJavascriptSources:
    def test_reads_modules_but_not_tests(self, tmp_path):
        (tmp_path / "lib" / "__tests__").mkdir(parents=True)
        (tmp_path / "lib" / "api.js").write_text("a")
        (tmp_path / "lib" / "__tests__" / "api.test.js").write_text("b")
        (tmp_path / "index.css").write_text("c")

        assert javascript_sources(tmp_path) == {"lib/api.js": "a"}


class TestCompare:
    def test_flags_limits_that_disagree(self):
        server = [Limit("s.py", 1, "MAX_LENGTH", 400), Limit("s.py", 2, "GRID_SIZE", 32)]
        page = [
            Limit("a.js", 1, "maxLength", 500, "MAX_LENGTH"),
            Limit("a.js", 2, "maxLength", 50, "TITLE_LENGTH"),
            Limit("a.js", 3, "GRID_SIZE", 16),
        ]
        problems = compare(server, page)

        assert problems == [
            "  a.js:1 maxLength 500 is above the server's 400",
            "  a.js:2 maxLength has no server limit called TITLE_LENGTH",
            "  GRID_SIZE is 16 on the page and 32 on the server",
        ]


class TestUnrecorded:
    def test_lists_limits_the_notes_do_not_name(self):
        limits = [
            Limit("s.py", 1, "MAX_LENGTH", 500),
            Limit("s.py", 2, "Settings.draw_limit_per_minute", 20),
            Limit("s.py", 3, "max_age", 600),
        ]

        assert unrecorded(limits, "MAX_LENGTH and DRAW_LIMIT_PER_MINUTE") == ["  s.py:3 max_age = 600"]


class TestCheckLimits:
    def test_reports_both_sides_and_what_limits_md_misses(self, tmp_path):
        (tmp_path / "backend" / "drew").mkdir(parents=True)
        (tmp_path / "frontend" / "src").mkdir(parents=True)
        (tmp_path / "backend" / "drew" / "routes.py").write_text("MAX_LENGTH = 500\n")
        (tmp_path / "frontend" / "src" / "api.js").write_text(API)
        (tmp_path / "LIMITS.md").write_text("MAX_LENGTH")
        text = check_limits(tmp_path)

        assert "  drew/routes.py:1 MAX_LENGTH = 500" in text
        assert "  api.js:1 MAX_LENGTH = 500" in text
        assert text.endswith("Not mentioned in LIMITS.md (check the row, or add one):\n  none")

    def test_says_when_limits_md_is_missing(self, tmp_path):
        (tmp_path / "backend" / "drew").mkdir(parents=True)
        (tmp_path / "frontend" / "src").mkdir(parents=True)

        assert check_limits(tmp_path).endswith("  LIMITS.md is missing")
