import ast
from pathlib import Path

import pytest

from devtools.tools.route_coverage import (
    marked_db,
    module_marked_db,
    normalize_path,
    parse_test_calls,
    path_text,
    route_coverage,
    routes_called,
)

BACKEND = Path(__file__).resolve().parents[3]
TESTS = '''
import pytest


def draw_twice(client):
    """Draws two prompts"""
    client.post("/api/draw", json={})


class TestDraw:
    def test_unit(self, client):
        client.get("/api/health")

    @pytest.mark.db
    def test_saves(self, client):
        draw_twice(client)


@pytest.mark.db
def test_reads(client):
    client.get(f"/api/items/{7}?page=2")
'''


class TestNormalizePath:
    @pytest.mark.parametrize(
        "path, expected",
        [("/api/items/{item_id}", "/api/items/:"), ("/api/items/7/", "/api/items/:"), ("/api/draw?x=1", "/api/draw")],
    )
    def test_writes_every_parameter_the_same_way(self, path, expected):
        assert normalize_path(path) == expected


class TestPathText:
    @pytest.mark.parametrize(
        "code, expected", [('"/api/draw"', "/api/draw"), ('f"/api/{x}/y"', "/api/:/y"), ("path", None)]
    )
    def test_reads_plain_and_formatted_paths(self, code, expected):
        assert path_text(ast.parse(code, mode="eval").body) == expected


class TestRoutesCalled:
    def test_finds_the_api_calls_only(self):
        tree = ast.parse('client.post("/api/draw"); client.get("/docs"); items.get("key")')

        assert routes_called(tree) == {"POST /api/draw"}


class TestMarkedDb:
    def test_finds_the_database_marker(self):
        decorators = ast.parse("@pytest.mark.db\n@pytest.mark.anyio\ndef f(): pass").body[0].decorator_list

        assert marked_db(decorators)
        assert not marked_db(decorators[1:])


class TestModuleMarkedDb:
    @pytest.mark.parametrize(
        "source, expected", [("pytestmark = pytest.mark.db", True), ("pytestmark = [pytest.mark.anyio]", False)]
    )
    def test_reads_pytestmark(self, source, expected):
        assert module_marked_db(ast.parse(source)) is expected


class TestParseTestCalls:
    def test_sorts_calls_into_unit_and_database_tests_following_helpers(self):
        unit, database = parse_test_calls(TESTS)

        assert unit == {"GET /api/health"}
        assert database == {"POST /api/draw", "GET /api/items/:"}


class TestRouteCoverage:
    def test_reports_the_tests_each_route_has(self):
        text = route_coverage(BACKEND)

        assert "GET    /api/health    unit" in text
        assert "POST   /api/draw      unit, database" in text
        assert "POST   /api/drawings  unit, database" in text
        assert text.endswith("no database test calls them:\n  none")
