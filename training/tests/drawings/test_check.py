import re
from pathlib import Path

import pytest

from drew_training.drawings.check import check, is_point
from drew_training.drawings.drawing import GRID_SIZE, MAX_POINTS, MAX_STROKES

BACKEND_BASE = Path(__file__).parents[3] / "backend" / "drew" / "drawer" / "base.py"
LINE_AND_DOT = [[(0, 0), (GRID_SIZE - 1, GRID_SIZE - 1)], [(3, 3)]]


def backend_limit(name: str) -> int:
    """Reads a limit's value from the API's drawing format"""
    match = re.search(rf"^{name} = (\d+)$", BACKEND_BASE.read_text(), re.MULTILINE)

    return int(match.group(1))


class TestIsPoint:
    @pytest.mark.parametrize("value", [(0, 0), [3, 4], (-1, 99)])
    def test_accepts_a_pair_of_integers(self, value):
        assert is_point(value)

    @pytest.mark.parametrize("value", [(1,), (1, 2, 3), (0.5, 1), (1.0, 2), (True, 0), ("1", "2"), 5, None])
    def test_refuses_anything_else(self, value):
        assert not is_point(value)


class TestCheck:
    @pytest.mark.parametrize(
        "strokes",
        [
            LINE_AND_DOT,
            [],
            [[[0, 0], [5, 5]]],
            [[(0, 0)] * MAX_POINTS],
            [[(0, 0)]] * MAX_STROKES,
        ],
    )
    def test_passes_a_drawing_the_api_accepts(self, strokes):
        assert check(strokes) is None

    @pytest.mark.parametrize(
        ("strokes", "problem"),
        [
            ("strokes", "A drawing is a list of strokes."),
            ([[(0, 0)]] * (MAX_STROKES + 1), f"A drawing has at most {MAX_STROKES} strokes."),
            ([5], "A stroke is a list of points."),
            ([[]], f"A stroke has 1 to {MAX_POINTS} points."),
            ([[(0, 0)] * (MAX_POINTS + 1)], f"A stroke has 1 to {MAX_POINTS} points."),
            ([[(0.5, 1)]], "(0.5, 1) is not a pair of integers."),
            ([[(GRID_SIZE, 0)]], f"Point ({GRID_SIZE}, 0) is off the {GRID_SIZE}x{GRID_SIZE} grid."),
            ([[(0, -1)]], f"Point (0, -1) is off the {GRID_SIZE}x{GRID_SIZE} grid."),
        ],
    )
    def test_names_the_first_rule_the_drawing_breaks(self, strokes, problem):
        assert check(strokes) == problem

    def test_checks_against_the_given_size(self):
        strokes = [[(9, 9), (10, 10)]]

        assert check(strokes, size=10) == "Point (10, 10) is off the 10x10 grid."
        assert check(strokes, size=11) is None

    @pytest.mark.parametrize(
        ("name", "value"), [("GRID_SIZE", GRID_SIZE), ("MAX_STROKES", MAX_STROKES), ("MAX_POINTS", MAX_POINTS)]
    )
    def test_uses_the_same_limits_as_the_api(self, name, value):
        assert backend_limit(name) == value
