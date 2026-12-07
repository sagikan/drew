import pytest
from pydantic import ValidationError

from drew.drawer.base import GRID_SIZE, MAX_POINTS, MAX_STROKES, Drawing


class TestDrawing:
    def test_accepts_lines_and_dots_on_the_grid(self):
        drawing = Drawing(size=GRID_SIZE, strokes=[[(0, 0), (GRID_SIZE - 1, GRID_SIZE - 1)], [(3, 3)]], model="test")

        assert drawing.strokes == [[(0, 0), (GRID_SIZE - 1, GRID_SIZE - 1)], [(3, 3)]]

    @pytest.mark.parametrize(
        "strokes",
        [
            [[(GRID_SIZE, 0)]],
            [[(0, -1)]],
            [[(0.5, 1)]],
            [[]],
            [[(0, 0)] * (MAX_POINTS + 1)],
            [[(0, 0)]] * (MAX_STROKES + 1),
        ],
    )
    def test_refuses_what_does_not_fit(self, strokes):
        with pytest.raises(ValidationError):
            Drawing(size=GRID_SIZE, strokes=strokes, model="test")
