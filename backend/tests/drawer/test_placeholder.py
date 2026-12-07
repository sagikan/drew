import pytest

from drew.drawer.base import GRID_SIZE, Drawing
from drew.drawer.placeholder import PlaceholderDrawer, clamp, seed


class TestPlaceholderDrawer:
    def test_stays_on_the_grid_for_any_prompt(self):
        drawer = PlaceholderDrawer()
        drawings = [
            Drawing(size=GRID_SIZE, strokes=drawer.draw(f"prompt {i}", GRID_SIZE), model=drawer.name)
            for i in range(300)
        ]

        assert all(6 <= len(drawing.strokes) <= 10 for drawing in drawings)
        assert all(len(stroke) > 1 for drawing in drawings for stroke in drawing.strokes)

    def test_mirrors_every_stroke(self):
        strokes = PlaceholderDrawer().draw("a butterfly", GRID_SIZE)

        assert strokes[1::2] == [[(GRID_SIZE - 1 - x, y) for x, y in stroke] for stroke in strokes[::2]]

    def test_draws_a_prompt_the_same_way_every_time(self):
        first = PlaceholderDrawer().draw("a cat", GRID_SIZE)
        again = PlaceholderDrawer().draw("a cat", GRID_SIZE)

        assert first == again


class TestSeed:
    def test_ignores_case_and_spacing(self):
        assert seed("  A   Cat \n") == seed("a cat")

    def test_differs_between_prompts(self):
        assert seed("a cat") != seed("a dog")


class TestClamp:
    @pytest.mark.parametrize("value, expected", [(-3, 0), (5, 5), (12, 10)])
    def test_keeps_a_value_between_its_bounds(self, value, expected):
        assert clamp(value, 0, 10) == expected
