import random

import pytest

from drew_training.drawings.check import check
from drew_training.drawings.codec import decode, encode
from drew_training.drawings.drawing import MAX_STROKES
from drew_training.drawings.fit import Rejected, fit
from drew_training.scenes.compose import compose, fit_in_box
from drew_training.scenes.layout import (
    COUNTS,
    MAX_BOX,
    MIN_BOX,
    Box,
    Relation,
    count_places,
    place_box,
    relation_places,
)

# A closed square, then a diagonal across it, in QuickDraw's [[xs], [ys]] strokes
SQUARE = [[[0, 100, 100, 0, 0], [0, 0, 100, 100, 0]], [[0, 100], [0, 100]]]
BOXES = [Box(16, 8, size) for size in range(MIN_BOX, MAX_BOX + 1)]
SEEDS = range(20)
# Three small fitted objects, as they'd sit in a scene's boxes
FIRST = [[(1, 9), (13, 9), (13, 21)], [(4, 12)]]
SECOND = [[(18, 10), (29, 22)]]
THIRD = [[(9, 18), (22, 18)], [(9, 29), (22, 29)]]
# Two objects whose strokes add up to more than a drawing may have
TOO_MANY = [[[(i % 16, 0)] for i in range(MAX_STROKES // 2 + 1)]] * 2


class TestFitInBox:
    @pytest.mark.parametrize("box", BOXES, ids=lambda box: f"{box.size} dots")
    def test_returns_the_doodle_fitted_at_the_box_size_moved_to_the_box(self, box):
        expected = [[(x + box.x, y + box.y) for x, y in stroke] for stroke in fit(SQUARE, size=box.size)]

        assert fit_in_box(SQUARE, box) == expected

    @pytest.mark.parametrize("box", BOXES, ids=lambda box: f"{box.size} dots")
    def test_fills_the_box_one_dot_in_from_its_edges(self, box):
        points = [point for stroke in fit_in_box(SQUARE, box) for point in stroke]
        xs = [x for x, _ in points]
        ys = [y for _, y in points]

        assert (min(xs), max(xs)) == (box.x + 1, box.x + box.size - 2)
        assert (min(ys), max(ys)) == (box.y + 1, box.y + box.size - 2)

    def test_keeps_every_point_on_the_grid_for_every_box_a_layout_places(self):
        layouts = [relation_places(relation, random.Random(0)) for relation in Relation] + [
            count_places(count) for count in COUNTS
        ]
        boxes = [place_box(place, random.Random(seed)) for places in layouts for place in places for seed in SEEDS]

        assert all(check(fit_in_box(SQUARE, box)) is None for box in boxes)

    def test_refuses_an_empty_doodle(self):
        with pytest.raises(Rejected):
            fit_in_box([], BOXES[0])


class TestCompose:
    def test_gives_one_object_the_tokens_encode_gives_it(self):
        tokens = compose([FIRST])

        assert tokens == encode(FIRST)

    @pytest.mark.parametrize("objects", [[FIRST, SECOND], [FIRST, SECOND, THIRD]], ids=["two", "three"])
    def test_joins_the_objects_strokes_in_order(self, objects):
        drawing = decode(compose(objects))

        assert drawing == [stroke for obj in objects for stroke in obj]

    @pytest.mark.parametrize("objects", [[FIRST, SECOND], [FIRST, SECOND, THIRD]], ids=["two", "three"])
    def test_takes_the_objects_tokens_less_one_per_join(self, objects):
        tokens = compose(objects)

        assert len(tokens) == sum(len(encode(obj)) for obj in objects) - (len(objects) - 1)

    @pytest.mark.parametrize("objects", [[], [[]]], ids=["no objects", "an object with no strokes"])
    def test_refuses_a_scene_with_no_strokes(self, objects):
        with pytest.raises(Rejected):
            compose(objects)

    def test_refuses_a_scene_with_more_strokes_than_a_drawing_may_have_however_many_tokens_it_allows(self):
        with pytest.raises(Rejected):
            compose(TOO_MANY, max_tokens=10_000)

    def test_accepts_a_scene_of_exactly_the_most_tokens(self):
        length = len(compose([FIRST, SECOND]))

        assert compose([FIRST, SECOND], max_tokens=length) == compose([FIRST, SECOND])

    def test_refuses_a_scene_over_the_most_tokens(self):
        length = len(compose([FIRST, SECOND]))

        with pytest.raises(Rejected):
            compose([FIRST, SECOND], max_tokens=length - 1)
