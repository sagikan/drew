import random

import pytest

from drew_training.drawings.drawing import GRID_SIZE
from drew_training.scenes.layout import (
    BOTTOM,
    CELL,
    COUNTS,
    LEFT,
    MAX_BOX,
    MIN_BOX,
    RIGHT,
    TOP,
    Box,
    Place,
    Relation,
    count_places,
    place_box,
    relation_places,
)

SEEDS = range(50)
# Every place a layout uses, with the top left dot of its cell
CELLS = {
    LEFT: (0, 8),
    RIGHT: (16, 8),
    TOP: (8, 0),
    BOTTOM: (8, 16),
    Place(0.25, 0.25): (0, 0),
    Place(0.75, 0.25): (16, 0),
    Place(0.5, 0.75): (8, 16),
}
# Every group of places one scene uses
LAYOUTS = [*(relation_places(relation, random.Random(0)) for relation in Relation), *map(count_places, COUNTS)]


def overlap(first: Box, second: Box) -> bool:
    """Returns whether two boxes share a dot"""
    return (
        first.x < second.x + second.size
        and second.x < first.x + first.size
        and first.y < second.y + second.size
        and second.y < first.y + first.size
    )


class TestRelationPlaces:
    @pytest.mark.parametrize(
        ("relation", "expected"),
        [
            (Relation.LEFT_OF, (LEFT, RIGHT)),
            (Relation.RIGHT_OF, (RIGHT, LEFT)),
            (Relation.ABOVE, (TOP, BOTTOM)),
            (Relation.BELOW, (BOTTOM, TOP)),
        ],
        ids=["left of", "right of", "above", "below"],
    )
    def test_places_the_first_named_subject_where_the_relation_says(self, relation, expected):
        places = relation_places(relation, random.Random(0))

        assert places == expected

    def test_puts_the_first_named_subject_higher_for_above(self):
        first, second = relation_places(Relation.ABOVE, random.Random(0))

        assert first.y < second.y

    def test_puts_next_to_subjects_side_by_side_in_either_order(self):
        orders = {relation_places(Relation.NEXT_TO, random.Random(seed)) for seed in SEEDS}

        assert orders == {(LEFT, RIGHT), (RIGHT, LEFT)}

    def test_draws_the_same_places_for_the_same_seed(self):
        first = [relation_places(Relation.NEXT_TO, random.Random(7)) for _ in SEEDS]
        second = [relation_places(Relation.NEXT_TO, random.Random(7)) for _ in SEEDS]

        assert first == second

    @pytest.mark.parametrize("relation", list(Relation))
    def test_keeps_every_place_inside_the_grid(self, relation):
        places = relation_places(relation, random.Random(0))

        assert all(0 < place.x < 1 and 0 < place.y < 1 for place in places)


class TestCountPlaces:
    def test_puts_two_side_by_side(self):
        places = count_places(2)

        assert places == (LEFT, RIGHT)

    def test_puts_three_in_a_triangle_two_on_top_one_centered_below(self):
        places = count_places(3)

        assert places == (Place(0.25, 0.25), Place(0.75, 0.25), Place(0.5, 0.75))

    @pytest.mark.parametrize("count", COUNTS)
    def test_returns_one_place_per_copy(self, count):
        places = count_places(count)

        assert len(places) == count
        assert len(set(places)) == count

    @pytest.mark.parametrize("count", [0, 1, 4])
    def test_refuses_a_count_it_has_no_layout_for(self, count):
        with pytest.raises(ValueError):
            count_places(count)


class TestPlaceBox:
    def test_gives_every_size_from_the_smallest_to_the_largest_box(self):
        sizes = {place_box(LEFT, random.Random(seed)).size for seed in SEEDS}

        assert sizes == set(range(MIN_BOX, MAX_BOX + 1))

    @pytest.mark.parametrize(("place", "cell"), CELLS.items(), ids=map(str, CELLS))
    def test_keeps_the_box_inside_the_cell_centered_on_its_place(self, place, cell):
        boxes = [place_box(place, random.Random(seed)) for seed in SEEDS]
        cell_x, cell_y = cell

        assert all(cell_x <= box.x and box.x + box.size <= cell_x + CELL for box in boxes)
        assert all(cell_y <= box.y and box.y + box.size <= cell_y + CELL for box in boxes)

    @pytest.mark.parametrize("place", CELLS, ids=map(str, CELLS))
    def test_keeps_the_box_inside_the_grid(self, place):
        boxes = [place_box(place, random.Random(seed)) for seed in SEEDS]

        assert all(box.x >= 0 and box.x + box.size <= GRID_SIZE for box in boxes)
        assert all(box.y >= 0 and box.y + box.size <= GRID_SIZE for box in boxes)

    @pytest.mark.parametrize("places", LAYOUTS, ids=[*map(str, Relation), *(f"{count} copies" for count in COUNTS)])
    def test_never_overlaps_the_boxes_of_one_scene(self, places):
        scenes = [[place_box(place, rng) for place in places] for rng in map(random.Random, SEEDS)]
        pairs = [(a, b) for boxes in scenes for i, a in enumerate(boxes) for b in boxes[i + 1 :]]

        assert not any(overlap(a, b) for a, b in pairs)

    def test_draws_the_same_box_for_the_same_seed(self):
        first = place_box(TOP, random.Random(7))
        second = place_box(TOP, random.Random(7))

        assert first == second
