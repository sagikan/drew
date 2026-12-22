from fractions import Fraction
from itertools import pairwise, product

import numpy as np
import pytest

from drew_training.drawings.drawing import GRID_SIZE
from drew_training.drawings.raster import BLANK, IMAGE_DTYPE, INK, plot_line, rasterize

# Every pair of points on a small grid, both ways round, ties included
SMALL = 6
PAIRS = list(product(product(range(SMALL), repeat=2), repeat=2))
# One line in each octant around (10, 10), worked out by rounding the true line, which never lands on a half here
OCTANTS = [
    ((10, 10), (15, 12), [(10, 10), (11, 10), (12, 11), (13, 11), (14, 12), (15, 12)]),
    ((10, 10), (12, 15), [(10, 10), (10, 11), (11, 12), (11, 13), (12, 14), (12, 15)]),
    ((10, 10), (8, 15), [(10, 10), (10, 11), (9, 12), (9, 13), (8, 14), (8, 15)]),
    ((10, 10), (5, 12), [(10, 10), (9, 10), (8, 11), (7, 11), (6, 12), (5, 12)]),
    ((10, 10), (5, 8), [(10, 10), (9, 10), (8, 9), (7, 9), (6, 8), (5, 8)]),
    ((10, 10), (8, 5), [(10, 10), (10, 9), (9, 8), (9, 7), (8, 6), (8, 5)]),
    ((10, 10), (12, 5), [(10, 10), (10, 9), (11, 8), (11, 7), (12, 6), (12, 5)]),
    ((10, 10), (15, 8), [(10, 10), (11, 10), (12, 9), (13, 9), (14, 8), (15, 8)]),
]
STRAIGHT = {
    "rightward": ((2, 5), (6, 5), [(2, 5), (3, 5), (4, 5), (5, 5), (6, 5)]),
    "leftward": ((6, 5), (2, 5), [(6, 5), (5, 5), (4, 5), (3, 5), (2, 5)]),
    "downward": ((3, 1), (3, 4), [(3, 1), (3, 2), (3, 3), (3, 4)]),
    "upward": ((3, 4), (3, 1), [(3, 4), (3, 3), (3, 2), (3, 1)]),
    "diagonal": ((1, 1), (4, 4), [(1, 1), (2, 2), (3, 3), (4, 4)]),
    "antidiagonal": ((4, 1), (1, 4), [(4, 1), (3, 2), (2, 3), (1, 4)]),
}
CORNERS = [(0, 0), (GRID_SIZE - 1, 0), (0, GRID_SIZE - 1), (GRID_SIZE - 1, GRID_SIZE - 1)]


def inked(image: np.ndarray) -> set[tuple[int, int]]:
    """Returns the (x, y) of every inked pixel of an image read image[y, x]"""
    return {(int(x), int(y)) for y, x in zip(*np.nonzero(image == INK), strict=True)}


def distance_from_true_line(point: tuple[int, int], start: tuple[int, int], end: tuple[int, int]) -> Fraction:
    """Returns how far a point sits from the true line across its minor axis, exactly"""
    (x0, y0), (x1, y1), (x, y) = start, end, point
    dx, dy = x1 - x0, y1 - y0
    if abs(dx) >= abs(dy):
        return abs(y - (y0 + Fraction(x - x0, dx) * dy))

    return abs(x - (x0 + Fraction(y - y0, dy) * dx))


class TestPlotLine:
    def test_returns_the_single_point_when_start_and_end_are_the_same(self):
        points = plot_line((7, 3), (7, 3))

        assert points == [(7, 3)]

    @pytest.mark.parametrize(("start", "end", "expected"), STRAIGHT.values(), ids=STRAIGHT.keys())
    def test_returns_every_point_of_a_straight_line(self, start, end, expected):
        points = plot_line(start, end)

        assert points == expected

    @pytest.mark.parametrize(("start", "end", "expected"), OCTANTS, ids=[f"octant {i}" for i in range(8)])
    def test_matches_the_known_points_of_a_line_in_each_octant(self, start, end, expected):
        points = plot_line(start, end)

        assert points == expected

    def test_starts_at_start_and_ends_at_end(self):
        lines = [(start, end, plot_line(start, end)) for start, end in PAIRS]

        assert all(points[0] == start and points[-1] == end for start, end, points in lines)

    def test_steps_one_point_at_a_time_with_no_gaps(self):
        lines = [plot_line(start, end) for start, end in PAIRS]

        for points in lines:
            for (x0, y0), (x1, y1) in pairwise(points):
                assert max(abs(x1 - x0), abs(y1 - y0)) == 1

    def test_returns_one_point_per_step_along_the_major_axis(self):
        lines = [((x0, y0), (x1, y1), plot_line((x0, y0), (x1, y1))) for (x0, y0), (x1, y1) in PAIRS]

        for (x0, y0), (x1, y1), points in lines:
            assert len(points) == max(abs(x1 - x0), abs(y1 - y0)) + 1

    def test_keeps_every_point_within_half_a_cell_of_the_true_line(self):
        lines = [(start, end, plot_line(start, end)) for start, end in PAIRS if start != end]

        for start, end, points in lines:
            assert all(distance_from_true_line(point, start, end) <= Fraction(1, 2) for point in points)

    def test_returns_the_same_points_in_reverse_when_drawn_backward(self):
        lines = [(plot_line(start, end), plot_line(end, start)) for start, end in PAIRS]

        for forward, backward in lines:
            assert backward == forward[::-1]


class TestRasterize:
    @pytest.mark.parametrize("size", [GRID_SIZE, 8])
    def test_returns_a_blank_square_image_of_the_given_size(self, size):
        image = rasterize([], size)

        assert image.shape == (size, size)
        assert image.dtype == IMAGE_DTYPE
        assert np.all(image == BLANK)

    def test_inks_a_one_point_stroke_as_one_pixel(self):
        image = rasterize([[(3, 7)]])

        assert inked(image) == {(3, 7)}

    def test_reads_the_image_as_rows_of_y_then_columns_of_x(self):
        image = rasterize([[(2, 5), (6, 5)]])

        assert np.all(image[5, 2:7] == INK)
        assert inked(image) == {(x, 5) for x in range(2, 7)}

    def test_inks_the_line_between_each_two_consecutive_points_of_a_stroke(self):
        image = rasterize([[(0, 0), (4, 0), (4, 3)]])

        assert inked(image) == {(x, 0) for x in range(5)} | {(4, y) for y in range(4)}

    def test_inks_the_points_plot_line_returns(self):
        image = rasterize([[start, end] for start, end, _ in OCTANTS])

        assert inked(image) == {point for _, _, points in OCTANTS for point in points}

    def test_leaves_the_gap_between_two_strokes_blank(self):
        image = rasterize([[(0, 0), (2, 0)], [(5, 0), (7, 0)]])

        assert np.all(image[0, 3:5] == BLANK)

    def test_inks_with_only_ink_and_blank_values(self):
        image = rasterize([[(0, 0), (31, 31)], [(31, 0), (0, 31)], [(16, 16)]])

        assert set(np.unique(image).tolist()) == {BLANK, INK}

    def test_inks_the_corners_of_the_grid(self):
        image = rasterize([[corner] for corner in CORNERS])

        assert inked(image) == set(CORNERS)
