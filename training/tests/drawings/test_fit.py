import pytest

from drew_training.drawings.drawing import MAX_POINTS, MAX_STROKES
from drew_training.drawings.fit import (
    Rejected,
    drop_repeats,
    fit,
    get_max_dist,
    get_perpendicular_distance,
    rdp,
    round_to_grid,
    scale_and_center,
    to_strokes,
)

WIDE = [[(0.0, 0.0), (100.0, 0.0), (100.0, 50.0)]]
WIDE_FITTED = [[(1, 8.25), (30, 8.25), (30, 22.75)]]
TALL = [[(0.0, 0.0), (0.0, 100.0), (50.0, 100.0)]]
TALL_FITTED = [[(8.25, 1), (8.25, 30), (22.75, 30)]]
LINE = [(i, 2 * i) for i in range(10)]
ZIGZAG = [(0, 0), (1, 3), (2, 0), (3, 3), (4, 0)]
L_SHAPE = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3)]
SQUARE = [(0, 0), (2, 0), (4, 0), (4, 2), (4, 4), (2, 4), (0, 4), (0, 2), (0, 0)]


def zigzag_raw(points: int) -> list[list[list[float]]]:
    """Builds a one-stroke QuickDraw doodle that zigzags through the given number of points"""
    return [[list(range(points)), [100 * (i % 2) for i in range(points)]]]


class TestToStrokes:
    def test_pairs_each_stroke_xs_with_its_ys(self):
        raw = [[[0, 10], [1, 11]], [[5], [6]]]

        assert to_strokes(raw) == [[(0, 1), (10, 11)], [(5, 6)]]

    def test_returns_no_strokes_for_an_empty_doodle(self):
        assert to_strokes([]) == []

    def test_refuses_a_stroke_whose_xs_and_ys_differ_in_length(self):
        with pytest.raises(ValueError):
            to_strokes([[[0, 1, 2], [0, 1]]])


class TestScaleAndCenter:
    @pytest.mark.parametrize(
        ("strokes", "expected"),
        [
            (WIDE, WIDE_FITTED),
            (TALL, TALL_FITTED),
            ([[(10.0, 20.0), (110.0, 70.0)]], [[(1, 8.25), (30, 22.75)]]),
        ],
    )
    def test_fills_the_longer_side_and_centers_the_shorter(self, strokes, expected):
        scaled = scale_and_center(strokes, 32, 1)

        assert scaled == [[pytest.approx(point) for point in stroke] for stroke in expected]

    def test_uses_the_given_size_and_margin(self):
        scaled = scale_and_center([[(0.0, 0.0), (3.0, 3.0)]], 10, 0)

        assert scaled == [[pytest.approx((0, 0)), pytest.approx((9, 9))]]

    def test_puts_a_doodle_of_one_spot_at_the_center_keeping_every_stroke(self):
        scaled = scale_and_center([[(7.0, 7.0)], [(7.0, 7.0)]], 32, 1)

        assert scaled == [[(15.5, 15.5)], [(15.5, 15.5)]]

    def test_returns_no_strokes_for_an_empty_doodle(self):
        assert scale_and_center([], 32, 1) == []


class TestRoundToGrid:
    def test_moves_each_point_to_its_nearest_dot(self):
        rounded = round_to_grid([[(1.4, 2.6), (29.9999, 0.2)], [(7.0, 8.0)]])

        assert rounded == [[(1, 3), (30, 0)], [(7, 8)]]

    def test_rounds_halves_to_the_even_dot(self):
        assert round_to_grid([[(2.5, 15.5)]]) == [[(2, 16)]]

    def test_returns_integers(self):
        rounded = round_to_grid([[(1.4, 2.6)]])

        assert all(isinstance(value, int) for value in rounded[0][0])


class TestDropRepeats:
    @pytest.mark.parametrize(
        ("stroke", "expected"),
        [
            ([], []),
            ([(1, 1)], [(1, 1)]),
            ([(3, 3), (3, 3), (3, 3)], [(3, 3)]),
            ([(1, 1), (1, 1), (2, 2), (2, 2), (1, 1)], [(1, 1), (2, 2), (1, 1)]),
            (ZIGZAG, ZIGZAG),
        ],
    )
    def test_keeps_one_point_of_each_run_of_equal_neighbors(self, stroke, expected):
        assert drop_repeats(stroke) == expected


class TestGetPerpendicularDistance:
    @pytest.mark.parametrize(
        ("point", "start", "end", "expected"),
        [
            ((0, 5), (0, 0), (10, 0), 5),
            ((5, 0), (0, 0), (10, 0), 0),
            ((20, 3), (0, 0), (10, 0), 3),
            ((0, 2), (0, 0), (2, 2), 2**0.5),
            ((3, 4), (0, 0), (0, 0), 5),
        ],
    )
    def test_measures_from_the_line_or_from_the_start_when_both_ends_meet(self, point, start, end, expected):
        assert get_perpendicular_distance(point, start, end) == pytest.approx(expected)


class TestGetMaxDist:
    @pytest.mark.parametrize(
        ("stroke", "expected"),
        [
            ([(0, 0), (5, 1), (10, 4), (10, 0)], (2, 4)),
            ([(0, 0), (1, 2), (2, 2), (3, 0)], (1, 2)),
            ([(0, 0), (1, 0), (2, 0)], (0, 0)),
            ([(0, 0), (5, 5)], (0, 0)),
        ],
    )
    def test_returns_the_first_farthest_inner_point_or_zero(self, stroke, expected):
        assert get_max_dist(stroke) == pytest.approx(expected)


class TestRdp:
    @pytest.mark.parametrize(
        ("stroke", "expected"),
        [
            ([], []),
            ([(5, 5)], [(5, 5)]),
            ([(0, 0), (3, 4)], [(0, 0), (3, 4)]),
            (LINE, [(0, 0), (9, 18)]),
            (ZIGZAG, ZIGZAG),
            (L_SHAPE, [(0, 0), (0, 3), (3, 3)]),
            (SQUARE, [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]),
        ],
    )
    def test_keeps_only_the_points_that_shape_the_stroke(self, stroke, expected):
        assert rdp(stroke, 0.75) == expected

    @pytest.mark.parametrize(("epsilon", "expected"), [(0.75, [(0, 0), (5, 1), (10, 0)]), (1.5, [(0, 0), (10, 0)])])
    def test_drops_a_point_closer_to_the_line_than_epsilon(self, epsilon, expected):
        assert rdp([(0, 0), (5, 1), (10, 0)], epsilon) == expected

    def test_returns_a_new_list(self):
        stroke = [(5, 5)]

        assert rdp(stroke, 0.75) is not stroke


class TestFit:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ([[[0, 100, 100], [0, 0, 50]], [[50], [25]]], [[(1, 8), (30, 8), (30, 23)], [(16, 16)]]),
            ([[[50], [25]]], [[(16, 16)]]),
            ([[[0, 50, 100], [10, 10, 10]]], [[(1, 16), (30, 16)]]),
            ([[[10, 10, 10], [0, 50, 100]]], [[(16, 1), (16, 30)]]),
            ([[[0, 100], [0, 50]], [[50, 50.4, 50.8], [25, 25.3, 25]]], [[(1, 8), (30, 23)], [(16, 16)]]),
        ],
        ids=["wider than tall", "one point", "horizontal line", "vertical line", "repeats after rounding"],
    )
    def test_fits_a_doodle_onto_the_grid(self, raw, expected):
        assert fit(raw) == expected

    def test_uses_the_given_size_and_margin(self):
        fitted = fit([[[0, 3], [0, 3]]], size=10, margin=0)

        assert fitted == [[(0, 0), (9, 9)]]

    def test_keeps_a_stroke_of_exactly_the_most_points(self):
        fitted = fit(zigzag_raw(MAX_POINTS), size=1000)

        assert len(fitted[0]) == MAX_POINTS

    @pytest.mark.parametrize(
        ("raw", "reason"),
        [
            ([], "A doodle has at least one stroke."),
            ([[[0], [0]]] * (MAX_STROKES + 1), f"A drawing has at most {MAX_STROKES} strokes."),
            ([[[0, 10], [0, 10]], [[], []]], f"A stroke has 1 to {MAX_POINTS} points."),
            (zigzag_raw(MAX_POINTS + 1), f"A stroke has 1 to {MAX_POINTS} points."),
        ],
    )
    def test_refuses_a_doodle_that_breaks_the_limits_naming_the_rule(self, raw, reason):
        with pytest.raises(Rejected) as rejected:
            fit(raw, size=1000)

        assert str(rejected.value) == reason

    def test_raises_a_value_error_not_a_rejection_for_broken_data(self):
        with pytest.raises(ValueError):
            fit([[[0, 1, 2], [0, 1]]])

    def test_leaves_the_raw_doodle_unchanged(self):
        raw = [[[0, 100, 100], [0, 0, 50]]]
        fit(raw)

        assert raw == [[[0, 100, 100], [0, 0, 50]]]
