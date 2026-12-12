import pytest

from drew_training.drawings.codec import Rejected, SpecialToken, decode, encode, get_point, get_point_id
from drew_training.drawings.drawing import GRID_SIZE, MAX_POINTS, MAX_STROKES

PAD, START, LIFT, END = SpecialToken.PAD, SpecialToken.START, SpecialToken.LIFT, SpecialToken.END
FIRST_ID = len(SpecialToken)
LAST_ID = FIRST_ID + GRID_SIZE * GRID_SIZE - 1
ALL_POINTS = [(x, y) for y in range(GRID_SIZE) for x in range(GRID_SIZE)]
POINT = get_point_id(1, 1)
LINE_AND_DOT = [[(0, 0), (GRID_SIZE - 1, GRID_SIZE - 1)], [(3, 3)]]
LINE_AND_DOT_TOKENS = [START, 4, 1027, LIFT, 103, END]
MOST_STROKES = [[(0, 0)]] * MAX_STROKES
LONGEST_STROKE = [[(i % 2, 0) for i in range(MAX_POINTS)]]
POINT_IDS = [((0, 0), 4), ((1, 0), 5), ((GRID_SIZE - 1, 0), 35), ((0, 1), 36), ((3, 3), 103), ((31, 31), 1027)]


class TestSpecialToken:
    def test_numbers_the_special_tokens_from_zero(self):
        assert [(token.name, token.value) for token in SpecialToken] == [
            ("PAD", 0),
            ("START", 1),
            ("LIFT", 2),
            ("END", 3),
        ]


class TestGetPointId:
    @pytest.mark.parametrize(("point", "expected"), POINT_IDS)
    def test_reads_the_grid_row_by_row_after_the_special_tokens(self, point, expected):
        assert get_point_id(*point) == expected

    def test_gives_every_grid_point_its_own_id_after_the_special_tokens(self):
        ids = [get_point_id(x, y) for x, y in ALL_POINTS]

        assert sorted(ids) == list(range(FIRST_ID, LAST_ID + 1))


class TestGetPoint:
    @pytest.mark.parametrize(("expected", "point_id"), POINT_IDS)
    def test_finds_the_grid_point_of_an_id(self, expected, point_id):
        assert get_point(point_id) == expected

    def test_undoes_get_point_id_for_every_grid_point(self):
        assert [get_point(get_point_id(x, y)) for x, y in ALL_POINTS] == ALL_POINTS


class TestEncode:
    @pytest.mark.parametrize(
        ("drawing", "expected"),
        [
            (LINE_AND_DOT, LINE_AND_DOT_TOKENS),
            ([[(5, 0)]], [START, 9, END]),
            ([[(0, 0)], [(1, 0)], [(2, 0)]], [START, 4, LIFT, 5, LIFT, 6, END]),
        ],
        ids=["line and dot", "one dot", "three dots"],
    )
    def test_writes_start_the_points_with_lift_between_strokes_then_end(self, drawing, expected):
        assert encode(drawing) == expected

    def test_writes_only_start_and_end_for_an_empty_drawing(self):
        assert encode([]) == [START, END]


class TestDecode:
    @pytest.mark.parametrize(
        ("tokens", "expected"),
        [
            (LINE_AND_DOT_TOKENS, LINE_AND_DOT),
            ([START, 9, END], [[(5, 0)]]),
            ([START, POINT, LIFT, POINT, END], [[(1, 1)], [(1, 1)]]),
        ],
        ids=["line and dot", "one dot", "a stroke starting where the last one ended"],
    )
    def test_reads_tokens_back_into_strokes(self, tokens, expected):
        assert decode(tokens) == expected

    @pytest.mark.parametrize(
        "drawing",
        [LINE_AND_DOT, MOST_STROKES, LONGEST_STROKE, [[(0, 0), (GRID_SIZE - 1, 0), (0, 0)]]],
        ids=["line and dot", "most strokes", "longest stroke", "a stroke that returns to its start"],
    )
    def test_undoes_encode(self, drawing):
        assert decode(encode(drawing)) == drawing

    @pytest.mark.parametrize(
        ("tokens", "reason"),
        [
            ([], "Tokens hold at least START, one point and END."),
            ([START, END], "Tokens hold at least START, one point and END."),
            ([POINT, POINT, END], "Tokens start with START and end with END."),
            ([START, POINT, POINT + 1], "Tokens start with START and end with END."),
            ([START, POINT, PAD, END], "PAD can't appear between START and END."),
            ([START, POINT, START, POINT, END], "START can't appear between START and END."),
            ([START, POINT, END, POINT, END], "END can't appear between START and END."),
            ([START, LIFT, POINT, END], "A stroke has at least one point before LIFT."),
            ([START, POINT, LIFT, LIFT, POINT, END], "A stroke has at least one point before LIFT."),
            ([START, POINT, LIFT, END], "The last stroke has at least one point before END."),
            (encode([[(0, 0)]] * (MAX_STROKES + 1)), f"A drawing has at most {MAX_STROKES} strokes."),
            (encode([[(i % 2, 0) for i in range(MAX_POINTS + 1)]]), f"A stroke has at most {MAX_POINTS} points."),
            ([START, POINT, POINT, END], "A stroke never repeats a point twice in a row."),
            ([START, LAST_ID + 1, END], f"Token {LAST_ID + 1} is not between 0 and {LAST_ID}."),
            ([START, -1, END], f"Token -1 is not between 0 and {LAST_ID}."),
        ],
        ids=[
            "no tokens",
            "no points",
            "no start",
            "no end",
            "pad inside",
            "start inside",
            "tokens after end",
            "lift first",
            "two lifts",
            "lift last",
            "too many strokes",
            "too many points",
            "repeated point",
            "id past the grid",
            "negative id",
        ],
    )
    def test_refuses_tokens_that_break_the_grammar_naming_the_rule(self, tokens, reason):
        with pytest.raises(Rejected) as rejected:
            decode(tokens)

        assert str(rejected.value) == reason
