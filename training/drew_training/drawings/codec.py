from enum import IntEnum

from .drawing import GRID_SIZE, MAX_POINTS, MAX_STROKES, GridDrawing

MAX_TOKENS = 128


type Tokens = list[int]


class SpecialToken(IntEnum):
    """The tokens that aren't grid points, numbered before the first point"""

    PAD = 0
    START = 1
    LIFT = 2
    END = 3


VOCAB_SIZE = len(SpecialToken) + GRID_SIZE * GRID_SIZE


def get_point_id(x: int, y: int) -> int:
    """Returns a grid point's token: its position read row by row, after the special tokens"""
    return len(SpecialToken) + GRID_SIZE * y + x


def get_point(point_id: int) -> tuple[int, int]:
    """Returns the grid point a point token stands for: the inverse of get_point_id"""
    point_id -= len(SpecialToken)

    return (point_id % GRID_SIZE, point_id // GRID_SIZE)


def encode(drawing: GridDrawing) -> Tokens:
    """Turns a drawing into tokens"""
    tokens = [SpecialToken.START]
    for i, stroke in enumerate(drawing):
        if i > 0:
            tokens.append(SpecialToken.LIFT)
        tokens.extend(get_point_id(x, y) for x, y in stroke)
    tokens.append(SpecialToken.END)

    return tokens


class Rejected(Exception):
    """Tokens which can't become a drawing, with the rule they break as its message"""


def decode(tokens: Tokens) -> GridDrawing:
    """Turns tokens back into a drawing, or raises Rejected with the grammar rule they break"""
    if len(tokens) < 3:
        raise Rejected("Tokens hold at least START, one point and END.")

    if tokens[0] != SpecialToken.START or tokens[-1] != SpecialToken.END:
        raise Rejected("Tokens start with START and end with END.")

    drawing = [[]]
    for token in tokens[1:-1]:
        match token:
            case SpecialToken.PAD | SpecialToken.START | SpecialToken.END:
                raise Rejected(f"{SpecialToken(token).name} can't appear between START and END.")
            case SpecialToken.LIFT:
                if not drawing[-1]:
                    raise Rejected("A stroke has at least one point before LIFT.")
                if len(drawing) == MAX_STROKES:
                    raise Rejected(f"A drawing has at most {MAX_STROKES} strokes.")
                drawing.append([])
            case point_id if 0 <= point_id < VOCAB_SIZE:
                if drawing[-1]:
                    if len(drawing[-1]) == MAX_POINTS:
                        raise Rejected(f"A stroke has at most {MAX_POINTS} points.")
                    if get_point_id(*drawing[-1][-1]) == point_id:
                        raise Rejected("A stroke never repeats a point twice in a row.")
                drawing[-1].append(get_point(point_id))
            case _:
                raise Rejected(f"Token {token} is not between 0 and {VOCAB_SIZE - 1}.")

    if not drawing[-1]:
        raise Rejected("The last stroke has at least one point before END.")

    return drawing
