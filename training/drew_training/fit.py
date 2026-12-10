from math import hypot, inf

from .check import GRID_SIZE, MAX_STROKES, check

MARGIN = 1
EPSILON = 0.75


type Point = tuple[float, float]
type Stroke = list[Point]
type GridPoint = tuple[int, int]
type GridStroke = list[GridPoint]
type RawStroke = list[list[float]]


def to_strokes(raw: list[RawStroke]) -> list[Stroke]:
    """Turns QuickDraw's [[xs], [ys]] strokes into lists of (x, y) points"""
    return [[(x, y) for x, y in zip(xs, ys, strict=True)] for xs, ys in raw]


def scale_and_center(strokes: list[Stroke], size: int, margin: int) -> list[Stroke]:
    """Scales a doodle by one factor to fill the grid inside the margin, centered on its shorter side"""
    min_x = min_y = inf
    max_x = max_y = -inf
    for stroke in strokes:
        for x, y in stroke:
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x)
            max_y = max(max_y, y)

    w, h = max_x - min_x, max_y - min_y
    span = size - 1 - margin * 2
    factor = span / max(w, h) if max(w, h) > 0 else 0
    offset_x = margin + (span - w * factor) / 2
    offset_y = margin + (span - h * factor) / 2

    return [
        [((x - min_x) * factor + offset_x, (y - min_y) * factor + offset_y) for x, y in stroke] for stroke in strokes
    ]


def round_to_grid(strokes: list[Stroke]) -> list[GridStroke]:
    """Moves every point to its nearest grid dot"""
    return [[(round(x), round(y)) for x, y in stroke] for stroke in strokes]


def drop_repeats(stroke: GridStroke) -> GridStroke:
    """Drops each point that equals the one before it"""
    if not stroke:
        return []

    no_repeats = [stroke[0]]
    for point in stroke[1:]:
        if point != no_repeats[-1]:
            no_repeats.append(point)

    return no_repeats


def get_perpendicular_distance(point: GridPoint, start: GridPoint, end: GridPoint) -> float:
    """Returns how far a point lies from the line through start and end, or from start when they're the same point"""
    xa, ya = start
    xb, yb = end
    a = ya - yb
    b = xb - xa
    if (a, b) == (0, 0):
        return hypot(point[0] - xa, point[1] - ya)

    c = xa * yb - xb * ya

    return abs(a * point[0] + b * point[1] + c) / hypot(a, b)


def get_max_dist(stroke: GridStroke) -> tuple[int, float]:
    """Returns the index and distance of the inner point farthest from the line between a stroke's ends, or (0, 0)"""
    max_d = max_d_idx = 0
    start, end = stroke[0], stroke[-1]
    for i in range(1, len(stroke) - 1):
        d = get_perpendicular_distance(stroke[i], start, end)
        if d > max_d:
            max_d = d
            max_d_idx = i

    return max_d_idx, max_d


def rdp(stroke: GridStroke, epsilon: float) -> GridStroke:
    """Simplifies a stroke with Ramer–Douglas–Peucker, keeping its first and last points"""
    if len(stroke) < 3:
        return list(stroke)

    max_d_idx, max_d = get_max_dist(stroke)
    if max_d > epsilon:
        a = rdp(stroke[: max_d_idx + 1], epsilon)
        b = rdp(stroke[max_d_idx:], epsilon)

        return a + b[1:]

    return [stroke[0], stroke[-1]]


class Rejected(Exception):
    """A doodle that can't become a drawing, with the rule it breaks as its message"""


def fit(
    raw: list[RawStroke], size: int = GRID_SIZE, margin: int = MARGIN, epsilon: float = EPSILON
) -> list[GridStroke]:
    """Fits a QuickDraw doodle onto the grid, or raises Rejected with the rule it breaks"""
    if not raw:
        raise Rejected("A doodle has at least one stroke.")

    if len(raw) > MAX_STROKES:
        raise Rejected(f"A drawing has at most {MAX_STROKES} strokes.")

    fitted = [
        rdp(drop_repeats(stroke), epsilon) for stroke in round_to_grid(scale_and_center(to_strokes(raw), size, margin))
    ]
    problem = check(fitted, size)
    if problem is not None:
        raise Rejected(problem)

    return fitted
