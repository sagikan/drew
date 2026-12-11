from .drawing import GRID_SIZE, MAX_POINTS, MAX_STROKES


def is_point(value: object) -> bool:
    """Checks that a value is a pair of integers, as a tuple or a list"""
    return (
        isinstance(value, tuple | list)
        and len(value) == 2
        and all(isinstance(n, int) and not isinstance(n, bool) for n in value)
    )


def check(strokes: object, size: int = GRID_SIZE) -> str | None:
    """Returns the first rule of the API's Drawing that the strokes break, or None when they pass"""
    if not isinstance(strokes, tuple | list):
        return "A drawing is a list of strokes."

    if len(strokes) > MAX_STROKES:
        return f"A drawing has at most {MAX_STROKES} strokes."

    for stroke in strokes:
        if not isinstance(stroke, tuple | list):
            return "A stroke is a list of points."

        if not 1 <= len(stroke) <= MAX_POINTS:
            return f"A stroke has 1 to {MAX_POINTS} points."

        for point in stroke:
            if not is_point(point):
                return f"{point!r} is not a pair of integers."

            x, y = point
            if not (0 <= x < size and 0 <= y < size):
                return f"Point ({x}, {y}) is off the {size}x{size} grid."

    return None
