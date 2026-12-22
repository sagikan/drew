from itertools import pairwise

import numpy as np

from .drawing import GRID_SIZE, GridDrawing, GridPoint

INK = 1
BLANK = 0
IMAGE_DTYPE = np.dtype(np.uint8)


def plot_line(start: GridPoint, end: GridPoint) -> list[GridPoint]:
    """Returns a line's grid points from start to end, both included, by Bresenham's algorithm, alike both ways round"""
    if end < start:
        return plot_line(end, start)[::-1]

    (x0, y0), (x1, y1) = start, end
    dx, sx = abs(x1 - x0), 1 if x0 < x1 else -1
    dy, sy = -abs(y1 - y0), 1 if y0 < y1 else -1
    error = dx + dy
    points = []
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * error
        if e2 >= dy:  # Step horizontally
            x0 += sx
            error += dy
        if e2 <= dx:  # Step vertically
            y0 += sy
            error += dx

    return points


def rasterize(drawing: GridDrawing, size: int = GRID_SIZE) -> np.ndarray:
    """Returns a drawing as a size × size image, read image[y, x]: INK on its lines and dots, BLANK elsewhere"""
    rasterized = np.full((size, size), BLANK, dtype=IMAGE_DTYPE)
    for stroke in drawing:
        if len(stroke) == 1:
            x, y = stroke[0]
            rasterized[y, x] = INK
            continue
        for start, end in pairwise(stroke):
            for x, y in plot_line(start, end):
                rasterized[y, x] = INK

    return rasterized
