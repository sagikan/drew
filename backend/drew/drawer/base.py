from typing import Protocol

from pydantic import BaseModel, model_validator

from .weights import Weights

GRID_SIZE = 32
MAX_STROKES = 64
MAX_POINTS = 256

# A dot on the grid: column, then row, both from 0 to size - 1, with (0, 0) at the top left
Point = tuple[int, int]
Stroke = list[Point]


class Drawer(Protocol):
    """What every model implements: a prompt in, strokes on a size x size grid out; built with its weights' paths"""

    name: str
    weights: tuple[Weights, ...]

    def draw(self, prompt: str, size: int) -> list[Stroke]:
        """Draws the prompt as strokes on a size x size grid"""


class Drawing(BaseModel):
    """A drawing as the API sends it. Built through validation, so a model can't hand the page bad points"""

    size: int
    strokes: list[Stroke]
    model: str

    @model_validator(mode="after")
    def fits_the_grid(self) -> Drawing:
        """Checks that every point is on the grid and the drawing isn't too big to send"""
        if len(self.strokes) > MAX_STROKES:
            raise ValueError(f"A drawing has at most {MAX_STROKES} strokes.")

        for stroke in self.strokes:
            if not 1 <= len(stroke) <= MAX_POINTS:
                raise ValueError(f"A stroke has 1 to {MAX_POINTS} points.")

            for x, y in stroke:
                if not (0 <= x < self.size and 0 <= y < self.size):
                    raise ValueError(f"Point ({x}, {y}) is off the {self.size}x{self.size} grid.")

        return self
