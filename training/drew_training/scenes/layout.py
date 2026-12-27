import random
from dataclasses import dataclass
from enum import StrEnum

from ..drawings.drawing import GRID_SIZE

COUNTS = (2, 3)
CELL = GRID_SIZE // 2
MIN_BOX = CELL - 2
MAX_BOX = CELL


class Relation(StrEnum):
    """A way two subjects can stand that a drawing on the grid can show, named by its words"""

    LEFT_OF = "left of"
    RIGHT_OF = "right of"
    ABOVE = "above"
    BELOW = "below"
    NEXT_TO = "next to"


@dataclass(frozen=True)
class Place:
    """Where an object's center goes, as fractions of the grid's width and height from its top left corner"""

    x: float
    y: float


@dataclass(frozen=True)
class Box:
    """A square of the grid that one object is fitted into: its top left dot and its side, in dots"""

    x: int
    y: int
    size: int


LEFT = Place(0.25, 0.5)
RIGHT = Place(0.75, 0.5)
TOP = Place(0.5, 0.25)
BOTTOM = Place(0.5, 0.75)


def relation_places(relation: Relation, rng: random.Random) -> tuple[Place, Place]:
    """Returns where the first-named subject goes, then the second-named, for a relation"""
    match relation:
        case Relation.LEFT_OF:
            return (LEFT, RIGHT)
        case Relation.RIGHT_OF:
            return (RIGHT, LEFT)
        case Relation.ABOVE:
            return (TOP, BOTTOM)
        case Relation.BELOW:
            return (BOTTOM, TOP)
        case Relation.NEXT_TO:
            return rng.choice(((LEFT, RIGHT), (RIGHT, LEFT)))


def count_places(count: int) -> tuple[Place, ...]:
    """Returns where each copy of a subject goes, for a count in COUNTS"""
    match count:
        case 2:
            return (LEFT, RIGHT)
        case 3:
            return (Place(0.25, 0.25), Place(0.75, 0.25), Place(0.5, 0.75))
        case _:
            raise ValueError(f"Count {count} is not one of {COUNTS}.")


def place_box(place: Place, rng: random.Random) -> Box:
    """Returns a box of random size at a random spot inside the half-grid cell centered on a place"""
    size = rng.randint(MIN_BOX, MAX_BOX)
    x = round(place.x * GRID_SIZE - CELL / 2) + rng.randint(0, CELL - size)
    y = round(place.y * GRID_SIZE - CELL / 2) + rng.randint(0, CELL - size)

    return Box(x, y, size)
