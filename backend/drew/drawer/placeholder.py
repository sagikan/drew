import hashlib
import random

from .base import Stroke

# The eight compass steps between neighboring dots, in turning order
DIRECTIONS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


class PlaceholderDrawer:
    """Stands in until a trained model exists: a mirrored doodle that's the same every time for a prompt"""

    name = "placeholder"
    weights = ()

    def draw(self, prompt: str, size: int) -> list[Stroke]:
        """Walks a few pens around the left half of the grid and mirrors each walk onto the right half"""
        rng = random.Random(seed(prompt))
        margin = size // 6
        low, high = margin, size - 1 - margin
        middle = size // 2
        walks = rng.randint(3, 5)
        strokes: list[Stroke] = []

        while len(strokes) < 2 * walks:
            x, y = rng.randint(low, middle), rng.randint(low, high)
            heading = rng.randrange(len(DIRECTIONS))
            points = [(x, y)]

            for _ in range(rng.randint(3, 7)):
                heading = (heading + rng.choice((-1, 0, 0, 1))) % len(DIRECTIONS)
                dx, dy = DIRECTIONS[heading]
                step = rng.randint(1, 3)
                x, y = clamp(x + dx * step, low, middle), clamp(y + dy * step, low, high)

                if (x, y) != points[-1]:
                    points.append((x, y))

            if len(points) > 1:
                strokes.append(points)
                strokes.append([(size - 1 - px, py) for px, py in points])

        return strokes


def seed(prompt: str) -> int:
    """Turns a prompt into a seed; case and spacing don't change it"""
    normalized = " ".join(prompt.lower().split())

    return int.from_bytes(hashlib.sha256(normalized.encode()).digest()[:8], "big")


def clamp(value: int, low: int, high: int) -> int:
    """Keeps a value between two bounds"""
    return max(low, min(high, value))
