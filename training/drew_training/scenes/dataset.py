import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from typing import Any

import numpy as np

from ..drawings.codec import MAX_TOKENS, VOCAB_SIZE, Tokens
from ..drawings.dataset import INDEX_FILE, MAX_SUBJECTS, META_FILE, TOKEN_DTYPE, TOKENS_FILE
from ..drawings.drawing import GRID_SIZE
from ..drawings.fit import EPSILON, MARGIN, RawStroke, Rejected
from .caption import count_caption, countable, relation_caption
from .compose import compose, fit_in_box
from .layout import COUNTS, MAX_BOX, MIN_BOX, Relation, count_places, place_box, relation_places

SCENE_INDEX_DTYPE = np.dtype(
    [("start", "<i8"), ("length", "<u2"), ("first", "<u2"), ("second", "<u2"), ("layout", "u1")]
)
LAYOUTS: tuple[Relation | int, ...] = (*Relation, *COUNTS)
HELD_OUT_SHARE = 0.05
MAX_ATTEMPTS = 1000

type Pools = Mapping[str, Sequence[list[RawStroke]]]


@dataclass(frozen=True)
class Scene:
    """A scene ready to write: its layout, its subjects in caption order (the same one twice for a count) and tokens"""

    layout: Relation | int
    first: str
    second: str
    tokens: Tokens


def held_out(first: str, second: str, layout: Relation | int) -> bool:
    """Returns whether a picture of two subjects is kept out of training, to test pairs the model has never seen"""
    match layout:
        case Relation.LEFT_OF | Relation.RIGHT_OF | Relation.NEXT_TO:
            axis = "row"
        case Relation.ABOVE | Relation.BELOW:
            axis = "column"
        case _:
            axis = f"count {layout}"
    low, high = sorted((first, second))
    key = f"{axis}|{low}|{high}".encode()
    fraction = int.from_bytes(blake2b(key, digest_size=8).digest()) / 2**64

    return fraction < HELD_OUT_SHARE


def sample_scene(pools: Pools, countable_subjects: Sequence[str], rng: random.Random, held: bool = False) -> Scene:
    """Returns a random scene of doodles from the pools, held out of training or not as asked"""
    subjects = list(pools)
    for _ in range(MAX_ATTEMPTS):
        layout = rng.choice(LAYOUTS)
        if isinstance(layout, Relation):
            first, second = rng.sample(subjects, 2)
            places = relation_places(layout, rng)
            doodles = [rng.choice(pools[first]), rng.choice(pools[second])]
        else:
            first = second = rng.choice(countable_subjects)
            places = count_places(layout)
            doodles = rng.sample(pools[first], layout)
        if held_out(first, second, layout) != held:
            continue
        try:
            drawings = [
                fit_in_box(doodle, place_box(place, rng)) for doodle, place in zip(doodles, places, strict=True)
            ]
            tokens = compose(drawings)
        except Rejected:
            continue

        return Scene(layout, first, second, tokens)

    raise RuntimeError(f"No scene in {MAX_ATTEMPTS} attempts.")


def write_scenes(
    folder: Path,
    pools: Pools,
    countable_subjects: Sequence[str],
    scenes: int,
    rng: random.Random,
    held: bool = False,
) -> dict[str, Any]:
    """Writes scenes' tokens back to back, with an index of their layouts and subjects, and returns the meta"""
    subjects = list(pools)
    if len(subjects) > MAX_SUBJECTS:
        raise ValueError(f"A dataset has at most {MAX_SUBJECTS} subjects.")

    numbers = {subject: i for i, subject in enumerate(subjects)}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / META_FILE).unlink(missing_ok=True)
    rows = []
    layouts = Counter()
    start = 0
    with (folder / TOKENS_FILE).open("wb") as tokens_file:
        for _ in range(scenes):
            scene = sample_scene(pools, countable_subjects, rng, held)
            np.asarray(scene.tokens, dtype=TOKEN_DTYPE).tofile(tokens_file)
            layout = LAYOUTS.index(scene.layout)
            rows.append((start, len(scene.tokens), numbers[scene.first], numbers[scene.second], layout))
            layouts[str(scene.layout)] += 1
            start += len(scene.tokens)

    np.save(folder / INDEX_FILE, np.array(rows, dtype=SCENE_INDEX_DTYPE))
    meta = {
        "subjects": subjects,
        "drawings": len(rows),
        "tokens": start,
        "grid_size": GRID_SIZE,
        "vocab_size": VOCAB_SIZE,
        "max_tokens": MAX_TOKENS,
        "fit": {"margin": MARGIN, "epsilon": EPSILON},
        "layouts": [str(layout) for layout in LAYOUTS],
        "held": held,
        "boxes": [MIN_BOX, MAX_BOX],
        "counts": {str(layout): layouts[str(layout)] for layout in LAYOUTS},
    }
    # Written last, so a run that stops halfway leaves no meta and load_dataset refuses the files
    (folder / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return meta


def scene_caption(layout: Relation | int, first: list[str], second: list[str], rng: random.Random) -> str:
    """Returns a random caption for a scene, from its layout and its subjects' names"""
    return (
        relation_caption(first, second, layout, rng)
        if isinstance(layout, Relation)
        else count_caption([subject for subject in first if countable(subject)], layout, rng)
    )
