import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from typing import Any

import numpy as np

from .codec import MAX_TOKENS, VOCAB_SIZE, Tokens, encode
from .drawing import GRID_SIZE
from .fit import EPSILON, MARGIN, Rejected, fit

TOKENS_FILE = "tokens.bin"
INDEX_FILE = "index.npy"
META_FILE = "meta.json"
SPLIT_FILE = "split.npy"
PARTS = ("train", "validation", "test")
PART_ENDS = (0.95, 0.975)
TOKEN_DTYPE = np.dtype("<u2")
INDEX_DTYPE = np.dtype([("start", "<i8"), ("length", "<u2"), ("subject", "<u2"), ("key_id", "<u8")])
MAX_SUBJECTS = np.iinfo(INDEX_DTYPE["subject"]).max + 1


class Skipped(Exception):
    """A doodle left out of the dataset, with the reason as its message"""


def tokenize(doodle: dict[str, Any], max_tokens: int = MAX_TOKENS) -> Tokens:
    """Returns the tokens of a recognized doodle once fitted, or raises Skipped with why it's left out"""
    if not doodle["recognized"]:
        raise Skipped("unrecognized")

    try:
        drawing = fit(doodle["drawing"])
    except Rejected as error:
        raise Skipped(f"rejected by fit: {error}") from error

    tokens = encode(drawing)
    if len(tokens) > max_tokens:
        raise Skipped(f"over {max_tokens} tokens")

    return tokens


def write_dataset(folder: Path, doodles: Mapping[str, Iterable[str]], max_tokens: int = MAX_TOKENS) -> dict[str, Any]:
    """Writes every kept doodle's tokens back to back, one subject after another, with an index, and returns the meta"""
    subjects = list(doodles)
    if len(subjects) > MAX_SUBJECTS:
        raise ValueError(f"A dataset has at most {MAX_SUBJECTS} subjects.")

    folder.mkdir(parents=True, exist_ok=True)
    (folder / META_FILE).unlink(missing_ok=True)
    (folder / SPLIT_FILE).unlink(missing_ok=True)

    counts = {}
    index_parts = []
    start = 0
    with (folder / TOKENS_FILE).open("wb") as tokens_file:
        for i, subject in enumerate(subjects):
            rows = []
            skipped = Counter()
            for line in doodles[subject]:
                doodle = json.loads(line)
                try:
                    tokens = tokenize(doodle, max_tokens)
                except Skipped as reason:
                    skipped[str(reason)] += 1
                    continue
                np.asarray(tokens, dtype=TOKEN_DTYPE).tofile(tokens_file)
                rows.append((start, len(tokens), i, int(doodle["key_id"])))
                start += len(tokens)
            index_parts.append(np.array(rows, dtype=INDEX_DTYPE))
            counts[subject] = {"kept": len(rows), "skipped": dict(skipped.most_common())}

    index = np.concatenate(index_parts) if index_parts else np.empty(0, dtype=INDEX_DTYPE)
    np.save(folder / INDEX_FILE, index)
    meta = {
        "subjects": subjects,
        "drawings": len(index),
        "tokens": start,
        "grid_size": GRID_SIZE,
        "vocab_size": VOCAB_SIZE,
        "max_tokens": max_tokens,
        "fit": {"margin": MARGIN, "epsilon": EPSILON},
        "counts": counts,
    }
    (folder / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return meta


@dataclass(frozen=True)
class Dataset:
    """A written dataset: its tokens stay on disk and are read only where used"""

    tokens: np.ndarray
    index: np.ndarray
    subjects: list[str]
    meta: dict[str, Any]

    def sequence(self, i: int) -> np.ndarray:
        """Returns the tokens of the i-th drawing, as 16-bit integers read from disk"""
        row = self.index[i]

        return self.tokens[row["start"] : row["start"] + row["length"]]


def load_dataset(folder: Path) -> Dataset:
    """Opens a written dataset without reading its tokens, or raises ValueError when it doesn't fit this code"""
    meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    if meta["grid_size"] != GRID_SIZE or meta["vocab_size"] != VOCAB_SIZE:
        raise ValueError(
            f"The dataset is for a {meta['grid_size']}x{meta['grid_size']} grid and {meta['vocab_size']} tokens, "
            f"not {GRID_SIZE}x{GRID_SIZE} and {VOCAB_SIZE}."
        )

    if meta["max_tokens"] > MAX_TOKENS:
        raise ValueError(f"The dataset holds sequences of up to {meta['max_tokens']} tokens, over {MAX_TOKENS}.")

    tokens_path = folder / TOKENS_FILE
    written = tokens_path.stat().st_size // TOKEN_DTYPE.itemsize
    if written != meta["tokens"]:
        raise ValueError(f"The tokens file holds {written} tokens, not the {meta['tokens']} its meta records.")

    index = np.load(folder / INDEX_FILE)
    if len(index) != meta["drawings"]:
        raise ValueError(f"The index holds {len(index)} drawings, not the {meta['drawings']} its meta records.")

    tokens = np.memmap(tokens_path, dtype=TOKEN_DTYPE, mode="r") if written else np.empty(0, dtype=TOKEN_DTYPE)

    return Dataset(tokens=tokens, index=index, subjects=meta["subjects"], meta=meta)


def assign_parts(key_ids: Iterable[int]) -> np.ndarray:
    """Returns each drawing's part of the split as its number in PARTS, decided by a hash of its key_id alone"""
    hashes = [int.from_bytes(blake2b(int(key_id).to_bytes(8, "little"), digest_size=8).digest()) for key_id in key_ids]
    fractions = np.array(hashes, dtype=np.float64) / 2**64

    return np.searchsorted(PART_ENDS, fractions, side="right").astype(np.uint8)


def write_split(folder: Path) -> dict[str, int]:
    """Saves which part of the split each drawing of a written dataset belongs to, and returns each part's size"""
    parts = assign_parts(load_dataset(folder).index["key_id"])
    np.save(folder / SPLIT_FILE, parts)

    return {name: int(np.count_nonzero(parts == p)) for p, name in enumerate(PARTS)}


def load_split(folder: Path) -> dict[str, np.ndarray]:
    """Returns the drawing numbers of each part of a dataset's saved split, or raises ValueError when it doesn't fit"""
    parts = np.load(folder / SPLIT_FILE)
    drawings = json.loads((folder / META_FILE).read_text(encoding="utf-8"))["drawings"]
    if len(parts) != drawings:
        raise ValueError(f"The split covers {len(parts)} drawings, not the dataset's {drawings}.")

    return {name: np.flatnonzero(parts == p) for p, name in enumerate(PARTS)}
