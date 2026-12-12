from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WORDS_FILE = "vocab.txt"
VECTORS_FILE = "vectors.npy"
COMMON_WORDS = 40_000
MAX_WORDS = 24
PAD_ID = 0


def tokenize(prompt: str) -> list[str]:
    """Returns a prompt's first MAX_WORDS words, lowercase and without punctuation"""
    return "".join(c if c.isalnum() else " " for c in prompt.lower()).split()[:MAX_WORDS]


def write_vocab(folder: Path, glove: Iterable[str], required: set[str], common: int = COMMON_WORDS) -> int:
    """Writes GloVe's most common words, plus the required ones, with their vectors, and returns how many"""
    missing, words, rows = set(required), [], []
    for line in glove:
        if len(words) >= common and not missing:
            break
        word, values = line.split(" ", 1)
        if tokenize(word) != [word]:  # Skip entries no prompt can produce
            continue
        if len(words) < common or word in missing:
            words.append(word)
            rows.append(np.array(values.split(), dtype=np.float16))
            missing.discard(word)

    if missing:
        raise ValueError(f"GloVe has no vector for: {', '.join(sorted(missing))}.")

    vectors = np.stack([np.zeros_like(rows[0]), *rows])
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / VECTORS_FILE, vectors)
    (folder / WORDS_FILE).write_text("\n".join(words) + "\n", encoding="utf-8", newline="\n")

    return len(words)


@dataclass(frozen=True)
class Vocab:
    """The words the model can read: each word's id is its row in the vectors"""

    ids: dict[str, int]
    vectors: np.ndarray

    def encode(self, prompt: str) -> list[int]:
        """Returns the ids of a prompt's words, skipping those outside the vocabulary"""
        return [self.ids[word] for word in tokenize(prompt) if word in self.ids]


def load_vocab(folder: Path) -> Vocab:
    """Opens a written vocabulary, or raises ValueError when its words and vectors don't match"""
    words = (folder / WORDS_FILE).read_text(encoding="utf-8").splitlines()
    vectors = np.load(folder / VECTORS_FILE)
    if len(words) + 1 != len(vectors):
        raise ValueError(
            f"The vocabulary has {len(words)} words but {len(vectors)} vectors, not one more than its words."
        )

    return Vocab(ids={word: i for i, word in enumerate(words, start=1)}, vectors=vectors)
