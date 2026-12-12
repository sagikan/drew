import random
import tomllib
from pathlib import Path

TEMPLATES: tuple[str, ...] = (
    "{name}",
    "{a_name}",
    "the {name}",
    "draw {a_name}",
    "drawing of {a_name}",
    "sketch {a_name}",
    "{name} please",
)
ARTICLE_EXCEPTIONS: dict[str, str] = {}


def add_article(name: str) -> str:
    """Returns a name with "a" or "an" before it"""
    article = ARTICLE_EXCEPTIONS.get(name, "an" if name[0] in "aeiou" else "a")

    return f"{article} {name}"


def templatize(template: str, name: str) -> str:
    """Returns the caption a template makes of a name"""
    return template.format(name=name, a_name=add_article(name))


def load_names(path: Path) -> dict[str, list[str]]:
    """Returns each subject's names from a names file"""
    with path.open("rb") as file:
        return tomllib.load(file)["names"]


def sample_caption(names: list[str], rng: random.Random) -> str:
    """Returns a random caption for a subject, from one of its names and one of the templates"""
    return templatize(rng.choice(TEMPLATES), rng.choice(names))
