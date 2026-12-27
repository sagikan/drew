import random

from ..text.caption import ARTICLE_EXCEPTIONS, add_article
from .layout import COUNTS, Relation

RELATION_TEMPLATES: tuple[str, ...] = (
    "{a_first} {relation} {a_second}",
    "{first} {relation} {second}",
    "draw {a_first} {relation} {a_second}",
    "drawing of {a_first} {relation} {a_second}",
    "sketch {a_first} {relation} {a_second}",
    "{a_first} {relation} {a_second} please",
)
RELATION_WORDS: dict[Relation, tuple[str, ...]] = {
    Relation.LEFT_OF: ("left of", "to the left of", "on the left of"),
    Relation.RIGHT_OF: ("right of", "to the right of", "on the right of"),
    Relation.ABOVE: ("above", "over"),
    Relation.BELOW: ("below", "under", "beneath", "underneath"),
    Relation.NEXT_TO: ("next to", "beside", "and"),
}
COUNT_TEMPLATES: tuple[str, ...] = (
    "{count} {names}",
    "draw {count} {names}",
    "drawing of {count} {names}",
    "sketch {count} {names}",
    "{count} {names} please",
)
COUNT_WORDS: dict[int, str] = {2: "two", 3: "three"}
PLURAL_EXCEPTIONS: dict[str, str] = {
    "fish": "fish",
    "foot": "feet",
    "knife": "knives",
    "leaf": "leaves",
    "loaf": "loaves",
    "mosquito": "mosquitoes",
    "mouse": "mice",
    "potato": "potatoes",
    "sheep": "sheep",
    "snowman": "snowmen",
    "tooth": "teeth",
    "tornado": "tornadoes",
}


def pluralize(name: str) -> str:
    """Returns the plural of a subject's name, from PLURAL_EXCEPTIONS or by the regular English endings"""
    if name in PLURAL_EXCEPTIONS:
        return PLURAL_EXCEPTIONS[name]
    if name.endswith(("s", "x", "z", "ch", "sh")):
        return name + "es"
    if name.endswith("y") and name[-2] not in "aeiou":
        return name[:-1] + "ies"

    return name + "s"


def countable(name: str) -> bool:
    """Returns whether "two" or "three" of a name reads right: false for mass nouns, plurals and one-of-a-kind names"""
    return ARTICLE_EXCEPTIONS.get(name) not in ("", "the")


def relation_caption(first: list[str], second: list[str], relation: Relation, rng: random.Random) -> str:
    """Returns a random caption naming the first subject, then the relation, then the second subject"""
    x, y = rng.choice(first), rng.choice(second)
    phrasing = rng.choice(RELATION_WORDS[relation])
    template = rng.choice(RELATION_TEMPLATES)

    return template.format(first=x, a_first=add_article(x), relation=phrasing, second=y, a_second=add_article(y))


def count_caption(names: list[str], count: int, rng: random.Random) -> str:
    """Returns a random caption asking for count copies of a subject"""
    if count not in COUNT_WORDS:
        raise ValueError(f"Count {count} is not one of {COUNTS}.")

    name = pluralize(rng.choice(names))
    template = rng.choice(COUNT_TEMPLATES)

    return template.format(count=COUNT_WORDS[count], names=name)
