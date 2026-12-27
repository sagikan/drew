import random
from pathlib import Path

import pytest

from drew_training.scenes.caption import (
    COUNT_TEMPLATES,
    COUNT_WORDS,
    PLURAL_EXCEPTIONS,
    RELATION_TEMPLATES,
    RELATION_WORDS,
    count_caption,
    countable,
    pluralize,
    relation_caption,
)
from drew_training.scenes.layout import COUNTS, Relation
from drew_training.text import caption
from drew_training.text.caption import ARTICLE_EXCEPTIONS, load_names

NAMES = load_names(Path(caption.__file__).parent / "names.toml")
SUBJECT_NAMES = {name for names in NAMES.values() for name in names}
SEEDS = range(500)
UNCOUNTABLE = sorted(name for name, article in ARTICLE_EXCEPTIONS.items() if article in ("", "the"))


class TestPluralize:
    @pytest.mark.parametrize(
        ("name", "plural"),
        [
            ("cat", "cats"),
            ("key", "keys"),
            ("tv", "tvs"),
            ("bus", "buses"),
            ("ax", "axes"),
            ("sax", "saxes"),
            ("waltz", "waltzes"),
            ("bench", "benches"),
            ("toothbrush", "toothbrushes"),
            ("butterfly", "butterflies"),
        ],
    )
    def test_adds_the_regular_ending(self, name: str, plural: str) -> None:
        result = pluralize(name)

        assert result == plural

    @pytest.mark.parametrize(
        ("name", "plural"),
        [("hot air balloon", "hot air balloons"), ("school bus", "school buses"), ("wine glass", "wine glasses")],
    )
    def test_pluralizes_the_last_word_of_a_longer_name(self, name: str, plural: str) -> None:
        result = pluralize(name)

        assert result == plural

    @pytest.mark.parametrize(("name", "plural"), PLURAL_EXCEPTIONS.items())
    def test_uses_the_exception_when_there_is_one(self, name: str, plural: str) -> None:
        result = pluralize(name)

        assert result == plural

    def test_lists_exceptions_only_for_subject_names(self) -> None:
        unknown = PLURAL_EXCEPTIONS.keys() - SUBJECT_NAMES

        assert not unknown


class TestCountable:
    @pytest.mark.parametrize("name", UNCOUNTABLE)
    def test_refuses_names_that_take_no_article_or_the(self, name: str) -> None:
        result = countable(name)

        assert not result

    @pytest.mark.parametrize("name", ["cat", "hot air balloon", "hourglass", "ufo"])
    def test_accepts_names_that_take_a_or_an(self, name: str) -> None:
        result = countable(name)

        assert result


class TestRelationCaption:
    @pytest.mark.parametrize("relation", list(Relation))
    def test_gives_every_template_and_phrasing_and_nothing_else(self, relation: Relation) -> None:
        expected = {
            template.format(first="cat", a_first="a cat", second="apple", a_second="an apple", relation=phrasing)
            for template in RELATION_TEMPLATES
            for phrasing in RELATION_WORDS[relation]
        }
        captions = {relation_caption(["cat"], ["apple"], relation, random.Random(seed)) for seed in SEEDS}

        assert captions == expected

    @pytest.mark.parametrize("relation", list(Relation))
    def test_names_the_first_subject_before_the_second(self, relation: Relation) -> None:
        captions = [relation_caption(["cat"], ["apple"], relation, random.Random(seed)) for seed in SEEDS]

        assert all(caption.index("cat") < caption.index("apple") for caption in captions)

    def test_picks_among_each_subjects_names(self) -> None:
        captions = [
            relation_caption(["cat", "kitten"], ["tree", "oak"], Relation.ABOVE, random.Random(seed)) for seed in SEEDS
        ]
        words = {word for caption in captions for word in caption.split()}

        assert {"cat", "kitten", "tree", "oak"} <= words

    def test_gives_the_same_caption_for_the_same_seed(self) -> None:
        first = relation_caption(["cat", "kitten"], ["tree", "oak"], Relation.BELOW, random.Random(7))
        second = relation_caption(["cat", "kitten"], ["tree", "oak"], Relation.BELOW, random.Random(7))

        assert first == second


class TestCountCaption:
    @pytest.mark.parametrize("count", COUNTS)
    def test_gives_every_template_with_the_plural_and_nothing_else(self, count: int) -> None:
        expected = {template.format(count=COUNT_WORDS[count], names="cats") for template in COUNT_TEMPLATES}
        captions = {count_caption(["cat"], count, random.Random(seed)) for seed in SEEDS}

        assert captions == expected

    def test_picks_among_the_subjects_names(self) -> None:
        captions = [count_caption(["cat", "kitten"], 2, random.Random(seed)) for seed in SEEDS]
        words = {word for caption in captions for word in caption.split()}

        assert {"cats", "kittens"} <= words

    @pytest.mark.parametrize("count", [0, 1, 4])
    def test_refuses_a_count_with_no_layout(self, count: int) -> None:
        with pytest.raises(ValueError):
            count_caption(["cat"], count, random.Random(0))

    def test_gives_the_same_caption_for_the_same_seed(self) -> None:
        first = count_caption(["cat", "kitten"], 3, random.Random(7))
        second = count_caption(["cat", "kitten"], 3, random.Random(7))

        assert first == second
