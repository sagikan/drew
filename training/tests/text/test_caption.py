import random
import tomllib
from pathlib import Path
from string import Formatter

import pytest

from drew_training.text import caption
from drew_training.text.caption import (
    ARTICLE_EXCEPTIONS,
    TEMPLATES,
    add_article,
    load_names,
    sample_caption,
    templatize,
)

PACKAGE = Path(caption.__file__).parent
NAMES = load_names(PACKAGE / "names.toml")
HOLDOUTS = load_names(PACKAGE / "holdouts.toml")
CAT_NAMES = ["cat", "orange cat"]


def flatten(names: dict[str, list[str]]) -> list[str]:
    """Returns the names of every subject in one list"""
    return [name for subject_names in names.values() for name in subject_names]


def all_captions(names: list[str]) -> set[str]:
    """Returns every caption the templates make of some names"""
    return {templatize(template, name) for template in TEMPLATES for name in names}


class TestTemplates:
    @pytest.mark.parametrize("template", TEMPLATES)
    def test_each_has_exactly_one_slot(self, template):
        slots = [slot for _, slot, _, _ in Formatter().parse(template) if slot is not None]

        assert slots in (["name"], ["a_name"])

    def test_never_repeat(self):
        assert len(set(TEMPLATES)) == len(TEMPLATES)


class TestAddArticle:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("cat", "a cat"),
            ("auto", "an auto"),
            ("elephant", "an elephant"),
            ("igloo", "an igloo"),
            ("owl", "an owl"),
            ("umbrella", "an umbrella"),
            ("hot dog", "a hot dog"),
            ("alarm clock", "an alarm clock"),
        ],
    )
    def test_picks_the_article_by_the_first_letter(self, name, expected):
        assert add_article(name) == expected

    @pytest.mark.parametrize(("name", "article"), [("hourglass", "an"), ("unicorn", "a")])
    def test_takes_an_exceptions_article_over_the_first_letters(self, monkeypatch, name, article):
        monkeypatch.setitem(ARTICLE_EXCEPTIONS, name, article)

        assert add_article(name) == f"{article} {name}"

    def test_leaves_a_name_bare_when_its_exception_is_empty(self, monkeypatch):
        monkeypatch.setitem(ARTICLE_EXCEPTIONS, "scissors", "")

        assert add_article("scissors") == "scissors"


class TestTemplatize:
    @pytest.mark.parametrize(
        ("template", "name", "expected"),
        [
            ("{name} please", "cat", "cat please"),
            ("draw {a_name}", "cat", "draw a cat"),
            ("draw {a_name}", "auto", "draw an auto"),
        ],
    )
    def test_fills_the_slot_the_template_uses(self, template, name, expected):
        assert templatize(template, name) == expected


class TestLoadNames:
    def test_returns_each_subjects_names_in_the_files_order(self, tmp_path):
        path = tmp_path / "names.toml"
        path.write_text('[names]\ncat = ["cat", "kitty"]\n"hot dog" = ["hot dog"]\n', encoding="utf-8")

        assert load_names(path) == {"cat": ["cat", "kitty"], "hot dog": ["hot dog"]}

    def test_refuses_a_file_that_lists_a_subject_twice(self, tmp_path):
        path = tmp_path / "names.toml"
        path.write_text('[names]\ncat = ["cat"]\ncat = ["kitty"]\n', encoding="utf-8")

        with pytest.raises(tomllib.TOMLDecodeError):
            load_names(path)


class TestNamesFiles:
    @pytest.mark.parametrize("names", [NAMES, HOLDOUTS], ids=["names", "holdouts"])
    def test_give_every_subject_they_list_at_least_one_name(self, names):
        assert [subject for subject, subject_names in names.items() if not subject_names] == []

    @pytest.mark.parametrize("name", flatten(NAMES) + flatten(HOLDOUTS))
    def test_hold_names_of_lowercase_words_and_digits_one_space_apart(self, name):
        words = name.split(" ")

        assert all(word.isascii() and word.isalnum() and word == word.lower() for word in words)

    def test_never_give_two_subjects_the_same_name(self):
        names = flatten(NAMES) + flatten(HOLDOUTS)

        assert sorted(set(names)) == sorted(names)

    def test_list_article_exceptions_only_for_their_names(self):
        names = set(flatten(NAMES) + flatten(HOLDOUTS))

        assert sorted(ARTICLE_EXCEPTIONS.keys() - names) == []

    def test_hold_out_words_only_for_subjects_with_training_names(self):
        assert HOLDOUTS.keys() <= NAMES.keys()

    @pytest.mark.parametrize("holdout", flatten(HOLDOUTS))
    def test_keep_held_out_words_out_of_every_training_caption(self, holdout):
        leaks = [caption for caption in all_captions(flatten(NAMES)) if f" {holdout} " in f" {caption} "]

        assert leaks == []


class TestSampleCaption:
    def test_returns_the_same_captions_for_the_same_seed(self):
        first, second = random.Random(7), random.Random(7)

        assert [sample_caption(CAT_NAMES, first) for _ in range(20)] == [
            sample_caption(CAT_NAMES, second) for _ in range(20)
        ]

    def test_draws_every_name_in_every_template_and_nothing_else(self):
        rng = random.Random(0)
        drawn = {sample_caption(CAT_NAMES, rng) for _ in range(1000)}

        assert drawn == all_captions(CAT_NAMES)
