import numpy as np
import pytest

from drew_training.text.vocab import (
    MAX_WORDS,
    PAD_ID,
    VECTORS_FILE,
    WORDS_FILE,
    Vocab,
    load_vocab,
    tokenize,
    write_vocab,
)

GLOVE = ["the 0.5 1\n", ", 9 9\n", "cat 1 -2\n", "'s 9 9\n", "café 3 0.25\n", "kitty -1 4\n", "t-shirt 9 9\n"]


def read_words(folder) -> list[str]:
    """Returns the lines of a written words file"""
    return (folder / WORDS_FILE).read_text(encoding="utf-8").splitlines()


class TestTokenize:
    @pytest.mark.parametrize(
        ("prompt", "expected"),
        [
            ("A Cat", ["a", "cat"]),
            ("a cat, please!", ["a", "cat", "please"]),
            ("don't", ["don", "t"]),
            ("t-shirt", ["t", "shirt"]),
            ("snake_case", ["snake", "case"]),
            ("2 cats", ["2", "cats"]),
            ("Café", ["café"]),
            ("  a \t cat\n", ["a", "cat"]),
            ("", []),
            (" ?! ", []),
        ],
        ids=[
            "case",
            "punctuation",
            "apostrophe",
            "hyphen",
            "underscore",
            "digits",
            "accent",
            "extra whitespace",
            "empty",
            "only punctuation",
        ],
    )
    def test_splits_a_prompt_into_lowercase_words(self, prompt, expected):
        assert tokenize(prompt) == expected

    def test_keeps_only_the_first_max_words_words(self):
        words = [f"word{i}" for i in range(MAX_WORDS + 1)]

        assert tokenize(" ".join(words)) == words[:MAX_WORDS]


class TestWriteVocab:
    def test_keeps_the_most_common_words_that_a_prompt_can_produce(self, tmp_path):
        count = write_vocab(tmp_path, GLOVE, set(), common=3)

        assert count == 3
        assert read_words(tmp_path) == ["the", "cat", "café"]

    def test_adds_the_required_words_past_the_most_common(self, tmp_path):
        count = write_vocab(tmp_path, GLOVE, {"the", "kitty"}, common=2)

        assert count == 3
        assert read_words(tmp_path) == ["the", "cat", "kitty"]

    def test_writes_every_word_when_glove_has_fewer_than_asked(self, tmp_path):
        assert write_vocab(tmp_path, GLOVE, set(), common=100) == 4

    def test_writes_16_bit_vectors_in_the_words_order_after_a_row_of_zeros(self, tmp_path):
        write_vocab(tmp_path, GLOVE, set(), common=2)
        vectors = np.load(tmp_path / VECTORS_FILE)

        assert vectors.dtype == np.float16
        assert vectors.tolist() == [[0, 0], [0.5, 1], [1, -2]]
        assert PAD_ID == 0

    def test_ends_lines_the_same_way_on_every_system(self, tmp_path):
        write_vocab(tmp_path, GLOVE, set(), common=2)

        assert (tmp_path / WORDS_FILE).read_bytes() == b"the\ncat\n"

    def test_refuses_required_words_glove_lacks_naming_them_and_writes_nothing(self, tmp_path):
        with pytest.raises(ValueError, match=r"GloVe has no vector for: bottlecap, t-shirt\."):
            write_vocab(tmp_path, GLOVE, {"cat", "t-shirt", "bottlecap"})

        assert list(tmp_path.iterdir()) == []


class TestVocab:
    @pytest.mark.parametrize(
        ("prompt", "expected"),
        [
            ("cat the", [2, 1]),
            ("The CAT!", [1, 2]),
            ("the purple cat", [1, 2]),
            ("cat cat", [2, 2]),
            ("purple", []),
            ("", []),
        ],
        ids=["the prompt's order", "case and punctuation", "unknown word", "repeated word", "only unknown", "empty"],
    )
    def test_encodes_a_prompts_known_words_as_their_ids(self, prompt, expected):
        vocab = Vocab(ids={"the": 1, "cat": 2}, vectors=np.zeros((3, 2), dtype=np.float16))

        assert vocab.encode(prompt) == expected


class TestLoadVocab:
    def test_numbers_the_words_from_one_so_each_id_is_its_row_in_the_vectors(self, tmp_path):
        write_vocab(tmp_path, GLOVE, set(), common=3)
        vocab = load_vocab(tmp_path)

        assert vocab.ids == {"the": 1, "cat": 2, "café": 3}
        assert vocab.vectors[vocab.ids["cat"]].tolist() == [1, -2]
        assert vocab.vectors.dtype == np.float16

    @pytest.mark.parametrize("words", ["the\n", "the\ncat\ncafé\n"], ids=["a word short", "a word over"])
    def test_refuses_words_and_vectors_that_dont_match(self, tmp_path, words):
        write_vocab(tmp_path, GLOVE, set(), common=2)
        (tmp_path / WORDS_FILE).write_text(words, encoding="utf-8")

        with pytest.raises(ValueError, match="but 3 vectors"):
            load_vocab(tmp_path)
