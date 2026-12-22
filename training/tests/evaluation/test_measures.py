import math

import pytest
import torch

from drew_training.drawings.codec import SpecialToken, encode
from drew_training.evaluation import measures
from drew_training.evaluation.measures import accuracy, confident_failures, diversity, validity

# Three rows whose highest logits are at subjects 0, 1 and 2
LOGITS = torch.tensor([[4.0, 1.0, 0.0, 0.0], [0.0, 3.0, 1.0, 0.0], [1.0, 0.0, 2.0, 0.0]])
GUESSES = [0, 1, 2]
# Rows 1, 2 and 4 are wrong, sure to 0.93, 0.40 and 0.80
PROBS = torch.tensor(
    [
        [0.91, 0.03, 0.06],
        [0.02, 0.05, 0.93],
        [0.40, 0.35, 0.25],
        [0.10, 0.80, 0.10],
        [0.05, 0.15, 0.80],
    ]
)
TARGETS = torch.tensor([0, 1, 1, 1, 0])
SUREST_FIRST = [1, 4, 2]
GOOD = encode([[(1, 1), (2, 2)], [(5, 5)]])
NO_END = [SpecialToken.START, 4, 5]
BAD_TOKEN = [SpecialToken.START, 4, 99_999, SpecialToken.END]


class TestAccuracy:
    @pytest.mark.parametrize("right", [0, 1, 2, 3])
    def test_returns_the_share_of_rows_whose_top_logit_is_their_target(self, right):
        targets = torch.tensor([guess if i < right else (guess + 1) % 4 for i, guess in enumerate(GUESSES)])
        result = accuracy(LOGITS, targets)

        assert result == pytest.approx(right / 3)

    def test_returns_a_python_float(self):
        result = accuracy(LOGITS, torch.tensor(GUESSES))

        assert type(result) is float


class TestDiversity:
    def test_returns_zero_for_identical_rows(self):
        result = diversity(torch.ones(5, 8))

        assert result == 0.0

    def test_returns_the_distance_between_two_rows(self):
        result = diversity(torch.tensor([[0.0, 0.0], [3.0, 4.0]]))

        assert result == pytest.approx(5.0)

    def test_never_counts_a_row_against_itself(self):
        # Pairs give 5, 0 and 5; counting each row against itself as well would give 20 / 9
        result = diversity(torch.tensor([[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]]))

        assert result == pytest.approx(10 / 3)

    @pytest.mark.parametrize("rows", [0, 1])
    def test_returns_nan_below_two_rows(self, rows):
        result = diversity(torch.ones(rows, 8))

        assert math.isnan(result)

    def test_returns_a_python_float(self):
        result = diversity(torch.rand(4, 8, generator=torch.Generator().manual_seed(0)))

        assert type(result) is float


class TestValidity:
    def test_returns_one_when_every_sample_passes(self):
        result = validity([GOOD, GOOD, GOOD])

        assert result == 1.0

    @pytest.mark.parametrize("broken", [NO_END, BAD_TOKEN, [], [SpecialToken.START, SpecialToken.END]])
    def test_counts_tokens_that_fail_to_decode_as_invalid(self, broken):
        result = validity([GOOD, broken, GOOD, GOOD])

        assert result == 0.75

    def test_counts_drawings_the_checker_refuses_as_invalid(self, monkeypatch):
        # decode already enforces every rule of the checker, so only a stand-in checker can refuse a decoded drawing
        monkeypatch.setattr(measures, "check", lambda drawing: "A rule." if len(drawing) == 2 else None)
        one_stroke = encode([[(1, 1)]])
        result = validity([GOOD, one_stroke, one_stroke, one_stroke])

        assert result == 0.75

    def test_raises_on_no_samples(self):
        with pytest.raises(ZeroDivisionError):
            validity([])


class TestConfidentFailures:
    def test_returns_only_wrong_rows(self):
        rows = confident_failures(PROBS, TARGETS, 10)

        assert set(rows) == set(SUREST_FIRST)

    def test_puts_the_surest_wrong_guess_first(self):
        rows = confident_failures(PROBS, TARGETS, 10)

        assert rows == SUREST_FIRST

    @pytest.mark.parametrize("count", [0, 1, 2])
    def test_returns_only_the_count_surest(self, count):
        rows = confident_failures(PROBS, TARGETS, count)

        assert rows == SUREST_FIRST[:count]

    def test_returns_fewer_than_count_when_fewer_are_wrong(self):
        rows = confident_failures(PROBS, TARGETS, 20)

        assert len(rows) == len(SUREST_FIRST)

    def test_returns_nothing_when_every_guess_is_right(self):
        rows = confident_failures(PROBS, PROBS.argmax(dim=-1), 5)

        assert rows == []

    def test_returns_python_ints(self):
        rows = confident_failures(PROBS, TARGETS, 10)

        assert all(type(row) is int for row in rows)
