from collections.abc import Callable
from functools import reduce

import pytest
import torch
from torch.nn import functional as F

from drew_training.drawings.check import check
from drew_training.drawings.codec import MAX_TOKENS, VOCAB_SIZE, SpecialToken, decode, get_point_id
from drew_training.drawings.drawing import MAX_POINTS, MAX_STROKES
from drew_training.model.cache import KVCache
from drew_training.model.encoder import Encoder
from drew_training.model.sampler import Pen, Settings, adjust, advance, allowed, guide, pick, sample, top_p
from drew_training.model.transformer import Config, Transformer
from drew_training.text.vocab import MAX_WORDS, PAD_ID

TINY = Config(layers=2, width=16, heads=4, max_tokens=8)
WORDS = 10
WORD_WIDTH = 8
# Two-word prompts, one-word and empty ones, padded to every slot
PROMPTS = F.pad(torch.tensor([[1, 2], [3, PAD_ID], [4, 5], [PAD_ID, PAD_ID]]), (0, MAX_WORDS - 2), value=PAD_ID)
ROUNDS = 50
SETTINGS = {
    "defaults": Settings(),
    "plain": Settings(guidance=1.0, temperature=1.0, top_p=1.0),
    "strong": Settings(guidance=3.0, temperature=1.5, top_p=0.5),
}
NAN = float("nan")
IDS = torch.arange(VOCAB_SIZE)
POINTS = torch.arange(VOCAB_SIZE) >= len(SpecialToken)
POINT = get_point_id(3, 5)
OTHER_POINT = get_point_id(9, 5)
THIRD_POINT = get_point_id(6, 10)
# A pen in the middle of a stroke, far from every limit
DRAWING = Pen(last=POINT, length=5, strokes=1, points=3)
# Probabilities out of order, so a sort is needed: sorted, 0.5, 0.3, 0.15, 0.05
PROBS = torch.tensor([[0.05, 0.5, 0.15, 0.3]])
CONDITIONAL = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
UNCONDITIONAL = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
# The last token refused
MASKS = torch.tensor([[True, True, True, False]])


@pytest.fixture
def models() -> tuple[Encoder, Transformer]:
    """Builds a tiny untrained encoder and transformer, in eval mode"""
    torch.manual_seed(0)
    encoder = Encoder(torch.randn(WORDS, WORD_WIDTH), width=TINY.width, heads=TINY.heads)
    transformer = Transformer(TINY)

    return encoder.eval(), transformer.eval()


class RecordingTransformer(Transformer):
    """A transformer that records, for each call, whether it got a prefix, how many tokens and which cache"""

    def __init__(self, config: Config) -> None:
        """Starts with no calls recorded"""
        super().__init__(config)
        self.calls: list[tuple[bool, int, KVCache | None]] = []

    def forward(
        self, prefix: tuple[torch.Tensor, torch.Tensor] | None, tokens: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        """Records the call, then runs the transformer as usual"""
        self.calls.append((prefix is not None, tokens.shape[1], cache))

        return super().forward(prefix, tokens, cache)


@pytest.fixture
def recording_models() -> tuple[Encoder, RecordingTransformer]:
    """Builds a tiny untrained encoder and a recording transformer, in eval mode"""
    torch.manual_seed(0)
    encoder = Encoder(torch.randn(WORDS, WORD_WIDTH), width=TINY.width, heads=TINY.heads)
    transformer = RecordingTransformer(TINY)

    return encoder.eval(), transformer.eval()


def sample_rounds(
    models: tuple[Encoder, Transformer], prompts: torch.Tensor, settings: Settings, rounds: int = ROUNDS, seed: int = 0
) -> list[list[int]]:
    """Samples every prompt rounds times with one seeded generator, and returns every drawing's tokens"""
    generator = torch.Generator().manual_seed(seed)

    return [row for _ in range(rounds) for row in sample(*models, prompts, settings, generator)]


def counting_numbers(seed: int = 0) -> tuple[list[float], Callable[[], float]]:
    """Returns a function giving seeded uniform numbers, and the list of those it has given"""
    generator = torch.Generator().manual_seed(seed)
    given: list[float] = []

    def uniform() -> float:
        """Gives the next number, and records it"""
        given.append(torch.rand((), generator=generator, dtype=torch.float64).item())

        return given[-1]

    return given, uniform


def only(*tokens: int) -> torch.Tensor:
    """Returns a mask over the vocabulary that is True for the given tokens alone"""
    return torch.isin(IDS, torch.tensor(tokens))


class TestSettings:
    @pytest.mark.parametrize(
        "values", [{}, {"guidance": 0.0}, {"top_p": 1.0}], ids=["defaults", "no guidance", "every token"]
    )
    def test_accepts_settings_in_range(self, values):
        settings = Settings(**values)

        assert isinstance(settings, Settings)

    @pytest.mark.parametrize(
        "values",
        [
            {"guidance": -1.0},
            {"guidance": NAN},
            {"temperature": 0.0},
            {"temperature": -1.0},
            {"temperature": NAN},
            {"top_p": 0.0},
            {"top_p": 1.5},
            {"top_p": NAN},
        ],
    )
    def test_refuses_a_setting_out_of_range(self, values):
        with pytest.raises(ValueError):
            Settings(**values)


class TestAllowed:
    def test_allows_only_points_after_start(self):
        mask = allowed(Pen())

        assert torch.equal(mask, POINTS)

    def test_allows_a_different_point_lift_or_end_after_a_point(self):
        mask = allowed(DRAWING)

        assert torch.equal(mask, (POINTS & (IDS != POINT)) | only(SpecialToken.LIFT, SpecialToken.END))

    def test_allows_only_points_after_lift(self):
        pen = Pen(last=SpecialToken.LIFT, length=6, strokes=1, points=3)

        assert torch.equal(allowed(pen), POINTS)

    @pytest.mark.parametrize(
        "pen", [Pen(), DRAWING, Pen(last=SpecialToken.LIFT, length=6, strokes=1)], ids=["start", "point", "lift"]
    )
    def test_never_allows_pad_or_start(self, pen):
        mask = allowed(pen)

        assert not mask[SpecialToken.PAD]
        assert not mask[SpecialToken.START]

    def test_allows_nothing_after_end(self):
        pen = Pen(last=SpecialToken.END, length=6, strokes=1, points=3)

        assert not allowed(pen).any()

    def test_refuses_lift_at_the_stroke_limit(self):
        pen = Pen(last=POINT, length=5, strokes=MAX_STROKES, points=1)
        mask = allowed(pen, max_tokens=1000)

        assert not mask[SpecialToken.LIFT]
        assert mask[SpecialToken.END]

    def test_refuses_a_point_at_the_point_limit(self):
        pen = Pen(last=POINT, length=5, strokes=1, points=MAX_POINTS)
        mask = allowed(pen, max_tokens=1000)

        assert torch.equal(mask, only(SpecialToken.LIFT, SpecialToken.END))

    @pytest.mark.parametrize(("length", "lift"), [(MAX_TOKENS - 3, True), (MAX_TOKENS - 2, False)])
    def test_refuses_lift_without_room_for_a_point_and_end(self, length, lift):
        pen = Pen(last=POINT, length=length, strokes=1, points=3)
        mask = allowed(pen)

        assert bool(mask[SpecialToken.LIFT]) is lift
        assert mask[OTHER_POINT]

    def test_allows_only_end_at_the_length_limit(self):
        pen = Pen(last=POINT, length=MAX_TOKENS - 1, strokes=1, points=3)

        assert torch.equal(allowed(pen), only(SpecialToken.END))

    def test_allows_nothing_at_or_past_the_length_limit(self):
        pen = Pen(last=POINT, length=MAX_TOKENS, strokes=1, points=3)

        assert not allowed(pen).any()

    @pytest.mark.parametrize("last", [SpecialToken.PAD, VOCAB_SIZE, -1], ids=["pad", "past the vocabulary", "negative"])
    def test_refuses_a_pen_whose_last_token_cant_come_before_another(self, last):
        with pytest.raises(ValueError):
            allowed(Pen(last=last, length=5))

    def test_follows_a_smaller_length_limit(self):
        pen = Pen(last=POINT, length=TINY.max_tokens - 1, strokes=1, points=3)

        assert torch.equal(allowed(pen, TINY.max_tokens), only(SpecialToken.END))


class TestAdvance:
    @pytest.mark.parametrize(
        ("tokens", "expected"),
        [
            ([], Pen()),
            ([POINT], Pen(last=POINT, length=2, strokes=1, points=1)),
            ([POINT, OTHER_POINT], Pen(last=OTHER_POINT, length=3, strokes=1, points=2)),
            (
                [POINT, OTHER_POINT, SpecialToken.LIFT, THIRD_POINT],
                Pen(last=THIRD_POINT, length=5, strokes=2, points=1),
            ),
            (
                [POINT, OTHER_POINT, SpecialToken.LIFT, THIRD_POINT, SpecialToken.END],
                Pen(last=SpecialToken.END, length=6, strokes=2, points=1),
            ),
        ],
        ids=["start", "one point", "two points", "second stroke", "end"],
    )
    def test_counts_tokens_strokes_and_points(self, tokens, expected):
        pen = reduce(advance, tokens, Pen())

        assert pen == expected

    @pytest.mark.parametrize(
        ("pen", "token"),
        [
            (Pen(), SpecialToken.END),
            (Pen(), SpecialToken.LIFT),
            (Pen(), SpecialToken.PAD),
            (DRAWING, SpecialToken.START),
            (DRAWING, POINT),
            (Pen(last=SpecialToken.END, length=6, strokes=1, points=3), POINT),
            (Pen(), -1),
            (Pen(), VOCAB_SIZE),
        ],
        ids=["end first", "lift first", "pad", "start again", "same point twice", "after end", "negative", "too big"],
    )
    def test_refuses_a_token_allowed_refuses(self, pen, token):
        with pytest.raises(ValueError):
            advance(pen, token)


class TestGuide:
    @pytest.mark.parametrize(
        ("weight", "expected"),
        [(0.0, [[1.0, 1.0]]), (1.0, [[2.0, 0.0]]), (2.0, [[3.0, -1.0]])],
        ids=["empty prompt's", "prompt's", "past the prompt's"],
    )
    def test_moves_from_the_empty_prompts_logits_through_the_prompts_by_weight(self, weight, expected):
        conditional = torch.tensor([[2.0, 0.0]])
        unconditional = torch.tensor([[1.0, 1.0]])
        logits = guide(conditional, unconditional, weight)

        assert torch.allclose(logits, torch.tensor(expected))


class TestTopP:
    @pytest.mark.parametrize(
        ("p", "kept"),
        [
            (0.9, [False, True, True, True]),
            (0.6, [False, True, False, True]),
            (0.4, [False, True, False, False]),
            (1.0, [True, True, True, True]),
        ],
    )
    def test_keeps_the_smallest_set_whose_probabilities_reach_p(self, p, kept):
        logits = PROBS.log()
        result = top_p(logits, p)

        assert torch.equal(result.isfinite(), torch.tensor([kept]))
        assert torch.equal(result[result.isfinite()], logits[result.isfinite()])

    @pytest.mark.parametrize("p", [0.0, 1e-6])
    def test_always_keeps_the_most_likely_token(self, p):
        result = top_p(PROBS.log(), p)

        assert torch.equal(result.isfinite(), torch.tensor([[False, True, False, False]]))

    def test_keeps_refused_tokens_refused_at_p_one(self):
        logits = torch.tensor([[0.0, 1.0, float("-inf"), 2.0]])
        result = top_p(logits, 1.0)

        assert torch.equal(result, logits)

    def test_cuts_each_row_on_its_own(self):
        logits = torch.cat((PROBS, torch.tensor([[0.6, 0.05, 0.05, 0.3]]))).log()
        result = top_p(logits, 0.7)

        assert torch.equal(result.isfinite(), torch.tensor([[False, True, False, True], [True, False, False, True]]))


class TestAdjust:
    def test_gives_refused_tokens_no_probability(self):
        logits = adjust(CONDITIONAL, UNCONDITIONAL, MASKS, Settings())

        assert logits.softmax(dim=-1)[0, 3] == 0

    def test_returns_no_nan_when_tokens_are_refused(self):
        logits = adjust(CONDITIONAL, UNCONDITIONAL, MASKS, Settings(top_p=1.0))
        probs = logits.softmax(dim=-1)

        assert not probs.isnan().any()
        assert torch.isclose(probs.sum(), torch.tensor(1.0))

    def test_guides_then_masks_then_divides_by_the_temperature(self):
        settings = Settings(guidance=2.0, temperature=0.5, top_p=1.0)
        logits = adjust(CONDITIONAL, UNCONDITIONAL, MASKS, settings)

        assert torch.allclose(logits[:, :3], torch.tensor([[2.0, 6.0, 10.0]]))
        assert logits[0, 3] == float("-inf")

    def test_cuts_the_tail_after_the_temperature(self):
        # At temperature 1 the top token holds under 0.9 of the probability; at 0.1 it holds nearly all of it
        conditional = torch.tensor([[0.0, 0.0, 0.0, 2.0]])
        settings = Settings(guidance=1.0, temperature=0.1, top_p=0.9)
        logits = adjust(conditional, conditional, torch.ones(1, 4, dtype=torch.bool), settings)

        assert torch.equal(logits.isfinite(), torch.tensor([[False, False, False, True]]))

    def test_leaves_the_models_logits_as_they_were(self):
        conditional = CONDITIONAL.clone()
        unconditional = UNCONDITIONAL.clone()
        adjust(conditional, unconditional, MASKS, Settings(guidance=1.0))

        assert torch.equal(conditional, CONDITIONAL)
        assert torch.equal(unconditional, UNCONDITIONAL)


class TestPick:
    @pytest.mark.parametrize(("uniform", "token"), [(0.0, 1), (0.04, 1), (0.05, 2), (0.54, 2), (0.55, 3), (0.99, 3)])
    def test_returns_the_first_token_whose_cumulative_probability_passes_the_number(self, uniform, token):
        logits = torch.log(torch.tensor([0.0, 0.05, 0.5, 0.45]))

        chosen = pick(logits, uniform)

        assert chosen == token

    def test_never_returns_a_token_without_probability(self):
        logits = torch.tensor([0.0, 0.0, float("-inf"), float("-inf")])

        chosen = [pick(logits, uniform) for uniform in (0.0, 0.5, 1 - 1e-17)]

        assert chosen == [0, 1, 1]

    def test_picks_in_64_bit_floats(self):
        # 1e-9 apart: float32 can't tell the two tokens' cumulative probabilities from 0.5
        logits = torch.log(torch.tensor([0.5 + 1e-9, 0.5 - 1e-9], dtype=torch.float64))

        chosen = pick(logits, 0.5)

        assert chosen == 0


class TestSample:
    @pytest.mark.parametrize("settings", SETTINGS.values(), ids=SETTINGS.keys())
    def test_every_sample_of_an_untrained_model_decodes(self, models, settings):
        rows = sample_rounds(models, PROMPTS, settings)

        assert all(check(decode(row)) is None for row in rows)

    def test_returns_one_drawing_of_plain_ints_per_prompt(self, models):
        rows = sample(*models, PROMPTS, Settings(), torch.Generator().manual_seed(0))

        assert len(rows) == len(PROMPTS)
        assert all(type(token) is int for row in rows for token in row)

    def test_stops_at_the_length_limit(self, models):
        rows = sample_rounds(models, PROMPTS, SETTINGS["plain"])
        lengths = [len(row) for row in rows]

        assert max(lengths) == TINY.max_tokens
        assert all(row[-1] == SpecialToken.END for row in rows)

    def test_draws_differently_for_the_same_prompt(self, models):
        rows = sample(*models, PROMPTS[:1].repeat(6, 1), Settings(), torch.Generator().manual_seed(0))

        assert len({tuple(row) for row in rows}) > 1

    def test_draws_the_same_for_the_same_seed(self, models):
        first = sample_rounds(models, PROMPTS, Settings(), rounds=3, seed=7)
        second = sample_rounds(models, PROMPTS, Settings(), rounds=3, seed=7)

        assert first == second

    def test_draws_the_same_with_and_without_the_cache_for_one_seed(self, models):
        cached = sample_rounds(models, PROMPTS, Settings(cache=True), rounds=10)
        plain = sample_rounds(models, PROMPTS, Settings(cache=False), rounds=10)

        assert cached == plain

    def test_runs_the_newest_token_alone_after_the_first_step_with_the_cache(self, recording_models):
        sample(*recording_models, PROMPTS, Settings(cache=True), torch.Generator().manual_seed(0))
        first, *later = recording_models[1].calls
        caches = {id(cache) for _, _, cache in recording_models[1].calls}

        assert first[:2] == (True, 1)
        assert later
        assert all(call[:2] == (False, 1) for call in later)
        assert len(caches) == 1
        assert first[2] is not None

    def test_runs_the_whole_drawing_every_step_without_the_cache(self, recording_models):
        sample(*recording_models, PROMPTS, Settings(cache=False), torch.Generator().manual_seed(0))
        calls = recording_models[1].calls

        assert [call[:2] for call in calls] == [(True, length) for length in range(1, len(calls) + 1)]
        assert all(cache is None for _, _, cache in calls)

    def test_draws_from_given_numbers_valid_drawings(self, models):
        _, uniform = counting_numbers()

        rows = sample(*models, PROMPTS, Settings(), uniform)

        assert all(check(decode(row)) is None for row in rows)

    def test_draws_the_same_for_the_same_numbers(self, models):
        first = sample(*models, PROMPTS, Settings(), counting_numbers(3)[1])
        second = sample(*models, PROMPTS, Settings(), counting_numbers(3)[1])

        assert first == second

    def test_takes_one_number_a_step_for_each_unfinished_drawing(self, models):
        given, uniform = counting_numbers()

        rows = sample(*models, PROMPTS, Settings(), uniform)

        assert len(given) == sum(len(row) - 1 for row in rows)
