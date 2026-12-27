import math

import pytest
import torch
from torch.nn import functional as F

from drew_training.drawings.codec import VOCAB_SIZE, SpecialToken
from drew_training.model.cache import KVCache
from drew_training.model.transformer import (
    MEDIUM,
    MLP,
    SMALL,
    Attention,
    Block,
    Config,
    Transformer,
    causal_mask,
    expected_parameters,
)

TINY = Config(layers=2, width=16, heads=4, prefix_length=2, max_tokens=8)
BATCH = 3
LENGTH = 5
CAUSAL = causal_mask(LENGTH)
# How a sequence of LENGTH positions is split across the calls that fill a cache
CHUNKS = {"one a step": (1, 1, 1, 1, 1), "several after the first": (2, 2, 1), "all at once": (5,)}


@pytest.fixture(autouse=True)
def seed():
    """Fixes the random numbers of every test"""
    torch.manual_seed(0)


@pytest.fixture
def model():
    """Builds a tiny transformer"""
    return Transformer(TINY)


def make_vectors(length: int = LENGTH) -> torch.Tensor:
    """Returns random vectors of the tiny width for a batch of sequences, shaped (batch size, length, width)"""
    return torch.randn(BATCH, length, TINY.width)


def make_inputs(length: int = LENGTH) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Returns a random prefix with every slot real, and random point tokens, for a batch of drawings"""
    vectors = torch.randn(BATCH, TINY.prefix_length, TINY.width)
    real = torch.ones(BATCH, TINY.prefix_length, dtype=torch.bool)
    tokens = torch.randint(len(SpecialToken), VOCAB_SIZE, (BATCH, length))

    return (vectors, real), tokens


def in_chunks(run, x: torch.Tensor, chunks: tuple[int, ...]) -> torch.Tensor:
    """Runs x through run a chunk of positions at a time, with one cache and the chunk's rows of the causal mask"""
    cache = KVCache(TINY.layers)
    outputs = []
    start = 0
    for count in chunks:
        outputs.append(run(x[:, start : start + count], CAUSAL[start : start + count, : start + count], cache))
        start += count

    return torch.cat(outputs, dim=1)


class TestCausalMask:
    def test_lets_each_position_read_itself_and_earlier_ones_only(self):
        expected = torch.tensor(
            [
                [1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0],
                [1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
            ],
            dtype=torch.bool,
        )

        assert torch.equal(causal_mask(5), expected)


class TestExpectedParameters:
    @pytest.mark.parametrize(
        ("config", "expected"), [(SMALL, 5_020_672), (MEDIUM, 14_608_896)], ids=["small", "medium"]
    )
    def test_follows_the_formula(self, config, expected):
        assert expected_parameters(config) == expected


class TestAttention:
    def test_keeps_the_shape_of_its_input(self):
        x = make_vectors()

        assert Attention(TINY)(x, CAUSAL).shape == x.shape

    @pytest.mark.parametrize("position", range(LENGTH))
    def test_lets_a_position_read_only_the_positions_its_mask_allows(self, position):
        x = make_vectors().requires_grad_()
        Attention(TINY)(x, CAUSAL.T)[:, position].sum().backward()
        reach = x.grad.abs().sum(dim=(0, 2))

        assert (reach[:position] == 0).all()
        assert (reach[position:] > 0).all()

    @pytest.mark.parametrize("chunks", CHUNKS.values(), ids=CHUNKS.keys())
    def test_gives_the_same_output_with_a_cache(self, chunks):
        attention = Attention(TINY)
        x = make_vectors()
        with torch.no_grad():
            plain = attention(x, CAUSAL)
            cached = in_chunks(lambda part, mask, cache: attention(part, mask, cache, 0), x, chunks)

        assert torch.allclose(cached, plain, atol=1e-6)

    def test_refuses_a_width_its_heads_dont_divide(self):
        config = Config(layers=1, width=10, heads=4)

        with pytest.raises(ValueError):
            Attention(config)


class TestMLP:
    def test_keeps_the_shape_of_its_input(self):
        x = make_vectors()

        assert MLP(TINY)(x).shape == x.shape


class TestBlock:
    def test_keeps_the_shape_of_its_input(self):
        x = make_vectors()

        assert Block(TINY)(x, CAUSAL).shape == x.shape

    @pytest.mark.parametrize("chunks", CHUNKS.values(), ids=CHUNKS.keys())
    def test_gives_the_same_output_with_a_cache(self, chunks):
        block = Block(TINY).eval()
        x = make_vectors()
        with torch.no_grad():
            plain = block(x, CAUSAL)
            cached = in_chunks(lambda part, mask, cache: block(part, mask, cache, 0), x, chunks)

        assert torch.allclose(cached, plain, atol=1e-6)


class TestTransformer:
    def test_returns_logits_over_the_vocabulary_for_each_drawing_token(self, model):
        logits = model(*make_inputs())

        assert logits.shape == (BATCH, LENGTH, VOCAB_SIZE)

    def test_keeps_earlier_outputs_when_a_later_token_changes(self, model):
        prefix, tokens = make_inputs()
        changed = tokens.clone()
        changed[:, 3] = SpecialToken.LIFT
        with torch.no_grad():
            before = model(prefix, tokens)
            after = model(prefix, changed)

        assert torch.allclose(before[:, :3], after[:, :3], atol=1e-6)
        assert not torch.allclose(before[:, 3:], after[:, 3:])

    def test_lets_every_drawing_position_read_the_prefix(self, model):
        (vectors, real), tokens = make_inputs()
        with torch.no_grad():
            before = model((vectors, real), tokens)
            after = model((torch.randn_like(vectors), real), tokens)
        unchanged = [i for i in range(LENGTH) if torch.allclose(before[:, i], after[:, i])]

        assert unchanged == []

    def test_never_reads_the_vectors_of_padded_prefix_slots(self, model):
        (vectors, real), tokens = make_inputs()
        real[:, 1:] = False
        changed = vectors.clone()
        changed[:, 1:] = torch.randn_like(changed[:, 1:])
        with torch.no_grad():
            before = model((vectors, real), tokens)
            after = model((changed, real), tokens)

        assert torch.allclose(before, after, atol=1e-6)

    def test_ties_the_head_to_the_token_embedding(self, model):
        assert model.head.weight is model.tokens.weight

    def test_gives_every_parameter_a_gradient(self, model):
        model(*make_inputs()).square().sum().backward()
        untrained = [name for name, values in model.named_parameters() if values.grad is None or not values.grad.any()]

        assert untrained == []

    def test_has_about_the_parameters_the_formula_expects(self):
        count = sum(values.numel() for values in Transformer(SMALL).parameters())

        assert count == pytest.approx(expected_parameters(SMALL), rel=0.01)

    def test_starts_with_a_loss_near_a_uniform_guess(self, model):
        prefix, tokens = make_inputs(TINY.max_tokens)
        with torch.no_grad():
            logits = model(prefix, tokens[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tokens[:, 1:].reshape(-1), ignore_index=SpecialToken.PAD)

        assert loss.item() == pytest.approx(math.log(VOCAB_SIZE), abs=0.1)

    def test_refuses_a_sequence_longer_than_its_positions(self, model):
        prefix, tokens = make_inputs(TINY.max_tokens + 1)

        with pytest.raises(ValueError):
            model(prefix, tokens)

    def test_refuses_a_prefix_of_another_length(self, model):
        (vectors, real), tokens = make_inputs()
        longer = (torch.cat((vectors, vectors), dim=1), torch.cat((real, real), dim=1))

        with pytest.raises(ValueError):
            model(longer, tokens)

    @pytest.mark.parametrize("chunks", CHUNKS.values(), ids=CHUNKS.keys())
    def test_gives_the_same_logits_with_a_cache_for_whole_and_padded_prefixes(self, model, chunks):
        prefix, tokens = make_inputs()
        prefix[1][0, 1:] = False
        cache = KVCache(TINY.layers)
        outputs = []
        start = 0
        with torch.no_grad():
            plain = model.eval()(prefix, tokens)
            for i, count in enumerate(chunks):
                outputs.append(model(prefix if i == 0 else None, tokens[:, start : start + count], cache))
                start += count

        assert torch.allclose(torch.cat(outputs, dim=1), plain, atol=1e-5)

    def test_fills_the_cache_with_the_prefix_and_every_token(self, model):
        prefix, tokens = make_inputs()
        cache = KVCache(TINY.layers)
        with torch.no_grad():
            model(prefix, tokens[:, :2], cache)
            model(None, tokens[:, 2:], cache)

        assert cache.length == TINY.prefix_length + LENGTH

    def test_keeps_the_prefixs_real_slots_in_the_cache_after_the_first_call(self, model):
        (vectors, real), tokens = make_inputs()
        real[0, 1:] = False
        cache = KVCache(TINY.layers)
        with torch.no_grad():
            model((vectors, real), tokens[:, :2], cache)
            model(None, tokens[:, 2:], cache)

        assert torch.equal(cache.real, real)

    def test_returns_logits_for_the_given_tokens_alone_after_the_first_cached_call(self, model):
        prefix, tokens = make_inputs()
        cache = KVCache(TINY.layers)
        with torch.no_grad():
            model(prefix, tokens[:, :2], cache)
            logits = model(None, tokens[:, 2:], cache)

        assert logits.shape == (BATCH, LENGTH - 2, VOCAB_SIZE)

    def test_refuses_a_token_past_its_positions_with_a_cache(self, model):
        prefix, tokens = make_inputs(TINY.max_tokens + 1)
        cache = KVCache(TINY.layers)
        with torch.no_grad():
            model(prefix, tokens[:, :-1], cache)

        with pytest.raises(ValueError):
            model(None, tokens[:, -1:], cache)

    def test_leaves_the_cache_empty_when_it_refuses_the_first_call(self, model):
        prefix, tokens = make_inputs(TINY.max_tokens + 1)
        cache = KVCache(TINY.layers)
        with pytest.raises(ValueError), torch.no_grad():
            model(prefix, tokens, cache)

        assert cache.length == 0
        assert cache.real is None
