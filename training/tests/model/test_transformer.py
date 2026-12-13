import math

import pytest
import torch
from torch.nn import functional as F

from drew_training.drawings.codec import VOCAB_SIZE, SpecialToken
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


def make_inputs(length: int = LENGTH) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns a random prefix and random point tokens for a batch of drawings"""
    prefix = torch.randn(BATCH, TINY.prefix_length, TINY.width)
    tokens = torch.randint(len(SpecialToken), VOCAB_SIZE, (BATCH, length))

    return prefix, tokens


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
        ("config", "expected"), [(SMALL, 5_015_552), (MEDIUM, 14_601_216)], ids=["small", "medium"]
    )
    def test_follows_the_formula(self, config, expected):
        assert expected_parameters(config) == expected


class TestAttention:
    def test_keeps_the_shape_of_its_input(self):
        x = make_vectors()

        assert Attention(TINY)(x).shape == x.shape

    @pytest.mark.parametrize("position", range(LENGTH))
    def test_never_lets_a_position_read_a_later_one(self, position):
        x = make_vectors().requires_grad_()
        Attention(TINY)(x)[:, position].sum().backward()
        reach = x.grad.abs().sum(dim=(0, 2))

        assert (reach[position + 1 :] == 0).all()
        assert (reach[: position + 1] > 0).all()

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

        assert Block(TINY)(x).shape == x.shape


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
        prefix, tokens = make_inputs()
        with torch.no_grad():
            before = model(prefix, tokens)
            after = model(torch.randn_like(prefix), tokens)
        unchanged = [i for i in range(LENGTH) if torch.allclose(before[:, i], after[:, i])]

        assert unchanged == []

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
        prefix, tokens = make_inputs()
        longer = torch.cat((prefix, prefix), dim=1)

        with pytest.raises(ValueError):
            model(longer, tokens)
