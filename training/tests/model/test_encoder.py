import pytest
import torch

from drew_training.model.encoder import PREFIX_LENGTH, Encoder
from drew_training.text.vocab import PAD_ID

VECTORS = torch.tensor([[0, 0, 0], [1, 2, 3], [3, -2, 1]], dtype=torch.float16)
WIDTH = 8


@pytest.fixture
def encoder():
    """Builds a small encoder over two made-up words, with a recognizable vector for the empty prompt"""
    torch.manual_seed(0)
    encoder = Encoder(VECTORS, WIDTH)
    with torch.no_grad():
        encoder.empty.copy_(torch.tensor([7.0, 8.0, 9.0]))

    return encoder


class TestEncoder:
    @pytest.mark.parametrize(
        ("ids", "expected"),
        [
            ([1], [1, 2, 3]),
            ([1, 2], [2, 0, 2]),
            ([1, 1, 1, 2], [1.5, 1, 2.5]),
            ([1, PAD_ID, PAD_ID], [1, 2, 3]),
            ([1, 2, PAD_ID], [2, 0, 2]),
            ([PAD_ID, PAD_ID], [7, 8, 9]),
            ([], [7, 8, 9]),
        ],
        ids=["one word", "two words", "repeated word", "padded word", "padded words", "only padding", "no ids"],
    )
    def test_averages_a_prompts_words_or_uses_the_empty_prompts_vector(self, encoder, ids, expected):
        average = encoder.average(torch.tensor([ids], dtype=torch.long))

        assert average.tolist() == [expected]

    def test_averages_each_prompt_of_a_batch_on_its_own(self, encoder):
        average = encoder.average(torch.tensor([[1, 2], [2, PAD_ID], [PAD_ID, PAD_ID]]))

        assert average.tolist() == [[2, 0, 2], [3, -2, 1], [7, 8, 9]]

    @pytest.mark.parametrize("prefix_length", [1, PREFIX_LENGTH])
    def test_returns_a_prefix_of_vectors_of_the_given_width_for_each_prompt(self, prefix_length):
        encoder = Encoder(VECTORS, WIDTH, prefix_length)
        prefix = encoder(torch.tensor([[1, 2], [2, PAD_ID], [PAD_ID, PAD_ID]]))

        assert prefix.shape == (3, prefix_length, WIDTH)

    def test_gives_different_prompts_different_prefixes(self, encoder):
        first, second, empty = encoder(torch.tensor([[1], [2], [PAD_ID]]))

        assert not torch.allclose(first, second)
        assert not torch.allclose(first, empty)

    def test_trains_everything_but_the_word_vectors(self, encoder):
        before = {name: values.clone() for name, values in encoder.state_dict().items()}
        optimizer = torch.optim.SGD([p for p in encoder.parameters() if p.requires_grad], lr=0.01)
        encoder(torch.tensor([[1, 2], [PAD_ID, PAD_ID]])).square().sum().backward()
        optimizer.step()
        after = encoder.state_dict()

        assert all(values.isfinite().all() for values in after.values())
        assert [name for name in before if torch.equal(before[name], after[name])] == ["words.weight"]
        assert not encoder.words.weight.requires_grad
