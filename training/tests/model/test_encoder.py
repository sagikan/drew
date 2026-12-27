import pytest
import torch

from drew_training.model.encoder import Encoder
from drew_training.text.vocab import PAD_ID

VECTORS = torch.tensor([[0, 0, 0], [1, 2, 3], [3, -2, 1]], dtype=torch.float16)
WIDTH = 8
HEADS = 2
# Two words, one word and no words, padded to two slots
PROMPTS = torch.tensor([[1, 2], [2, PAD_ID], [PAD_ID, PAD_ID]])


@pytest.fixture
def encoder():
    """Builds a small encoder over two made-up words, in eval mode"""
    torch.manual_seed(0)

    return Encoder(VECTORS, WIDTH, HEADS).eval()


def pad(ids: torch.Tensor, slots: int) -> torch.Tensor:
    """Returns the prompts with padding added up to the given number of slots"""
    return torch.cat((ids, torch.full((len(ids), slots - ids.shape[1]), PAD_ID)), dim=1)


class TestEncoder:
    def test_keeps_the_word_vectors_it_was_given(self, encoder):
        assert torch.equal(encoder.words.weight, VECTORS.float())

    def test_returns_a_vector_of_the_given_width_for_each_slot_of_each_prompt(self, encoder):
        prefix, real = encoder(PROMPTS)

        assert prefix.shape == (3, 2, WIDTH)
        assert real.shape == (3, 2)

    def test_marks_the_words_and_slot_zero_of_an_empty_prompt_as_real(self, encoder):
        _, real = encoder(PROMPTS)

        assert real.tolist() == [[True, True], [True, False], [True, False]]

    def test_gives_an_empty_prompt_finite_vectors(self, encoder):
        prefix, _ = encoder(torch.full((1, 5), PAD_ID))

        assert prefix.isfinite().all()

    def test_gives_the_same_vectors_to_real_slots_however_much_padding_follows(self, encoder):
        with torch.no_grad():
            short, real = encoder(PROMPTS)
            long, _ = encoder(pad(PROMPTS, 6))

        assert torch.allclose(long[:, :2][real], short[real], atol=1e-6)

    def test_gives_a_word_a_different_vector_in_another_place(self, encoder):
        with torch.no_grad():
            forward, _ = encoder(torch.tensor([[1, 2]]))
            backward, _ = encoder(torch.tensor([[2, 1]]))

        assert not torch.allclose(forward[0, 0], backward[0, 1])
        assert not torch.allclose(forward[0, 1], backward[0, 0])

    def test_gives_different_prompts_different_prefixes(self, encoder):
        prefix, _ = encoder(torch.tensor([[1], [2], [PAD_ID]]))
        first, second, empty = prefix

        assert not torch.allclose(first, second)
        assert not torch.allclose(first, empty)

    def test_trains_everything_but_the_word_vectors(self, encoder):
        before = {name: values.clone() for name, values in encoder.state_dict().items()}
        optimizer = torch.optim.SGD([p for p in encoder.parameters() if p.requires_grad], lr=0.01)
        encoder.train()(torch.tensor([[1, 2], [PAD_ID, PAD_ID]]))[0].square().sum().backward()
        optimizer.step()
        after = encoder.state_dict()

        assert all(values.isfinite().all() for values in after.values())
        assert [name for name in before if torch.equal(before[name], after[name])] == ["words.weight"]
        assert not encoder.words.weight.requires_grad

    @pytest.mark.parametrize("word_noise", [0.0, 0.5])
    def test_adds_no_word_noise_in_eval_mode(self, word_noise):
        torch.manual_seed(0)
        noisy = Encoder(VECTORS, WIDTH, HEADS, word_noise=word_noise).eval()

        first, _ = noisy(PROMPTS)
        second, _ = noisy(PROMPTS)

        assert torch.equal(first, second)

    def test_adds_word_noise_while_training(self):
        torch.manual_seed(0)
        noisy = Encoder(VECTORS, WIDTH, HEADS, word_noise=0.5).train()

        first, _ = noisy(PROMPTS)
        second, _ = noisy(PROMPTS)

        assert not torch.equal(first, second)

    def test_trains_without_noise_when_word_noise_is_zero(self):
        torch.manual_seed(0)
        plain = Encoder(VECTORS, WIDTH, HEADS).train()

        first, _ = plain(PROMPTS)
        second, _ = plain(PROMPTS)

        assert torch.equal(first, second)

    def test_leaves_an_empty_prompt_untouched_by_word_noise(self):
        torch.manual_seed(0)
        noisy = Encoder(VECTORS, WIDTH, HEADS, word_noise=0.5).train()
        empty = torch.full((1, 2), PAD_ID)

        first, _ = noisy(empty)
        second, _ = noisy(empty)

        assert torch.equal(first, second)

    def test_refuses_negative_word_noise(self):
        with pytest.raises(ValueError):
            Encoder(VECTORS, WIDTH, HEADS, word_noise=-0.1)
