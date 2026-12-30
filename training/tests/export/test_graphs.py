import pytest
import torch
from torch import nn

from drew_training.export.graphs import CachedDecoder, ExportDecoder, ExportEncoder, HalfEmbedding
from drew_training.text.vocab import MAX_WORDS, PAD_ID

from .conftest import TINY, WORDS

# Two prompts with padding, and an empty one
IDS = torch.tensor([[1, 2, 3] + [PAD_ID] * (MAX_WORDS - 3), [4] + [PAD_ID] * (MAX_WORDS - 1), [PAD_ID] * MAX_WORDS])
TOKENS = torch.randint(3, 1028, (3, TINY.max_tokens), generator=torch.Generator().manual_seed(2))


def empty_past(batch: int) -> list[torch.Tensor]:
    """Returns every layer's keys and values for no positions yet"""
    head = TINY.width // TINY.heads

    return [torch.zeros(batch, TINY.heads, 0, head) for _ in range(2 * TINY.layers)]


class TestHalfEmbedding:
    def test_keeps_its_table_as_16_bit_floats(self):
        table = HalfEmbedding(torch.randn(5, 3))

        assert table.weight.dtype == torch.float16

    def test_returns_rows_rounded_to_16_bits_as_32_bit_floats(self):
        weight = torch.randn(5, 3)

        rows = HalfEmbedding(weight)(torch.tensor([[4, 0]]))

        assert rows.dtype == torch.float32
        assert torch.equal(rows, weight.half().float()[[4, 0]][None])


class TestExportEncoder:
    def test_gives_the_encoders_outputs_for_16_bit_vectors(self, encoder):
        prefix, real = ExportEncoder(encoder)(IDS)
        expected_prefix, expected_real = encoder(IDS)

        assert torch.equal(prefix, expected_prefix)
        assert torch.equal(real, expected_real)

    def test_leaves_the_trained_encoders_table_as_it_was(self, encoder):
        ExportEncoder(encoder)

        assert isinstance(encoder.words, nn.Embedding)
        assert encoder.words.weight.dtype == torch.float32
        assert encoder.words.weight.shape[0] == WORDS


class TestExportDecoder:
    def test_gives_the_transformers_logits(self, encoder, transformer):
        prefix = encoder(IDS)

        logits = ExportDecoder(transformer)(*prefix, TOKENS)

        assert torch.equal(logits, transformer(prefix, TOKENS))


class TestCachedDecoder:
    def test_gives_the_transformers_logits_one_token_at_a_time(self, encoder, transformer):
        vectors, real = encoder(IDS)
        decoder = CachedDecoder(transformer)
        expected = transformer((vectors, real), TOKENS)

        logits, *past = decoder(vectors, real, TOKENS[:, :1], *empty_past(3))
        steps = [logits]
        for i in range(1, TINY.max_tokens):
            logits, *past = decoder(vectors[:, :0], real, TOKENS[:, i : i + 1], *past)
            steps.append(logits)

        assert torch.allclose(torch.cat(steps, dim=1), expected, atol=1e-5)

    def test_takes_several_new_tokens_in_one_call(self, encoder, transformer):
        vectors, real = encoder(IDS)
        decoder = CachedDecoder(transformer)
        expected = transformer((vectors, real), TOKENS)

        first, *past = decoder(vectors, real, TOKENS[:, :5], *empty_past(3))
        rest, *_ = decoder(vectors[:, :0], real, TOKENS[:, 5:], *past)

        assert torch.allclose(torch.cat((first, rest), dim=1), expected, atol=1e-5)

    @pytest.mark.parametrize("tokens", [1, 4])
    def test_returns_every_layers_keys_and_values_for_every_position(self, encoder, transformer, tokens):
        vectors, real = encoder(IDS)

        _, *present = CachedDecoder(transformer)(vectors, real, TOKENS[:, :tokens], *empty_past(3))

        assert len(present) == 2 * TINY.layers
        assert all(part.shape == (3, TINY.heads, MAX_WORDS + tokens, TINY.width // TINY.heads) for part in present)
