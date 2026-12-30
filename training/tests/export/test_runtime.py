import pytest
import torch
from torch.nn import functional as F

from drew_training.export.runtime import OnnxDecoder, OnnxEncoder, open_session
from drew_training.model.cache import KVCache
from drew_training.model.sampler import Settings, sample
from drew_training.text.vocab import MAX_WORDS, PAD_ID

from .conftest import TINY

# Two-word prompts, a one-word and an empty one, padded to every slot
PROMPTS = F.pad(torch.tensor([[1, 2], [3, PAD_ID], [4, 5], [PAD_ID, PAD_ID]]), (0, MAX_WORDS - 2), value=PAD_ID)
SEEDS = range(5)


class TestOpenSession:
    def test_opens_a_file_on_the_cpu(self, files):
        session = open_session(files["encoder"])

        assert session.get_providers() == ["CPUExecutionProvider"]

    def test_runs_on_the_given_number_of_threads(self, files):
        session = open_session(files["encoder"], threads=1)

        assert session.get_session_options().intra_op_num_threads == 1


class TestOnnxEncoder:
    def test_gives_the_encoders_outputs(self, files, encoder):
        prefix, real = OnnxEncoder(files["encoder"])(PROMPTS)
        expected_prefix, expected_real = encoder(PROMPTS)

        assert torch.allclose(prefix, expected_prefix, atol=1e-5)
        assert torch.equal(real, expected_real)


class TestOnnxDecoder:
    @pytest.mark.parametrize("name", ["decoder", "cached"])
    def test_reads_the_transformers_sizes_from_the_file(self, files, name):
        decoder = OnnxDecoder(files[name])

        assert decoder.config == TINY
        assert len(decoder.blocks) == TINY.layers

    @pytest.mark.parametrize(("name", "cached"), [("decoder", False), ("cached", True)])
    def test_knows_whether_its_file_takes_a_cache(self, files, name, cached):
        decoder = OnnxDecoder(files[name])

        assert decoder.cached == cached

    @pytest.mark.parametrize(("name", "cache"), [("decoder", True), ("cached", False)])
    def test_refuses_a_cache_its_file_doesnt_match(self, files, encoder, name, cache):
        decoder = OnnxDecoder(files[name])

        with pytest.raises(ValueError, match="cache"):
            decoder(encoder(PROMPTS), torch.ones(4, 1, dtype=torch.long), KVCache(TINY.layers) if cache else None)

    def test_fills_the_cache_like_the_transformer(self, files, encoder, transformer):
        prefix = encoder(PROMPTS)
        tokens = torch.ones(4, 3, dtype=torch.long)
        cache, expected = KVCache(TINY.layers), KVCache(TINY.layers)

        OnnxDecoder(files["cached"])(prefix, tokens, cache)
        transformer(prefix, tokens, expected)

        assert cache.length == expected.length == MAX_WORDS + 3
        assert torch.equal(cache.real, expected.real)
        assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(cache.keys, expected.keys, strict=True))

    @pytest.mark.parametrize(("name", "cache"), [("decoder", False), ("cached", True)])
    def test_lets_sample_draw_what_the_pytorch_models_draw(self, files, encoder, transformer, name, cache):
        settings = Settings(cache=cache)
        onnx_encoder, onnx_decoder = OnnxEncoder(files["encoder"]), OnnxDecoder(files[name])

        for seed in SEEDS:
            drawn = sample(onnx_encoder, onnx_decoder, PROMPTS, settings, torch.Generator().manual_seed(seed))
            expected = sample(encoder, transformer, PROMPTS, settings, torch.Generator().manual_seed(seed))
            assert drawn == expected
