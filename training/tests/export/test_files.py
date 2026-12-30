import numpy as np
import onnx
import pytest
import torch
from torch import nn

from drew_training.export.files import (
    decoder_metadata,
    example_prefix,
    past_names,
    quantize,
    read_metadata,
    write_metadata,
    write_onnx,
    write_words,
)
from drew_training.export.runtime import open_session
from drew_training.text.vocab import MAX_WORDS, PAD_ID, Vocab, load_vocab

from .conftest import TINY, WORD_WIDTH

TOLERANCE = 1e-5
GENERATOR = torch.Generator().manual_seed(3)


def random_ids(batch: int, words: int) -> torch.Tensor:
    """Returns random padded prompts, the first one empty"""
    ids = torch.randint(1, 11, (batch, words), generator=GENERATOR)
    ids[:, words // 2 + 1 :] = PAD_ID
    ids[0] = PAD_ID

    return ids


def random_tokens(batch: int, length: int) -> torch.Tensor:
    """Returns random drawing tokens"""
    return torch.randint(3, 1028, (batch, length), generator=GENERATOR)


def run_cached(
    session, prefix: tuple[torch.Tensor, torch.Tensor], tokens: torch.Tensor, steps: list[int]
) -> np.ndarray:
    """Runs the cached decoder file over the tokens in calls of the given sizes, and returns all the logits"""
    vectors, real = (part.detach().numpy() for part in prefix)
    batch = len(tokens)
    names = past_names(TINY.layers, "past")
    past = {name: np.zeros((batch, TINY.heads, 0, TINY.width // TINY.heads), np.float32) for name in names}
    logits, start = [], 0
    for size in steps:
        out = session.run(
            None, {"prefix": vectors, "real": real, "tokens": tokens[:, start : start + size].numpy(), **past}
        )
        logits.append(out[0])
        past = dict(zip(names, out[1:], strict=True))
        vectors = vectors[:, :0]
        start += size

    return np.concatenate(logits, axis=1)


@pytest.fixture(scope="module")
def quantized(files, tmp_path_factory):
    """The tiny encoder and decoder quantized"""
    folder = tmp_path_factory.mktemp("int8")
    paths = {name: folder / f"{name}.onnx" for name in ("encoder", "decoder")}
    for name, path in paths.items():
        quantize(files[name], path)

    return paths


class TestPastNames:
    def test_names_each_layers_keys_then_values(self):
        names = past_names(2, "past")

        assert names == ["past_keys_0", "past_values_0", "past_keys_1", "past_values_1"]


class TestDecoderMetadata:
    def test_records_the_decoders_sizes(self, transformer):
        metadata = decoder_metadata(transformer)

        assert metadata == {"layers": 2, "heads": 4, "width": 16, "prefix_length": MAX_WORDS, "max_tokens": 12}


class TestReadMetadata:
    def test_reads_the_sizes_an_export_records(self, files, transformer):
        metadata = read_metadata(files["cached"])

        assert metadata == decoder_metadata(transformer)


class TestWriteMetadata:
    def test_replaces_the_sizes_a_file_had(self, files, tmp_path):
        path = tmp_path / "copy.onnx"
        path.write_bytes(files["decoder"].read_bytes())

        write_metadata(path, {"width": 3})

        assert read_metadata(path) == {"width": 3}


class TestWriteOnnx:
    def test_leaves_the_named_dimensions_open(self, tmp_path):
        path = tmp_path / "linear.onnx"
        layer = nn.Linear(4, 2)

        write_onnx(
            layer, (torch.randn(3, 4),), path, (["x"], ["y"]), {"x": {0: "batch"}, "y": {0: "batch"}}, {"size": 4}
        )
        session = open_session(path)

        for batch in (1, 5):
            x = torch.randn(batch, 4)
            (y,) = session.run(None, {"x": x.numpy()})
            assert np.allclose(y, layer(x).detach().numpy(), atol=TOLERANCE)
        assert read_metadata(path) == {"size": 4}


class TestExportEncoder:
    @pytest.mark.parametrize("shape", [(3, 5), (1, 1), (1, MAX_WORDS), (4, 1)])
    def test_matches_the_encoder_at_any_batch_and_prompt_length(self, files, encoder, shape):
        ids = random_ids(*shape)

        prefix, real = open_session(files["encoder"]).run(None, {"ids": ids.numpy()})
        expected_prefix, expected_real = encoder(ids)

        assert np.abs(prefix - expected_prefix.detach().numpy()).max() < TOLERANCE
        assert np.array_equal(real, expected_real.numpy())

    def test_stores_the_word_vectors_as_16_bit_floats(self, files):
        tables = [t for t in onnx.load(files["encoder"]).graph.initializer if tuple(t.dims) == (11, WORD_WIDTH)]

        assert [t.data_type for t in tables] == [onnx.TensorProto.FLOAT16]

    def test_records_the_width_and_the_word_slots(self, files):
        metadata = read_metadata(files["encoder"])

        assert metadata == {"width": TINY.width, "max_words": MAX_WORDS}


class TestExamplePrefix:
    def test_returns_a_prefix_with_its_last_slots_padded(self, transformer):
        vectors, real = example_prefix(transformer, 3)

        assert vectors.shape == (3, MAX_WORDS, TINY.width)
        assert real[:, : MAX_WORDS // 2].all()
        assert not real[:, MAX_WORDS // 2 :].any()


class TestExportDecoder:
    @pytest.mark.parametrize(("batch", "length"), [(3, 7), (1, 1), (1, TINY.max_tokens), (5, 1)])
    def test_matches_the_transformer_at_any_batch_and_length(self, files, encoder, transformer, batch, length):
        prefix = encoder(random_ids(batch, MAX_WORDS))
        tokens = random_tokens(batch, length)

        (logits,) = open_session(files["decoder"]).run(
            None, {"prefix": prefix[0].detach().numpy(), "real": prefix[1].numpy(), "tokens": tokens.numpy()}
        )

        assert np.abs(logits - transformer(prefix, tokens).detach().numpy()).max() < TOLERANCE


class TestExportCachedDecoder:
    @pytest.mark.parametrize("batch", [1, 3])
    def test_matches_the_transformer_token_by_token_through_a_whole_drawing(self, files, encoder, transformer, batch):
        prefix = encoder(random_ids(batch, MAX_WORDS))
        tokens = random_tokens(batch, TINY.max_tokens)

        logits = run_cached(open_session(files["cached"]), prefix, tokens, [1] * TINY.max_tokens)

        assert np.abs(logits - transformer(prefix, tokens).detach().numpy()).max() < TOLERANCE

    def test_takes_several_new_tokens_in_one_call(self, files, encoder, transformer):
        prefix = encoder(random_ids(2, MAX_WORDS))
        tokens = random_tokens(2, TINY.max_tokens)

        logits = run_cached(open_session(files["cached"]), prefix, tokens, [5, 1, TINY.max_tokens - 6])

        assert np.abs(logits - transformer(prefix, tokens).detach().numpy()).max() < TOLERANCE

    def test_records_the_decoders_sizes(self, files, transformer):
        metadata = read_metadata(files["cached"])

        assert metadata == decoder_metadata(transformer)


class TestQuantize:
    @pytest.mark.parametrize("name", ["encoder", "decoder"])
    def test_stores_the_weight_matrices_as_8_bit_integers(self, quantized, name):
        types = {t.data_type for t in onnx.load(quantized[name]).graph.initializer if len(t.dims) == 2}

        assert onnx.TensorProto.INT8 in types

    def test_leaves_the_word_vectors_as_16_bit_floats(self, quantized):
        tables = [t for t in onnx.load(quantized["encoder"]).graph.initializer if tuple(t.dims) == (11, WORD_WIDTH)]

        assert [t.data_type for t in tables] == [onnx.TensorProto.FLOAT16]

    def test_keeps_the_files_sizes(self, files, quantized):
        metadata = read_metadata(quantized["decoder"])

        assert metadata == read_metadata(files["decoder"])

    def test_gives_logits_close_to_the_full_files(self, files, quantized, encoder):
        prefix = encoder(random_ids(3, MAX_WORDS))
        inputs = {
            "prefix": prefix[0].detach().numpy(),
            "real": prefix[1].numpy(),
            "tokens": random_tokens(3, 6).numpy(),
        }

        (full,) = open_session(files["decoder"]).run(None, inputs)
        (small,) = open_session(quantized["decoder"]).run(None, inputs)

        assert np.abs(small - full).max() < 0.1 * np.abs(full).max()


class TestWriteWords:
    def test_writes_the_words_in_the_order_of_their_rows(self, tmp_path):
        vocab = Vocab(ids={"cat": 2, "a": 1, "tree": 3}, vectors=np.zeros((4, 2), np.float16))

        write_words(vocab, tmp_path / "vocab.txt")

        assert (tmp_path / "vocab.txt").read_text(encoding="utf-8") == "a\ncat\ntree\n"

    def test_writes_what_load_vocab_reads_back(self, tmp_path):
        vocab = Vocab(ids={"cat": 2, "a": 1, "tree": 3}, vectors=np.zeros((4, 2), np.float16))
        np.save(tmp_path / "vectors.npy", vocab.vectors)

        write_words(vocab, tmp_path / "vocab.txt")

        assert load_vocab(tmp_path).ids == vocab.ids
