from pathlib import Path

import pytest
import torch

from drew_training.export.files import export_cached_decoder, export_decoder, export_encoder
from drew_training.model.encoder import Encoder
from drew_training.model.transformer import Config, Transformer

TINY = Config(layers=2, width=16, heads=4, max_tokens=12)
WORDS = 11
WORD_WIDTH = 8


@pytest.fixture(scope="session")
def encoder() -> Encoder:
    """A tiny untrained encoder whose word vectors are already 16-bit, as vectors.npy stores them"""
    torch.manual_seed(0)

    return Encoder(torch.randn(WORDS, WORD_WIDTH).half().float(), width=TINY.width, heads=TINY.heads).eval()


@pytest.fixture(scope="session")
def transformer() -> Transformer:
    """A tiny untrained drawing transformer"""
    torch.manual_seed(1)

    return Transformer(TINY).eval()


@pytest.fixture(scope="session")
def files(tmp_path_factory, encoder, transformer) -> dict[str, Path]:
    """The tiny models exported once for every test: encoder, decoder and cached decoder"""
    folder = tmp_path_factory.mktemp("onnx")
    paths = {name: folder / f"{name}.onnx" for name in ("encoder", "decoder", "cached")}
    export_encoder(encoder, paths["encoder"])
    export_decoder(transformer, paths["decoder"])
    export_cached_decoder(transformer, paths["cached"])

    return paths
