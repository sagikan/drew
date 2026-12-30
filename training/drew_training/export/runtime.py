from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ..model.cache import KVCache
from ..model.transformer import Config
from .files import past_names, read_metadata


def open_session(path: Path, threads: int = 0) -> ort.InferenceSession:
    """Opens an ONNX file for onnxruntime on the CPU, on the given number of threads (0 lets onnxruntime choose)"""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads

    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class OnnxEncoder:
    """encoder.onnx behind Encoder's call: padded word ids in, the prefix vectors and their real slots out"""

    def __init__(self, path: Path, threads: int = 0) -> None:
        """Opens the file"""
        self.session = open_session(path, threads)

    def __call__(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the prefix vectors and which slots are real, on the CPU"""
        prefix, real = self.session.run(None, {"ids": ids.cpu().numpy()})

        return torch.from_numpy(prefix), torch.from_numpy(real)


class OnnxDecoder:
    """A decoder file behind Transformer's call, so sample can draw through onnxruntime"""

    def __init__(self, path: Path, threads: int = 0) -> None:
        """Opens the file and reads its sizes; a file with past keys and values takes a cache, one without doesn't"""
        self.session = open_session(path, threads)
        sizes = read_metadata(path)
        self.config = Config(
            layers=sizes["layers"],
            width=sizes["width"],
            heads=sizes["heads"],
            prefix_length=sizes["prefix_length"],
            max_tokens=sizes["max_tokens"],
        )
        self.blocks = range(self.config.layers)
        self.cached = any(i.name == past_names(1, "past")[0] for i in self.session.get_inputs())

    def __call__(
        self, prefix: tuple[torch.Tensor, torch.Tensor] | None, tokens: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        """Returns the logits after each drawing token, on the CPU; with a cache, only the first call has the prefix"""
        if (cache is not None) != self.cached:
            raise ValueError("A cache needs the cached decoder file, and the plain file needs no cache.")

        tokens = tokens.cpu().numpy()
        if cache is None:
            vectors, real = prefix
            (logits,) = self.session.run(
                None, {"prefix": vectors.detach().cpu().numpy(), "real": real.cpu().numpy(), "tokens": tokens}
            )

            return torch.from_numpy(logits)

        batch = len(tokens)
        names = past_names(self.config.layers, "past")
        if prefix is None:
            vectors = np.zeros((batch, 0, self.config.width), dtype=np.float32)
            past = [part.numpy() for layer in zip(cache.keys, cache.values, strict=True) for part in layer]
        else:
            vectors = prefix[0].detach().cpu().numpy()
            cache.real = prefix[1].cpu()
            head = self.config.width // self.config.heads
            past = [np.zeros((batch, self.config.heads, 0, head), dtype=np.float32) for _ in names]
        logits, *present = self.session.run(
            None,
            {"prefix": vectors, "real": cache.real.numpy(), "tokens": tokens, **dict(zip(names, past, strict=True))},
        )
        cache.keys = [torch.from_numpy(keys) for keys in present[0::2]]
        cache.values = [torch.from_numpy(values) for values in present[1::2]]

        return torch.from_numpy(logits)
