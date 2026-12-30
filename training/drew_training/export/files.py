import warnings
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from ..drawings.codec import SpecialToken
from ..model.encoder import Encoder
from ..model.transformer import Transformer
from ..text.vocab import MAX_WORDS, PAD_ID, Vocab
from .graphs import CachedDecoder, ExportDecoder, ExportEncoder

OPSET = 18
EXAMPLE_BATCH = 2
EXAMPLE_WORDS = 3
EXAMPLE_TOKENS = 3
EXAMPLE_PAST = 4


def past_names(layers: int, kind: str) -> list[str]:
    """Returns the names of every layer's keys and values, as the cached decoder's inputs or outputs"""
    return [f"{kind}_{part}_{layer}" for layer in range(layers) for part in ("keys", "values")]


def decoder_metadata(transformer: Transformer) -> dict[str, int]:
    """Returns the sizes a decoder file records, so whatever runs it needs nothing else"""
    config = transformer.config

    return {
        "layers": len(transformer.blocks),
        "heads": config.heads,
        "width": config.width,
        "prefix_length": config.prefix_length,
        "max_tokens": config.max_tokens,
    }


def read_metadata(path: Path) -> dict[str, int]:
    """Returns the sizes an ONNX file records"""
    return {prop.key: int(prop.value) for prop in onnx.load(path, load_external_data=False).metadata_props}


def write_metadata(path: Path, metadata: dict[str, int]) -> None:
    """Records sizes in an ONNX file, replacing any it had"""
    model = onnx.load(path)
    del model.metadata_props[:]
    for key, value in metadata.items():
        model.metadata_props.add(key=key, value=str(value))
    onnx.save(model, path)


def write_onnx(
    model: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    path: Path,
    names: tuple[list[str], list[str]],
    axes: dict[str, dict[int, str]],
    metadata: dict[str, int],
) -> None:
    """Writes a model as one ONNX file with the TorchScript exporter, its named dimensions left open, and its sizes"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        torch.onnx.export(
            model.eval(),
            inputs,
            path,
            input_names=names[0],
            output_names=names[1],
            dynamic_axes=axes,
            opset_version=OPSET,
            dynamo=False,
        )
    write_metadata(path, metadata)


def export_encoder(encoder: Encoder, path: Path) -> None:
    """Writes the encoder as one ONNX file: padded word ids in, prefix vectors and their real slots out"""
    ids = torch.full((EXAMPLE_BATCH, EXAMPLE_WORDS), PAD_ID, dtype=torch.long)
    ids[0, :2] = 1
    slots = {0: "batch", 1: "words"}
    write_onnx(
        ExportEncoder(encoder),
        (ids,),
        path,
        (["ids"], ["prefix", "real"]),
        {"ids": slots, "prefix": slots, "real": slots},
        {"width": encoder.config.width, "max_words": MAX_WORDS},
    )


def example_prefix(transformer: Transformer, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns a random prefix and a real mask with the last slots padded, shaped for the transformer"""
    config = transformer.config
    real = torch.ones(batch, config.prefix_length, dtype=torch.bool)
    real[:, config.prefix_length // 2 :] = False

    return torch.randn(batch, config.prefix_length, config.width), real


def export_decoder(transformer: Transformer, path: Path) -> None:
    """Writes the transformer without a cache: the prefix, its real slots and the drawing so far in, logits out"""
    prefix, real = example_prefix(transformer, EXAMPLE_BATCH)
    drawing = torch.full((EXAMPLE_BATCH, EXAMPLE_TOKENS), SpecialToken.START, dtype=torch.long)
    tokens = {0: "batch", 1: "tokens"}
    write_onnx(
        ExportDecoder(transformer),
        (prefix, real, drawing),
        path,
        (["prefix", "real", "tokens"], ["logits"]),
        {"prefix": {0: "batch"}, "real": {0: "batch"}, "tokens": tokens, "logits": tokens},
        decoder_metadata(transformer),
    )


def export_cached_decoder(transformer: Transformer, path: Path) -> None:
    """Writes the transformer with its keys and values as inputs and outputs, one pair per layer"""
    config = transformer.config
    layers = len(transformer.blocks)
    prefix, real = example_prefix(transformer, EXAMPLE_BATCH)
    drawing = torch.full((EXAMPLE_BATCH, EXAMPLE_TOKENS), SpecialToken.START, dtype=torch.long)
    pasts = [
        torch.randn(EXAMPLE_BATCH, config.heads, EXAMPLE_PAST, config.width // config.heads) for _ in range(2 * layers)
    ]
    tokens = {0: "batch", 1: "tokens"}
    write_onnx(
        CachedDecoder(transformer),
        (prefix, real, drawing, *pasts),
        path,
        (["prefix", "real", "tokens", *past_names(layers, "past")], ["logits", *past_names(layers, "present")]),
        {
            "prefix": {0: "batch", 1: "prefix_slots"},
            "real": {0: "batch"},
            "tokens": tokens,
            "logits": tokens,
            **{name: {0: "batch", 2: "past"} for name in past_names(layers, "past")},
            **{name: {0: "batch", 2: "positions"} for name in past_names(layers, "present")},
        },
        decoder_metadata(transformer),
    )


def quantize(source: Path, path: Path) -> None:
    """Writes an 8-bit copy of an ONNX file: its weight matrices quantized, its lookup tables left as they are"""
    quantize_dynamic(source, path, op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
    write_metadata(path, read_metadata(source))


def write_words(vocab: Vocab, path: Path) -> None:
    """Writes the vocabulary's words one per line, in the order of their rows in the GloVe table"""
    words = sorted(vocab.ids, key=vocab.ids.get)
    path.write_text("\n".join(words) + "\n", encoding="utf-8", newline="\n")
