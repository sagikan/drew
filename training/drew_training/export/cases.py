import base64
import json
from collections.abc import Iterable
from pathlib import Path

import torch

from ..drawings.codec import decode
from ..model.cache import KVCache
from ..model.encoder import Encoder
from ..model.sampler import Settings, sample
from ..model.transformer import Transformer
from ..text.vocab import MAX_WORDS, PAD_ID, Vocab, tokenize


def half_base64(values: torch.Tensor) -> str:
    """Returns the values as little-endian 16-bit floats, in base64"""
    return base64.b64encode(values.detach().cpu().half().numpy().astype("<f2").tobytes()).decode("ascii")


def tokenizer_cases(vocab: Vocab, prompts: Iterable[str]) -> dict:
    """Returns each prompt's words and ids, with the part of the vocabulary they use"""
    cases = [{"prompt": prompt, "words": tokenize(prompt), "ids": vocab.encode(prompt)} for prompt in prompts]
    used = sorted({word for case in cases for word in case["words"] if word in vocab.ids})

    return {"vocab": {word: vocab.ids[word] for word in used}, "cases": cases}


class RecordingDecoder:
    """A decoder that rounds the logits after each call's last token to 16 bits, and keeps them"""

    def __init__(self, decoder: Transformer) -> None:
        """Wraps the decoder, with nothing recorded yet"""
        self.decoder = decoder
        self.config = decoder.config
        self.blocks = decoder.blocks
        self.steps: list[torch.Tensor] = []

    def __call__(
        self, prefix: tuple[torch.Tensor, torch.Tensor] | None, tokens: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        """Returns the logits after the last token only, rounded as they are recorded"""
        # Rounded before the sampler sees them, so the recorded logits are exactly the ones it drew from
        last = self.decoder(prefix, tokens, cache)[:, -1].detach().cpu().half().float()
        self.steps.append(last)

        return last[:, None]


def sampling_case(
    encoder: Encoder, decoder: Transformer, vocab: Vocab, prompt: str, settings: Settings, seed: int
) -> dict:
    """Draws one prompt from seeded uniform numbers, and returns what another loop needs to draw it the same"""
    ids = vocab.encode(prompt)
    padded = torch.tensor([ids + [PAD_ID] * (MAX_WORDS - len(ids))])
    recorder = RecordingDecoder(decoder)
    generator = torch.Generator().manual_seed(seed)
    uniforms: list[float] = []

    def uniform() -> float:
        """Gives the next seeded number in [0, 1), and records it"""
        uniforms.append(torch.rand((), generator=generator, dtype=torch.float64).item())

        return uniforms[-1]

    (tokens,) = sample(encoder, recorder, padded, settings, uniform)
    # One row a step: the prompt's logits, then the empty prompt's
    logits = torch.stack(recorder.steps)

    return {
        "prompt": prompt,
        "ids": ids,
        "settings": {"guidance": settings.guidance, "temperature": settings.temperature, "top_p": settings.top_p},
        "max_tokens": decoder.config.max_tokens,
        "steps": len(recorder.steps),
        "logits": half_base64(logits),
        "uniforms": uniforms,
        "tokens": tokens,
        "strokes": [[list(point) for point in stroke] for stroke in decode(tokens)],
    }


def write_cases(path: Path, cases: object) -> int:
    """Writes cases as JSON, and returns the file's size in bytes"""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(cases, ensure_ascii=False, separators=(",", ":")) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")

    return path.stat().st_size
