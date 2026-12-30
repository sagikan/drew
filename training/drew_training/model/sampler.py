import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..drawings.codec import MAX_TOKENS, VOCAB_SIZE, SpecialToken, Tokens
from ..drawings.drawing import MAX_POINTS, MAX_STROKES
from .cache import KVCache
from .encoder import Encoder
from .transformer import Transformer


@dataclass(frozen=True)
class Settings:
    """How the loop adjusts the model's logits before it draws each token"""

    guidance: float = 2.0
    temperature: float = 0.6
    top_p: float = 0.8
    cache: bool = True

    def __post_init__(self) -> None:
        """Checks that each setting is in its range"""
        if not self.guidance >= 0:
            raise ValueError(f"Guidance must be at least 0, not {self.guidance}.")
        if not self.temperature > 0:
            raise ValueError(f"Temperature must be above 0, not {self.temperature}.")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"Top-p must be above 0 and at most 1, not {self.top_p}.")


@dataclass(frozen=True)
class Pen:
    """Where one drawing stands: what the grammar needs to know about its tokens so far"""

    last: int = SpecialToken.START
    length: int = 1
    strokes: int = 0  # A stroke counts from its first point
    points: int = 0  # Points in the current stroke


def allowed(pen: Pen, max_tokens: int = MAX_TOKENS) -> torch.Tensor:
    """Returns a boolean mask over the vocabulary, True for each token the grammar and Drew's limits allow next"""
    if pen.last == SpecialToken.END or pen.length >= max_tokens:
        return torch.full((VOCAB_SIZE,), False)

    token_ids = torch.arange(VOCAB_SIZE)
    if pen.length == max_tokens - 1:
        return token_ids == SpecialToken.END

    match pen.last:
        case SpecialToken.START | SpecialToken.LIFT:
            mask = token_ids >= len(SpecialToken)
        case point_id if len(SpecialToken) <= point_id < VOCAB_SIZE:
            mask = ~torch.isin(token_ids, torch.tensor([SpecialToken.PAD, SpecialToken.START, point_id]))
            if pen.length >= max_tokens - 2 or pen.strokes == MAX_STROKES:
                mask &= token_ids != SpecialToken.LIFT
            if pen.points == MAX_POINTS:
                mask &= token_ids < len(SpecialToken)
        case _:
            raise ValueError(f"Token {pen.last} can't come before another token.")

    return mask


def advance(pen: Pen, token: int, max_tokens: int = MAX_TOKENS) -> Pen:
    """Returns the pen after one more token, or raises ValueError for a token allowed would refuse"""
    if token < 0 or token >= VOCAB_SIZE:
        raise ValueError(f"Token {token} is not between 0 and {VOCAB_SIZE - 1}.")

    mask = allowed(pen, max_tokens)
    if not mask[token]:
        raise ValueError(f"Token {token} is not allowed to advance after last token {pen.last}.")

    strokes, points = pen.strokes, pen.points
    if token >= len(SpecialToken):
        if pen.last in (SpecialToken.START, SpecialToken.LIFT):
            strokes += 1
            points = 0
        points += 1

    return dataclasses.replace(pen, last=token, length=pen.length + 1, strokes=strokes, points=points)


def guide(conditional: torch.Tensor, unconditional: torch.Tensor, weight: float) -> torch.Tensor:
    """Returns classifier-free guided logits: from the empty prompt's toward the prompt's, past them above weight 1"""
    return unconditional + weight * (conditional - unconditional)


def top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Returns the logits with every token outside the smallest set whose probabilities reach p set to minus infinity"""
    sorted_logits = torch.sort(logits, dim=-1, descending=True).values
    prob = F.softmax(sorted_logits, dim=-1)
    kept = (torch.cumsum(prob, dim=-1) - prob < p).sum(dim=-1, keepdim=True).clamp(min=1)
    cutoff = sorted_logits.gather(-1, kept - 1)

    return logits.masked_fill(logits < cutoff, float("-inf"))


def adjust(
    conditional: torch.Tensor, unconditional: torch.Tensor, masks: torch.Tensor, settings: Settings
) -> torch.Tensor:
    """Returns the next-token logits after guidance, grammar, temperature and top-p, in that order"""
    logits = guide(conditional, unconditional, settings.guidance)
    logits.masked_fill_(~masks, float("-inf"))
    logits = logits / settings.temperature
    logits = top_p(logits, settings.top_p)

    return logits


def pick(logits: torch.Tensor, uniform: float) -> int:
    """Returns the token a uniform number in [0, 1) lands on: the first whose cumulative probability passes it"""
    probabilities = F.softmax(logits.double(), dim=-1)
    cumulative = torch.cumsum(probabilities, dim=-1)
    # The last token with any probability, should rounding leave the total a hair under the number
    last = int(torch.nonzero(probabilities).max())

    return min(int(torch.searchsorted(cumulative, torch.tensor([uniform], dtype=torch.float64), right=True)), last)


@torch.no_grad()
def sample(
    encoder: Encoder,
    transformer: Transformer,
    prompt_ids: torch.Tensor,
    settings: Settings,
    generator: torch.Generator | Callable[[], float],
) -> list[Tokens]:
    """Returns one drawing's tokens per prompt padded to MAX_WORDS, valid by construction; both models in eval mode"""
    # With a function instead of a torch generator, each unfinished drawing takes one of its numbers a step, in order,
    # and the logits are adjusted in 64-bit floats: the page's loop does the same, so equal numbers draw equal tokens
    device = prompt_ids.device
    max_tokens = transformer.config.max_tokens
    b = len(prompt_ids)
    cache = KVCache(len(transformer.blocks)) if settings.cache else None
    prefix = encoder(torch.cat((prompt_ids, torch.zeros_like(prompt_ids))))
    tokens = torch.full((2 * b, 1), SpecialToken.START, device=device)
    pens = [Pen() for _ in range(b)]
    pad_only = torch.arange(VOCAB_SIZE) == SpecialToken.PAD
    while any(pen.last != SpecialToken.END for pen in pens):
        logits = (
            transformer(prefix, tokens, cache)[:, -1].float()
            if cache is None or cache.length == 0
            else transformer(None, tokens[:, -1:], cache)[:, -1].float()
        )
        masks = torch.stack([pad_only if pen.last == SpecialToken.END else allowed(pen, max_tokens) for pen in pens])
        if callable(generator):
            logits = adjust(logits[:b].double(), logits[b:].double(), masks.to(device), settings)
            chosen = [
                SpecialToken.PAD if pen.last == SpecialToken.END else pick(row.cpu(), generator())
                for pen, row in zip(pens, logits, strict=True)
            ]
            next_token = torch.tensor(chosen, device=device)[:, None]
        else:
            logits = adjust(logits[:b], logits[b:], masks.to(device), settings)
            next_token = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator)
        tokens = torch.cat((tokens, next_token.repeat(2, 1)), dim=1)
        pens = [
            pen if pen.last == SpecialToken.END else advance(pen, token, max_tokens)
            for pen, token in zip(pens, next_token[:, 0].tolist(), strict=True)
        ]

    return [row[: row.index(SpecialToken.END) + 1] for row in tokens[:b].tolist()]
