from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from ..drawings.codec import MAX_TOKENS, VOCAB_SIZE
from ..text.vocab import MAX_WORDS
from .cache import KVCache

INIT_STD = 0.02


@dataclass(frozen=True)
class Config:
    """The sizes of a drawing transformer"""

    layers: int
    width: int
    heads: int
    prefix_length: int = MAX_WORDS
    max_tokens: int = MAX_TOKENS
    dropout: float = 0.0

    @property
    def positions(self) -> int:
        """Returns how many positions the model reads at most: the prefix, then the drawing"""
        return self.prefix_length + self.max_tokens


SMALL = Config(layers=6, width=256, heads=8)
MEDIUM = Config(layers=8, width=384, heads=8)


def causal_mask(size: int) -> torch.Tensor:
    """Returns a size × size boolean matrix, True where the row's position may read the column's: itself and earlier"""
    return torch.tril(torch.ones(size, size, dtype=torch.bool))


def expected_parameters(config: Config) -> int:
    """Returns the parameter count the guide's formula expects: 12·L·d² + 1028·d + P·d"""
    return (12 * config.layers * config.width + VOCAB_SIZE + config.positions) * config.width


class Attention(nn.Module):
    """Masked multi-head self-attention: each position mixes in the values of the positions its mask marks True"""

    def __init__(self, config: Config) -> None:
        """Creates the joint query, key and value projection, the output projection and the dropouts"""
        super().__init__()
        d = config.width
        self.h = config.heads
        if d % self.h != 0:
            raise ValueError(f"{self.h} heads don't divide a width of {d}.")
        self.d_h = d // self.h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, cache: KVCache | None = None, layer: int = 0
    ) -> torch.Tensor:
        """Returns the attention output for x, both shaped (batch size, positions, width)"""
        B, S, d = x.shape
        q, k, v = (y.view(B, S, self.h, self.d_h).transpose(1, 2) for y in self.qkv(x).chunk(3, dim=-1))
        if cache is not None:
            k, v = cache.append(layer, k, v)
        # (Q @ K^T) / sqrt(d // h) with -inf wherever mask is False (for softmax)
        scores = (q @ k.transpose(-2, -1)) / sqrt(self.d_h)
        scores.masked_fill_(~mask, float("-inf"))
        # Softmax normalization of query-key compatibility with dropout regularization
        weights = self.attn_drop(F.softmax(scores, dim=-1))
        # Multiplication of weights by V to get weighted values, then transpose back + heads merge
        out = (weights @ v).transpose(1, 2).reshape(B, S, d)
        # Final d->d projection + residual dropout
        out = self.resid_drop(self.proj(out))

        return out


class MLP(nn.Module):
    """The feed-forward part of a block: width to 4 × width and back, with a GELU between"""

    def __init__(self, config: Config) -> None:
        """Creates the two linear layers and the dropout"""
        super().__init__()
        d = config.width
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.proj = nn.Linear(4 * d, d, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the MLP output for x, both shaped (batch size, positions, width)"""
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """One transformer block: pre-LN attention, then a pre-LN MLP, each added back to its input"""

    def __init__(self, config: Config) -> None:
        """Creates the two LayerNorms, the attention and the MLP"""
        super().__init__()
        d = config.width
        self.norm1 = nn.LayerNorm(d, bias=False)
        self.attention = Attention(config)
        self.norm2 = nn.LayerNorm(d, bias=False)
        self.mlp = MLP(config)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, cache: KVCache | None = None, layer: int = 0
    ) -> torch.Tensor:
        """Returns the block output for x, both shaped (batch size, positions, width)"""
        x = x + self.attention(self.norm1(x), mask, cache, layer)

        return x + self.mlp(self.norm2(x))


class Transformer(nn.Module):
    """Predicts the next drawing token at every position, from a prompt's prefix and the drawing tokens so far"""

    def __init__(self, config: Config) -> None:
        """Creates the causal mask, embeddings, blocks, final LayerNorm and the head tied to the token embedding"""
        super().__init__()
        self.config = config
        d = config.width
        self.register_buffer("mask", causal_mask(config.positions), persistent=False)
        self.tokens = nn.Embedding(VOCAB_SIZE, d)
        self.positions = nn.Embedding(config.positions, d)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(d, bias=False)
        self.head = nn.Linear(d, VOCAB_SIZE, bias=False)
        self.head.weight = self.tokens.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Draws a linear or embedding layer's weights from a small normal distribution and zeroes its bias"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=INIT_STD)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=INIT_STD)

    def forward(
        self, prefix: tuple[torch.Tensor, torch.Tensor] | None, tokens: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        """Returns the logits after each given drawing token; with a cache, only the first call takes the prefix"""
        offset = cache.length if cache is not None else 0

        S = tokens.shape[1]
        K = self.config.prefix_length
        if prefix is not None:
            vectors, real = prefix
            if vectors.shape[1] != K:
                raise ValueError(f"Lengths of configured ({K}) and given ({vectors.shape[1]}) prefixes don't match.")
            S += K
        else:
            real = cache.real if cache is not None else None
        T = S + offset
        if self.config.positions < T:
            raise ValueError(f"Sequence of length {T} exceeds max positions count ({self.config.positions}).")
        if cache is not None:
            cache.real = real
        B = tokens.shape[0]
        if real is not None:
            keys = torch.cat((real, torch.ones(B, T - K, dtype=torch.bool, device=tokens.device)), dim=1)

        # Concatenation of the prefix, if given, and the embedded drawing tokens, plus each position's vector
        out = (
            torch.cat((vectors, self.tokens(tokens)), dim=1) if prefix is not None else self.tokens(tokens)
        ) + self.positions(torch.arange(offset, T, device=tokens.device))
        # Dropout regularization on the embeddings
        out = self.drop(out)
        # Masking (at/before query + real)
        mask = self.mask[offset:T, :T]
        if real is not None:
            mask = mask & keys[:, None, None, :]
        # Application of all transformer blocks, sequentially
        for layer, block in enumerate(self.blocks):
            out = block(out, mask, cache, layer)
        # Layer normalization + slice to drawing tokens only (prefix positions don't predict)
        out = self.norm(out)
        if prefix is not None:
            out = out[:, K:]

        return self.head(out)
