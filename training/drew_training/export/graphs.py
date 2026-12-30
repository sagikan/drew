import copy
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from ..model.encoder import Encoder
from ..model.transformer import Transformer


class HalfEmbedding(nn.Module):
    """A frozen lookup table stored as 16-bit floats, whose rows come out as 32-bit"""

    def __init__(self, weight: torch.Tensor) -> None:
        """Keeps the table's rows rounded to 16 bits"""
        super().__init__()
        self.register_buffer("weight", weight.detach().half())

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Returns the rows of the given ids, as 32-bit floats"""
        return F.embedding(ids, self.weight).float()


class ExportEncoder(nn.Module):
    """The encoder as it is exported: its GloVe table stored as 16-bit floats, everything else unchanged"""

    def __init__(self, encoder: Encoder) -> None:
        """Copies the encoder, so the trained one keeps its own table"""
        super().__init__()
        self.encoder = copy.deepcopy(encoder).eval()
        self.encoder.words = HalfEmbedding(encoder.words.weight)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the prefix vectors and which slots are real, as Encoder does"""
        return self.encoder(ids)


class ExportDecoder(nn.Module):
    """The drawing transformer without a cache: the whole prefix and drawing so far on every call"""

    def __init__(self, transformer: Transformer) -> None:
        """Wraps the trained transformer"""
        super().__init__()
        self.transformer = transformer

    def forward(self, prefix: torch.Tensor, real: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Returns the logits after each drawing token"""
        return self.transformer((prefix, real), tokens)


class CachedDecoder(nn.Module):
    """The drawing transformer with each layer's past keys and values as plain inputs and outputs"""

    def __init__(self, transformer: Transformer) -> None:
        """Wraps the trained transformer"""
        super().__init__()
        self.transformer = transformer

    def forward(
        self, prefix: torch.Tensor, real: torch.Tensor, tokens: torch.Tensor, *past: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Returns the logits after each new drawing token, then every layer's keys and values so far"""
        t = self.transformer
        B, P = prefix.shape[:2]
        L = past[0].shape[2]
        T = L + P + tokens.shape[1]
        x = torch.cat((prefix, t.tokens(tokens)), dim=1) + t.positions(torch.arange(L, T, device=tokens.device))
        # The prefix's real slots, then every drawing token
        keys = torch.cat((real, torch.ones(B, T, dtype=torch.bool, device=tokens.device)), dim=1)[:, :T]
        mask = (torch.arange(L, T, device=tokens.device)[:, None] >= torch.arange(T, device=tokens.device)) & keys[
            :, None, None, :
        ]
        present = []
        for layer, block in enumerate(t.blocks):
            attention = block.attention
            S = x.shape[1]
            q, k, v = (
                y.reshape(B, S, attention.h, attention.d_h).transpose(1, 2)
                for y in attention.qkv(block.norm1(x)).chunk(3, dim=-1)
            )
            k = torch.cat((past[2 * layer], k), dim=2)
            v = torch.cat((past[2 * layer + 1], v), dim=2)
            present += [k, v]
            scores = (q @ k.transpose(-2, -1)) / sqrt(attention.d_h)
            weights = F.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
            out = (weights @ v).transpose(1, 2).reshape(B, S, -1)
            x = x + attention.proj(out)
            x = x + block.mlp(block.norm2(x))

        return (t.head(t.norm(x)[:, P:]), *present)
