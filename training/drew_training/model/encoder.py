import torch
from torch import nn

from ..text.vocab import MAX_WORDS, PAD_ID
from .transformer import Block, Config, Transformer


class Encoder(nn.Module):
    """Turns prompts into prefix vectors: their words' frozen GloVe vectors, read in context by a small transformer"""

    def __init__(self, vectors: torch.Tensor, width: int, heads: int, layers: int = 2, dropout: float = 0.0) -> None:
        """Creates the frozen GloVe lookup, empty prompt vector, projection, positions, blocks and final LayerNorm"""
        super().__init__()
        self.config = Config(layers=layers, width=width, heads=heads, dropout=dropout)
        self.words = nn.Embedding.from_pretrained(vectors.float(), freeze=True)
        self.empty = nn.Parameter(torch.zeros(width))
        self.proj = nn.Linear(vectors.shape[1], width)
        self.positions = nn.Embedding(MAX_WORDS, width)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(self.config) for _ in range(layers))
        self.norm = nn.LayerNorm(width, bias=False)
        self.proj.apply(Transformer._init_weights)
        self.positions.apply(Transformer._init_weights)
        self.blocks.apply(Transformer._init_weights)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns each prompt's slot vectors, shaped (batch size, slots, width), and which slots hold something"""
        real = ids != PAD_ID
        empty = ~real.any(dim=1)
        slots = torch.arange(ids.shape[1], device=ids.device)
        stand_in = (slots == 0) & empty[:, None]
        x = self.proj(self.words(ids))
        x = torch.where(stand_in[..., None], self.empty, x)
        x = x + self.positions(slots)
        x = self.drop(x)
        real = real | stand_in
        mask = real[:, None, None, :]
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)

        return x, real
