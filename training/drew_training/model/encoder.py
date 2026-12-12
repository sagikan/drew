import torch
from torch import nn

from ..text.vocab import PAD_ID

PREFIX_LENGTH = 4


class Encoder(nn.Module):
    """Turns prompts into prefix vectors: the average of their words' frozen GloVe vectors, through a small MLP"""

    def __init__(self, vectors: torch.Tensor, width: int, prefix_length: int = PREFIX_LENGTH) -> None:
        """Creates the frozen pre-trained vectors lookup, the empty prompt vectors, and MLP from given parameters"""
        super().__init__()
        self.words = nn.Embedding.from_pretrained(vectors.float(), freeze=True)
        self.empty = nn.Parameter(torch.zeros(vectors.shape[1]))
        self.k = prefix_length
        self.d = width
        self.net = nn.Sequential(nn.Linear(vectors.shape[1], self.d), nn.GELU(), nn.Linear(self.d, self.k * self.d))

    def average(self, ids: torch.Tensor) -> torch.Tensor:
        """Returns the average word vector of each padded prompt, or the learned vector for an empty one"""
        total = self.words(ids).sum(dim=1)
        count = (ids != PAD_ID).sum(dim=1, keepdim=True)

        return torch.where(count > 0, total / count, self.empty)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Returns each padded prompt's prefix, shaped (batch size, prefix length, width)"""
        return self.net(self.average(ids)).view(-1, self.k, self.d)
