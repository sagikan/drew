import torch


class KVCache:
    """Every attention layer's keys and values for the positions already computed, so a step computes only new ones"""

    def __init__(self, layers: int) -> None:
        """Starts with no positions in any layer"""
        self.keys: list[torch.Tensor | None] = [None] * layers
        self.values: list[torch.Tensor | None] = [None] * layers

    @property
    def length(self) -> int:
        """Returns how many positions the cache holds"""
        return 0 if self.keys[0] is None else self.keys[0].shape[2]

    def append(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Adds one layer's keys and values for the new positions, and returns all of that layer's so far"""
        if self.keys[layer] is None:
            self.keys[layer] = keys
            self.values[layer] = values
        else:
            self.keys[layer] = torch.cat((self.keys[layer], keys), dim=2)
            self.values[layer] = torch.cat((self.values[layer], values), dim=2)

        return self.keys[layer], self.values[layer]
