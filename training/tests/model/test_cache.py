import pytest
import torch

from drew_training.model.cache import KVCache

LAYERS = 3
BATCH = 2
HEADS = 4
HEAD_WIDTH = 8
# A first call with a prefix and START, then one position a step
STEPS = (5, 1, 1)


@pytest.fixture(autouse=True)
def seed():
    """Fixes the random numbers of every test"""
    torch.manual_seed(0)


def make_positions(count: int) -> torch.Tensor:
    """Returns random keys or values for count positions, shaped (batch size, heads, positions, head width)"""
    return torch.randn(BATCH, HEADS, count, HEAD_WIDTH)


def fill(cache: KVCache, steps: tuple[int, ...]) -> None:
    """Appends each step's positions to every layer, as one forward call does"""
    for count in steps:
        for layer in range(LAYERS):
            cache.append(layer, make_positions(count), make_positions(count))


class TestKVCache:
    def test_starts_with_no_positions(self):
        cache = KVCache(LAYERS)

        assert cache.length == 0
        assert cache.real is None

    @pytest.mark.parametrize("steps", [STEPS[:1], STEPS[:2], STEPS], ids=["first call", "one step", "two steps"])
    def test_length_counts_the_positions_appended(self, steps):
        cache = KVCache(LAYERS)
        fill(cache, steps)

        assert cache.length == sum(steps)
        assert isinstance(cache.length, int)

    def test_append_returns_the_earlier_and_new_positions_in_order(self):
        cache = KVCache(LAYERS)
        first_keys, first_values = make_positions(5), make_positions(5)
        new_keys, new_values = make_positions(1), make_positions(1)
        cache.append(0, first_keys, first_values)
        keys, values = cache.append(0, new_keys, new_values)

        assert torch.equal(keys, torch.cat((first_keys, new_keys), dim=2))
        assert torch.equal(values, torch.cat((first_values, new_values), dim=2))

    def test_returns_the_given_positions_on_a_layers_first_append(self):
        cache = KVCache(LAYERS)
        given_keys, given_values = make_positions(5), make_positions(5)
        keys, values = cache.append(1, given_keys, given_values)

        assert torch.equal(keys, given_keys)
        assert torch.equal(values, given_values)

    def test_keeps_each_layer_apart(self):
        cache = KVCache(LAYERS)
        layer_keys = [make_positions(5) for _ in range(LAYERS)]
        for layer, keys in enumerate(layer_keys):
            cache.append(layer, keys, keys * 2)

        assert all(torch.equal(cache.keys[layer], keys) for layer, keys in enumerate(layer_keys))
        assert all(torch.equal(cache.values[layer], keys * 2) for layer, keys in enumerate(layer_keys))
