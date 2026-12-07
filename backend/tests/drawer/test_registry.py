import hashlib
import io

import pytest

from drew.drawer.placeholder import PlaceholderDrawer
from drew.drawer.registry import MODELS, fetch_weights, find_model, load_drawer, model_label
from drew.drawer.weights import Weights, WeightsError, version_of

CONTENT = b"tiny weights"
TINY_WEIGHTS = Weights("tiny.bin", "https://example.com/tiny.bin", hashlib.sha256(CONTENT).hexdigest())


class Tiny:
    """A model with one weights file, standing in for a trained one"""

    name = "tiny"
    weights = (TINY_WEIGHTS,)

    def __init__(self, path):
        """Keeps the path it was built with"""
        self.path = path

    def draw(self, prompt, size):
        """Draws one dot in the corner"""
        return [[(0, 0)]]


@pytest.fixture
def tiny(monkeypatch):
    """Registers the Tiny model for one test"""
    monkeypatch.setitem(MODELS, Tiny.name, Tiny)

    return Tiny


class TestFindModel:
    def test_keeps_the_placeholder_registered(self):
        assert find_model("placeholder") is PlaceholderDrawer

    def test_refuses_an_unknown_model(self):
        with pytest.raises(RuntimeError, match="Unknown DREW_MODEL"):
            find_model("nope")


class TestLoadDrawer:
    def test_builds_every_registered_model_without_weights(self, tmp_path):
        drawers = {name: load_drawer(name, tmp_path) for name, model in MODELS.items() if not model.weights}

        assert "placeholder" in drawers
        assert all(drawer.name == name for name, drawer in drawers.items())

    def test_builds_a_model_with_the_path_of_its_checked_weights(self, tmp_path, tiny):
        (tmp_path / "tiny.bin").write_bytes(CONTENT)
        drawer = load_drawer("tiny", tmp_path)

        assert drawer.path == tmp_path / "tiny.bin"

    def test_refuses_to_build_a_model_whose_weights_dont_check_out(self, tmp_path, tiny):
        (tmp_path / "tiny.bin").write_bytes(b"swapped")

        with pytest.raises(WeightsError):
            load_drawer("tiny", tmp_path)


class TestFetchWeights:
    def test_downloads_what_the_model_needs(self, tmp_path, tiny, monkeypatch):
        monkeypatch.setattr("drew.drawer.weights.urlopen", lambda url, timeout, context: io.BytesIO(CONTENT))
        paths = fetch_weights("tiny", tmp_path)

        assert paths == [tmp_path / "tiny.bin"]
        assert paths[0].read_bytes() == CONTENT

    def test_has_nothing_to_download_for_the_placeholder(self, tmp_path):
        assert fetch_weights("placeholder", tmp_path) == []


class TestModelLabel:
    def test_names_a_model_without_weights_by_its_name(self):
        assert model_label(PlaceholderDrawer()) == "placeholder"

    def test_adds_the_version_of_the_weights(self, tmp_path):
        assert model_label(Tiny(tmp_path)) == f"tiny@{version_of(Tiny.weights)}"
