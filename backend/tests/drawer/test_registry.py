import pytest

from drew.drawer.registry import MODELS, load_drawer


class TestLoadDrawer:
    def test_builds_every_registered_model(self):
        drawers = {name: load_drawer(name) for name in MODELS}

        assert all(drawer.name == name for name, drawer in drawers.items())

    def test_refuses_an_unknown_model(self):
        with pytest.raises(RuntimeError, match="Unknown DREW_MODEL"):
            load_drawer("nope")
