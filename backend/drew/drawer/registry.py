from .base import Drawer
from .placeholder import PlaceholderDrawer

# Every model the API can run, by the name DREW_MODEL picks it with
MODELS: dict[str, type[Drawer]] = {
    PlaceholderDrawer.name: PlaceholderDrawer,
}


def load_drawer(name: str) -> Drawer:
    """Builds the named model. Runs once per process at startup, so a real model loads its weights here"""
    if name not in MODELS:
        raise RuntimeError(f"Unknown DREW_MODEL {name!r}. Choose one of: {', '.join(MODELS)}.")

    return MODELS[name]()
