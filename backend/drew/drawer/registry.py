from pathlib import Path

from .base import Drawer
from .placeholder import PlaceholderDrawer
from .weights import WEIGHTS_DIR, check, fetch, version_of

# Every model the API can run, by the name DREW_MODEL picks it with
MODELS: dict[str, type[Drawer]] = {
    PlaceholderDrawer.name: PlaceholderDrawer,
}


def find_model(name: str) -> type[Drawer]:
    """Returns the model registered under a name"""
    if name not in MODELS:
        raise RuntimeError(f"Unknown DREW_MODEL {name!r}. Choose one of: {', '.join(MODELS)}.")

    return MODELS[name]


def load_drawer(name: str, folder: Path = WEIGHTS_DIR) -> Drawer:
    """Builds the named model with the paths of its checked weights files. Runs once per process, at startup"""
    model = find_model(name)
    paths = [check(weights, folder) for weights in model.weights]

    return model(*paths)


def fetch_weights(name: str, folder: Path = WEIGHTS_DIR) -> list[Path]:
    """Downloads the weights the named model needs; the build runs it with `python -m drew.drawer`"""
    return [fetch(weights, folder) for weights in find_model(name).weights]


def model_label(drawer: Drawer) -> str:
    """Names the model a drawing came from: its name, plus the version of its weights when it has any"""
    version = version_of(drawer.weights)

    return f"{drawer.name}@{version}" if version else drawer.name
