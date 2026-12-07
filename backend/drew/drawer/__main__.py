from ..config import Settings
from .registry import fetch_weights

# The build runs `python -m drew.drawer`, so the weights DREW_MODEL needs ship with the deploy
if __name__ == "__main__":
    model = Settings.from_env().model
    paths = fetch_weights(model)
    print(f"{model}: {len(paths)} weights file(s) ready" + "".join(f"\n  {path}" for path in paths))
