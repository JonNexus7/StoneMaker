"""Built-in presets, stored as ordinary recipe files: presets/<family>/<name>.json."""
from pathlib import Path

HERE = Path(__file__).parent


def list_presets():
    return {"%s/%s" % (p.parent.name, p.stem): p for p in sorted(HERE.glob("*/*.json"))}


def load_preset(name):
    from ..recipe import Recipe, RecipeError
    found = list_presets()
    if name not in found:
        raise RecipeError("no preset %r. Available: %s" % (name, ", ".join(found)))
    return Recipe.load(found[name])
