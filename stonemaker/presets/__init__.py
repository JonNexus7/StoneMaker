"""Built-in presets, stored as ordinary recipe files: presets/<family>/<name>.json."""
from pathlib import Path

HERE = Path(__file__).parent


ORDER = ["jade/glass", "jade/icy", "jade/glutinous", "jade/fine-bean", "jade/bean", "jade/moss-in-snow",
         "jade/emerald-vein", "jade/oil-green", "jade/celadon",
         "marble/calacatta", "marble/carrara", "marble/statuary", "marble/sculptors-white",
         "marble/nero-marquina", "marble/bardiglio", "granite/fine",
         "granite/salt-and-pepper", "granite/bianco-sardo", "granite/impala",
         "granite/coarse-white", "weathered/stone"]


def list_presets():
    """Presets in a fixed order: jade from clearest to deepest green, then marble, then granite, then weathered stone (others after)."""
    found = {"%s/%s" % (p.parent.name, p.stem): p for p in sorted(HERE.glob("*/*.json"))}
    rank = {n: i for i, n in enumerate(ORDER)}
    return dict(sorted(found.items(), key=lambda kv: (rank.get(kv[0], len(ORDER)), kv[0])))


def load_preset(name):
    from ..recipe import Recipe, RecipeError
    found = list_presets()
    if name not in found:
        raise RecipeError("no preset %r. Available: %s" % (name, ", ".join(found)))
    return Recipe.load(found[name])
