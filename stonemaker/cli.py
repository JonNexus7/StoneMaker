"""Command line: stonemaker make | presets | recipe | share | unshare | match"""
import argparse
import json
import sys

from . import __version__
from .presets import list_presets, load_preset
from .threemf import LAYER_HEIGHTS
from .cores import allow_processes
from .recipe import Recipe, RecipeError, match_filaments


def _recipe(args):
    if getattr(args, "recipe", None):
        return Recipe.load(args.recipe)
    if getattr(args, "code", None):
        return Recipe.from_share_code(args.code)
    return load_preset(args.preset)


def _set(recipe, pairs):
    """Apply --set name=value overrides (values are JSON, or plain text)."""
    params = dict(recipe.params)
    for kv in pairs or []:
        k, _, v = kv.partition("=")
        try:
            params[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            params[k.strip()] = v
    return Recipe(recipe.engine, params, recipe.filaments, recipe.name, recipe.author, recipe.notes, "custom" if pairs else recipe.status)


def cmd_make(args):
    from .pipeline import make
    from .threemf import made_here
    if made_here(args.model):
        print("warning: %s was made by StoneMaker, so it already has a look. Use the original model instead." % args.model)
    r = _set(_recipe(args), args.set)
    bed = tuple(float(x) for x in args.bed_center.split(","))
    make(args.model, r, args.out, scale=args.scale / 100.0, voxel=args.voxel, bed_center=bed, layer=args.layer_height)
    return 0


def cmd_presets(args):
    for name, path in list_presets().items():
        r = Recipe.load(path)
        print("%-22s %-7s %s" % (name, r.status, r.notes))
    return 0


def cmd_recipe(args):
    r = _set(_recipe(args), args.set)
    if args.name:
        r.name = args.name
    if args.author:
        r.author = args.author
    for spec in args.filament or []:
        # role=slot,name,#RRGGBB[,td]
        role, _, rest = spec.partition("=")
        bits = [b.strip() for b in rest.split(",")]
        f = {"slot": int(bits[0])}
        if len(bits) > 1 and bits[1]:
            f["name"] = bits[1]
        if len(bits) > 2 and bits[2]:
            f["color"] = bits[2]
        if len(bits) > 3 and bits[3]:
            f["td"] = float(bits[3])
        if "name" in f and f["name"] != r.filaments.get(role, {}).get("name"):
            r.filaments.get(role, {}).pop("optics", None)     # a different filament: the measurement was the old one's
            r.filaments.get(role, {}).pop("own_color", None)
        elif "color" in f and f["color"].upper() != str(r.filaments.get(role, {}).get("color")).upper():
            f["own_color"] = True                             # recoloured: the colour given counts, not a measurement
        r.filaments.setdefault(role, {}).update(f)
    r.status = "custom"
    Recipe.from_dict(r.to_dict())            # re-validate after edits
    r.save(args.out)
    print("saved", args.out)
    return 0


def cmd_share(args):
    print(Recipe.load(args.recipe).share_code())
    return 0


def cmd_unshare(args):
    r = Recipe.from_share_code(args.code)
    r.save(args.out)
    print("saved %s (%s, %s engine)" % (args.out, r.name, r.engine))
    return 0


def cmd_match(args):
    r = _recipe(args)
    lib = json.load(open(args.library, encoding="utf-8"))
    for role, m in match_filaments(r, lib).items():
        pick = m["pick"]["name"] if m["pick"] else "-"
        de = "" if m["delta_e"] is None else "dE %4.1f" % m["delta_e"]
        print("%-7s %-30s -> %-30s %s%s" % (role, m["want"].get("name"), pick, de, ("   ! " + m["warning"]) if m["warning"] else ""))
    return 0


def cmd_filaments(args):
    from . import filamentdb
    if args.action == "update":
        filamentdb.fetch(args.out)
        return 0
    doc = filamentdb.load()
    if not doc:
        print("No filament library yet: run 'stonemaker filaments update' (needs internet).")
        return 1
    hits = filamentdb.search(doc, " ".join(args.text or []), with_td=not args.all, limit=args.limit)
    for h in hits:
        td = "TD %4.1f" % h["td"] if h.get("td") is not None else "TD  ?  "
        print("%s  %s  %s" % (h["hex"], td, filamentdb.label(h)))
    print("%d shown. %s" % (len(hits), "; ".join(doc["credits"])))
    if not doc.get("fetched"):
        print("FilamentColors.xyz isn't downloaded yet: run 'stonemaker filaments update' (needs internet).")
    return 0


def cmd_graphics(args):
    """List what the app's Render button could run on."""
    from .render import devices
    for i, d in enumerate(devices()):
        print("%s %s (%.1f GB, %d units)" % ("*" if i == 0 else " ", d.name.strip(), d.global_mem_size / 2 ** 30, d.max_compute_units))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="stonemaker", description="Layered-filament jade, marble and granite looks for multi-tool printers.")
    ap.add_argument("--version", action="version", version="StoneMaker " + __version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def source(p, required=True):
        g = p.add_mutually_exclusive_group(required=required)
        g.add_argument("--preset", "-p", help="built-in preset, e.g. jade/icy (see 'stonemaker presets')")
        g.add_argument("--recipe", "-r", help="a recipe file (.stone.json)")
        g.add_argument("--code", "-c", help="a share code (SM1:...)")
        p.add_argument("--set", "-s", action="append", metavar="NAME=VALUE", help="override a setting, e.g. --set nat_share=0.4")

    p = sub.add_parser("make", help="turn a model into a layered multi-part 3MF")
    p.add_argument("model", help="STL, OBJ, 3MF or PLY of one closed solid")
    p.add_argument("-o", "--out", required=True, help="output .3mf")
    source(p)
    p.add_argument("--scale", type=float, default=100.0, help="scale in percent (default 100)")
    p.add_argument("--voxel", type=float, help="voxel size in mm (default 0.1, or 0.12 for jade models over 60 mm; smaller is finer and slower)")
    p.add_argument("--layer-height", type=float, default=0.2, choices=LAYER_HEIGHTS,
                   help="layer height to print at, in mm; it is set in the 3MF (default 0.2)")
    p.add_argument("--bed-center", default="135,135", help="x,y of the bed centre in mm (default 135,135 for a 270 mm bed)")
    p.set_defaults(func=cmd_make)

    p = sub.add_parser("presets", help="list built-in presets")
    p.set_defaults(func=cmd_presets)

    p = sub.add_parser("recipe", help="save a recipe file, starting from a preset, recipe or share code")
    source(p)
    p.add_argument("-o", "--out", required=True, help="output .stone.json")
    p.add_argument("--name")
    p.add_argument("--author")
    p.add_argument("--filament", "-f", action="append", metavar="ROLE=SLOT,NAME,#RRGGBB[,TD]", help="set a role's filament")
    p.set_defaults(func=cmd_recipe)

    p = sub.add_parser("share", help="print a share code for a recipe file")
    p.add_argument("recipe")
    p.set_defaults(func=cmd_share)

    p = sub.add_parser("unshare", help="save a share code as a recipe file")
    p.add_argument("code")
    p.add_argument("-o", "--out", required=True)
    p.set_defaults(func=cmd_unshare)

    p = sub.add_parser("filaments", help="search the filament library, or update it from FilamentColors.xyz")
    p.add_argument("action", choices=["search", "update"])
    p.add_argument("text", nargs="*", help="words to search for, e.g. polymaker translucent")
    p.add_argument("--all", action="store_true", help="also show filaments without a TD value")
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--out", help="update: where to save (default: your StoneMaker data folder)")
    p.set_defaults(func=cmd_filaments)

    p = sub.add_parser("graphics", help="list the graphics cards the app's Render button can use (* is the one it picks)")
    p.set_defaults(func=cmd_graphics)

    p = sub.add_parser("match", help="suggest which of your filaments to use for each role of a recipe")
    source(p)
    p.add_argument("--library", "-l", required=True, help="JSON list of your filaments: [{\"name\", \"color\", \"td\"}, ...]")
    p.set_defaults(func=cmd_match)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if argv is None:                       # run as a program, not called from someone's script
        allow_processes()
    try:
        return args.func(args)
    except (RecipeError, OSError, ValueError) as e:
        print("error:", e, file=sys.stderr)
        return 2

