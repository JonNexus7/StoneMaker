"""Make a reference card: one 26 mm test dome per preset of a family, on a labelled card.

    python scripts/make_card.py jade  [-o "StoneMaker jade card.3mf"]
    python scripts/make_card.py stone [-o "StoneMaker stone card.3mf"]

Every dome is made with StoneMaker itself, exactly as the app makes the test dome, and its number is cut
(mirrored) into its underside.
  jade:  green card (slot 4) with raised white lettering (slot 3); slots 1 jade, 2 natural, 3 white, 4 green.
  stone: white card (slot 3) with raised black lettering (slot 1); slots 1 black, 2 natural, 3 white, 4 grey.
"""
import argparse
import os
import sys
import tempfile

import manifold3d as mf
import numpy as np
import trimesh
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stonemaker import engines                                      # noqa: E402
from stonemaker.parts import to_arrays                              # noqa: E402
from stonemaker.pipeline import default_voxel                      # noqa: E402
from stonemaker.presets import load_preset                         # noqa: E402
from stonemaker.threemf import write_3mf                           # noqa: E402
from stonemaker.voxel import load_model, voxelize                  # noqa: E402

FAMILIES = {
    "jade": dict(rows=[["jade/glass", "jade/icy", "jade/glutinous"],
                       ["jade/fine-bean", "jade/bean", "jade/moss-in-snow"],
                       ["jade/emerald-vein", "jade/oil-green", "jade/celadon"]],
                 title="3D LAYERED JADE", card_slot=4, text_slot=3,
                 slots={1: "Translucent jade", 2: "Translucent natural", 3: "Opaque white", 4: "Translucent green"}),
    "stone": dict(rows=[["marble/calacatta", "marble/carrara", "marble/statuary"],
                        ["marble/sculptors-white", "marble/nero-marquina", "marble/bardiglio"],
                        ["granite/fine", "granite/salt-and-pepper", "granite/bianco-sardo"],
                        ["granite/impala", "granite/coarse-white"]],
                  title="3D LAYERED STONE", card_slot=3, text_slot=1,
                  slots={1: "Black", 2: "Translucent natural", 3: "Opaque white", 4: "Translucent grey"}),
}
PX, PY, R = 41.0, 41.0, 13.0          # dome spacing and radius (the app's test dome)
T_CARD, T_TXT = 1.0, 0.6              # card thickness; lettering stands 0.6 mm (3 layers) proud
FP = FontProperties(family="DejaVu Sans", weight="bold")


def M(V, F):
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(F, np.uint32)))


def text_shape(s, size):
    tp = TextPath((0, 0), s, size=size, prop=FP)
    polys = sorted([Polygon(p).buffer(0) for p in tp.to_polygons() if len(p) > 2], key=lambda p: -p.area)
    shapes = []
    for p in polys:                                   # glyph holes (the inside of an 'o') are cut from their outline
        for k, sh in enumerate(shapes):
            if sh.contains(p.representative_point()):
                shapes[k] = sh.difference(p)
                break
        else:
            shapes.append(p)
    return unary_union(shapes)


def extrude(shape, z0, h, mirror=False):
    out = mf.Manifold()
    for g in (shape.geoms if shape.geom_type == "MultiPolygon" else [shape]):
        m = trimesh.creation.extrude_polygon(g, h)
        V, F = m.vertices.copy(), m.faces
        if mirror:
            V[:, 0] *= -1
            F = F[:, ::-1]
        V[:, 2] += z0
        out = out + M(V, F)
    return out


def centred(shape, cx, cy):
    b = shape.bounds
    return affinity.translate(shape, cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2)


def on_baseline(shape, cx, base):
    b = shape.bounds
    return affinity.translate(shape, cx - (b[0] + b[2]) / 2, base)


def test_dome():
    path = os.path.join(tempfile.gettempdir(), "stonemaker-card-dome.stl")
    dome = mf.Manifold.sphere(1.0, 160).scale([R, R, R]) ^ mf.Manifold.cube([4 * R, 4 * R, 2 * R]).translate([-2 * R, -2 * R, 0])
    m = dome.to_mesh()
    trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)).export(path)
    return path


def dome_parts(preset, dome_path):
    """{slot: Manifold} for one preset's test dome, made the way the app makes it."""
    recipe = load_preset(preset)
    eng = engines.get(recipe.engine)
    p = recipe.params
    model = load_model(dome_path, 1.0, log=lambda *a: None)
    grid = voxelize(model, default_voxel(recipe.engine, model), bed_is_surface=p.get("bed_skin", True),
                    nearest=eng.NEEDS_NEAREST, log=lambda *a: None)
    mat = eng.generate(model, grid, p, log=lambda *a: None)
    built = eng.build_parts(model, grid, mat, p, log=lambda *a: None)
    out = {}
    for code, part in built.items():
        V, F = to_arrays(part, min_body=0.05 if code == 2 else 0.5)
        if len(F):
            slot = recipe.filaments[eng.ROLES[code - 1]]["slot"]
            out[slot] = out[slot] + M(V, F) if slot in out else M(V, F)
    return recipe.name, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("family", choices=sorted(FAMILIES))
    ap.add_argument("-o", "--out", help='default: "StoneMaker <family> card.3mf"')
    args = ap.parse_args()
    fam = FAMILIES[args.family]
    out_path = args.out or "StoneMaker %s card.3mf" % args.family
    rows = fam["rows"]

    dome_path = test_dome()
    # columns far enough apart that neighbouring labels (5.4 mm text) keep at least 5 mm between them
    def label(name):
        return name[:-5] if name.endswith(" jade") else name    # the card's title already says jade

    def width(name):
        b = text_shape(label(name), 5.4).bounds
        return b[2] - b[0]
    widths = [[width(load_preset(p).name) for p in row] for row in rows]
    px = max([PX] + [(a + b) / 2 + 5.0 for row in widths for a, b in zip(row, row[1:])])
    slots = {1: [], 2: [], 3: [], 4: []}
    centres, names = [], []
    n = 0
    for r, row in enumerate(rows):
        for c, preset in enumerate(row):
            n += 1
            x = (c - (len(row) - 1) / 2) * px
            y = ((len(rows) - 1) / 2 - r) * PY - 3.0
            name, parts = dome_parts(preset, dome_path)
            print("%d  %-14s slots %s" % (n, name, sorted(parts)))
            num = text_shape(str(n), 7.0)
            num = affinity.translate(num, -(num.bounds[0] + num.bounds[2]) / 2, -(num.bounds[1] + num.bounds[3]) / 2)
            cut = extrude(num, -0.1, 0.7, mirror=True).translate([x, y, 0])    # reads correctly from below
            for slot, m in parts.items():
                slots[slot].append(m.translate([x, y, 0]) - cut)
            centres.append((x, y))
            names.append(label(name))

    labels = unary_union([on_baseline(text_shape(nm, 5.4), x, y - R - 7.0) for nm, (x, y) in zip(names, centres)])
    title = centred(text_shape(fam["title"], 7.5), 0, (len(rows) - 1) / 2 * PY - 3.0 + R + 8.0)
    txt = unary_union([labels, title])
    tb = txt.bounds
    W = max(3 * px + 2, 2 * max(-tb[0], tb[2]) + 2 * 4.0)     # wide enough for the widest label, 4 mm margin
    top, bot = title.bounds[3] + 4.0, labels.bounds[1] - 4.0
    card = mf.Manifold.cube([W, top - bot, T_CARD]).translate([-W / 2, bot, 0])
    rad = 5.0                                             # rounded corners
    for sx in (-1, 1):
        for edge in (bot, top):
            cx, cy = sx * (W / 2 - rad), edge + rad if edge == bot else edge - rad
            box = mf.Manifold.cube([rad, rad, T_CARD + 0.2]).translate([cx if sx > 0 else cx - rad, cy if edge == top else cy - rad, -0.1])
            card = card - (box - mf.Manifold.cylinder(T_CARD + 0.4, rad, rad, 64).translate([cx, cy, -0.2]))
    card = card - mf.Manifold.batch_boolean(
        [mf.Manifold.cylinder(T_CARD + 0.2, R, R, 256).translate([x, y, -0.1]) for x, y in centres], mf.OpType.Add)
    slots[fam["card_slot"]].append(card)
    slots[fam["text_slot"]].append(extrude(txt, T_CARD, T_TXT))

    parts = []
    for slot, ms in slots.items():
        if not ms:
            continue
        m = mf.Manifold.batch_boolean(ms, mf.OpType.Add)
        mm = m.to_mesh()
        parts.append({"name": "%s (slot %d)" % (fam["slots"][slot], slot), "slot": slot,
                      "V": np.asarray(mm.vert_properties)[:, :3], "F": np.asarray(mm.tri_verts), "infill": "100%"})
    size = write_3mf(out_path, parts, "StoneMaker %s card" % args.family)
    print("wrote %s, %.1f x %.1f x %.1f mm" % ((out_path,) + tuple(size)))


if __name__ == "__main__":
    main()
