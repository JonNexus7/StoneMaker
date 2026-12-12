"""Make the stone reference card: one 26 mm test dome per shipping stone preset, on a labelled white card.

    python scripts/make_stone_card.py [-o "StoneMaker stone card.3mf"]

Every dome is made with StoneMaker itself, exactly as the app makes the test dome, and its number is cut
(mirrored) into its underside. The card is opaque white (slot 3) with raised black lettering (slot 1).
Slots: 1 black, 2 translucent natural, 3 opaque white, 4 translucent grey.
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

ROWS = [["marble/calacatta", "marble/carrara", "marble/nero-marquina"],
        ["marble/bardiglio", "granite/fine"]]
TITLE = "3D LAYERED STONE"
PX, PY, R = 41.0, 41.0, 13.0          # dome spacing and radius (the app's test dome)
T_CARD, T_TXT = 1.0, 0.6              # card thickness; lettering stands 0.6 mm (3 layers) proud
FP = FontProperties(family="DejaVu Sans", weight="bold")
SLOT_NAMES = {1: "Black", 2: "Translucent natural", 3: "Opaque white", 4: "Translucent grey"}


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
    ap.add_argument("-o", "--out", default="StoneMaker stone card.3mf")
    args = ap.parse_args()

    dome_path = test_dome()
    slots = {1: [], 2: [], 3: [], 4: []}
    centres, names = [], []
    n = 0
    for r, row in enumerate(ROWS):
        for c, preset in enumerate(row):
            n += 1
            x = (c - (len(row) - 1) / 2) * PX
            y = (0.5 - r) * PY - 3.0
            name, parts = dome_parts(preset, dome_path)
            print("%d  %-14s slots %s" % (n, name, sorted(parts)))
            num = text_shape(str(n), 7.0)
            num = affinity.translate(num, -(num.bounds[0] + num.bounds[2]) / 2, -(num.bounds[1] + num.bounds[3]) / 2)
            cut = extrude(num, -0.1, 0.7, mirror=True).translate([x, y, 0])    # reads correctly from below
            for slot, m in parts.items():
                slots[slot].append(m.translate([x, y, 0]) - cut)
            centres.append((x, y))
            names.append(name)

    labels = unary_union([on_baseline(text_shape(nm, 5.4), x, y - R - 7.0) for nm, (x, y) in zip(names, centres)])
    title = centred(text_shape(TITLE, 7.5), 0, 0.5 * PY - 3.0 + R + 8.0)
    txt = unary_union([labels, title])
    tb = txt.bounds
    W = max(3 * PX + 2, 2 * max(-tb[0], tb[2]) + 2 * 4.0)     # wide enough for the widest label, 4 mm margin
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
    slots[3].append(card)
    slots[1].append(extrude(txt, T_CARD, T_TXT))

    parts = []
    for slot, ms in slots.items():
        if not ms:
            continue
        m = mf.Manifold.batch_boolean(ms, mf.OpType.Add)
        mm = m.to_mesh()
        parts.append({"name": "%s (slot %d)" % (SLOT_NAMES[slot], slot), "slot": slot,
                      "V": np.asarray(mm.vert_properties)[:, :3], "F": np.asarray(mm.tri_verts), "infill": "100%"})
    size = write_3mf(args.out, parts, "StoneMaker stone card")
    print("wrote %s, %.1f x %.1f x %.1f mm" % ((args.out,) + tuple(size)))


if __name__ == "__main__":
    main()
