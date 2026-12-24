"""Make a filament calibration coupon: two tiles that measure how each translucent filament prints.

    python scripts/make_coupon.py jade  [-o "StoneMaker jade coupon.3mf"]
    python scripts/make_coupon.py stone [-o "StoneMaker stone coupon.3mf"]

TOP tile (printed flat): steps of translucent filament over opaque white, read on top surfaces.
WALL tile (printed standing): the same steps on its front face, which prints as walls, the way a statue's skin
does; snap off its three support fins after printing. Then lay the WALL tile on its back next to the TOP tile and
photograph both from above.

Each tile has one row (band) per translucent filament and the same thickness steps along it, the first being
bare white for reference. The stone coupon also has a row of white steps over black, starting at bare black, which
measures how well the white covers. Four ArUco markers (OpenCV DICT_4X4_1000, 2.5 mm squares) are inlaid flush at the corners
of each tile, each with its own code, so the app can tell the tiles apart, which way round they are and the
perspective of the photo. Markers and labels use the darkest filament loaded.
"""
import argparse
import os
import sys

import cv2
import manifold3d as mf
import numpy as np
from shapely import affinity
from shapely.geometry import box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from make_card import extrude, text_shape                     # noqa: E402
from stonemaker.coupon import (DARK_BACKING, FAMILY_DARK, FAMILY_ROWS, MARK, MARKER_IDS, SQ,  # noqa: E402
                               END, STEPS_BY_TILE, VERSIONS)
from stonemaker.threemf import write_3mf                       # noqa: E402

CELL, ROW_H, ROW_GAP = 9.0, 9.0, 1.5                            # step width, row height, gap between rows (mm)
M = 3.0                                                         # margin (mm)
DEPTH = 4.0                                                     # thickest step, on both tiles
LABEL_W = 10.0                                                  # column for the row labels
BASE = 1.6                                                      # opaque white under the thickest step
INLAY = 2.0                                                     # depth of markers and lettering: a clear green needs
                                                                # about 2 mm to read as dark (0.6 mm can be near-white)
DICT = cv2.aruco.DICT_4X4_1000

FAMILIES = {
    # rows: (tool slot, label, backing) from stonemaker.coupon; dark: slot of markers, lettering, dark backing
    "jade": dict(rows=FAMILY_ROWS["jade"], white=3, dark=FAMILY_DARK["jade"],
                 slots={1: "Translucent jade", 2: "Translucent natural", 3: "Opaque white", 4: "Translucent green"}),
    "stone": dict(rows=FAMILY_ROWS["stone"], white=3, dark=FAMILY_DARK["stone"],
                  slots={1: "Black", 2: "Translucent natural", 3: "Opaque white", 4: "Translucent grey"}),
}


def marker_ids(family, tile):
    """IDs of the four corner markers (top-left, top-right, bottom-right, bottom-left) of a tile."""
    return MARKER_IDS[(family, tile)]


def layout(family):
    """Where everything sits on a tile face, in mm (x right, y up from the tile's bottom-left)."""
    rows = FAMILIES[family]["rows"]
    strip = MARK + 2 * M
    W = M + LABEL_W + 9 * CELL + END
    H = 2 * strip + len(rows) * ROW_H + (len(rows) - 1) * ROW_GAP
    cells = []                                                  # (row, step, x0, y0)
    for r in range(len(rows)):
        y0 = H - strip - (r + 1) * ROW_H - r * ROW_GAP
        for s in range(9):
            cells.append((r, s, M + LABEL_W + s * CELL, y0))
    corners = [(M, H - M - MARK), (W - M - MARK, H - M - MARK), (W - M - MARK, M), (M, M)]   # TL TR BR BL
    return dict(W=W, H=H, strip=strip, cells=cells, corners=corners)


def marker_shape(mid, x0, y0):
    """The dark squares of one ArUco marker (with its black border) as a polygon, bottom-left at (x0, y0)."""
    d = cv2.aruco.getPredefinedDictionary(DICT)
    n = int(round(MARK / SQ))
    bits = cv2.aruco.generateImageMarker(d, mid, n, borderBits=1)
    squares = [box(x0 + c * SQ, y0 + (n - 1 - r) * SQ, x0 + (c + 1) * SQ, y0 + (n - r) * SQ)
               for r in range(n) for c in range(n) if bits[r, c] == 0]
    return unary_union(squares)


def tile(family, which):
    """{slot: Manifold} for one tile lying flat, measured face up at z = top."""
    fam = FAMILIES[family]
    L = layout(family)
    top = BASE + DEPTH
    st = STEPS_BY_TILE[which]
    if which == "top":                                          # lying flat, square corners are the first to lift
        outline = box(CORNER, CORNER, L["W"] - CORNER, L["H"] - CORNER).buffer(CORNER, quad_segs=16)
        body = extrude(outline, 0.0, top)
    else:                                                       # stands on its bottom edge, so that stays full length
        body = mf.Manifold.cube([L["W"], L["H"], top])
    parts = {}

    def add(slot, m):
        parts[slot] = parts[slot] + m if slot in parts else m

    for r, s, x0, y0 in L["cells"]:
        d = st[s]
        slot, _, backing = fam["rows"][r]
        if d > 0:                                               # white steps: solid, with the white under the others
            add(COVER if slot == fam["white"] else slot, mf.Manifold.cube([CELL, ROW_H, d]).translate([x0, y0, top - d]))
        if backing == "dark":
            add(fam["dark"], mf.Manifold.cube([CELL, ROW_H, DARK_BACKING]).translate([x0, y0, top - d - DARK_BACKING]))
    dark = unary_union([marker_shape(i, x, y) for i, (x, y) in zip(marker_ids(family, which), L["corners"])])
    for r, (slot, label, backing) in enumerate(fam["rows"]):
        y0 = L["cells"][r * 9][3]
        if r and fam["rows"][r - 1][0] == slot:
            continue                                            # same filament as the row above; its steps say it all
        t = text_shape(label, 4.5)
        b = t.bounds
        dark = dark.union(affinity.translate(t, M + (LABEL_W - (b[2] - b[0])) / 2 - b[0] - 1.0,
                                             y0 + (ROW_H - (b[3] - b[1])) / 2 - b[1]))
    name = text_shape(("TOP" if which == "top" else "WALL") + " v%d" % VERSIONS[family], 6.0)
    b = name.bounds
    dark = dark.union(affinity.translate(name, (L["W"] - (b[2] - b[0])) / 2 - b[0],
                                         L["H"] - L["strip"] / 2 - (b[3] - b[1]) / 2 - b[1]))
    add(fam["dark"], extrude(dark, top - INLAY, INLAY + 0.01))
    taken = mf.Manifold.batch_boolean(list(parts.values()), mf.OpType.Add)
    for slot in list(parts):
        parts[slot] = parts[slot] ^ body
    # Solid white right under every step. The slicer only makes a surface solid where nothing prints on it, so under
    # a step it would leave the white as sparse infill, which shows through the translucent filament and makes a
    # darker, patchy backing than the bare-white reference step. This is its own part at 100% infill.
    under = []
    for r, s, x0, y0 in L["cells"]:
        bottom = top - st[s] - (DARK_BACKING if fam["rows"][r][2] == "dark" else 0.0)
        under.append(mf.Manifold.cube([CELL, ROW_H, SOLID_UNDER]).translate([x0, y0, bottom - SOLID_UNDER]))
    backing = (mf.Manifold.batch_boolean(under, mf.OpType.Add) ^ body) - taken
    if COVER in parts:
        backing = backing + parts.pop(COVER)
    parts[BACKING] = backing
    parts[fam["white"]] = (body - taken - backing) + (parts.get(fam["white"]) or mf.Manifold())
    return parts


SOLID_UNDER = 1.0                                                # solid white under each step (mm)
COVER = "cover"                                                  # key of the white steps while a tile is put together
BACKING = "backing"                                              # key of that solid white in a tile's parts


FIN_GAP, FIN_T, TAB = 0.3, 1.6, 0.8                              # support fins: gap to the tile, thickness, tab size
CORNER = 5.0                                                     # radius of the TOP tile's corners: leaves the markers
                                                                 # over 2 mm of white, which reading them needs
EAR_R, EAR_H = 6.0, 0.4                                          # mouse ears: radius, thickness (two layers)


def fins(W, H, depth):
    """Removable support fins behind the standing WALL tile, so it can't tip or come off the bed while it prints.

    Three triangular buttresses stand against the tile's back (the face that isn't measured), 0.3 mm away and joined
    to it only by small tabs, so they snap off afterwards. Mouse ears at the fins' tips and the tile's corners hold
    them to the bed, so no slicer brim is needed."""
    out = mf.Manifold()
    reach, tall = max(20.0, 0.35 * H), 0.7 * H
    tri = mf.CrossSection([[(0.0, 0.0), (reach, 0.0), (0.0, tall)]])
    for x in (8.0, W / 2 - FIN_T / 2, W - 8.0 - FIN_T):
        fin = tri.extrude(FIN_T)                                  # in its own x-y plane, extruded along z
        fin = fin.transform(np.array([[0, 0, 1, x], [1, 0, 0, depth + FIN_GAP], [0, 1, 0, 0]], float))
        out = out + fin
        for z in np.arange(4.0, tall - 4.0, 12.0):                # tabs across the gap
            out = out + mf.Manifold.cube([FIN_T, FIN_GAP + 0.4, TAB]).translate([x, depth - 0.2, z])
        out = out + ear(x + FIN_T / 2, depth + FIN_GAP + reach - 2.0)   # where the fin's base would peel first
    # and the tile's two bottom corners, cut off flush with its back so the tile still lies flat on its back for the
    # photo with them attached
    front = mf.Manifold.cube([W + 4 * EAR_R, depth + 2 * EAR_R, EAR_H + 1]).translate([-2 * EAR_R, -2 * EAR_R, -0.5])
    for x in (0.0, W):
        out = out + (ear(x, depth / 2) ^ front)
    return out


def ear(x, y):
    """A thin disc on the bed that holds a corner down; peels off after printing (no slicer brim needed)."""
    return mf.Manifold.cylinder(EAR_H, EAR_R, EAR_R, 48).translate([x, y, 0])


def corner_ears(W, H):
    """Mouse ears under the TOP tile's four corners. They are as low as the bed, so the tile lies flat with them on."""
    i = CORNER * (1 - 0.5 ** 0.5)                                 # the middle of the rounded corner
    return mf.Manifold.batch_boolean([ear(x, y) for x in (i, W - i) for y in (i, H - i)], mf.OpType.Add)


def stand_up(m, depth):
    """Turn a tile lying face up into one standing on its bottom edge with the face towards -y (the front)."""
    return m.transform(np.array([[1, 0, 0, 0], [0, 0, -1, depth], [0, 1, 0, 0]], float))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("family", choices=sorted(FAMILIES))
    ap.add_argument("-o", "--out")
    ap.add_argument("--data", action="store_true",
                    help="write the app's copy (stonemaker/data/coupon-FAMILY.npz) instead of a 3MF: the app adds the "
                         "user's tool numbers and filament names when it saves the coupon")
    args = ap.parse_args()
    fam = FAMILIES[args.family]
    out = args.out or "StoneMaker %s coupon.3mf" % args.family
    L = layout(args.family)
    depth = BASE + DEPTH
    top = tile(args.family, "top")
    white = top[fam["white"]]
    others = mf.Manifold.batch_boolean([m for s, m in top.items() if s != fam["white"]], mf.OpType.Add)
    top[fam["white"]] = white + (corner_ears(L["W"], L["H"]) - others)
    wall = {s: stand_up(m, depth) for s, m in tile(args.family, "wall").items()}
    wall[fam["white"]] = wall[fam["white"]] + fins(L["W"], L["H"], depth)
    wall = {s: m.translate([0, L["H"] + 14, 0]) for s, m in wall.items()}
    keys = sorted(set(top) | set(wall), key=lambda k: (k == BACKING, k if k != BACKING else 0))
    parts = []
    for key in keys:
        m = mf.Manifold.batch_boolean([x for x in (top.get(key), wall.get(key)) if x is not None], mf.OpType.Add)
        mm = m.to_mesh()
        s = fam["white"] if key == BACKING else key
        name = "%s (slot %d)" % (fam["slots"][s], s)
        if key == BACKING:
            name = "%s, solid under the steps (slot %d)" % (fam["slots"][s], s)
        part = {"name": name, "slot": s,
                "V": np.asarray(mm.vert_properties)[:, :3], "F": np.asarray(mm.tri_verts), "infill": "100%"}
        if key == fam["white"]:
            # the white under each step is its own solid part, and the bare-white step is a top surface (solid
            # shells), so the rest can be sparse: under half the filament and time of a solid tile
            part.update(infill="15%", settings={"top_shell_thickness": "1", "top_shell_layers": "5"})
        parts.append(part)
    if args.data:
        import json
        path = os.path.join(os.path.dirname(__file__), "..", "stonemaker", "data", "coupon-%s.npz" % args.family)
        arrays = {}
        for i, p in enumerate(parts):
            arrays["V%d" % i] = p["V"].astype(np.float32)
            arrays["F%d" % i] = p["F"].astype(np.int32)
        meta = [{"slot": p["slot"], "backing": p["name"].find("solid under") >= 0, "infill": p["infill"],
                 "settings": p.get("settings") or {}} for p in parts]
        np.savez_compressed(path, meta=json.dumps({"version": VERSIONS[args.family], "parts": meta}), **arrays)
        print("wrote %s (%d parts, %.0f KB)" % (os.path.normpath(path), len(parts), os.path.getsize(path) / 1024))
        return
    size = write_3mf(out, parts, "StoneMaker %s coupon" % args.family)
    print("wrote %s, %.1f x %.1f x %.1f mm; TOP tile %.0f x %.0f mm, WALL tile stands %.0f mm tall"
          % ((out,) + tuple(size) + (L["W"], L["H"], L["H"])))


if __name__ == "__main__":
    main()
