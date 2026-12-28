"""Read a photo of a calibration coupon (scripts/make_coupon.py) and measure how each translucent filament prints.

Each step is a known thickness d of translucent filament over the opaque white core. Its colour, divided by the
bare-white step of the same row (which cancels the camera's exposure and white balance), is modelled as
    c(d) = colour * (1 - exp(-k d)) + 1 * exp(-k d)          (per linear-RGB channel)
so the thick end gives the filament's colour in print and the rate gives k, its "reach" (1/mm): the two numbers
the preview composites with.

The opaque white itself is measured the other way round, in steps over black: whites differ a lot in how well they
cover (one 0.2 mm layer can hide half of what is under it, or nearly all), which decides how strongly anything
printed just under the white shows through.
"""
from dataclasses import dataclass

import numpy as np

STEPS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.2, 1.6, 2.4, 4.0]           # mm of translucent filament over white
CELL, ROW_H, ROW_GAP = 9.0, 9.0, 1.5
M, LABEL_W = 3.0, 10.0
END = 10.0                                                    # white past the thickest step: light leaks in
                                                              # through a thinner edge and brightens it
# rows, top to bottom: (tool slot, label, backing). A clear filament over white barely changes anything, so its
# colour and reach can't be told apart there: the natural also gets a row over the darkest filament loaded. The white
# is measured over black (the jade coupon has no black, so only the stone coupon does).
FAMILY_ROWS = {
    "jade": [(1, "T1", "white"), (2, "T2", "white"), (2, "T2", "dark"), (4, "T4", "white")],
    "stone": [(2, "T2", "white"), (2, "T2", "dark"), (4, "T4", "white"), (3, "T3", "dark")],
}
FAMILY_DARK = {"jade": 4, "stone": 1}                         # slot of the markers, lettering and dark backing
DARK_BACKING = 1.0                                            # mm of dark filament under a dark-backed row
# Corner markers (top-left, top-right, bottom-right, bottom-left) of each tile, from OpenCV's DICT_4X4_1000. Chosen so
#  - a mirror image of any of them is not a valid code, so a mirrored photo shows no markers instead of wrong ones;
#  - any two differ by at least 3 bits in every rotation and mirror image, so one misprinted bit still reads right;
#  - they print cleanly: no lone green squares or one-square green notches (every green square sits in a solid 2x2
#    green block), and no squares of one colour that touch only at a corner, which a slicer can't print as a point
#    and bridges or pinches off instead. The TOP tiles get the codes with the fewest lone white squares.
#    tests/test_coupon.py checks all of this.
MARKER_IDS = {
    ("jade", "top"): [987, 183, 216, 130], ("jade", "wall"): [495, 525, 118, 250],
    ("stone", "top"): [433, 470, 251, 379], ("stone", "wall"): [414, 467, 275, 384],
}
# Coupons people may already have printed, still read: (rows, corner markers per tile). The stone coupon v3 had no
# white-over-black row and the same markers in the opposite corners. Two markers in a photo only line up with one of
# the two arrangements, so an old print can't be mistaken for a new one.
OLDER = {"stone": [(FAMILY_ROWS["stone"][:3], {"top": [251, 379, 433, 470], "wall": [275, 384, 414, 467]})]}
SQ = 2.5                                                      # marker square (mm)
MARK = 6 * SQ                                                 # 4x4 code plus its one-square border
# A wall is built from whole extrusion lines, so the WALL tile's steps are whole 0.4 mm line widths (finer steps
# print the same as the next line width up).
STEPS_BY_TILE = {"top": STEPS, "wall": [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 3.2, 4.0]}
VERSIONS = {"jade": 3, "stone": 4}                            # printed on the tiles ("TOP v3")
PX_PER_MM = 10.0


def layout(n_rows):
    strip = MARK + 2 * M
    W = M + LABEL_W + len(STEPS) * CELL + END
    H = 2 * strip + n_rows * ROW_H + (n_rows - 1) * ROW_GAP
    corners = [(M, H - M - MARK), (W - M - MARK, H - M - MARK), (W - M - MARK, M), (M, M)]   # TL TR BR BL
    return W, H, strip, corners


def cell_origin(r, s, n_rows):
    W, H, strip, _ = layout(n_rows)
    return M + LABEL_W + s * CELL, H - strip - (r + 1) * ROW_H - r * ROW_GAP


def which_marker(mid):
    """(family, tile, corner index) for a marker id, or None."""
    for (fam, tile), ids in MARKER_IDS.items():
        if mid in ids:
            return fam, tile, ids.index(mid)
    return None



def srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


@dataclass
class RowResult:
    slot: int
    colour: np.ndarray        # linear RGB the filament tends to when thick, relative to the white core
    k: np.ndarray             # reach per colour channel (1/mm): how fast red, green and blue light are used up
    rms: float                # fit error (linear RGB)
    measured: dict            # backing -> per step, linear RGB relative to the bare white


def _fit(rows, d=STEPS):
    """Fit a filament's rows [(relative colours per step, backing colour)], steps d (mm): per channel, the colour it
    tends to when thick and its reach, c(d) = colour (1 - e^-kd) + backing e^-kd. Tinted filaments use up some colours
    much faster than others (Translucent Green is bright green when thin and nearly black when thick), which one
    reach for all three channels can't show."""
    from scipy.optimize import least_squares
    d = np.asarray(d)
    col, k, err = np.zeros(3), np.zeros(3), []
    for ch in range(3):
        def resid(p):
            t = np.exp(-p[1] * d)
            return np.concatenate([p[0] * (1 - t) + back[ch] * t - rel[:, ch] for rel, back in rows])
        res = least_squares(resid, [rows[0][0][-1, ch], 1.0], bounds=([0, 0.01], [1.5, 50.0]))
        col[ch], k[ch] = res.x
        err.append(res.fun)
    return col, k, float(np.sqrt(np.mean(np.concatenate(err) ** 2)))


def read_photo(img_bgr, log=print):
    """Find every coupon tile in a photo and measure its rows. Returns {(family, tile): [RowResult, ...]}."""
    import cv2
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000),
                                  cv2.aruco.DetectorParameters())
    # Mirrored photos (some phones' front cameras) show no markers, since every code is mirror-safe; look at the
    # photo both ways round anyway and keep the reading where more markers sit where the layout says they should.
    best = None
    for mirrored in (False, True):
        img = cv2.flip(img_bgr, 1) if mirrored else img_bgr
        # try grey and each colour channel and keep whichever shows the most markers: translucent green markers
        # stand out most in the red channel, which green filament absorbs
        corners, ids = (), None
        for chan in (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), img[:, :, 2], img[:, :, 1], img[:, :, 0]):
            c, i, rej = det.detectMarkers(chan)
            c, i = list(c), ([] if i is None else i.ravel().tolist())
            for rc, ri in _rescue(chan, rej):                     # markers one misprinted bit away
                c.append(rc)
                i.append(ri)
            if i and (ids is None or len(i) > len(ids)):
                corners, ids = c, np.array(i)
        found = {}
        for c, i in zip(corners if ids is not None else [], ids.ravel() if ids is not None else []):
            w = which_marker(int(i))
            if w:
                found.setdefault(w[:2], {})[int(i)] = c.reshape(4, 2)
        tiles = {}
        for (fam, tile), marks in found.items():
            if len(marks) < 2:
                continue
            fits = []                                                # today's coupon, then older ones
            for rows, order in [(FAMILY_ROWS[fam], MARKER_IDS[(fam, tile)])] + [(r, m[tile]) for r, m in OLDER.get(fam, [])]:
                Hm, inliers = _homography(len(rows), {order.index(i): c for i, c in marks.items()})
                if Hm is not None and inliers >= 8:                  # at least two markers' corners agree
                    fits.append((inliers, Hm, rows))
            if fits:
                n_in, Hm, rows = max(fits, key=lambda f: f[0])
                tiles[(fam, tile)] = (Hm, len(marks), rows)
        score = sum(t[1] for t in tiles.values())
        if best is None or score > best[0]:
            best = (score, mirrored, img, tiles)
    if not best or not best[3]:
        return {}
    _, mirrored, img, tiles = best
    results = {}
    for (fam, tile), (Hm, n, rows) in sorted(tiles.items(), key=lambda t: t[0]):
        results[(fam, tile)] = _measure(img, rows, Hm, tile)
        log("found %s %s tile (%d of 4 markers%s)" % (fam, tile.upper(), n, ", mirrored photo" if mirrored else ""))
    return results


_CODES = None


def _codes():
    """Inner 4x4 bits of each of our marker ids, every rotation and mirror image: [(bits, id, rot, mirrored)]."""
    global _CODES
    if _CODES is None:
        import cv2
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
        _CODES = []
        for mid in (i for ids in MARKER_IDS.values() for i in ids):
            b = (cv2.aruco.generateImageMarker(d, mid, 6) > 0)[1:5, 1:5]
            for fl in (False, True):
                for rot in range(4):
                    _CODES.append((np.rot90(np.fliplr(b) if fl else b, rot), mid, rot, fl))
    return _CODES


def _rescue(chan, rejected):
    """Read marker-shaped squares OpenCV rejected. Small isolated features on a printed top surface can come out
    smudged, which flips one bit; accept a square when exactly one of our codes (counting rotations and mirror
    images) is within one bit of it, so a smudge can never turn it into a different marker or a mirrored one."""
    import cv2
    S, n = 60, 6
    out = []
    for q in rejected:
        q = q.reshape(4, 2).astype(np.float32)
        Hq = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [S, 0], [S, S], [0, S]]))
        w = cv2.warpPerspective(chan, Hq, (S, S))
        _, b = cv2.threshold(w, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        c = S // n
        bits = np.array([[b[i * c + 3:(i + 1) * c - 3, j * c + 3:(j + 1) * c - 3].mean() > 0.5 for j in range(n)]
                         for i in range(n)])
        if bits[0].sum() + bits[-1].sum() + bits[1:-1, 0].sum() + bits[1:-1, -1].sum() > 1:
            continue                                              # the dark border must be (nearly) intact
        near = [(mid, rot) for code, mid, rot, fl in _codes() if (code != bits[1:5, 1:5]).sum() <= 1 and not fl
                ] + [None for code, mid, rot, fl in _codes() if (code != bits[1:5, 1:5]).sum() <= 1 and fl]
        if len(near) != 1 or near[0] is None:
            continue
        mid, rot = near[0]
        # the square's corners start at its top-left as seen; roll them so they start at the marker's own top-left
        out.append((np.roll(q, rot, axis=0).reshape(1, 4, 2), mid))
    return out


def _homography(n_rows, marks):
    """Photo-to-tile mapping from the markers found, and how many marker corners agree with it."""
    import cv2
    W, H, strip, corner_pos = layout(n_rows)
    src, dst = [], []
    for ci, pts in marks.items():
        x0, y0 = corner_pos[ci]
        # ArUco corner order: top-left, top-right, bottom-right, bottom-left of the marker (image up = +y)
        for (u, v), p in zip([(x0, y0 + MARK), (x0 + MARK, y0 + MARK), (x0 + MARK, y0), (x0, y0)], pts):
            src.append(p)
            dst.append((u * PX_PER_MM, (H - v) * PX_PER_MM))
    Hm, mask = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 3.0 * PX_PER_MM / 10)
    return Hm, int(mask.sum()) if mask is not None else 0


def _measure(img, spec, Hm, tile):
    import cv2
    n_rows = len(spec)
    W, H, strip, _ = layout(n_rows)
    d = STEPS_BY_TILE[tile]
    flat = cv2.warpPerspective(img, Hm, (int(W * PX_PER_MM), int(H * PX_PER_MM)), flags=cv2.INTER_AREA)
    rgb = srgb_to_lin(flat[:, :, ::-1] / 255.0)
    def patch(x0, x1, ytop0, ytop1):                          # median colour of a box, y measured from the top (mm)
        return np.median(rgb[int(ytop0 * PX_PER_MM):int(ytop1 * PX_PER_MM),
                             int(x0 * PX_PER_MM):int(x1 * PX_PER_MM)].reshape(-1, 3), axis=0)

    # Bare white beside every cell: in the 1.5 mm gaps between rows and just above the first and below the last
    # row, under each step. Lighting is never even across a tile (10% is typical), so each cell is compared with
    # the white right next to it, which cancels that as well as exposure and white balance.
    bands = []                                                 # (y from the top at the band's centre, [white per step])
    for r in range(n_rows + 1):
        if r == 0:
            yc = strip - 1.2                                   # between the top markers' margin and the first row
        elif r == n_rows:
            yc = H - strip + 1.2
        else:
            yc = H - cell_origin(r - 1, 0, n_rows)[1] + ROW_GAP / 2
        bands.append((yc, [patch(x0 + CELL * 0.2, x0 + CELL * 0.8, yc - 0.35, yc + 0.35)
                           for x0 in (cell_origin(0, s, n_rows)[0] for s in range(len(d)))]))
    vals, whites = [], []
    for r in range(n_rows):
        row, wrow = [], []
        (ya, wa), (yb, wb) = bands[r], bands[r + 1]
        for s in range(len(d)):
            x0, y0 = cell_origin(r, s, n_rows)
            yc = H - y0 - ROW_H / 2
            row.append(patch(x0 + CELL * 0.25, x0 + CELL * 0.75, yc - ROW_H / 4, yc + ROW_H / 4))
            t = (yc - ya) / (yb - ya)
            wrow.append(wa[s] * (1 - t) + wb[s] * t)
        vals.append(np.array(row))
        whites.append(np.array(wrow))
    rel = [v / np.maximum(w, 1e-4) for v, w in zip(vals, whites)]
    rows = []
    for slot in dict.fromkeys(sl for sl, _, _ in spec):
        mine = [(rel[r], rel[r][0]) for r, (sl, _, _) in enumerate(spec) if sl == slot]
        col, k, rms = _fit(mine, d)
        rows.append(RowResult(slot, col, k, rms, {spec[r][2]: rel[r] for r, (sl, _, _) in enumerate(spec) if sl == slot}))
    return rows


# ---------- in the app ----------
# The coupon's tool positions follow each engine's role order: 1 skin/dark/flake, 2 clear, 3 core, 4 accent.
WHITE = 3
FAMILY_OF_ENGINE = {"jade": "jade", "marble": "stone", "granite": "stone", "weathered": "stone"}


def write_coupon(path, family, tools):
    """Save the coupon for `family` ('jade' or 'stone') as a 3MF. tools: {coupon position 1-4: (tool number, filament
    name)}, the user's tools for the roles in that order. The shapes ship with the app (data/coupon-*.npz, made by
    scripts/make_coupon.py --data)."""
    import json
    from pathlib import Path
    from .threemf import write_3mf
    with np.load(Path(__file__).parent / "data" / ("coupon-%s.npz" % family)) as z:
        meta = json.loads(str(z["meta"]))
        parts = []
        for i, m in enumerate(meta["parts"]):
            tool, name = tools[m["slot"]]
            label = name or "Tool %d" % tool
            if m["backing"]:
                label += ", solid under the steps"
            parts.append({"name": "%s (Tool %d)" % (label, tool), "slot": tool, "infill": m["infill"],
                          "settings": m["settings"], "V": z["V%d" % i].astype(float), "F": z["F%d" % i]})
    return write_3mf(path, parts, "StoneMaker %s calibration coupon v%d" % (family, meta["version"]))


def measured_rows(results):
    """Pick one measurement per filament from read_photo's results: the TOP tile's (flat layers, the cleanest), or
    the WALL tile's if the TOP tile wasn't found. Returns {family: {coupon position: (RowResult, tile)}}."""
    out = {}
    for (fam, tile), rows in sorted(results.items(), key=lambda kv: kv[0][1] != "top"):
        for r in rows:
            out.setdefault(fam, {}).setdefault(r.slot, (r, tile))
    return out


def optics_of(row, source, color=None):
    """The optics a tool keeps for the preview, from one measured row. color: keep this colour instead of the measured
    one, for the white: the coupon compares everything with that same white, so it can't tell what shade it is."""
    rgb = np.round(lin_to_srgb(np.clip(row.colour, 0, 1)) * 255).astype(int)
    return {"color": color or "#%02X%02X%02X" % tuple(rgb), "k": [round(float(x), 3) for x in row.k], "source": source}


def check(row):
    """A plain-words concern about a measurement, or None. A clear filament is measured mostly from its dark-backed
    row; a large fit error means glare, shadow or a smudged photo."""
    if row.rms > 0.05:
        return "the steps don't follow a smooth curve (glare, shadow or blur in the photo?)"
    if "dark" in row.measured and float(np.mean(row.measured["dark"][0])) > 0.1:
        return "the dark under this strip isn't dark (did that filament run out during the print?)"
    if row.slot == WHITE:
        if float(np.mean(row.colour)) < 0.8:
            return "the thickest white step still looks dark (shadow or blur in the photo?)"
        return None                        # a white may well cover in a single layer
    if float(np.max(row.k)) >= 49.0:
        return "the thinnest step is already as dark as it gets: is this tool's filament opaque?"
    return None
