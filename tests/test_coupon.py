import pytest
import numpy as np

from stonemaker import coupon as C


def test_marker_ids_map_to_tiles():
    assert C.which_marker(987) == ("jade", "top", 0)
    assert C.which_marker(250) == ("jade", "wall", 3)
    assert C.which_marker(433) == ("stone", "top", 0)
    assert C.which_marker(0) is None
    ids = [i for v in C.MARKER_IDS.values() for i in v]
    assert len(ids) == len(set(ids)) == 16


def test_markers_are_mirror_safe():
    """A mirrored marker must not read as any valid code, so mirrored photos can't be misread."""
    import pytest
    cv2 = pytest.importorskip("cv2")
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    for mid in [i for v in C.MARKER_IDS.values() for i in v]:
        img = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, mid, 120, borderBits=1), 40, 40, 40, 40,
                                 cv2.BORDER_CONSTANT, value=255)
        _, ids, _ = det.detectMarkers(img)
        assert ids is not None and ids.ravel().tolist() == [mid]
        _, ids, _ = det.detectMarkers(cv2.flip(img, 1))
        assert ids is None or len(ids) == 0, "marker %d reads as %s when mirrored" % (mid, ids.ravel().tolist())


def test_fit_recovers_a_clear_filament_with_both_backings():
    d = np.asarray(C.STEPS)
    col, k = C.srgb_to_lin([0.91, 0.90, 0.82]), np.array([0.15, 0.15, 0.15])
    t = np.exp(-np.outer(d, k))
    back = np.array([0.05, 0.25, 0.08])                      # a dark green backing
    white_row = col * (1 - t) + t
    dark_row = col * (1 - t) + back * t
    got_col, got_k, rms = C._fit([(white_row, white_row[0]), (dark_row, dark_row[0])])
    assert np.allclose(got_k, k, atol=1e-3) and np.allclose(got_col, col, atol=1e-3) and rms < 1e-4


def test_fit_recovers_a_reach_per_channel():
    """A green tint: red and blue are used up fast, green slowly, so it goes from bright green to nearly black."""
    d = np.asarray(C.STEPS_BY_TILE["top"])
    col, k = np.array([0.0, 0.02, 0.01]), np.array([8.0, 1.2, 6.0])
    t = np.exp(-np.outer(d, k))
    row = col * (1 - t) + t
    got_col, got_k, rms = C._fit([(row, row[0])], d)
    assert np.allclose(got_k, k, rtol=1e-2) and np.allclose(got_col, col, atol=1e-3) and rms < 1e-4


def test_rescue_one_bad_bit():
    """A marker with any one misprinted bit is either read as itself, corners in the right order, or not at all."""
    cv2 = pytest.importorskip("cv2")
    from stonemaker.coupon import _rescue
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    cell, pad = 20, 40
    rescued = total = 0
    for mid in [i for ids in C.MARKER_IDS.values() for i in ids]:
        base = cv2.aruco.generateImageMarker(d, mid, 6 * cell)
        for bi in range(16):
            m = base.copy()
            y, x = (1 + bi // 4) * cell, (1 + bi % 4) * cell
            m[y:y + cell, x:x + cell] = 255 - m[y:y + cell, x:x + cell]
            img = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
            s = 6 * cell
            q = np.float32([[pad, pad], [pad + s, pad], [pad + s, pad + s], [pad, pad + s]])
            for r in range(4):
                out = _rescue(img, [np.roll(q, r, axis=0).reshape(1, 4, 2)])
                total += 1
                if out:
                    assert out[0][1] == mid
                    assert np.allclose(out[0][0].reshape(4, 2), q)
                    rescued += 1
    assert rescued > 0.9 * total


def _inner(cv2, mid):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    return (cv2.aruco.generateImageMarker(d, mid, 6) > 0).astype(int)        # 1 = white, with the border


def test_markers_differ_by_three_bits_even_mirrored():
    """So _rescue never has two codes within one bit of a square, and one bad bit can't read as another marker."""
    cv2 = pytest.importorskip("cv2")
    ids = [i for v in C.MARKER_IDS.values() for i in v]
    for a in ids:
        for b in ids:
            for fl in (0, 1):
                for rot in range(4):
                    if a == b and not fl and rot == 0:
                        continue
                    other = _inner(cv2, b)[1:5, 1:5]
                    other = np.rot90(np.fliplr(other) if fl else other, rot)
                    assert (_inner(cv2, a)[1:5, 1:5] != other).sum() >= 3, (a, b, fl, rot)


def test_markers_have_no_thin_green_features_or_corner_contacts():
    """Lone green squares and one-square green notches can vanish on a printed top surface, so every green square
    sits in a solid 2x2 green block (the border counts as green). Squares of one colour that touch only at a corner
    can't be printed as a point: the slicer bridges or pinches them, so there are none."""
    cv2 = pytest.importorskip("cv2")
    for (fam, tile), ids in C.MARKER_IDS.items():
        for mid in ids:
            f = _inner(cv2, mid)
            thin = [(r, c) for r in range(1, 5) for c in range(1, 5) if f[r, c] == 0 and not any(
                (f[r + a:r + a + 2, c + b:c + b + 2] == 0).all() for a in (-1, 0) for b in (-1, 0))]
            assert not thin, (fam, tile, mid, thin)
            corners = [(r, c) for r in range(5) for c in range(5)
                       if f[r, c] == f[r + 1, c + 1] != f[r, c + 1] == f[r + 1, c]]
            assert not corners, (fam, tile, mid, corners)



@pytest.mark.parametrize("family", ["jade", "stone"])
def test_app_writes_the_coupon_with_the_users_tools(tmp_path, family):
    import re
    import zipfile
    tools = {1: (3, "Dark one"), 2: (1, "Clear one"), 3: (4, "White one"), 4: (2, "Accent one")}
    C.write_coupon(tmp_path / "c.3mf", family, tools)
    cfg = zipfile.ZipFile(tmp_path / "c.3mf").read("Metadata/model_settings.config").decode()
    names = re.findall(r'<part id="\d+"[^>]*>\s*<metadata key="name" value="([^"]+)"/>', cfg)
    assert len(names) == 5
    for name in names:
        n = re.search(r"\(Tool (\d)\)$", name)
        assert n and any(int(n.group(1)) == t and name.startswith(nm) for t, nm in tools.values()), name
    assert names.count("White one, solid under the steps (Tool 4)") == 1


def test_measurements_become_tool_optics():
    from stonemaker.recipe import _optics_ok
    row = C.RowResult(1, np.array([0.05, 0.12, 0.08]), np.array([3.0, 2.0, 2.7]), 0.01, {})
    o = C.optics_of(row, "coupon")
    assert _optics_ok(o) and o["k"] == [3.0, 2.0, 2.7] and o["color"].startswith("#")
    assert C.check(row) is None
    assert C.check(C.RowResult(1, row.colour, row.k, 0.08, {})) is not None
    results = {("jade", "wall"): [C.RowResult(1, row.colour, row.k * 2, 0.01, {})],
               ("jade", "top"): [row]}
    picked = C.measured_rows(results)["jade"][1]
    assert picked[1] == "top" and picked[0] is row


def _photo(cv2, rows, markers, tile, optics, hide=()):
    """A coupon tile as a camera would see it: at an angle, unevenly lit, a little noisy."""
    W, H, strip, corners = C.layout(len(rows))
    px = 8
    lin = np.full((int(H * px), int(W * px), 3), 0.8)
    def paint(x0, y0, w, h, c):                                  # noqa: E306
        lin[int((H - y0 - h) * px):int((H - y0) * px), int(x0 * px):int((x0 + w) * px)] = c
    black = np.full(3, 0.02)
    for r, (slot, _, backing) in enumerate(rows):
        col, k = optics[slot]
        back = black if backing == "dark" else np.full(3, 0.8)
        for s, d in enumerate(C.STEPS_BY_TILE[tile]):
            t = np.exp(-np.asarray(k) * d)
            paint(*C.cell_origin(r, s, len(rows)), C.CELL, C.ROW_H, 0.8 * np.asarray(col) * (1 - t) + back * t)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    for i, (mid, (x, y)) in enumerate(zip(markers, corners)):
        if i in hide:
            continue
        for a, b in np.argwhere(cv2.aruco.generateImageMarker(dic, mid, 6) == 0):
            paint(x + b * C.SQ, y + (5 - a) * C.SQ, C.SQ, C.SQ, black)
    lin *= np.linspace(0.85, 1.0, lin.shape[1])[None, :, None]
    img = (C.lin_to_srgb(lin)[:, :, ::-1] * 255).astype(np.uint8)
    h, w = img.shape[:2]
    P = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
                                    np.float32([[80, 60], [w + 20, 90], [w + 60, h + 50], [50, h + 80]]))
    out = cv2.warpPerspective(img, P, (w + 140, h + 140), borderValue=(150, 150, 150))
    noise = np.random.default_rng(0).normal(0, 2, out.shape)
    return np.clip(out + noise, 0, 255).astype(np.uint8)


STONE = {2: ([0.45, 0.42, 0.32], [0.16, 0.16, 0.21]), 3: ([1.0, 1.0, 1.0], [2.9, 3.4, 4.1]),
         4: ([0.15, 0.15, 0.15], [2.3, 2.5, 3.0])}


@pytest.mark.parametrize("tile", ["top", "wall"])
@pytest.mark.parametrize("hide", [(), (0, 1), (1, 3)])
def test_stone_coupon_measures_how_well_the_white_covers(tile, hide):
    cv2 = pytest.importorskip("cv2")
    got = C.read_photo(_photo(cv2, C.FAMILY_ROWS["stone"], C.MARKER_IDS[("stone", tile)], tile, STONE, hide), log=lambda m: None)
    rows = {r.slot: r for r in got[("stone", tile)]}
    assert set(rows) == {2, 3, 4}
    white = rows[C.WHITE]
    assert np.allclose(white.k, STONE[3][1], rtol=0.08) and np.allclose(white.colour, 1, atol=0.05)
    assert C.check(white) is None
    o = C.optics_of(white, "coupon", "#F7F7F7")
    assert o["color"] == "#F7F7F7" and np.allclose(o["k"], white.k, atol=1e-3)      # keeps the filament's own colour


@pytest.mark.parametrize("hide", [(), (0, 1), (2, 3), (0, 3), (0, 2)])
def test_older_stone_coupons_still_read(hide):
    """v3 had no white row and the markers in the opposite corners: read as v3, never as a new one."""
    cv2 = pytest.importorskip("cv2")
    rows, marks = C.OLDER["stone"][0]
    got = C.read_photo(_photo(cv2, rows, marks["top"], "top", STONE, hide), log=lambda m: None)[("stone", "top")]
    assert [r.slot for r in got] == [2, 4]
    assert np.allclose(got[1].k, STONE[4][1], rtol=0.08)


def test_white_and_black_are_not_matched_by_scaling():
    from stonemaker import match as M
    f = {"name": "x", "optics": {"color": "#FFFFFF", "k": [3.0, 3.0, 3.0]}}
    g = {"name": "y", "optics": {"color": "#FFFFFF", "k": [5.0, 5.0, 5.0]}}
    assert M.factors({"core": f, "accent": f}, {"core": g, "accent": g}, ["core", "accent"]).keys() == {"accent"}


@pytest.mark.parametrize("family", ["jade", "stone"])
def test_top_tile_has_round_corners_with_ears_and_room_round_the_markers(family):
    import json
    from pathlib import Path
    mf = pytest.importorskip("manifold3d")
    with np.load(Path(C.__file__).parent / "data" / ("coupon-%s.npz" % family)) as z:
        parts = [mf.Manifold(mf.Mesh(vert_properties=z["V%d" % i], tri_verts=z["F%d" % i].astype(np.uint32)))
                 for i in range(len(json.loads(str(z["meta"]))["parts"]))]
    assert all(p.status() == mf.Error.NoError for p in parts)
    W, H, _, corners = C.layout(len(C.FAMILY_ROWS[family]))
    whole = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    assert abs(sum(p.volume() for p in parts) - whole.volume()) < 1          # the ears don't overlap anything
    def solid(x, y, z):                                                      # noqa: E306
        return (whole ^ mf.Manifold.cube([0.1, 0.1, 0.02], True).translate([x, y, z])).volume() > 1e-4
    for x, y, sx, sy in ((0, 0, 1, 1), (W, 0, -1, 1), (W, H, -1, -1), (0, H, 1, -1)):
        assert not solid(x + sx * 0.8, y + sy * 0.8, 5.0)                    # rounded
        assert solid(x + sx * 1.8, y + sy * 1.8, 5.0)                        # and over 1.5 mm of tile outside the marker,
        assert solid(x - sx * 2, y - sy * 2, 0.2) and not solid(x - sx * 2, y - sy * 2, 0.6)   # whose corner is at 3, 3


def test_a_strip_whose_dark_ran_out_is_flagged():
    """A real WALL tile: the black spool ran out partway up, so the strip that should be over black was over grey."""
    ok = {i: np.full(3, 0.02 + 0.03 * i) for i in range(9)}
    bad = {**ok, 0: np.full(3, 0.23)}
    row = lambda m: C.RowResult(2, np.full(3, 0.6), np.full(3, 0.16), 0.02, {"dark": m})      # noqa: E731
    assert C.check(row(ok)) is None and "ran out" in C.check(row(bad))
