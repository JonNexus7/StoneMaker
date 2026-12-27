"""Marble veins: natural (not parallel bands) on big models, the Vein strength setting, and statuary clouds."""
import copy

import numpy as np
import pytest

from stonemaker.engines import marble
from stonemaker.presets import load_preset
from stonemaker.recipe import validate


def _plane(size=400.0, n=160):
    """A flat sheet of points, like the front of a big statue."""
    a = np.linspace(-size / 2, size / 2, n)
    X, Z = np.meshgrid(a, a)
    return np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1)


def _gaps(p, P):
    """Distances between vein crossings along vertical lines of the sheet: even for parallel bands."""
    rel = marble._pattern(P, p)[0]
    n = int(np.sqrt(len(P)))
    v = (rel < 1).reshape(n, n)
    gaps = []
    for col in range(0, n, 8):
        on = np.flatnonzero(np.diff(v[:, col].astype(int)) == 1)
        gaps += list(np.diff(on))
    return np.array(gaps, float)


def test_natural_veins_are_irregular_on_a_big_model():
    P = _plane()
    nat = load_preset("marble/carrara").params
    old = copy.deepcopy(nat)                                            # the old Carrara: parallel bands
    old["features"][0]["nets"] = [{"dir": [0.8, 0.42, 0.43], "spacing": 18, "width": 2.4, "turb": 2.6, "seed": 3.3,
                                   "wseed": 61, "wlam": 18}]
    g_old, g_nat = _gaps(old, P), _gaps(nat, P)
    cv = lambda g: g.std() / g.mean()                                   # noqa: E731
    assert cv(g_nat) > 1.5 * cv(g_old)                                  # uneven spacing, not repeating bands


def test_vein_strength_thins_veins_and_turns_black_grey():
    P = _plane(200, 120)
    p = copy.deepcopy(load_preset("marble/nero-marquina").params)
    cover = lambda q: float((marble._pattern(P, q)[0] < 1).mean())     # noqa: E731
    full = cover(p)
    p["veins"] = 0.3
    assert cover(p) < 0.4 * full
    cal = copy.deepcopy(load_preset("marble/calacatta").params)
    assert "dark" in marble.used_roles(cal)
    cal["veins"] = 0.3
    assert "dark" not in marble.used_roles(cal) and "accent" in marble.used_roles(cal)
    rels = marble._pattern(P, cal)
    m = marble._assign(rels, np.full(len(P), 0.9), cal)
    assert not (m == marble.CODE["dark"]).any()


def test_clouds_hide_under_white_deeper_toward_their_edges():
    r = load_preset("marble/statuary")
    validate(r)
    p = r.params
    c = p["clouds"]
    skin = sum(t for _, t in p["body"]["stack"])
    assert c["role"] == "accent" and c["skin"] >= skin + 0.4           # two layers of white over it: at the surface
    P = _plane(300, 150)                                                # the grey looked like a stain
    pat = marble._pattern(P, p)
    cl = pat[-1][0]
    veins = np.min(pat[:-1], axis=0) < 1
    assert 0.05 < (cl > 0).mean() < 0.7                                 # patches, not everywhere
    code = lambda t: marble._assign(pat, np.full(len(P), t), p)         # noqa: E731
    mid, rim = ~veins & (cl > 0.95 * c["thick"]), ~veins & (cl > 0) & (cl < 0.2 * c["thick"])
    assert mid.any() and rim.any()
    assert (code(c["skin"] - 0.05)[~veins] == marble.CODE["core"]).all()
    assert (code(c["skin"] + 0.1)[mid] == marble.CODE["accent"]).all()
    assert (code(c["skin"] + 0.1)[rim] == marble.CODE["core"]).all()
    assert (code(c["edge"] + 0.1)[rim] == marble.CODE["accent"]).all()


def test_fracture_webs_and_streaks():
    """Calacatta, Carrara and Nero Marquina veins follow fractures (a web of cells), Bardiglio has tapering streaks."""
    for name in ("calacatta", "carrara", "nero-marquina", "statuary"):
        p = load_preset("marble/" + name).params
        assert any(n.get("type") == "cells" for f in p["features"] for n in f["nets"]), name
    b = load_preset("marble/bardiglio").params
    assert all(n.get("gate", {}).get("lens") for f in b["features"] for n in f["nets"])
    P = _plane(200, 120)
    for name in ("calacatta", "carrara", "nero-marquina", "bardiglio", "statuary"):
        rels = marble._pattern(P, load_preset("marble/" + name).params)[:-1]
        share = float((np.min(rels, axis=0) < 1).mean())
        assert 0.01 < share < 0.5, (name, share)                       # veins, but not everywhere


def _net(**k):
    d = {"type": "cells", "size": 30, "width": 1.0, "dir": [0.5, -0.62, 0.6], "stretch": 0.4, "warp": 0.0, "turb": 0.0,
         "keep": 1.0, "pinch": 1.0, "seed": 3.3}
    d.update(k)
    return d


def test_cracks_keep_their_width_where_pieces_meet_or_are_flattened():
    """The distance to a crack is the true one, so its value never rises faster than the point moves (no blobs)."""
    p = load_preset("marble/carrara").params
    P = _plane(80, 200)
    step = np.array([0.05, 0, 0])
    a, b = marble._rel(P, _net(), p), marble._rel(P + step, _net(), p)
    ok = (a < 3) & (b < 3)
    g = np.abs(b - a)[ok] / 0.05
    gz = np.abs(marble._rel(P + step[[1, 2, 0]], _net(), p) - a)[ok] / 0.05
    assert np.percentile(np.hypot(g, gz), 90) < 1.05
    lone = _net(keep=0.0)
    assert (marble._rel(P, lone, p) > 1).mean() > 0.999


def test_cracks_follow_the_flow_and_stop():
    p = load_preset("marble/carrara").params
    P = _plane(200, 200)
    share = lambda **k: float((marble._rel(P, _net(**k), p) < 1).mean())  # noqa: E731
    every = share()
    assert 0.2 * every < share(cross=0.1) < 0.95 * every                # fewer that run against it
    assert share(open=0.5) < 0.8 * every                                # and gaps along the way


def test_veins_are_never_thinner_than_a_nozzle_can_draw():
    """min (mm): thin parts of a vein are drawn at that width or left out, so none print as a row of dots."""
    dist, half = np.zeros(4) + 0.1, np.array([0.05, 0.15, 0.5, 0.0])
    r = marble._printable(dist, half, {"min": 0.4})
    assert r[0] > 1e3 and np.isclose(r[1], 0.5) and np.isclose(r[2], 0.2) and r[3] > 1e3
    assert np.isclose(marble._printable(dist, half, {})[0], 2.0)        # no min: as before
    for name in ("carrara", "nero-marquina"):
        for f in load_preset("marble/" + name).params["features"]:
            assert all(n["min"] >= 0.4 for n in f["nets"]), name


def test_veins_narrow_where_they_join():
    p = load_preset("marble/carrara").params
    P = _plane(200, 200)
    share = lambda **k: float((marble._rel(P, _net(width=2.0, **k), p) < 1).mean())  # noqa: E731
    assert share(neck=0.6) < share()


def test_thin_white_on_steep_sides_is_at_least_a_printed_line():
    """A printed Statuary dome had dark dashes where the white over a soft vein was narrower than a line."""
    from stonemaker.engines.marble import _printable_cover
    sk = np.array([0.4, 0.45, 0.6, 0.72, 0.95])
    wall = _printable_cover(sk, 0.4, 0.42, np.ones(5), False) - 0.4
    assert ((wall < 1e-6) | (wall > 0.419)).all() and wall[-1] == pytest.approx(0.55)
    assert np.allclose(_printable_cover(sk, 0.4, 0.42, np.zeros(5), False), sk)            # flat tops: as they were
    assert (_printable_cover(np.array([0.52]), 0.4, 0.42, np.ones(1), True) > 0.8).all()   # a hidden vein stays hidden


def test_statuary_veins_sink_instead_of_stopping():
    from stonemaker.engines import marble as M
    p = load_preset("marble/statuary").params
    f = p["features"][0]
    P = np.random.default_rng(0).uniform(-40, 40, (60000, 3))
    rel, sink = M._rel(P, f["nets"][0], p), M._sink(P, f, p)
    on = rel < 1
    assert on.sum() > 300
    top = sum(t for _, t in p["body"]["stack"])
    m = M._layers(P, np.full(len(P), top + 0.02), p, np.ones(len(P)))
    grey = m == M.CODE["accent"]
    assert not grey[sink >= 0.4].any()                       # past the turning point it is under the white
    assert grey[on & (sink < 0.4)].mean() > 0.95
    deep = M._layers(P, np.full(len(P), top + 0.95), p, np.ones(len(P))) == M.CODE["accent"]
    assert deep[on & (sink > 0.6) & (sink < 0.95)].mean() > 0.5


def test_sculptors_white_keeps_all_grey_under_the_white():
    """For faces: no vein or cloud at the skin, and on upright sides at least a printed line of white over them."""
    from stonemaker.engines import marble as M
    r = load_preset("marble/sculptors-white")
    validate(r)
    p = r.params
    P = np.random.default_rng(0).uniform(-80, 80, (120000, 3))
    top = sum(t for _, t in p["body"]["stack"])
    pat = M._pattern(P, p)
    grey = lambda t, steep: (M._assign(pat, np.full(len(P), t), p, np.full(len(P), steep)) == M.CODE["accent"]).mean()  # noqa: E731
    assert max(grey(t, s) for t in (0.1, top + 0.02, top + 0.15) for s in (0.0, 1.0)) == 0
    assert grey(top + 0.4, 1.0) == 0
    assert grey(1.1, 1.0) > 0.03                              # but it is there, deeper down
    assert M.used_roles(p) == ["clear", "core", "accent"]


@pytest.mark.parametrize("name", ["statuary", "sculptors-white", "calacatta", "bardiglio"])
def test_skipping_empty_stone_changes_nothing(name):
    """Large models: each set of veins is only worked out near its own veins. The result has to be the same."""
    import trimesh
    from stonemaker.engines import marble as M
    from stonemaker.pipeline import load_model
    from stonemaker.voxel import band_chunks, voxelize
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        trimesh.creation.icosphere(subdivisions=4, radius=11).export(d + "/b.stl")
        model = load_model(d + "/b.stl", 1.0, log=lambda *a: None)
    g = voxelize(model, 0.15, bed_is_surface=True, nearest=False, log=lambda *a: None)
    p = load_preset("marble/" + name).params
    idx = next(iter(band_chunks(g, M.needed_depth(p), 10 ** 7)))
    ii = np.unravel_index(idx, g.inside.shape)
    P = np.stack([g.xs[ii[0]], g.ys[ii[1]], g.zs[ii[2]]], 1)
    tn, steep = g.t.ravel()[idx] + g.h / 2, M._steepness(g, idx)
    quick, full = M._by_blocks(P, ii, tn, g, p, steep), M._layers(P, tn, p, steep)
    assert (quick != full).mean() < 1e-5
