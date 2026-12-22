"""Marble veins: natural (not parallel bands) on big models, the Vein strength setting, and statuary clouds."""
import copy

import numpy as np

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


def test_statuary_has_soft_grey_clouds_under_the_skin():
    r = load_preset("marble/statuary")
    validate(r)
    p = r.params
    P = _plane(300, 150)
    cl = marble._pattern(P, p)[-1]
    share = (cl > 0).mean()
    assert 0.05 < share < 0.6                                           # patches, not everywhere
    skin = sum(t for _, t in p["body"]["stack"])
    m = marble._assign(marble._pattern(P, p), np.full(len(P), skin + 0.05), p)
    assert (m[cl > 0.2] == marble.CODE["accent"]).mean() > 0.9          # just under the skin, the grey shows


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
