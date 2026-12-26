import copy

import numpy as np
import pytest
from scipy.spatial import cKDTree

from stonemaker import paint
from stonemaker.recipe import Recipe, RecipeError


def test_strength_is_full_inside_fades_just_outside_and_stops_beyond():
    P = np.stack(np.meshgrid(np.linspace(-8, 8, 161), np.linspace(-8, 8, 161), [0.0]), -1).reshape(-1, 3)
    r = np.linalg.norm(P, axis=1)
    for dab in ([0, 0, 0, 5], [0, 0, 0, 5, 0, 0, 1], [0, 0, 0, 5, 0, 0, 1, 1.0]):
        f = paint.strength(P, [dab])
        assert (f[r <= 5] == 1).all() and (f[r > 5 * (1 + paint.FRAY)] == 0).all()   # full where the brush showed
        ring = f[(r > 5.3) & (r < 6.5)]
        assert ((ring > 0) & (ring < 1)).all()                                        # fading just outside it
    half = paint.strength(P, [[0, 0, 0, 5, 0, 0, 1, 0.4]])
    assert np.allclose(half[r <= 5], 0.4) and not paint.mask(P, [[0, 0, 0, 5, 0, 0, 1, 0.4]]).any()
    both = paint.strength(P, [[0, 0, 0, 5, 0, 0, 1, 0.4], [0, 0, 0, 3, 0, 0, 1, 0.9]])  # overlapping: the strongest
    assert np.allclose(both[r <= 3], 0.9) and np.allclose(both[(r > 4.1) & (r <= 5)], 0.4)
    assert not paint.strength(P, []).any()


def test_a_dab_clears_straight_down_under_the_painted_surface():
    """A small brush on the surface (facing +z) clears the layers under it too: a black flake 1.5 mm down, right
    under the painted spot, is outside a 1 mm ball around the dab but inside its column."""
    below = np.array([[0.0, 0.0, -1.5], [0.0, 0.0, -4.0], [0.5, 0.0, -2.0]])
    assert paint.mask(below, [[0, 0, 0, 1.0, 0, 0, 1]]).all()
    assert not paint.mask(below, [[0, 0, 0, 1.0]])[:2].any()                # an old dab without a direction: a ball
    assert not paint.mask(np.array([[0.0, 0.0, -9.0], [0.0, 0.0, 2.0]]), [[0, 0, 0, 1.0, 0, 0, 1]]).any()


def test_valid_and_recipes_accept_only_proper_painting():
    assert paint.valid([[1, 2, 3, 4]]) and paint.valid([[1, 2, 3, 4, 0, 0, 1]]) and paint.valid([])
    assert paint.valid([[1, 2, 3, 4, 0, 0, 1, 0.5]]) and not paint.valid([[1, 2, 3, 4, 0, 0, 1, 0]])
    assert not paint.valid([[1, 2, 3]]) and not paint.valid([[1, 2, 3, -1]]) and not paint.valid("x")
    Recipe("granite", {"keep_clear": [[0, 0, 13, 5]]})
    with pytest.raises(RecipeError):
        Recipe("granite", {"keep_clear": [[0, 0, 13]]})


def test_saved_per_model_by_contents(tmp_path, monkeypatch):
    monkeypatch.setattr("stonemaker.filamentdb.user_dir", lambda: tmp_path)
    a, b = tmp_path / "a.stl", tmp_path / "b.stl"
    a.write_bytes(b"model one")
    b.write_bytes(b"model one")                                    # same contents: same painting
    paint.save(a, [[1, 2, 3, 4]])
    assert paint.load(b) == [[1, 2, 3, 4, 0, 0, 0, 1, paint.CLEAR]]        # older dabs come back filled in
    paint.save(a, [])
    assert paint.load(a) == []
    assert paint.scaled([[1, 2, 3, 4]], 2.0) == [[2, 4, 6, 8]]
    assert paint.scaled([[1, 2, 3, 4, 0, 0, 1]], 2.0) == [[2, 4, 6, 8, 0, 0, 1]]        # directions don't scale


def _dome():
    """The app's 26 mm test dome, made here so the tests don't need the app's Qt libraries."""
    import tempfile
    from pathlib import Path

    import manifold3d as mf
    import trimesh
    p = Path(tempfile.gettempdir()) / "stonemaker-test-dome-tests.stl"
    if not p.exists():
        R = 13.0
        dome = mf.Manifold.sphere(1.0, 160).scale([R, R, R]) ^ mf.Manifold.cube([4 * R, 4 * R, 2 * R]).translate([-2 * R, -2 * R, 0])
        m = dome.to_mesh()
        trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)).export(p)
    return str(p)


@pytest.mark.parametrize("preset", ["granite/impala", "granite/salt-and-pepper", "marble/bardiglio",
                                    "marble/nero-marquina", "jade/emerald-vein", "jade/moss-in-snow"])
def test_painting_keeps_the_area_plain_and_changes_nothing_else(preset):
    from stonemaker.presets import load_preset
    from stonemaker.preview import display_mesh, make_preview
    path = _dome()
    disp = display_mesh(path)
    V = np.asarray(disp.vertices)
    dist = np.linalg.norm(V[:, :2], axis=1)                              # across the dome from the painted top
    r = load_preset(preset)
    a = np.asarray(make_preview(path, r, 1.0, display=disp).colors)[:, :3].astype(float)
    r2 = copy.deepcopy(r)
    r2.params["keep_clear"] = [[0, 0, 13, 5, 0, 0, 1]]                  # a 5 mm dab on top, surface facing up
    b = np.asarray(make_preview(path, r2, 1.0, display=disp).colors)[:, :3].astype(float)
    assert np.abs(a[dist > 8.5] - b[dist > 8.5]).max() < 1e-6           # untouched beyond the painting and its fray
    plain = r2.params.copy()
    plain["features"] = [] if r.engine == "marble" else plain.get("features")
    if r.engine == "granite":                                            # no black flakes in the painted area
        assert (b[dist < 3.5].max(1) < 70).mean() == 0
    if r.engine == "marble":                                             # the plain body there, no veins
        body = np.asarray(make_preview(path, load_preset(preset).__class__(r.engine, plain, r.filaments), 1.0,
                                       display=disp).colors)[:, :3].astype(float)
        assert np.abs(b[dist < 3.5] - body[dist < 3.5]).max() < 1e-6


def test_part_strength_thins_granite_grain_by_grain():
    """At 40% about 40% of the black flakes and grey quartz go, whole grains at a time: the area stays granite."""
    import copy
    from stonemaker.presets import load_preset
    from stonemaker.preview import display_mesh, make_preview
    path = _dome()
    disp = display_mesh(path)
    V = np.asarray(disp.vertices)
    top = np.linalg.norm(V[:, :2], axis=1) < 4
    r = load_preset("granite/salt-and-pepper")
    dark = {}
    for s in (None, 0.4, 1.0):
        x = copy.deepcopy(r)
        if s:
            x.params["keep_clear"] = [[0, 0, 13, 6, 0, 0, 1, s]]
        c = np.asarray(make_preview(path, x, 1.0, display=disp).colors)[:, :3]
        dark[s] = (c[top].max(1) < 70).mean()
    assert dark[1.0] == 0 and 0.35 * dark[None] < dark[0.4] < 0.85 * dark[None]


def test_dragging_the_brush_paints_a_continuous_stroke():
    """A drag paints between the mouse positions, not only where the button went down."""
    pytest.importorskip("vtkmodules")                                    # the app's 3D view (not in the test-only setup)
    from types import SimpleNamespace
    from stonemaker.gui.painting import Painter
    spin = lambda v: SimpleNamespace(value=lambda: v)                    # noqa: E731
    win = SimpleNamespace(brush_spin=spin(2.0), strength_spin=spin(60), scale_spin=spin(100),
                          brush_box=SimpleNamespace(currentIndex=lambda: 2))
    pa = Painter(win)
    pts = np.random.default_rng(0).uniform(-10, 10, (2000, 3))
    pa.vtree, pa.painted, pa._apply = cKDTree(pts), np.zeros((len(pts), 3)), lambda: None
    up = np.array([0.0, 0.0, 1.0])
    pa._dab((np.array([0.0, 0, 0]), up))                                 # button down
    pa._dab((np.array([5.0, 0, 0]), up))                                 # a quick drag
    assert paint.valid(pa.dabs) and len(pa.dabs) > 3
    assert max(d[0] for d in pa.dabs) == 5.0 and all(d[4:] == [0, 0, 1, 0.6, 2] for d in pa.dabs)
    assert pa.painted[:, 2].max() == 0.6 and pa.painted[:, :2].max() == 0


def test_the_last_stroke_wins_where_brushes_overlap():
    P = np.array([[0.0, 0, 0], [4.0, 0, 0], [20.0, 0, 0]])
    rich = [0, 0, 0, 5, 0, 0, 1, 1.0, paint.RICH]
    white = [1, 0, 0, 1.5, 0, 0, 1, 0.5, paint.WHITE]
    F = paint.fields(P, [rich, white])
    assert np.allclose(F[:, 0], [0, 0.5, 0])                             # white over rich: white, at its strength
    assert np.allclose(F[:, 1], [0, 0, 1])                               # rich where white didn't reach
    assert not F[:, 2].any()                                             # nothing far away
    assert np.allclose(paint.fields(P, [white, rich])[:, 0], [0, 0, 1])  # the other way round: rich
    assert paint.valid([rich, white]) and not paint.valid([rich[:8] + [4]])


def _top_colours(preset, brush, s=1.0):
    import copy
    from stonemaker.presets import load_preset
    from stonemaker.preview import display_mesh, make_preview
    path = _dome()
    disp = display_mesh(path)
    V = np.asarray(disp.vertices)
    top = np.linalg.norm(V[:, :2], axis=1) < 3.5
    r = copy.deepcopy(load_preset(preset))
    if brush is not None:
        r.params["keep_clear"] = [[0, 0, 13, 5, 0, 0, 1, s, brush]]
    return np.asarray(make_preview(path, r, 1.0, display=disp).colors)[:, :3][top].astype(float)


@pytest.mark.parametrize("preset", ["granite/salt-and-pepper", "marble/bardiglio", "marble/nero-marquina",
                                    "jade/moss-in-snow", "jade/celadon"])
def test_white_is_lighter_and_rich_darker(preset):
    lum = lambda c: c.mean()                                             # noqa: E731
    plain, white, rich = (_top_colours(preset, b) for b in (None, paint.WHITE, paint.RICH))
    assert lum(white) > lum(plain) - 1 and lum(rich) < lum(plain) + 1
    assert lum(white) - lum(rich) > 25


def test_after_a_stroke_the_tint_is_redrawn_only_nearby_and_matches_a_full_redraw():
    pytest.importorskip("vtkmodules")
    from types import SimpleNamespace
    from stonemaker.gui.painting import Painter
    spin = lambda v: SimpleNamespace(value=lambda: v)                    # noqa: E731
    win = SimpleNamespace(brush_spin=spin(2.0), strength_spin=spin(70), scale_spin=spin(100),
                          brush_box=SimpleNamespace(currentIndex=lambda: 1), painting_changed=lambda: None)
    pa = Painter(win)
    pts = np.random.default_rng(1).uniform(-20, 20, (4000, 3))
    pa.mesh = SimpleNamespace(n_points=len(pts), points=pts)
    pa.vtree, pa._apply, pa.on = cKDTree(pts), lambda: None, True
    pa.dabs = [[-15.0, 0, 0, 3, 0, 0, 1, 1.0, 2]]
    pa._recolour()
    pa._dab((np.array([0.0, 0, 0]), np.array([0, 0, 1.0])))
    pa._dab((np.array([6.0, 0, 0]), np.array([0, 0, 1.0])))
    pa.stroke = None
    pa._changed()
    quick = pa.painted.copy()
    pa._recolour()
    assert np.allclose(quick, pa.painted) and quick[:, 1].max() == 0.7 and quick[:, 2].max() == 1.0


def test_a_painting_can_mix_dabs_from_older_versions(tmp_path, monkeypatch):
    """Painting carried on from an earlier version mixes 8-number dabs (no brush type) with today's 9-number ones."""
    old = [0, 0, 0, 2, 0, 0, 1, 1.0]
    rich = [10, 0, 0, 2, 0, 0, 1, 0.5, paint.RICH]
    assert paint.valid([old, rich]) and paint.valid([[0, 0, 0, 2], rich])
    F = paint.fields([[0, 0, 0], [10, 0, 0]], [old, rich])
    assert np.allclose(F[:, 0], [1, 0, 0]) and np.allclose(F[:, 1], [0, 0, 0.5])
    import stonemaker.filamentdb as fdb
    monkeypatch.setattr(fdb, "user_dir", lambda: tmp_path)
    model = tmp_path / "m.stl"
    model.write_bytes(b"solid m")
    paint.save(model, [old, rich])
    assert paint.load(model) == [old + [paint.CLEAR], rich]             # loaded with all nine numbers


def test_the_erase_brush_takes_painting_away():
    pytest.importorskip("vtkmodules")
    from types import SimpleNamespace
    from stonemaker.gui.painting import ERASE, Painter
    spin = lambda v: SimpleNamespace(value=lambda: v)                    # noqa: E731
    pick = SimpleNamespace(i=2)
    win = SimpleNamespace(brush_spin=spin(2.0), strength_spin=spin(100), scale_spin=spin(100),
                          brush_box=SimpleNamespace(currentIndex=lambda: pick.i), painting_changed=lambda: None)
    pa = Painter(win)
    pts = np.random.default_rng(2).uniform(-10, 10, (2000, 3))
    pa.vtree, pa.painted, pa._apply = cKDTree(pts), np.zeros((len(pts), 3)), lambda: None
    up = np.array([0, 0, 1.0])
    pa._dab((np.array([0.0, 0, 0]), up))
    pa._dab((np.array([8.0, 0, 0]), up))
    pa.stroke = None
    pick.i = ERASE
    assert pa._erase_brush()
    pa.erasing = pa._erase_brush()
    pa._dab((np.array([0.0, 0, 0]), up))
    assert pa.painted[np.linalg.norm(pts - [0, 0, 0], axis=1) < 2].max() == 0       # tint rubbed out at once
    pa.stroke, pa.mesh = None, None                                      # (no mesh: no tint to redraw)
    pa._changed()
    F = paint.fields([[0, 0, 0], [1.5, 0, 0], [8, 0, 0]], pa.dabs)
    assert F[:, 0].max() == 0 and F[:, 1].max() == 0 and F[2, 2] == 1   # gone under the eraser, kept beyond it


def test_an_eraser_takes_away_exactly_where_it_goes_and_part_strength_fades():
    P = np.array([[0.0, 0, 0], [3.0, 0, 0], [6.0, 0, 0]])
    big = [0, 0, 0, 8, 0, 0, 1, 1.0, paint.WHITE]                        # one big dab
    rub = [0, 0, 0, 2, 0, 0, 1, 1.0, paint.ERASE]
    F = paint.fields(P, [big, rub])
    assert np.allclose(F[1], [0, 1, 1])                                  # a small hole in the big dab, not all of it
    half = paint.fields(P, [big, rub[:7] + [0.5, paint.ERASE]])
    assert np.allclose(half[1], [0.5, 1, 1])
    assert paint.fields(P, [rub, big])[1].min() == 1                     # an eraser before painting does nothing
    assert paint.prune([big, rub]) == [big, rub] and paint.prune([rub]) == []
    assert paint.prune([[0, 0, 0, 1, 0, 0, 1, 1.0, 1], rub]) == []       # covered completely: both go


@pytest.mark.parametrize("helpers", [False, True])
def test_painting_reaches_big_marbles(helpers, monkeypatch):
    """Big models are worked out in pieces, by helper processes in the app: the painting must get there too (0.5.1 lost it)."""
    from stonemaker import cores
    from stonemaker.engines import marble
    from stonemaker.presets import load_preset
    monkeypatch.setattr(marble, "PIECE", 1500)
    monkeypatch.setattr(cores.os, "cpu_count", lambda: 2)
    P = np.random.default_rng(3).uniform(0, 30, (6000, 3))
    p = dict(load_preset("marble/calacatta").params, keep_clear=[[15.0, 15.0, 15.0, 9.0]])
    inside = np.linalg.norm(P - 15, axis=1) < 9
    bare = marble._pattern(P, dict(p, keep_clear=[]))
    assert (bare[0][inside] < 1).any() and (bare[-1][0] is None or (bare[-1][0][inside] > 0).any())
    cores.allow_processes(helpers)
    try:
        with cores.crew():
            got = marble._pattern(P, p)
    finally:
        cores.allow_processes(False)
    whole = marble._pattern_at(P, p)
    assert np.isinf(got[0][inside]).all()                  # no veins where it was kept clear
    for a, b in zip(got[:-1], whole[:-1]):
        assert (a == b).all()
    assert got[-1][0] is None or (got[-1][0] == whole[-1][0]).all()


def test_white_paint_reaches_thin_parts():
    """A 2.4 mm thick wall (a nose, say) painted white turns white: clear over a white core, and no jade."""
    import manifold3d as mf
    from stonemaker.engines import jade
    from stonemaker.presets import load_preset
    from stonemaker.voxel import voxelize
    quiet = lambda *a: None                                              # noqa: E731
    m = mf.Manifold.cube([2.4, 16, 16]) + mf.Manifold.cube([12, 16, 4])
    g = voxelize(m, 0.15, log=quiet)
    x, y, z = np.meshgrid(g.xs, g.ys, g.zs, indexing="ij")
    wall = g.inside & (np.abs(y - 8) < 3) & (np.abs(z - 10) < 3)
    for look in ("moss-in-snow", "icy", "glutinous"):
        p = dict(load_preset("jade/" + look).params)
        plain = jade.generate(m, g, p, log=quiet)
        assert (plain[wall] == 1).mean() > 0.2                           # by itself, too thin for white
        p["keep_clear"] = [[0, 8, 10, 6, -1, 0, 0, 1, paint.WHITE], [2.4, 8, 10, 6, 1, 0, 0, 1, paint.WHITE]]
        mat = jade.generate(m, g, p, log=quiet)
        assert not np.isin(mat[wall], (1, 4)).any(), look
        assert (mat[wall] == 3).mean() > 0.25 and (mat[wall] == 2).mean() > 0.2, look
