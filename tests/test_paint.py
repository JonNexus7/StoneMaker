import copy

import numpy as np
import pytest

from stonemaker import paint
from stonemaker.recipe import Recipe, RecipeError


def test_mask_is_clear_inside_frays_at_the_rim_and_stops_beyond():
    P = np.stack(np.meshgrid(np.linspace(-6, 6, 121), np.linspace(-6, 6, 121), [0.0]), -1).reshape(-1, 3)
    m = paint.mask(P, [[0, 0, 0, 5]])
    r = np.linalg.norm(P, axis=1)
    assert m[r < 2.9].all() and not m[r > 5].any()
    assert 0.05 < m[(r > 3.2) & (r < 4.8)].mean() < 0.95          # an irregular edge, not a hard circle
    assert not paint.mask(P, []).any()


def test_valid_and_recipes_accept_only_proper_painting():
    assert paint.valid([[1, 2, 3, 4]]) and paint.valid([])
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
    assert paint.load(b) == [[1, 2, 3, 4]]
    paint.save(a, [])
    assert paint.load(a) == []
    assert paint.scaled([[1, 2, 3, 4]], 2.0) == [[2, 4, 6, 8]]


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
    dist = np.linalg.norm(V - [0, 0, 13], axis=1)
    r = load_preset(preset)
    a = np.asarray(make_preview(path, r, 1.0, display=disp).colors)[:, :3].astype(float)
    r2 = copy.deepcopy(r)
    r2.params["keep_clear"] = [[0, 0, 13, 7]]
    b = np.asarray(make_preview(path, r2, 1.0, display=disp).colors)[:, :3].astype(float)
    assert np.abs(a[dist > 8] - b[dist > 8]).max() < 1e-6               # untouched outside the painting
    plain = r2.params.copy()
    plain["features"] = [] if r.engine == "marble" else plain.get("features")
    if r.engine == "granite":                                            # no black flakes in the painted area
        assert (b[dist < 3.5].max(1) < 70).mean() == 0
    if r.engine == "marble":                                             # the plain body there, no veins
        body = np.asarray(make_preview(path, load_preset(preset).__class__(r.engine, plain, r.filaments), 1.0,
                                       display=disp).colors)[:, :3].astype(float)
        assert np.abs(b[dist < 3.5] - body[dist < 3.5]).max() < 1e-6
