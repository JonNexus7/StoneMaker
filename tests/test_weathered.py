"""Weathered stone: the look that follows the model's shape."""
import manifold3d as mf
import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from stonemaker import engines, match, paint
from stonemaker.engines import weathered as W
from stonemaker.presets import load_preset
from stonemaker.preview import display_mesh, make_preview
from stonemaker.voxel import voxelize

QUIET = lambda *a: None                                              # noqa: E731


def grooved():
    """A block with three 2 mm wide, 3 mm deep grooves across its top."""
    m = mf.Manifold.cube([24, 16, 10])
    for x in (5, 11, 17):
        m -= mf.Manifold.cube([2, 20, 4]).translate([x, -2, 7])
    return m


@pytest.fixture(scope="module")
def block(tmp_path_factory):
    s = grooved().refine_to_length(0.8).to_mesh()
    f = tmp_path_factory.mktemp("w") / "block.stl"
    trimesh.Trimesh(np.asarray(s.vert_properties)[:, :3], np.asarray(s.tri_verts)).export(f)
    return str(f)


def _look(block, **params):
    r, tm = load_preset("weathered/stone"), display_mesh(block)
    r.params.update(params)
    c = np.asarray(make_preview(block, r, voxel=0.25, display=tm).colors, float).mean(1)
    V, N = np.asarray(tm.vertices), np.asarray(tm.vertex_normals)
    inner = (V[:, 1] > 2) & (V[:, 1] < 14)
    floor = inner & (np.abs(V[:, 2] - 7) < 0.01) & (N[:, 2] > 0.9)
    top = inner & (V[:, 2] > 9.99) & (N[:, 2] > 0.99) & (V[:, 0] > 20.5) & (V[:, 0] < 22.5)
    return c[floor].mean() if floor.any() else c[inner & (V[:, 2] < 7.5) & (V[:, 2] > 6.9)].mean(), c[top].mean()


PLAIN = dict(dirt=0.0, streaks=0.0, cracks=0.0, pits=0.0)


def test_grooves_are_dark_and_flat_parts_pale(block):
    groove, top = _look(block, **PLAIN)
    assert top - groove > 50
    groove0, top0 = _look(block, folds=0.0, **PLAIN)
    assert abs(top0 - top) < 6 and groove0 > groove + 40             # it's the folds setting that does it


def test_more_grey_makes_it_darker(block):
    assert _look(block, skin=0.6, **PLAIN)[1] < _look(block, **PLAIN)[1] - 8


def test_dirt_alone_never_puts_black_under_the_grey():
    m = mf.Manifold.sphere(12, 96)
    m = m.translate([0, 0, 12])
    g = voxelize(m, 0.3, log=QUIET)
    p = dict(load_preset("weathered/stone").params, cracks=0.0, pits=0.0, dirt=1.0, streaks=1.5)
    S = W._surface_points(m, 0.6)
    d, _, dark, _ = W.Pattern(m, g, p)(S)
    assert dark[S[:, 2] > 1].mean() < 0.002 and np.ptp(d) > 0.3


@pytest.mark.parametrize("scale", [1.0, 1.7])
def test_parts_fill_the_model_and_grey_covers_the_white(scale):
    r = load_preset("weathered/stone")
    p = match.apply("weathered", r.params, {"accent": scale})
    assert np.isclose(p["skin"], r.params["skin"] * scale)
    m = grooved()
    g = voxelize(m, 0.12, log=QUIET)
    mat = W.generate(m, g, p, log=QUIET)
    assert not (mat[g.inside] == 0).any() and not (mat == W.CODE["clear"]).any()
    parts = W.build_parts(m, g, mat, p, log=QUIET)
    assert abs(sum(x.volume() for x in parts.values()) - m.volume()) < 0.01 * m.volume()
    assert min(b.volume() for b in parts[1].decompose()) > W.MIN_BODY
    white = trimesh.Trimesh(*(lambda s: (np.asarray(s.vert_properties)[:, :3], np.asarray(s.tri_verts)))(parts[3].to_mesh()))
    d, _ = cKDTree(W._surface_points(m, 0.06)).query(white.sample(3000, seed=1))
    assert np.percentile(d, 1) > 0.6 * p["skin"]


def test_needs_no_clear_filament_and_drops_black_when_unused():
    r = load_preset("weathered/stone")
    assert r.used_roles() == ["dark", "core", "accent"]
    r.params.update(folds=0.0, cracks=0.0, pits=0.0)
    assert r.used_roles() == ["core", "accent"]


def test_painting(block):
    r, tm = load_preset("weathered/stone"), display_mesh(block)
    V = np.asarray(tm.vertices)
    spot = (np.linalg.norm(V - [12, 8, 7], axis=1) < 2.5) & (V[:, 2] < 7.5)
    lum = {}
    for b in (None, paint.CLEAR, paint.WHITE, paint.RICH):
        r.params.pop(paint.KEY, None)
        if b is not None:
            r.params[paint.KEY] = [[12, 8, 7, 5, 0, 0, 1, 1.0, b]]
        lum[b] = np.asarray(make_preview(block, r, voxel=0.25, display=tm).colors, float)[spot].mean()
    assert lum[paint.WHITE] > lum[paint.CLEAR] + 15 > lum[None] + 40
    assert lum[paint.RICH] < lum[None] + 1


def test_tall_statues_get_a_coarser_grid():
    from stonemaker.pipeline import default_voxel
    assert default_voxel("weathered", mf.Manifold.cube([30, 30, 40])) == 0.1
    assert 0.15 < default_voxel("weathered", mf.Manifold.cube([117, 127, 200])) <= 0.2
    assert engines.get("weathered").NEEDS_NEAREST


def test_no_setting_shares_a_label_with_another_family():
    """Labels in the app go by the setting's name: a name used twice would relabel the other family's slider."""
    others = {k for n in ("jade", "marble", "granite") for k in engines.get(n).PARAMS}
    assert set(W.PARAMS) & others <= {"seed"}


def test_a_long_narrow_fold_stays_one_line():
    """Its thinnest stretches used to be dropped, which printed as a row of dashes."""
    x, z = (a.ravel() for a in np.meshgrid(np.arange(60), np.arange(80), indexing="ij"))
    half = np.where((z // 10) % 2, 3, 1.5)
    fold = (np.abs(x - 30) < half) & (z > 10)
    spot = (np.abs(x - 10) < 1.5) & (np.abs(z - 40) < 3)             # a small one on its own still goes
    d = np.full(len(x), 0.4, np.float32)
    _, dark = W._tidy(d, d, fold | spot, fold | spot, (x, np.zeros_like(x), z), 0.1)
    assert all(dark[(z == k) & (np.abs(x - 30) < 5)].sum() >= 3 for k in range(12, 79))
    assert not dark[np.abs(x - 10) < 6].any()


def test_pits_are_spread_out_and_vary_in_size():
    m = grooved()
    g = voxelize(m, 0.3, log=QUIET)
    p = dict(load_preset("weathered/stone").params, pits=1.0)
    tree, rad = W.Pattern(m, g, p).pits
    assert len(rad) > 10 and not len(tree.query_pairs(3.0)) and rad.max() > 1.3 * rad.min()


def test_folds_have_no_hard_edge():
    """Where the black behind a fold starts and ends, the grey is thick enough on both sides to hide the change."""
    m = grooved()
    g = voxelize(m, 0.3, log=QUIET)
    p = dict(load_preset("weathered/stone").params, pits=0, cracks=0)
    S = W._surface_points(m, 0.2)
    d, _, dark, _ = W.Pattern(m, g, p)(S)
    from scipy.spatial import cKDTree
    pr = cKDTree(S).query_pairs(0.15, output_type="ndarray")
    edge = pr[dark[pr[:, 0]] != dark[pr[:, 1]]]
    assert len(edge) > 20
    assert np.median(d[edge]) > 0.9 and d[dark].min() < 0.5          # and the middle of a fold is still dark
