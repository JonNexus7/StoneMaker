"""The speed-ups must give exactly what the straightforward code gives, so existing presets print the same."""
import warnings

import numpy as np
import pytest
from scipy import ndimage

from stonemaker import noise, voxel
from stonemaker.parts import to_arrays


def _hash_noise_direct(q, seed):
    q = np.asarray(q, dtype=np.float64)
    k = np.floor(q).astype(np.int64)
    f = q - k
    f = f * f * (3 - 2 * f)
    out = 0.0
    for i in (0, 1):
        for j in (0, 1):
            for l in (0, 1):
                h = (np.sin((k[:, 0] + i) * 127.1 + (k[:, 1] + j) * 311.7 + (k[:, 2] + l) * 74.7 + seed) * 43758.5453) % 1.0
                out = out + h * (f[:, 0] if i else 1 - f[:, 0]) * (f[:, 1] if j else 1 - f[:, 1]) * (f[:, 2] if l else 1 - f[:, 2])
    return out - 0.5


@pytest.mark.parametrize("spread", [0.5, 4.0, 60.0, 5000.0])
def test_hash_noise_matches_direct_formula(spread):
    q = np.random.default_rng(3).uniform(-spread, spread, (20000, 3))
    assert np.array_equal(noise.hash_noise(q, 3.3), _hash_noise_direct(q, 3.3))


def _blob(shape=(48, 44, 40), seed=0):
    v = ndimage.gaussian_filter(np.random.default_rng(seed).random(shape), 3)
    return v > np.quantile(v, 0.55)


def test_depth_matches_scipy():
    pytest.importorskip("edt")
    X = _blob()
    assert np.array_equal(voxel._depth(X, 0.1).astype(np.float32),
                          ndimage.distance_transform_edt(X, sampling=0.1).astype(np.float32))


@pytest.mark.parametrize("r", [1, 2, 4, 6])
def test_ball_opening_matches_scipy(r):
    pytest.importorskip("edt")
    X = _blob(seed=r)
    X[:, :, :3] = True                       # touching the array edge, where scipy treats outside as empty
    ball = np.linalg.norm(np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1], axis=0) <= r
    assert np.array_equal(voxel.ball_opening(X, r), ndimage.binary_opening(X, structure=ball))


def test_to_arrays_matches_trimesh_split():
    import manifold3d as mf
    import trimesh
    shapes = [mf.Manifold.cube([4, 4, 4]), mf.Manifold.sphere(0.2, 12).translate([8, 0, 0]),
              mf.Manifold.cube([1, 1, 1]).translate([0, 9, 0]), mf.Manifold.sphere(1.5, 24).translate([0, 0, 9])]
    m = mf.Manifold.batch_boolean(shapes, mf.OpType.Add)    # the shapes don't touch, so this just joins them
    for min_body in (0.0, 0.05, 0.5, 2.0):
        mesh = m.to_mesh()
        tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            bodies = [b for b in tm.split(only_watertight=False) if abs(b.volume) > min_body]
        ref = trimesh.util.concatenate(bodies) if len(bodies) > 1 else bodies[0]
        V, F = to_arrays(m, min_body)
        assert np.array_equal(V, ref.vertices) and np.array_equal(F, ref.faces)


@pytest.mark.parametrize("preset", ["jade/icy", "jade/moss-in-snow", "jade/emerald-vein"])
def test_jade_point_rule_matches_generate(preset, tmp_path):
    """The preview's single-point layering rule must agree with generate() on every inside voxel."""
    import manifold3d as mf
    from stonemaker.engines import jade
    from stonemaker.presets import load_preset
    p = load_preset(preset).params
    model = mf.Manifold.sphere(9.0, 64) ^ mf.Manifold.cube([30, 30, 30]).translate([-15, -15, 0])
    grid = voxel.voxelize(model, 0.25, nearest=True, log=lambda *a: None)
    look = {}
    mat = jade.generate(model, grid, p, log=lambda *a: None, look=look)
    shell = ndimage.binary_dilation(grid.inside) & ~grid.inside

    def spread(vals, dtype=np.float32):
        a = np.zeros(grid.inside.shape, dtype)
        a[shell] = vals
        return a.ravel()[grid.idx]
    ins = grid.inside
    got = jade.assign(spread(look["nat"], bool)[ins], spread(look["d"])[ins], spread(look["g"])[ins],
                      spread(look["sk"])[ins], look["over"], grid.t[ins], p)
    assert np.array_equal(got, mat[ins])
