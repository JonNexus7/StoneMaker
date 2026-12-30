"""The jade engine's quicker blur must average like the plain one it replaced."""
import numpy as np
from scipy import ndimage

from stonemaker.engines.jade import _blur, _gradient


def test_blur_matches_a_plain_gaussian():
    x = np.indices((90, 90, 90)) - 45
    r = np.sqrt((x ** 2).sum(0))
    shell = (r > 29) & (r < 30.5)
    at = np.stack(np.nonzero(shell))
    v = np.sin(at[0] / 5.0) + np.cos(at[2] / 7.0)
    for sigma in (1.5, 4.0, 5.0, 10.0):
        a, w = np.zeros(shell.shape), np.zeros(shell.shape)
        a[shell], w[shell] = v, 1
        want = ndimage.gaussian_filter(a, sigma)[shell] / ndimage.gaussian_filter(w, sigma)[shell]
        assert np.abs(_blur(v, at, shell.shape, sigma) - want).max() < 0.03 * np.ptp(want), sigma


def test_gradient_at_points():
    a = np.random.default_rng(1).random((9, 8, 7))
    at = np.stack(np.nonzero(a > 0.3))
    assert np.allclose(_gradient(a, at), np.stack([g[tuple(at)] for g in np.gradient(a)], 1))


def test_grow_is_a_plain_dilation():
    from stonemaker.voxel import grow
    m = np.random.default_rng(3).random((70, 30, 40)) > 0.995
    for n in (1, 2, 5):
        assert (grow(m, n) == ndimage.binary_dilation(m, iterations=n)).all(), n


def test_noise_in_pieces_is_the_same():
    from stonemaker.noise import PermNoise
    n, p = PermNoise(7), np.random.default_rng(4).random((40000, 3)) * 50
    assert (n(p) == n._at(p)).all()


def test_preview_blends_but_keeps_what_the_stone_has():
    """The preview's look between voxels: no accent where there is none around, and depths within the voxels' own range."""
    import manifold3d as mf

    from stonemaker.engines import jade
    from stonemaker.presets import load_preset
    from stonemaker.voxel import voxelize
    ball = mf.Manifold.sphere(10, 96).translate((0, 0, 10))
    g = voxelize(ball, 0.5, bed_is_surface=True, nearest=True, log=lambda *a: None)
    p, look = load_preset("jade/glass").params, {}
    jade.generate(ball, g, p, log=lambda *a: None, look=look)
    pattern, _ = jade.preview_sampler(ball, g, p, log=lambda *a: None)
    nat, d, acc, sk, _ = pattern(look["SP"] + 0.1)
    assert nat.dtype == bool and look["d"].min() - 1e-5 <= d.min() and d.max() <= look["d"].max() + 1e-5
    on = look["g"][look["g"] > 0]
    assert len(on) and ((acc == 0) | ((acc >= on.min() - 1e-5) & (acc <= on.max() + 1e-5))).all()


def test_broken_patch_edges_have_few_bits_too_small_to_print(monkeypatch):
    """The edges of the white patches stay broken up, but with far fewer pieces shorter than a printed line is useful."""
    import manifold3d as mf
    from scipy import ndimage
    from stonemaker.engines import jade
    from stonemaker.presets import load_preset
    from stonemaker.voxel import voxelize
    quiet = lambda *a: None                                              # noqa: E731
    m = mf.Manifold.cylinder(24, 14, 14, 96)
    g = voxelize(m, 0.15, log=quiet)
    p = load_preset("jade/moss-in-snow").params

    def count():
        look = {}
        jade.generate(m, g, p, log=quiet, look=look)
        v = np.zeros(g.inside.shape, bool)
        v[jade.dilate(g.inside) & ~g.inside] = look["nat"]
        n = 0
        for z in range(20, v.shape[2] - 20, 4):
            lab, k = ndimage.label(v[:, :, z], structure=np.ones((3, 3)))
            n += (np.bincount(lab.ravel())[1:] * g.h < 1).sum() if k else 0
        return n, look["nat"].mean()

    now, share = count()
    monkeypatch.setattr(jade, "SOFTEN", 1e-3)
    monkeypatch.setattr(jade, "SPECK", 0.0)
    before, share0 = count()
    assert before > 20 and 0 < now < 0.6 * before
    assert abs(share - share0) < 0.02


def test_no_short_pieces_within_a_level():
    """The tip of a patch is part of something bigger, but a layer cut through it prints as a dot: those go too."""
    from stonemaker.engines.jade import _short
    m = np.zeros((40, 5, 6), bool)
    m[2:30, 2, :3] = True                                  # a long patch,
    m[10:13, 2, 3] = True                                  # its 3 voxel tip, one level up,
    m[33:35, 2, 1] = True                                  # and a dot on its own
    at = np.stack(np.nonzero(np.ones_like(m)))
    out = _short(m.ravel(), at, 8).reshape(m.shape)
    assert out[10:13, 2, 3].all() and out[33:35, 2, 1].all() and out.sum() == 5
