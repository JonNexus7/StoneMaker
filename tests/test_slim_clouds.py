"""Clouds fade out on slim parts, where the thin white over them prints with gaps."""
import manifold3d as mf
import numpy as np

from stonemaker import paint
from stonemaker.engines import marble as M
from stonemaker.presets import load_preset
from stonemaker.voxel import voxelize

QUIET = lambda *a: None                                              # noqa: E731


def _cloudy(**more):
    p = load_preset("marble/sculptors-white").params
    p["features"] = []
    p["clouds"].update(above=-9.0, **more)                           # cloud everywhere
    return p


def _grey(model, p):
    g = voxelize(model, 0.4, log=QUIET)
    m = M.generate(model, g, p, log=QUIET)
    return (m == M.CODE["accent"]).sum() / g.inside.sum()


def test_clouds_leave_a_thin_rod_but_not_a_broad_block():
    rod, block = mf.Manifold.cylinder(40, 4, 4, 64), mf.Manifold.cube([50, 50, 50])
    assert _grey(rod, _cloudy(slim=None)) > 0.1
    assert _grey(rod, _cloudy()) < 0.01
    assert _grey(block, _cloudy()) > 0.6 * _grey(block, _cloudy(slim=None))


def test_preview_agrees_with_the_print():
    rod, p = mf.Manifold.cylinder(40, 4, 4, 64), _cloudy()
    g = voxelize(rod, 0.4, log=QUIET)
    pattern, _ = M.sampler(rod, p, g)
    P = np.array([[4 - 1.2, 0, z] for z in (15.0, 20.0, 25.0)])
    assert not np.any(pattern(P)[-1][0])


def test_painting_rich_brings_a_cloud_back():
    rod, p = mf.Manifold.cylinder(40, 4, 4, 64), _cloudy()
    p[paint.KEY] = [[4, 0, 20, 5, 1, 0, 0, 1.0, paint.RICH]]
    g = voxelize(rod, 0.4, log=QUIET)
    m = M.generate(rod, g, p, log=QUIET)
    z = np.abs(g.zs - 20) < 2
    assert (m[:, :, z] == M.CODE["accent"]).sum() > 50
