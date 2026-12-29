"""The renderer: filament optics from the preview's, the grid it works on, and (where OpenCL exists) a small picture."""
import numpy as np
import pytest

from stonemaker import render
from stonemaker.presets import list_presets, load_preset


def test_formula_matches_the_coupon():
    """Absorption and scattering fitted to the printed coupon with a full simulation, green channel."""
    o = render.optics(load_preset("marble/statuary"))[1]
    grey, white = o[3], o[2]
    assert grey[0] == pytest.approx(0.313, rel=0.15) and grey[1] == pytest.approx(1.373, rel=0.15)
    assert white[1] == pytest.approx(20.9, rel=0.05) and white[0] < 0.01


def test_every_look_has_usable_optics():
    for name in list_presets():
        o = render.optics(load_preset(name))
        assert o.shape == (3, 4, 2) and np.isfinite(o).all() and (o >= 0).all() and (o.sum(-1) > 0.01).all(), name


def test_spread_only_fills_air():
    m = np.zeros((9, 9, 9), np.uint8)
    m[3:6, 3:6, 3:6] = 2
    s = render.spread(m, 2)
    assert (s[m > 0] == 2).all() and s[1, 4, 4] == 2 and s[0, 4, 4] == 0


def test_distance_is_smooth_on_a_ball():
    import manifold3d as mf

    from stonemaker.voxel import voxelize
    h, r = 0.3, 6.0
    for bed in (True, False):
        g = voxelize(mf.Manifold.sphere(r, 128), h, bed_is_surface=bed, nearest=False, log=lambda *a: None)
        o = np.array([g.xs[0], g.ys[0], g.zs[0]]) - h / 2
        D = render.distance_field(mf.Manifold.sphere(r, 128), g, o, samples=200_000) / 4096
        q = np.sqrt(g.xs[:, None, None] ** 2 + g.ys[None, :, None] ** 2 + g.zs[None, None, :] ** 2)
        near = np.abs(q - r) < 0.45
        assert np.abs(D - (r - q))[near].max() < 0.06
        assert (-D <= q - r + 0.06)[q > r].all()            # never claims more free space than there is
        assert ((D > 0) == (q < r))[np.abs(q - r) > 0.06].all()


def test_another_look_keeps_the_shape(tmp_path):
    f = _ball(tmp_path)
    a = render.prepare(f, load_preset("marble/nero-marquina"), voxel=0.3)
    assert "surface" in render._TOOK
    b = render.prepare(f, load_preset("marble/statuary"), voxel=0.3)
    assert list(render._TOOK) == ["stone"]
    render._SHAPE.clear()
    fresh = render.prepare(f, load_preset("marble/bardiglio"), voxel=0.3)
    render.prepare(f, load_preset("marble/statuary"), voxel=0.3)
    again = render.prepare(f, load_preset("marble/bardiglio"), voxel=0.3)     # using a shape twice doesn't change it
    assert (fresh[0] == again[0]).all() and (a[0] != b[0]).any()


def _ball(tmp_path):
    import trimesh
    f = tmp_path / "ball.stl"
    trimesh.creation.icosphere(3, 6.0).export(f)
    return str(f)


def _device():
    try:
        return render.devices()[0]
    except render.NoGraphicsCard as e:
        pytest.skip(str(e))


VIEW = ((0, -60, 25), (0, 0, 0), (0, 0, 1), 20.0)


def test_picture(tmp_path):
    _device()
    shown = []
    im, note = render.render(_ball(tmp_path), load_preset("marble/nero-marquina"), VIEW, (48, 40), voxel=0.3, samples=4,
                             show=lambda *a: shown.append(a))
    assert im.shape == (40, 48, 5) and im[12, 24, 3] == 255 and im[1, 1, 3] == 0 and "samples" in note
    assert im[12, 24, :3].mean() < im[1, 1, :3].mean() - 40        # black stone on a pale backdrop


def test_stop_keeps_what_there_is(tmp_path):
    _device()
    stop = tmp_path / "stop"
    stop.touch()
    im, note = render.render(_ball(tmp_path), load_preset("marble/nero-marquina"), VIEW, (48, 40), voxel=0.3, stop=str(stop))
    assert im is None and note == ""


def test_grain_is_the_noise_that_is_left():
    rng = np.random.default_rng(1)
    first, second = (100 + rng.normal(0, 2, (160, 160, 1)) * np.ones(3) for _ in range(2))
    assert render.grain(first, (first + second) / 2) == pytest.approx(2 / np.sqrt(2), rel=0.15)


def test_grain_counts_for_less_on_dark_stone():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 2, (2, 160, 160, 1)) * np.ones(3)
    for level, share in ((60, 1 / 1.7), (220, 1.0)):
        a, b = level + noise
        assert render.grain(a, (a + b) / 2, seen=True) == pytest.approx(share * render.grain(a, (a + b) / 2), rel=0.02)


def test_stops_when_clean(tmp_path):
    _device()
    _, note = render.render(_ball(tmp_path), load_preset("marble/nero-marquina"), VIEW, (48, 40), voxel=0.3, samples=200,
                            clean=50.0)
    assert note.startswith("16 samples")


def test_lamp_goes_with_the_viewer():
    for light, (r, n, u) in ((k, v) for k, v in render.LIGHTS.items() if v):
        for a in (0.3, 2.0, 4.5):
            fwd = np.array([-np.cos(a), -np.sin(a), -0.3])
            right = np.cross(fwd, (0, 0, 1.0))
            right /= np.linalg.norm(right)
            d, strength, _ = render.lamp(fwd / np.linalg.norm(fwd), right, light)
            assert strength > 0 and d[2] > 0
            assert np.sign(round(d @ right, 6)) == np.sign(r) and np.sign(round(-d[:2] @ fwd[:2], 6)) == np.sign(n), light


def test_depths_are_right_on_average():
    """A gently sloping surface: the share of voxels shallower than a layer's depth must follow the slope, not steps."""
    import types
    h, n = 0.2, 100
    x, y, z = np.meshgrid(*[(np.arange(n) + 0.5) * h] * 3, indexing="ij")
    true = z - 0.031 * x - 0.017 * y - 2.0
    grid = types.SimpleNamespace(h=h, inside=true > 0, t=np.where(true > 0, np.ceil(true / h) * h, 0).astype(np.float32))
    render.smooth_depth(grid, (np.clip(true, -7.9, 7.9) * 4096).astype(np.int16), 0.0)
    deep = h * (grid.inside & (grid.t >= 0.8)).sum(2)                    # how much lies below the layer
    want = n * h - (2.8 + 0.031 * x + 0.017 * y)[:, :, 0]
    assert np.abs((deep - want).reshape(25, 4, 25, 4).mean((1, 3))).max() < 0.045          # 0.086 without the staggering


def test_shine_only_adds_light_to_the_stone():
    im = np.zeros((10, 10, 5), np.uint8)
    im[..., :3] = 90
    im[4:6, 4:6, 3:] = (255, 120)
    flat, plain, more = (render.finish(im, 1.0, s) for s in (0, 1, 3))
    assert (flat == 90).all() and (plain[0] == 90).all() and (more[0] == 90).all()
    assert 90 < plain[4, 4, 0] < more[4, 4, 0]


def test_contrast_leaves_the_background_alone():
    im = np.zeros((20, 20, 4), np.uint8)
    im[..., :3] = 200
    im[5:15, 5:15] = (240, 240, 240, 255)
    im[8:10, 8:10, :3] = 100
    out = render.contrast(im, 1.7)
    assert (out[0] == 200).all() and (out[6, 6] == 240).all() and (out[8, 8] < 70).all()
    assert (render.contrast(im, 1.0) == im[..., :3]).all()


def test_smoothing_leaves_no_rings():
    """A soft shadow with a little grain: cleaned, it must still change gradually, not in steps of a whole level."""
    pytest.importorskip("cv2")
    true = np.tile(np.linspace(180, 186, 600), (200, 1))[..., None] * np.ones(3)
    raw = np.clip(true + np.random.default_rng(2).normal(0, 2, (200, 600, 1)), 0, 255).astype(np.uint8)
    out = render.smooth(raw, 1.0).astype(float)
    assert out.std(0).mean() < raw.std(0).mean() * 0.7
    off = (out - (true - 0.5)).mean((0, 2))
    assert np.abs(np.convolve(off, np.ones(20) / 20, "valid")).max() < 0.3


def test_no_specks_on_the_floor(tmp_path):
    _device()
    im, _ = render.render(_ball(tmp_path), load_preset("marble/statuary"), VIEW, (64, 64), voxel=0.3, samples=8, clean=0,
                          light_from="Behind")
    assert (im[im[..., 3] == 0][:, 4] == 0).all()              # the floor has no mirrored light


def test_contrast_reaches_the_reflections():
    """Black stone is dark by itself; what shows on it is reflected light, which the contrast must deepen too."""
    im = np.zeros((20, 20, 5), np.uint8)
    im[..., 3] = 255
    im[..., :3] = 8
    im[..., 4] = 70
    im[:2, :, :3] = 200                                        # a pale vein
    soft, hard = render.finish(im, 1.0), render.finish(im, 1.8)
    assert hard[10, 10, 0] < 0.7 * soft[10, 10, 0] and hard[0, 0, 0] >= soft[0, 0, 0] - 3
