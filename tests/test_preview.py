import manifold3d as mf
import numpy as np
import trimesh

from stonemaker.presets import load_preset
from stonemaker.preview import make_preview


def test_preview_colours_follow_the_recipe(tmp_path):
    m = (mf.Manifold.sphere(1.0, 64).scale([8, 8, 8]) ^ mf.Manifold.cube([40, 40, 20]).translate([-20, -20, 0])).to_mesh()
    p = tmp_path / "dome.stl"
    trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)).export(p)
    nero = make_preview(str(p), load_preset("marble/nero-marquina"), voxel=0.25)
    assert nero.colors.shape == (len(nero.vertices), 3) and nero.colors.dtype == np.uint8
    snow = make_preview(str(p), load_preset("jade/moss-in-snow"), voxel=0.25)
    # a black-bodied marble reads much darker than white snow jade
    assert nero.colors.mean() + 40 < snow.colors.mean()


def test_measured_optics_match_names_from_presets_and_library():
    from stonemaker.preview import measured_optics
    assert measured_optics("Polymaker Translucent Jade PLA")["color"] == "#445750"
    assert measured_optics("Polymaker Panchroma Translucent PLA Translucent Natural") is not None
    assert measured_optics("Polymaker Translucent Grey PLA")["color"] == "#6C6C6B"
    assert measured_optics("Polymaker Translucent Red PLA") is None
    assert measured_optics("Generic Translucent Green") is None and measured_optics(None) is None


def test_preview_layering_matches_the_coupon_model():
    """A slab of thickness d over white previews as colour (1 - e^-kd) + white e^-kd, per channel: the same model the
    coupon is fitted with, so measured values carry straight over."""
    from stonemaker.preview import _composite, _lin_to_srgb
    col = np.array([[0, 0, 0], [0.05, 0.12, 0.08], [1, 1, 1]], float)
    kk = np.array([[0, 0, 0], [3.0, 2.0, 2.7], [50, 50, 50]], float)
    depths = np.arange(0.005, 3.0, 0.01)
    for d in (0.2, 0.8, 2.0):
        got = _composite(lambda z: np.array([1 if z < d else 2], np.int8), depths, 1, col, kk)[0]
        t = np.exp(-kk[1] * d)
        want = (_lin_to_srgb(col[1] * (1 - t) + t) * 255).astype(int)
        assert np.abs(got.astype(int) - want).max() <= 2


def test_app_code_never_imports_all_of_vtk():
    """'import vtk' loads every VTK module, and the Windows build leaves unused ones out: in the app it fails (the
    first keep-clear build stuck at 'Loading model…'). Import the classes needed from vtkmodules.* instead."""
    import re
    from pathlib import Path
    root = Path(__file__).parent.parent / "stonemaker"
    bad = [str(f.relative_to(root)) for f in root.rglob("*.py")
           if re.search(r"^\s*(import vtk\b|from vtk import)", f.read_text("utf-8"), re.M)]
    assert not bad, bad
