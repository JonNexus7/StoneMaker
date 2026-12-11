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
