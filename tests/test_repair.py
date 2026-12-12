import manifold3d as mf
import numpy as np
import pytest
import trimesh

from stonemaker.voxel import ModelError, load_model


def dome_mesh():
    m = (mf.Manifold.sphere(1.0, 48).scale([8, 8, 8]) ^ mf.Manifold.cube([40, 40, 20]).translate([-20, -20, 0])).to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)


def vol():
    return 2 / 3 * np.pi * 8 ** 3


def test_small_hole_is_filled(tmp_path):
    tm = dome_mesh()
    tm.update_faces(np.arange(1, len(tm.faces)))          # one missing triangle
    p = tmp_path / "hole.stl"
    tm.export(p)
    assert abs(load_model(str(p)).volume() - vol()) / vol() < 0.05


def test_flipped_triangles_are_fixed(tmp_path):
    tm = dome_mesh()
    f = np.asarray(tm.faces).copy()
    f[::7] = f[::7, ::-1]
    p = tmp_path / "flipped.obj"
    trimesh.Trimesh(tm.vertices, f, process=False).export(p)
    assert abs(load_model(str(p)).volume() - vol()) / vol() < 0.05


def test_overlapping_bodies_are_merged(tmp_path):
    a = trimesh.creation.box((10, 10, 10))
    b = trimesh.creation.box((10, 10, 10))
    b.apply_translation((5, 0, 0))
    p = tmp_path / "two.stl"
    trimesh.util.concatenate([a, b]).export(p)
    assert abs(load_model(str(p)).volume() - 1500) < 1


def test_hopeless_mesh_raises(tmp_path):
    p = tmp_path / "flat.stl"
    trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [1, 3, 2]]).export(p)
    with pytest.raises(ModelError):
        load_model(str(p))


def test_reads_a_multi_part_3mf(tmp_path):
    from stonemaker.pipeline import make
    from stonemaker.presets import load_preset
    p = tmp_path / "dome.stl"
    dome_mesh().export(p)
    out = tmp_path / "parts.3mf"
    make(str(p), load_preset("marble/nero-marquina"), str(out), voxel=0.2, log=lambda *a: None)
    assert abs(load_model(str(out)).volume() - vol()) / vol() < 0.05     # StoneMaker's own parts merge back into one solid
