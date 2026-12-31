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


def test_a_gap_where_three_triangles_meet_is_closed(tmp_path):
    """A real model had one: a missing sliver beside an edge used three times, which ordinary hole filling skips."""
    tm = dome_mesh()
    V, F = np.asarray(tm.vertices), np.asarray(tm.faces)
    a, b, c = F[100]
    V = np.vstack([V, V[[a, b, c]].mean(0) - 0.1 * V[[a, b, c]].mean(0)])
    p = len(V) - 1
    F = np.vstack([F, [a, b, p], [b, c, p]])              # a fin inside: (a, b) used three times, two open sides
    F = F[np.arange(len(F)) != 500]                       # and an ordinary hole
    f = tmp_path / "fin.ply"
    trimesh.Trimesh(V, F, process=False).export(f)
    said = []
    m = load_model(str(f), log=said.append)
    assert abs(m.volume() - vol()) / vol() < 0.05
    assert any("closed" in s for s in said)


def test_big_openings_are_not_guessed(tmp_path):
    tm = dome_mesh()
    tm.update_faces(tm.triangles_center[:, 2] < 5)        # the top cut off
    f = tmp_path / "open.stl"
    tm.export(f)
    with pytest.raises(ModelError):
        load_model(str(f))


def test_scattered_missing_triangles_are_closed(tmp_path):
    tm = dome_mesh()
    keep = np.random.default_rng(0).random(len(tm.faces)) > 0.01
    tm.update_faces(keep)
    f = tmp_path / "moth.stl"
    tm.export(f)
    assert abs(load_model(str(f)).volume() - vol()) / vol() < 0.05


def test_a_file_that_cannot_be_reached_says_so(tmp_path):
    with pytest.raises(ModelError, match="can't be reached"):
        load_model(str(tmp_path / "unplugged" / "model.stl"))
