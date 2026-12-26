"""The finer preview: more points on the same shape, and closer to what gets printed."""
import manifold3d as mf
import numpy as np
import trimesh

from stonemaker.presets import load_preset
from stonemaker.preview import display_mesh, fine_preview, make_preview, refine_mesh


def _box(tmp_path, size):
    m = mf.Manifold.cube(size).to_mesh()
    p = tmp_path / "box.stl"
    trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)).export(p)
    return str(p)


def test_refining_keeps_the_shape():
    for tm in (trimesh.creation.box((10, 3, 1)), trimesh.creation.cone(4, 9), trimesh.creation.icosphere(2, 5)):
        V, F, N = refine_mesh(tm.vertices, tm.faces, tm.vertex_normals, 0.7)
        out = trimesh.Trimesh(V, F, process=False)
        assert out.is_watertight and out.is_winding_consistent
        assert np.isclose(out.area, tm.area) and np.isclose(out.volume, tm.volume)
        assert out.edges_unique_length.max() <= 0.7 + 1e-9
        assert np.allclose(np.linalg.norm(N, axis=1), 1) and (V[:len(tm.vertices)] == tm.vertices).all()


def test_fine_preview_shows_more_points(tmp_path, monkeypatch):
    import stonemaker.preview as pv
    monkeypatch.setattr(pv, "FINE_FACES", 60_000)
    monkeypatch.setattr(pv, "FINE_VOXELS", 3e5)
    path = _box(tmp_path, [20, 20, 12])
    for look in ("jade/moss-in-snow", "marble/nero-marquina", "granite/fine"):
        rec, tm = load_preset(look), display_mesh(path)
        quick, fine = make_preview(path, rec, voxel=0.4, display=tm), fine_preview(path, rec, display=tm)
        assert len(fine.faces) > 20_000 > len(quick.faces)
        assert fine.colors.shape == fine.normals.shape == (len(fine.vertices), 3)
        assert len(np.unique(fine.colors, axis=0)) > 3, look       # it has a pattern
