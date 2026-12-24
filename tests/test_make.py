import re
import zipfile

import manifold3d as mf
import numpy as np
import pytest
import trimesh

from stonemaker.pipeline import make
from stonemaker.presets import load_preset


def _objects(xml):
    for ob in xml.split("<object ")[1:]:
        V = np.array(re.findall(r'x="([-\d.]+)" y="([-\d.]+)" z="([-\d.]+)"', ob), float)
        F = np.array(re.findall(r'v1="(\d+)" v2="(\d+)" v3="(\d+)"', ob), int)
        yield V, F


@pytest.fixture(scope="module")
def dome(tmp_path_factory):
    m = (mf.Manifold.sphere(1.0, 96).scale([8, 8, 8]) ^ mf.Manifold.cube([40, 40, 20]).translate([-20, -20, 0])).to_mesh()
    p = tmp_path_factory.mktemp("m") / "dome.stl"
    trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)).export(p)
    return p


@pytest.mark.parametrize("name", ["jade/emerald-vein", "marble/nero-marquina", "granite/fine"])
def test_make_fills_the_model(dome, tmp_path, name):
    out = tmp_path / "out.3mf"
    make(str(dome), load_preset(name), str(out), voxel=0.15, log=lambda *a: None)
    z = zipfile.ZipFile(out)
    assert z.namelist()[0] == "[Content_Types].xml"
    cfg = z.read("Metadata/model_settings.config").decode()
    assert 'key="extruder"' in cfg
    obj = cfg.split("<part ")[0]                       # the object's own settings, before its parts
    assert '<metadata key="wall_generator" value="arachne"/>' in obj   # thin skins need Arachne
    vol = sum(abs(trimesh.Trimesh(V, F, process=False).volume) for V, F in _objects(z.read("3D/Objects/object_1.model").decode()))
    target = 2 / 3 * np.pi * 8 ** 3
    assert abs(vol - target) / target < 0.02           # the parts fill the model, no gaps or overlaps


def _level_area_at_cuts(objects, near=0.02):
    """mm2 of level surface within `near` of a slicer's cuts (0.2 mm layers, first layer 0.2 or 0.25), above the bed."""
    objects = list(objects)
    bed, total = min(V[:, 2].min() for V, F in objects), 0.0
    for V, F in objects:
        T = V[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        a = np.linalg.norm(n, axis=1)
        z = T[:, :, 2].mean(1) - bed
        d = np.min([np.abs((z - c + 0.1) % 0.2 - 0.1) for c in (0.1, 0.15)], axis=0)
        total += a[(np.abs(n[:, 2]) > 0.995 * np.maximum(a, 1e-12)) & (d < near) & (z > 0.15)].sum() / 2
    return total


@pytest.mark.parametrize("height", [4.0, 4.05, 4.1, 4.15])
@pytest.mark.parametrize("name", ["marble/nero-marquina", "marble/bardiglio"])
def test_flat_tops_slice_cleanly(tmp_path, monkeypatch, name, height):
    """A flat colour boundary on a slicer's cut prints as jagged shards of both colours: a real Bardiglio tile did."""
    import stonemaker.pipeline as PL
    trimesh.creation.box((16, 16, height)).export(tmp_path / "slab.stl")
    got = {}
    for fixed in (True, False):
        if not fixed:
            monkeypatch.setattr(PL, "avoid_cuts", lambda parts: 0)
        out = tmp_path / "out.3mf"
        make(str(tmp_path / "slab.stl"), load_preset(name), str(out), log=lambda *a: None)
        obs = list(_objects(zipfile.ZipFile(out).read("3D/Objects/object_1.model").decode()))
        got[fixed] = _level_area_at_cuts(obs), sum(trimesh.Trimesh(V, F, process=False).volume for V, F in obs), \
            [trimesh.Trimesh(V, F, process=False).is_volume for V, F in obs]
    print(name, height, got)
    assert got[True][2] == got[False][2]                  # the parts are as sound as they were
    assert got[True][0] < 5 and abs(got[True][1] / got[False][1] - 1) < 0.02
