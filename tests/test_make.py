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
