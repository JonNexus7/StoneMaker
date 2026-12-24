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


def _level_area_at_cuts(objects, near=0.02, layer=0.2):
    """The biggest level sheet (mm2 within 0.01 mm of height) that is within `near` of a slicer's cuts (first layer
    0.2 or 0.25), above the bed. Specks spread over many heights don't matter: each is under a line's width."""
    objects = list(objects)
    bed, at = min(V[:, 2].min() for V, F in objects), np.zeros(10000)
    for V, F in objects:
        T = V[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        a = np.linalg.norm(n, axis=1)
        z = T[:, :, 2].mean(1) - bed
        d = np.min([np.abs((z - f) % layer - layer / 2) for f in (0.2, 0.25)], axis=0)
        m = (np.abs(n[:, 2]) > 0.995 * np.maximum(a, 1e-12)) & (d < near) & (z > 0.15)
        at += np.bincount(np.rint(z[m] / 0.01).astype(int), a[m] / 2, minlength=len(at))
    return at.max()


@pytest.mark.parametrize("height", [4.0, 4.05, 4.1, 4.15])
@pytest.mark.parametrize("name", ["marble/nero-marquina", "marble/bardiglio"])
def test_flat_tops_slice_cleanly(tmp_path, monkeypatch, name, height):
    """A flat colour boundary on a slicer's cut prints as jagged shards of both colours: a real Bardiglio tile did."""
    import stonemaker.pipeline as PL
    trimesh.creation.box((16, 16, height)).export(tmp_path / "slab.stl")
    got = {}
    for fixed in (True, False):
        if not fixed:
            monkeypatch.setattr(PL, "avoid_cuts", lambda parts, **k: 0)
        out = tmp_path / "out.3mf"
        make(str(tmp_path / "slab.stl"), load_preset(name), str(out), log=lambda *a: None)
        obs = list(_objects(zipfile.ZipFile(out).read("3D/Objects/object_1.model").decode()))
        got[fixed] = _level_area_at_cuts(obs), sum(trimesh.Trimesh(V, F, process=False).volume for V, F in obs), \
            [trimesh.Trimesh(V, F, process=False).is_volume for V, F in obs]
    print(name, height, got)
    assert got[True][2] == got[False][2]                  # the parts are as sound as they were
    assert got[True][0] < 5 and abs(got[True][1] / got[False][1] - 1) < 0.02


@pytest.mark.parametrize("layer", [0.16, 0.12, 0.1, 0.08])
def test_thinner_layers_slice_cleanly_and_are_set_in_the_file(tmp_path, layer):
    """The two first layers' cuts are only 0.03 to 0.11 mm apart here, so there's less room, but never a cut on a sheet."""
    trimesh.creation.box((16, 16, 4.05)).export(tmp_path / "slab.stl")
    out = tmp_path / "out.3mf"
    make(str(tmp_path / "slab.stl"), load_preset("marble/bardiglio"), str(out), log=lambda *a: None, layer=layer)
    z = zipfile.ZipFile(out)
    obj = z.read("Metadata/model_settings.config").decode().split("<part ")[0]
    assert '<metadata key="layer_height" value="%g"/>' % layer in obj
    assert _level_area_at_cuts(_objects(z.read("3D/Objects/object_1.model").decode()), 0.012, layer) < 5


def test_cut_shift_is_small_and_clears_every_cut():
    from stonemaker import threemf as T
    for layer in T.LAYER_HEIGHTS:
        cuts, clear = T._cuts(layer)
        assert clear >= 0.025 - 1e-6
        for z in np.arange(1, 3, 0.005):
            d = T._cut_shift(z, layer)
            assert abs(d) <= 0.066
            assert min(abs((z + d - c + layer / 2) % layer - layer / 2) for c in cuts) >= clear - 1e-6


def test_other_layer_heights_are_refused(tmp_path):
    with pytest.raises(ValueError, match="layer height"):
        make("x.stl", load_preset("jade/icy"), str(tmp_path / "o.3mf"), layer=0.3)


def test_coupon_is_always_printed_at_the_height_its_steps_need(tmp_path):
    from stonemaker import coupon as C
    C.write_coupon(tmp_path / "c.3mf", "stone", {i: (i, "x") for i in (1, 2, 3, 4)})
    cfg = zipfile.ZipFile(tmp_path / "c.3mf").read("Metadata/model_settings.config").decode()
    assert '<metadata key="layer_height" value="0.2"/>' in cfg.split("<part ")[0]
