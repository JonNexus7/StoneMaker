"""StoneMaker's own prints are recognised, so they aren't opened by mistake as models."""
import re
import zipfile

import pytest
import trimesh

from stonemaker.threemf import made_here, write_3mf


@pytest.fixture
def ours(tmp_path):
    b = trimesh.creation.box((5, 5, 5))
    f = tmp_path / "Elephant - Nero Marquina.3mf"
    write_3mf(str(f), [{"name": "%s - %s (slot %d)" % (r, n, s), "slot": s, "V": b.vertices, "F": b.faces}
                       for r, n, s in (("Dark", "Black PLA", 1), ("Core", "White PLA", 3))], "Nero Marquina (StoneMaker)")
    return f


def _again(src, out, change):
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(out, "w") as b:
        for n in a.namelist():
            b.writestr(n, change(n, a.read(n).decode()))
    return out


def test_own_print_is_recognised(ours):
    assert made_here(ours)


def test_still_recognised_after_a_slicer_saved_it(ours, tmp_path):
    f = _again(ours, tmp_path / "saved.3mf", lambda n, s: s.replace(">StoneMaker<", ">BambuStudio-02.03.01.51<"))
    assert made_here(f)


def test_other_files_are_not(ours, tmp_path):
    def plain(n, s):
        return re.sub(r'value="[^"]*slot \d\)"', 'value="elephant.stl"', s.replace(">StoneMaker<", ">BambuStudio-02.03.01.51<"))
    assert not made_here(_again(ours, tmp_path / "plain.3mf", plain))
    trimesh.creation.box((5, 5, 5)).export(tmp_path / "box.3mf")
    trimesh.creation.box((5, 5, 5)).export(tmp_path / "box.stl")
    (tmp_path / "junk.3mf").write_text("not a 3MF")
    for name in ("box.3mf", "box.stl", "junk.3mf", "missing.3mf"):
        assert not made_here(tmp_path / name)
