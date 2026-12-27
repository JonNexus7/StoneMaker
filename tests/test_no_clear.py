"""Printers with no clear filament loaded: the look is made without it, never with a stand-in like black."""
import manifold3d as mf
import numpy as np
import pytest

from stonemaker import engines
from stonemaker.match import lacks_clear, without_clear
from stonemaker.preview import filament_optics
from stonemaker.presets import list_presets, load_preset
from stonemaker.recipe import validate
from stonemaker.voxel import voxelize

NATURAL = {"slot": 2, "name": "Polymaker Translucent Natural PLA", "color": "#E8E6D0", "td": 21.0}


def test_what_can_stand_in_for_natural():
    ok = lambda shared=False, **f: not lacks_clear(NATURAL, f, shared)                               # noqa: E731
    assert ok(slot=2, name="Clear PLA", color="#EEEEEE", td=None)
    assert ok(slot=4, name="Other brand", color="#F0EEDD", td=15.0)
    assert ok(slot=2, name="Translucent Pink", color="#E06080", td=10.0)               # put there on purpose
    assert not ok(slot=2, name="Natural PLA", color="#E9DFD3", td=None)                # often a cloudy cream: needs a TD
    assert ok(slot=2, name="Natural PLA", color="#E9DFD3", td=18.0)
    assert not ok(slot=1, name="Black PLA", color="#1A1A1A", td=None)
    assert not ok(slot=3, name="White PLA", color="#FFFFFF", td=3.7)
    assert not ok(slot=4, name="Translucent Grey", color="#9199A4", td=11.5)           # only the best of a bad lot
    assert not ok(shared=True, slot=1, name="Translucent Jade", color="#7CC4A4", td=20.0)


@pytest.mark.parametrize("name", sorted(list_presets()))
def test_every_look_without_clear(name):
    rec = load_preset(name)
    before = str(rec.params)
    r = without_clear(rec)
    validate(r)
    assert str(rec.params) == before and rec.filaments["clear"]["slot"] == 2            # the recipe itself is untouched
    assert 2 not in {r.filaments[role]["slot"] for role in r.used_roles()}
    if r.engine != "jade":
        assert "clear" not in r.used_roles()


@pytest.mark.parametrize("name", ["marble/nero-marquina", "marble/calacatta", "marble/sculptors-white", "granite/fine",
                                  "jade/icy"])
def test_the_parts_fill_the_model(name):
    r = without_clear(load_preset(name))
    eng, p, quiet = engines.get(r.engine), r.params, lambda *a: None
    m = mf.Manifold.cylinder(9, 9, 6, 64)
    g = voxelize(m, 0.2, bed_is_surface=p.get("bed_skin", True), nearest=eng.NEEDS_NEAREST, log=quiet)
    parts = eng.build_parts(m, g, eng.generate(m, g, p, log=quiet), p, log=quiet)
    if r.engine != "jade":
        assert 2 not in parts or parts[2].volume() < 1e-6
    assert abs(sum(x.volume() for x in parts.values()) - m.volume()) < 0.01 * m.volume()


def test_black_without_a_td_is_not_previewed_as_clear():
    assert filament_optics({"name": "Black PLA", "color": "#1A1A1A", "td": None}, "clear")[1].min() > 5
    assert filament_optics({"name": "White PLA", "color": "#FFFFFF", "td": None}, "clear")[1].min() > 1
    assert filament_optics({"name": "Clear PLA", "color": "#E8E6D0", "td": None}, "clear")[1].max() < 1
