import copy

import pytest

from stonemaker import match as M
from stonemaker.presets import load_preset


def jade(name="Polymaker Translucent Jade PLA", **kw):
    return dict({"name": name, "color": "#AAF2D6", "td": 20.0}, **kw)


def test_same_filaments_change_nothing():
    for preset in ("jade/icy", "marble/bardiglio", "marble/calacatta", "granite/fine"):
        r = load_preset(preset)
        s = M.factors(r.filaments, copy.deepcopy(r.filaments), r.roles)
        assert s == {}
        assert M.apply(r.engine, r.params, s) == r.params


def test_clearer_jade_gets_a_thicker_skin_and_only_translucent_roles_scale():
    r = load_preset("jade/icy")
    mine = copy.deepcopy(r.filaments)
    mine["skin"] = {"name": "Some clearer jade", "color": "#AAF2D6", "td": 40.0,
                    "optics": {"color": "#445750", "k": [1.5, 0.99, 1.36]}}     # half the measured jade's reach
    mine["core"] = {"name": "Another white", "color": "#F4F4F4", "td": 2.0}
    s = M.factors(r.filaments, mine, r.roles)
    assert set(s) == {"skin"} and s["skin"][0] == pytest.approx(2.0, abs=0.01)
    p = M.apply("jade", r.params, M.scale(s))
    assert p["depth_mm"] == [pytest.approx(d * 2.0, abs=0.01) for d in r.params["depth_mm"]]
    assert p["vskin"] == pytest.approx(r.params["vskin"] * 2.0, abs=0.01)
    assert p["nat_skin"] == r.params["nat_skin"] and p["vmin"] == r.params["vmin"]


def test_factors_stay_within_limits_and_say_so():
    r = load_preset("jade/icy")
    mine = copy.deepcopy(r.filaments)
    mine["skin"] = {"name": "Nearly clear", "color": "#DDF5EE", "optics": {"color": "#445750", "k": [0.2, 0.2, 0.2]}}
    f, note = M.factors(r.filaments, mine, r.roles)["skin"]
    assert f == M.LIMITS[1] and "clearer" in note


def test_marble_veins_move_down_with_the_layers_above_them():
    r = load_preset("marble/bardiglio")                 # body: clear 0.3, accent 0.6; white streaks 0.3 to 0.9
    p = M.apply("marble", r.params, {"clear": 1.5, "accent": 0.5})
    assert p["body"]["stack"] == [["clear", 0.45], ["accent", 0.3]]
    white = p["features"][2]["zones"][0]["layers"]
    assert white == [["core", 0.45, 1.05]]               # under the thicker clear, same 0.6 mm of white
    grey = p["features"][1]["zones"][0]["layers"]        # darker streaks: grey 0.3-2.2, half as thick
    assert grey == [["accent", 0.45, 1.4]]


def test_marble_feather_skin_follows_the_body_and_thickness_the_accent():
    r = load_preset("marble/calacatta")                 # body clear 0.4; feather skin 0.4-0.6, thick 0.3-1.3
    p = M.apply("marble", r.params, {"clear": 2.0, "accent": 0.5})
    fe = p["features"][0]["feather"]
    assert fe["skin"] == [0.8, 1.0]                       # 0.4 inside the body's clear doubles; beyond it shifts
    assert fe["thick"] == [0.15, 0.65]


def test_granite_stacks_stay_contiguous():
    r = load_preset("granite/fine")                     # quartz: accent 0-0.5, clear 0.5-1.1
    p = M.apply("granite", r.params, {"accent": 2.0, "clear": 0.5})
    assert p["layers"]["quartz"] == [["accent", 0.0, 1.0], ["clear", 1.0, 1.3]]
    assert p["layers"]["biotite"] == [["clear", 0.0, 0.2], ["flake", 0.2, 1.2]]


def test_matched_params_still_make_a_valid_recipe():
    from stonemaker.recipe import Recipe
    for preset in ("jade/icy", "marble/bardiglio", "marble/calacatta", "granite/fine", "marble/nero-marquina"):
        r = load_preset(preset)
        s = {role: 1.7 for role in r.roles}
        d = r.to_dict()
        d["params"] = M.apply(r.engine, r.params, s)
        Recipe.from_dict(d)                              # raises if anything is out of range


def test_unmeasured_filaments_are_left_alone_with_a_note():
    r = load_preset("jade/icy")
    mine = copy.deepcopy(r.filaments)
    mine["skin"] = {"name": "Brand X Jade", "color": "#99DDBB", "td": 35.0}      # TD only
    fs = M.factors(r.filaments, mine, r.roles)
    assert fs["skin"][0] is None and "calibrate" in fs["skin"][1]
    assert M.scale(fs) == {} and "calibrate" in M.describe(fs, {"skin": "jade skin"})


def _white(k, **kw):
    return dict({"name": "My white", "color": "#FFFFFF", "td": 5.0, "optics": {"color": "#FFFFFF", "k": [k] * 3}}, **kw)


@pytest.mark.parametrize("name", ["statuary", "carrara", "calacatta"])
def test_white_cover_follows_how_well_the_white_covers(name):
    """What's hidden under the white shows through as strongly with a denser or a thinner white."""
    import numpy as np
    r = load_preset("marble/" + name)
    assert M.hides_under_white("marble", r.params)
    kr = M.reach(r.filaments["core"], "core")
    top = sum(t for _, t in r.params["body"]["stack"])
    for k in (kr * 1.6, kr * 0.7, 9.0):                 # 9: a white far denser than most
        s = M.factors(r.filaments, dict(r.filaments, core=_white(k)), r.roles, white=True)
        assert set(s) == {"core"} and M.LIMITS[0] <= s["core"][0] <= M.LIMITS[1]
        p = M.apply("marble", r.params, M.scale(s))
        assert p["body"] == r.params["body"]
        pairs = [(a, b) for f, g in zip(r.params["features"], p["features"]) if f.get("feather")
                 for a, b in zip(f["feather"]["skin"], g["feather"]["skin"])]
        if r.params.get("clouds"):
            pairs += [(r.params["clouds"][x], p["clouds"][x]) for x in ("skin", "edge")]
        for a, b in pairs:
            assert b - top == pytest.approx((a - top) * s["core"][0], abs=0.002)
            if s["core"][0] not in M.LIMITS:
                assert np.exp(-k * (b - top)) == pytest.approx(np.exp(-kr * (a - top)), abs=0.01)


def test_white_that_hides_nothing_keeps_its_thickness():
    for name in ("nero-marquina", "bardiglio"):
        r = load_preset("marble/" + name)
        assert not M.hides_under_white("marble", r.params)
        assert M.apply("marble", r.params, {"core": 0.5}) == r.params
    assert not M.hides_under_white("jade", load_preset("jade/icy").params)


def test_unmeasured_white_leaves_the_look_alone_and_says_so():
    r = load_preset("marble/statuary")
    fs = M.factors(r.filaments, dict(r.filaments, core={"name": "Brand X White", "color": "#FFFFFF", "td": 4.0}),
                   r.roles, white=True)
    assert fs["core"][0] is None and M.apply("marble", r.params, M.scale(fs)) == r.params
    assert "white: not measured" in M.describe(fs, {"core": "white"})


def test_built_in_white_is_only_for_the_plain_kind():
    from stonemaker.preview import measured_optics
    assert measured_optics("SUNLU PLA White")["k"] == [3.08, 3.51, 4.2]
    for other in ("SUNLU PLA Matte White", "SUNLU White PLA+", "SUNLU Silk White", "Inland White"):
        assert measured_optics(other) is None
