import json

import pytest

from stonemaker.presets import list_presets, load_preset
from stonemaker.recipe import CODE_PREFIX, Recipe, RecipeError, match_filaments


def test_every_preset_loads():
    names = list_presets()
    assert {"jade/icy", "marble/nero-marquina", "granite/fine"} <= set(names)
    for n in names:
        load_preset(n)


def test_file_round_trip(tmp_path):
    r = load_preset("jade/moss-in-snow")
    r.params["nat_share"] = 0.42
    f = tmp_path / "mine.stone.json"
    r.save(f)
    r2 = Recipe.load(f)
    assert r2.params == r.params and r2.filaments == r.filaments and r2.name == r.name


@pytest.mark.parametrize("name", ["jade/glass", "marble/calacatta", "granite/fine"])
def test_share_code_round_trip(name):
    r = load_preset(name)
    r.params["seed"] = 42
    r.filaments[r.roles[0]]["name"] = "My spool"
    code = r.share_code()
    assert code.startswith(CODE_PREFIX) and "\n" not in code
    r2 = Recipe.from_share_code(code[:20] + "\n" + code[20:])     # line breaks from a forum post are fine
    assert r2.params == r.params and r2.filaments == r.filaments and r2.engine == r.engine


def test_share_code_is_short_for_simple_changes():
    r = Recipe("jade", {"nat_share": 0.4})
    assert len(r.share_code()) < 400


def test_damaged_codes_are_rejected():
    code = load_preset("jade/icy").share_code()
    for bad in ("hello", CODE_PREFIX + "!!!", code[:-10]):
        with pytest.raises(RecipeError):
            Recipe.from_share_code(bad)


def test_zip_bomb_is_rejected():
    import base64
    import zlib
    raw = json.dumps({"e": "jade", "n": "x" * 200000}).encode()
    code = CODE_PREFIX + base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode().rstrip("=")
    with pytest.raises(RecipeError):
        Recipe.from_share_code(code)


@pytest.mark.parametrize("params", [
    {"no_such_setting": 1}, {"nat_share": "lots"}, {"vmode": "swirl"}, {"depth_u": [0, 1], "depth_mm": [0.4]},
])
def test_bad_settings_are_rejected(params):
    with pytest.raises(RecipeError):
        Recipe("jade", params)


def test_bad_filaments_are_rejected():
    with pytest.raises(RecipeError):
        Recipe("jade", filaments={"skin": {"color": "green"}})
    with pytest.raises(RecipeError):
        Recipe("jade", filaments={"flake": {"slot": 1}})
    with pytest.raises(RecipeError):
        Recipe("marble", {"body": {"stack": [["purple", 0.3]], "fill": "core"}})


def test_filament_matching_warns_on_opacity():
    r = load_preset("marble/bardiglio")
    lib = [{"name": "Opaque grey", "color": "#9098A2", "td": 1.5},
           {"name": "Galaxy black", "color": "#151515", "td": 0.8},
           {"name": "Natural", "color": "#E0E5E3", "td": 25},
           {"name": "White", "color": "#FAFAFA", "td": 3.5}]
    m = match_filaments(r, lib)
    assert m["dark"]["pick"]["name"] == "Galaxy black"
    assert m["core"]["pick"]["name"] == "White"
    assert m["accent"]["warning"] and "opaque" in m["accent"]["warning"]


def test_assign_tools_follows_what_is_loaded():
    from stonemaker.recipe import assign_tools
    nero = load_preset("marble/nero-marquina").filaments
    jade_tools = [dict(f) for f in load_preset("jade/icy").filaments.values()]     # jade, natural, white, emerald
    stone_tools = [{"name": "Natural", "color": "#E8E6D0", "td": 21}, {"name": "Black", "color": "#151515", "td": 0.5},
                   {"name": "Grey", "color": "#9199A4", "td": 11.5}, {"name": "White", "color": "#FFFFFF", "td": 3.7}]
    a = assign_tools(nero, stone_tools)
    assert {r: t for r, (t, w) in a.items()} == {"dark": 2, "clear": 1, "accent": 3, "core": 4}
    assert not any(w for _, w in a.values())
    b = assign_tools(nero, jade_tools)               # stone look on a jade setup: black has no match
    assert b["dark"][1]


def test_used_roles():
    from stonemaker.presets import load_preset
    assert load_preset("marble/carrara").used_roles() == ["clear", "core", "accent"]
    nero = load_preset("marble/nero-marquina")
    assert "accent" not in nero.used_roles()            # the grey halo is off by default
    nero.params["halo"] = True
    assert "accent" in nero.used_roles()
    assert load_preset("granite/fine").used_roles() == ["flake", "clear", "core", "accent"]


def test_assign_tools_skips_empty_tools():
    from stonemaker.presets import load_preset
    from stonemaker.recipe import DEFAULT_FILAMENTS, assign_tools
    r = load_preset("marble/carrara")
    wanted = {k: r.filaments[k] for k in r.used_roles()}
    tools = [DEFAULT_FILAMENTS["marble"][k] for k in ("clear", "core", "accent")]   # tools 2, 3, 4 loaded; 1 empty
    got = assign_tools(wanted, tools, numbers=[2, 3, 4])
    assert {k: t for k, (t, _) in got.items()} == {"clear": 2, "core": 3, "accent": 4}


def test_measured_optics_are_kept_and_checked(tmp_path):
    r = load_preset("jade/icy")
    r.filaments["skin"]["optics"] = {"color": "#445750", "k": [3.0, 1.98, 2.72], "source": "coupon"}
    r.save(tmp_path / "r.stone.json")
    assert Recipe.load(tmp_path / "r.stone.json").filaments["skin"]["optics"]["k"] == [3.0, 1.98, 2.72]
    bad = r.to_dict()
    bad["filaments"]["skin"]["optics"] = {"color": "#445750", "k": [3.0, -1, 2.72]}
    with pytest.raises(RecipeError):
        Recipe.from_dict(bad)
