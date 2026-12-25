"""A colour picked by hand must show, even on a filament that has been measured."""
import numpy as np

from stonemaker import render
from stonemaker.match import measured
from stonemaker.preview import filament_optics
from stonemaker.presets import load_preset


def test_a_hand_picked_colour_beats_the_measurement():
    jade = {"slot": 1, "name": "Polymaker Translucent Jade PLA", "color": "#7FB08C", "td": 8.0}
    pink = dict(jade, color="#FF8FA3", own_color=True, optics={"color": "#445750", "k": [3.0, 2.0, 2.7]})
    a, b = filament_optics(jade, "skin")[0], filament_optics(pink, "skin")[0]
    assert a[1] > a[0] and b[0] > b[1] * 1.5              # green, then pink
    assert measured(jade) and not measured(pink)


def test_render_and_recipe_follow_it():
    r = load_preset("jade/glass")
    before = render.optics(r)
    for f in r.filaments.values():
        f.update(color="#AA0000", own_color=True)
    r = type(r).from_dict(r.to_dict())                    # survives saving and loading
    after = render.optics(r)
    assert not np.allclose(before, after)
    red, green = after[0], after[1]
    assert (red[:, 0] / red.sum(1) < green[:, 0] / green.sum(1)).all()        # red absorbs less red than green
