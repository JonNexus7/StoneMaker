"""Match a look to the user's filaments.

Every preset was tuned with particular filaments (its recipe's filaments, measured or estimated from their TD). With
other filaments the same layer thicknesses look deeper or shallower: a clearer jade lets more white through. Matching
scales each translucent filament's layers so they hold back the same share of light as the preset's did. It changes
thickness only: hue stays the filament's own, which the preview shows.

Whites differ too: one 0.2 mm layer hides anything from half of what's under it to nearly all. Where a marble hides grey
clouds or soft veins under its white, that white cover is scaled the same way, so they show through as strongly as they
did in the preset. White that hides nothing keeps its thickness.
"""
import copy
import re

import numpy as np

from .preview import filament_optics

LUMA = np.array([0.2126, 0.7152, 0.0722])  # how much red, green and blue each count toward brightness to the eye
OPAQUE_K = 6.0                             # reach (1/mm) above this: opaque enough that thickness doesn't show
LIMITS = (0.5, 2.0)                        # beyond these the look changes too much, or layers outgrow thin parts


def reach(f, role):
    """One number for how fast a filament uses up light, weighted as the eye sees brightness (1/mm)."""
    return float(LUMA @ filament_optics(f, role)[1])


def measured(f):
    """True if the preview knows this filament from a coupon (its own measurement, or a built-in one)."""
    from .preview import measurement
    return bool(measurement(f))


def hides_under_white(engine, params):
    """True if this look has grey clouds or soft veins under a cover of the body's white."""
    if engine != "marble" or (params.get("body") or {}).get("fill") != "core":
        return False
    top = sum(t for _, t in params["body"].get("stack") or [])
    fe = [f["feather"] for f in params.get("features") or [] if f.get("feather")]
    c = params.get("clouds") or {}
    deepest = max([max(f.get("skin") or [0]) for f in fe] + [c.get("skin", 0), c.get("edge") or 0])
    return deepest > top + 1e-6


def factors(reference, actual, roles, white=False):
    """{role: (factor or None, note)} for the translucent roles whose filament differs from the preset's: the preset's
    reach over the user's, within LIMITS. Only measured filaments are matched (TD estimates are too rough to be worth
    reshaping a look for): an unmeasured one gets factor None and a note. white: match the opaque white too, for a look
    that hides_under_white; its factor is for that cover only."""
    out = {}
    for role in roles:
        cover = role == "core" and white
        if role in ("core", "dark") and not cover:
            continue                       # opaque white and black: their thickness isn't scaled
        ref, act = reference.get(role), actual.get(role)
        if not ref or not act:
            continue
        kr, ka = reach(ref, role), reach(act, role)
        if (kr >= OPAQUE_K or ka >= OPAQUE_K) and not cover:
            continue                       # opaque either way
        if abs(kr / ka - 1) <= 0.02:
            continue                       # the same filament, or near enough
        if not (measured(ref) and measured(act)):
            out[role] = (None, "not measured: calibrate it to match" if not measured(act) else
                         "the preset's filament isn't measured")
            continue
        want = kr / ka
        f = float(np.clip(want, *LIMITS))
        note = None
        if f != want:
            note = ("much clearer than the preset's filament: layers can only grow %g×" % LIMITS[1] if want > f else
                    "much denser than the preset's filament: layers can only shrink to %g×" % LIMITS[0])
        out[role] = (round(f, 3), note)
    return out


def scale(fs):
    """{role: factor} for apply(), from factors()."""
    return {role: f for role, (f, note) in fs.items() if f is not None}


def _stack(layers, s, warp=None):
    """Layers [role, from, to] (mm below the surface) with each layer's thickness scaled by its role's factor.
    A layer keeps its place relative to what lies above it: directly under the previous layer if it was, else at its
    depth mapped through warp (the body's stretched layers), or shifted by however much the layers above it grew."""
    out, prev_old, prev_new = [], 0.0, 0.0
    for role, a, b in sorted(layers, key=lambda L: L[1]):
        if abs(a - prev_old) < 1e-9:
            a2 = prev_new
        elif warp is not None:
            a2 = warp(a)
        else:
            a2 = prev_new + (a - prev_old)
        b2 = a2 + (b - a) * s.get(role, 1.0)
        out.append([role, round(a2, 3), round(b2, 3)])
        prev_old, prev_new = b, b2
    return out


def _body_warp(stack, s, below=1.0):
    """Depth below the surface before -> after the body's layers are scaled. Deeper than the stack it's shifted, with
    the distance below the stack scaled by `below` (the white cover over clouds and soft veins)."""
    xs, ys = [0.0], [0.0]
    for role, t in stack:
        xs.append(xs[-1] + t)
        ys.append(ys[-1] + t * s.get(role, 1.0))
    return lambda d: float(np.interp(d, xs, ys)) if d <= xs[-1] else ys[-1] + (d - xs[-1]) * below


def apply(engine, params, s):
    """A copy of a recipe's params with translucent layers scaled: s = {role: factor}."""
    p = copy.deepcopy(params)
    if not s:
        return p
    if engine == "jade":
        from .engines.jade import PARAMS

        def fit(key, v):                  # stay inside the setting's range, as if typed in the app
            lo, hi = PARAMS[key][1], PARAMS[key][2]
            return round(min(max(v, lo), hi), 3)
        k = s.get("skin", 1.0)
        if "depth_mm" in p:
            p["depth_mm"] = [round(d * k, 3) for d in p["depth_mm"]]
        for key in ("vskin", "vskin_max", "vedge"):
            if p.get(key) is not None:
                p[key] = fit(key, p[key] * k)
        if p.get("nat_skin") is not None:
            p["nat_skin"] = fit("nat_skin", p["nat_skin"] * s.get("clear", 1.0))
        for key in ("vmin", "vmax"):
            if p.get(key) is not None:
                p[key] = fit(key, p[key] * s.get("accent", 1.0))
    elif engine == "marble":
        body = p.get("body") or {}
        stack = body.get("stack") or []
        s = dict(s)
        white = s.pop("core", 1.0)            # only ever the cover over what's hidden, never white streaks or the body
        warp = _body_warp(stack, s)
        under = _body_warp(stack, s, white if hides_under_white(engine, p) else 1.0)
        body["stack"] = [[role, round(t * s.get(role, 1.0), 3)] for role, t in stack]
        for feat in p.get("features") or []:
            for zone in feat.get("zones") or []:
                zone["layers"] = _stack(zone.get("layers") or [], s, warp)
            fe = feat.get("feather")
            if fe:
                if "skin" in fe:
                    fe["skin"] = [round(under(x), 3) for x in fe["skin"]]
                if "thick" in fe:
                    fe["thick"] = [round(x * s.get(fe.get("role", "accent"), 1.0), 3) for x in fe["thick"]]
        c = p.get("clouds")
        if c:
            if "skin" in c:
                c["skin"] = round(under(c["skin"]), 3)
            if c.get("edge"):
                c["edge"] = round(under(c["edge"]), 3)
            c["thick"] = round(c["thick"] * s.get(c.get("role", "accent"), 1.0), 3)
    elif engine == "granite":
        for mineral, layers in (p.get("layers") or {}).items():
            p["layers"][mineral] = _stack(layers, s)
        if p.get("wall"):
            p["wall"] = round(min(max(p["wall"] * s.get("clear", 1.0), 0.0), 1.2), 3)
    elif engine == "weathered":
        p["skin"] = round(p["skin"] * s.get("accent", 1.0), 3)              # every depth of grey goes with it
    return p


CLEAR_NAMES = re.compile(r"clear|crystal|transparent|translucent", re.I)       # not "natural": much of it is cloudy cream


def see_through(f):
    """True if light gets well into this filament, going by its TD, or by its name if the TD isn't known."""
    if f.get("td"):
        return f["td"] > 6
    return bool(CLEAR_NAMES.search(f.get("name") or ""))


def lacks_clear(want, filament, shared):
    """True if the filament found for a look's clear layers can't do that job: it's opaque, it's another part's
    filament (shared), or it's a colour picked only because nothing better was loaded. A see-through colour put in the
    clear filament's own slot is taken as meant."""
    if shared or not see_through(filament):
        return True
    from .recipe import delta_e
    own = want.get("slot") == filament.get("slot")
    return not own and delta_e(want.get("color") or "#E8E6D0", filament.get("color") or "#808080") > 25


def without_clear(recipe):
    """A copy of the recipe for a printer with no clear filament loaded. Marble and granite lose their clear outer layer
    and everything under it moves up, so the stone's own colours are at the surface. What's left of clear (glassy grains,
    jade's white patches) prints in the white."""
    r = copy.deepcopy(recipe)
    if r.engine != "jade":
        p = r.params = apply(r.engine, r.params, {"clear": 0.0})
        kept = lambda layers: [L for L in layers if L[2] > L[1]]                      # noqa: E731
        if r.engine == "marble":
            p["body"]["stack"] = [L for L in p["body"]["stack"] if L[1] > 0]
            for feat in p.get("features") or []:
                for zone in feat.get("zones") or []:
                    zone["layers"] = kept(zone["layers"])
        elif r.engine == "granite":
            p["wall"] = 0.0
            p["layers"] = {mineral: kept(layers) for mineral, layers in p["layers"].items()}
    r.filaments["clear"] = copy.deepcopy(r.filaments["core"])
    return r


def describe(fs, words):
    """Plain words for the panel, e.g. 'jade skin 1.4× thicker; accent: not measured, calibrate it to match'."""
    parts = []
    for role, (f, note) in fs.items():
        w = words.get(role, role)
        if role == "core" and f is not None:
            w += " over the soft veins"
        if f is None:
            parts.append("%s: %s" % (w, note))
        else:
            parts.append("%s %.2g× %s%s" % (w, f, "thicker" if f > 1 else "thinner", " (%s)" % note if note else ""))
    return "; ".join(parts)
