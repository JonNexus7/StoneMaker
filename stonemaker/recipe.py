"""Recipes: a saved set of slider settings plus the filament for each role.

A recipe file (``*.stone.json``) and a built-in preset are the same thing. Recipes never contain
model geometry or bias painting, so sharing one never shares anyone's model.

Share codes are the same recipe, minified, compressed and base64url-encoded behind an ``SM1:``
prefix, short enough to paste into a forum post. Only settings that differ from the engine's
defaults are included.
"""
import base64
import copy
import json
import math
import zlib
from pathlib import Path

from . import engines

FORMAT = "stonemaker-recipe"
VERSION = 1
CODE_PREFIX = "SM1:"
MAX_CODE_BYTES = 64 * 1024          # decoded size limit for share codes from strangers

# The filaments the presets were tuned and print-tested with. The clear layers need a very clear PLA, and
# Polymaker's Panchroma Translucent line (Natural, and Jade and Green in its Extra-Translucent type) is the only one
# known to work; the white core and the black can be any opaque PLA (the jade card used Inland white).
# Translucent Jade is listed by Polymaker as #AAF2D6 and measures TD 20; the preview keeps #7CC4A4, which was
# matched against the printed jade card. Translucent Green's TD is unknown: a TD meter reads it as 100 (no
# filament), so it stays blank.
DEFAULT_FILAMENTS = {
    "jade": {
        "skin":   {"slot": 1, "name": "Polymaker Translucent Jade PLA", "color": "#7CC4A4", "td": 20.0},
        "clear":  {"slot": 2, "name": "Polymaker Translucent Natural PLA", "color": "#E8E6D0", "td": 21.0},
        "core":   {"slot": 3, "name": "Opaque white PLA", "color": "#FFFFFF", "td": 3.7},
        "accent": {"slot": 4, "name": "Polymaker Translucent Green PLA", "color": "#008729", "td": None},
    },
    "marble": {
        "dark":   {"slot": 1, "name": "Black PLA", "color": "#1A1A1A", "td": None},
        "clear":  {"slot": 2, "name": "Polymaker Translucent Natural PLA", "color": "#E8E6D0", "td": 21.0},
        "core":   {"slot": 3, "name": "Opaque white PLA", "color": "#FFFFFF", "td": 3.7},
        "accent": {"slot": 4, "name": "Polymaker Translucent Grey PLA", "color": "#9199A4", "td": 11.5},
    },
    "granite": {
        "flake":  {"slot": 1, "name": "Black PLA", "color": "#1A1A1A", "td": None},
        "clear":  {"slot": 2, "name": "Polymaker Translucent Natural PLA", "color": "#E8E6D0", "td": 21.0},
        "core":   {"slot": 3, "name": "Opaque white PLA", "color": "#FFFFFF", "td": 3.7},
        "accent": {"slot": 4, "name": "Polymaker Translucent Grey PLA", "color": "#9199A4", "td": 11.5},
    },
    "weathered": {
        "dark":   {"slot": 1, "name": "Black PLA", "color": "#1A1A1A", "td": None},
        "clear":  {"slot": 2, "name": "Polymaker Translucent Natural PLA", "color": "#E8E6D0", "td": 21.0},
        "core":   {"slot": 3, "name": "Opaque white PLA", "color": "#FFFFFF", "td": 3.7},
        "accent": {"slot": 4, "name": "Polymaker Translucent Grey PLA", "color": "#9199A4", "td": 11.5},
    },
}


class RecipeError(ValueError):
    pass


class Recipe:
    def __init__(self, engine, params=None, filaments=None, name="Untitled", author="", notes="", status="custom"):
        self.engine = engine
        mod = engines.get(engine)
        self.params = engines.defaults(engine)
        for k, v in (params or {}).items():
            self.params[k] = copy.deepcopy(v)
        self.filaments = copy.deepcopy(DEFAULT_FILAMENTS[engine])
        for role, f in (filaments or {}).items():
            self.filaments.setdefault(role, {}).update(f)
        self.name, self.author, self.notes, self.status = name, author, notes, status
        self.roles = mod.ROLES
        validate(self)

    def used_roles(self):
        """Roles that end up in the print with these settings (all of them if the engine can't say)."""
        fn = getattr(engines.get(self.engine), "used_roles", None)
        return fn(self.params) if fn else list(self.roles)

    # ---------- files ----------
    def to_dict(self, full=True):
        d = {"format": FORMAT, "version": VERSION, "name": self.name, "engine": self.engine}
        for k in ("author", "notes", "status"):
            if getattr(self, k):
                d[k] = getattr(self, k)
        d["filaments"] = self.filaments
        d["params"] = self.params if full else self.changed_params()
        return d

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise RecipeError("not a StoneMaker recipe")
        if int(d.get("version", 0)) > VERSION:
            raise RecipeError("this recipe needs a newer StoneMaker (recipe version %s)" % d.get("version"))
        return cls(d.get("engine"), d.get("params"), d.get("filaments"),
                   d.get("name", "Untitled"), d.get("author", ""), d.get("notes", ""), d.get("status", "custom"))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            raise RecipeError("%s is not valid JSON: %s" % (path, e)) from None

    def changed_params(self):
        dflt = engines.defaults(self.engine)
        return {k: v for k, v in self.params.items() if dflt.get(k) != v}

    # ---------- share codes ----------
    def share_code(self):
        dflt = DEFAULT_FILAMENTS[self.engine]
        d = {"n": self.name, "e": self.engine,
             "f": {r: [f.get("slot"), f.get("name"), f.get("color"), f.get("td")]
                   for r, f in self.filaments.items() if f != dflt.get(r)},
             "p": self.changed_params()}
        if self.author:
            d["a"] = self.author
        if self.notes:
            d["o"] = self.notes
        raw = json.dumps(d, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return CODE_PREFIX + base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode("ascii").rstrip("=")

    @classmethod
    def from_share_code(cls, code):
        code = "".join(code.split())                  # tolerate line breaks from forum posts
        if not code.startswith(CODE_PREFIX):
            raise RecipeError("share codes start with %s" % CODE_PREFIX)
        body = code[len(CODE_PREFIX):]
        try:
            comp = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
            dec = zlib.decompressobj()
            raw = dec.decompress(comp, MAX_CODE_BYTES)
            if dec.unconsumed_tail:
                raise RecipeError("share code is too large")
            d = json.loads(raw.decode("utf-8"))
        except RecipeError:
            raise
        except Exception:
            raise RecipeError("this share code is damaged or incomplete") from None
        if not isinstance(d, dict):
            raise RecipeError("this share code is damaged or incomplete")
        fil = {}
        for role, v in (d.get("f") or {}).items():
            if not (isinstance(v, list) and len(v) == 4):
                raise RecipeError("bad filament entry for %r" % role)
            fil[role] = {"slot": v[0], "name": v[1], "color": v[2], "td": v[3]}
        return cls(d.get("e"), d.get("p"), fil, d.get("n", "Shared recipe"), d.get("a", ""), d.get("o", ""), status="shared")


# ---------- validation ----------
def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _check_layers(layers, roles, where):
    if not isinstance(layers, list):
        raise RecipeError("%s must be a list" % where)
    for L in layers:
        if not (isinstance(L, list) and len(L) in (2, 3) and L[0] in roles and all(_num(x) for x in L[1:])):
            raise RecipeError("bad layer %r in %s (expected [role, mm] or [role, from_mm, to_mm])" % (L, where))


def validate(r):
    mod = engines.get(r.engine)
    roles = mod.ROLES
    from .paint import KEY, valid
    if KEY in r.params and not valid(r.params[KEY]):
        raise RecipeError("painting must be a list of [x, y, z, radius], optionally followed by nx, ny, nz, strength (0-1) "
                          "and brush (0 keep clear, 1 white, 2 rich)")
    unknown = set(r.params) - set(mod.PARAMS) - {KEY}
    if unknown:
        raise RecipeError("unknown settings for %s: %s" % (r.engine, ", ".join(sorted(unknown))))
    for k, v in r.params.items():
        if k == KEY:
            continue
        dflt = mod.PARAMS[k][0]
        if dflt is None:
            if v is not None and not _num(v):
                raise RecipeError("%s must be a number or null" % k)
        elif _num(dflt):
            if not _num(v):
                raise RecipeError("%s must be a number" % k)
        elif isinstance(dflt, bool) and not isinstance(v, bool):
            raise RecipeError("%s must be true or false" % k)
        elif isinstance(dflt, str) and not isinstance(v, str):
            raise RecipeError("%s must be text" % k)
    if r.engine == "jade":
        if r.params["vmode"] not in ("ridge", "spots", "all", "sheet", "marble"):
            raise RecipeError("vmode must be ridge, spots, all, sheet or marble")
        if r.params["core_role"] not in ("core", "clear"):
            raise RecipeError("core_role must be core or clear")
        du, dm = r.params["depth_u"], r.params["depth_mm"]
        if not (isinstance(du, list) and isinstance(dm, list) and len(du) == len(dm) >= 2 and all(map(_num, du + dm))):
            raise RecipeError("depth_u and depth_mm must be equal-length lists of numbers")
    elif r.engine == "marble":
        b = r.params["body"]
        if not (isinstance(b, dict) and b.get("fill") in roles):
            raise RecipeError("body.fill must be one of %s" % roles)
        _check_layers(b.get("stack", []), roles, "body.stack")
        if not isinstance(r.params["features"], list):
            raise RecipeError("features must be a list")
        for i, f in enumerate(r.params["features"]):
            if not isinstance(f, dict) or not f.get("nets"):
                raise RecipeError("feature %d needs nets" % i)
            for net in f["nets"]:
                if isinstance(net, dict) and net.get("type") == "cells":
                    if not (_num(net.get("size")) and net["size"] > 0 and _num(net.get("width"))):
                        raise RecipeError("feature %d has a bad cells net (needs size and width)" % i)
                    continue
                if not (isinstance(net, dict) and _num(net.get("spacing")) and net["spacing"] > 0 and _num(net.get("width"))
                        and isinstance(net.get("dir"), list) and len(net["dir"]) == 3 and all(map(_num, net["dir"]))):
                    raise RecipeError("feature %d has a bad net (needs dir[3], spacing, width)" % i)
            for z in f.get("zones", []):
                _check_layers(z.get("layers"), roles, "feature %d zone" % i)
            if f.get("feather") and f["feather"].get("role") not in roles:
                raise RecipeError("feature %d feather role must be one of %s" % (i, roles))
        c = r.params.get("clouds")
        if c and not (isinstance(c, dict) and _num(c.get("thick")) and c.get("role", "accent") in roles):
            raise RecipeError("clouds needs thick (mm) and a role from %s" % roles)
    elif r.engine == "granite":
        L = r.params["layers"]
        if not isinstance(L, dict):
            raise RecipeError("layers must map mineral names to layer lists")
        for name, layers in L.items():
            if name not in ("chalky", "glassy", "quartz", "biotite"):
                raise RecipeError("unknown mineral %r" % name)
            _check_layers(layers, roles, "layers.%s" % name)
        if r.params["grain"] <= 0.2 or r.params["flake"] <= 0.2:
            raise RecipeError("grain and flake must be above 0.2 mm")
    elif r.engine == "weathered":
        if min(r.params[k] for k in ("skin", "fold_size", "crack_size", "crack_width")) <= 0.1:
            raise RecipeError("skin, fold_size, crack_size and crack_width must be above 0.1 mm")
    for role, f in r.filaments.items():
        if role not in roles:
            raise RecipeError("unknown role %r for %s (roles: %s)" % (role, r.engine, ", ".join(roles)))
        slot = f.get("slot")
        if not (isinstance(slot, int) and 1 <= slot <= 16):
            raise RecipeError("filament slot for %s must be 1-16" % role)
        if f.get("color") is not None and not _hex_ok(f["color"]):
            raise RecipeError("filament colour for %s must look like #RRGGBB" % role)
        if f.get("td") is not None and not (_num(f["td"]) and f["td"] > 0):
            raise RecipeError("TD for %s must be a positive number" % role)
        if f.get("name") is not None and (not isinstance(f["name"], str) or len(f["name"]) > 120):
            raise RecipeError("filament name for %s must be text up to 120 characters" % role)
        if f.get("own_color") is not None and not isinstance(f["own_color"], bool):
            raise RecipeError("own_color for %s must be true or false" % role)
        if f.get("optics") is not None and not _optics_ok(f["optics"]):
            raise RecipeError("measured optics for %s must be {color: #RRGGBB, k: [red, green, blue] above 0}" % role)
    for k in ("name", "author", "notes", "status"):
        v = getattr(r, k)
        if not isinstance(v, str) or len(v) > 2000:
            raise RecipeError("%s must be text up to 2000 characters" % k)


def _optics_ok(o):
    """Optics measured from a calibration coupon: the colour a filament tends to when thick and its reach per channel."""
    return (isinstance(o, dict) and _hex_ok(o.get("color")) and isinstance(o.get("k"), list) and len(o["k"]) == 3
            and all(_num(x) and 0 < x <= 100 for x in o["k"])
            and (o.get("source") is None or (isinstance(o["source"], str) and len(o["source"]) <= 200)))


def _hex_ok(c):
    return isinstance(c, str) and len(c) == 7 and c[0] == "#" and all(ch in "0123456789abcdefABCDEF" for ch in c[1:])


# ---------- matching someone else's filaments to yours ----------
def _lab(hexc):
    rgb = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    M = [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
    X, Y, Z = (sum(M[i][j] * lin[j] for j in range(3)) for i in range(3))
    wn = (0.95047, 1.0, 1.08883)

    def f(t):
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116

    fx, fy, fz = f(X / wn[0]), f(Y / wn[1]), f(Z / wn[2])
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def delta_e(c1, c2):
    a, b = _lab(c1), _lab(c2)
    return math.dist(a, b)


def _opacity(td):
    if td is None:
        return None
    return "opaque" if td < 3 else ("translucent" if td > 6 else "semi")


def match_filaments(recipe, library):
    """Suggest a filament from `library` (list of {name, color, td}) for each role of `recipe`.

    Returns {role: {"want": ..., "pick": ..., "delta_e": float, "warning": str or None}}.
    The score is colour difference (CIE76) plus a penalty for a different TD (opacity matters as much as hue).
    """
    out = {}
    for role, want in recipe.filaments.items():
        best, best_s = None, float("inf")
        for f in library:
            if not f.get("color"):
                continue
            s = delta_e(want["color"], f["color"])
            if want.get("td") and f.get("td"):
                s += 20 * abs(math.log(f["td"] / want["td"]))
            if s < best_s:
                best, best_s = f, s
        warn = None
        if best is None:
            warn = "no filament in your list has a colour"
        else:
            de = delta_e(want["color"], best["color"])
            ow, ob = _opacity(want.get("td")), _opacity(best.get("td"))
            if ow and ob and {ow, ob} == {"opaque", "translucent"}:
                warn = "%s is %s but the recipe expects %s: the look will change a lot" % (best.get("name"), ob, ow)
            elif de > 15:
                warn = "closest colour is still far off (dE %.0f)" % de
            elif want.get("td") and not best.get("td"):
                warn = "no TD for %s; set it so depths can be checked" % best.get("name")
        out[role] = {"want": want, "pick": best, "delta_e": None if best is None else delta_e(want["color"], best["color"]), "warning": warn}
    return out


def _score(want, have):
    s = delta_e(want.get("color") or "#808080", have.get("color") or "#808080")
    if want.get("td") and have.get("td"):
        s += 20 * abs(math.log(have["td"] / want["td"]))
    return s


def _warning(want, have):
    ow, ob = _opacity(want.get("td")), _opacity(have.get("td"))
    if ow and ob and {ow, ob} == {"opaque", "translucent"}:
        return "this tool's filament is %s, the look expects %s" % (ob, ow)
    de = delta_e(want.get("color") or "#808080", have.get("color") or "#808080")
    if de > 25:
        return "colour is far from what this look expects (%s)" % (want.get("name") or want.get("color"))
    return None


def assign_tools(wanted, tools, numbers=None):
    """Pick a tool for each role so the loaded filaments fit the look as well as possible.

    wanted: {role: filament the look was designed with}; tools: the filaments loaded; numbers: each one's tool
    number on the printer (default 1, 2, 3, ...; give them when some tools are empty).
    Each role gets its own tool when there are enough. Returns {role: (tool number, warning or None)}.
    The tool the look names is preferred on a near tie, so a matching setup keeps its usual order.
    """
    import itertools
    roles = list(wanted)
    n = len(tools)
    if n == 0:
        return {}
    numbers = list(numbers) if numbers is not None else list(range(1, n + 1))
    cost = [[_score(wanted[r], tools[t]) + (0 if wanted[r].get("slot") == numbers[t] else 2) for t in range(n)] for r in roles]
    best, best_c = None, float("inf")
    if n >= len(roles):
        for perm in itertools.permutations(range(n), len(roles)):
            c = sum(cost[i][t] for i, t in enumerate(perm))
            if c < best_c:
                best, best_c = perm, c
    else:                                    # fewer tools than roles: let roles share
        best = [min(range(n), key=lambda t: cost[i][t]) for i in range(len(roles))]
    return {r: (numbers[best[i]], _warning(wanted[r], tools[best[i]])) for i, r in enumerate(roles)}
