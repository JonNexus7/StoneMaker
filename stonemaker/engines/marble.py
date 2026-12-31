"""Marble engine: a layered body with directional, turbulent vein networks cut through it.

Roles (material codes): 1 dark (black), 2 clear (uncoloured), 3 core (white), 4 accent (translucent grey).

A recipe describes:
  body      the layers every surface gets, from the surface down, and the fill below them
  features  vein systems applied in order. Each has one or more networks (parallel bands bent by
            turbulence); `rel` is the distance from a vein centre divided by its local half-width,
            so rel < 1 is inside a vein. Zones turn rel ranges into layers [role, from_mm, to_mm];
            an optional feather lays a profile-shaped layer (thick in the middle, thin at the edges).
            A network can also bend slowly (drift), leave some veins out (keep) and give each vein its own
            width (vary), so a big model shows irregular, natural veins rather than parallel bands.
  clouds    optional: soft patches where a thin layer (usually the grey) lies under the skin, thicker
            in the middle of a patch, fading out at its edges: the gentle clouding of statuary marble.
  feather   sink: the vein's depth drifts along its length, so it surfaces, thins and sinks away under the white;
            cover: the narrowest strip of white (mm) over a soft vein on steep sides, about one printed line.
"""
import threading

import numpy as np
from scipy import ndimage
from scipy.special import ndtr, ndtri

from ..cores import crew, share
from ..noise import hash_noise as vn, hash_turb
from ..parts import by_precedence
from ..voxel import band_chunks

ROLES = ["dark", "clear", "core", "accent"]
NEEDS_NEAREST = False
CODE = {r: i + 1 for i, r in enumerate(ROLES)}

PARAMS = {
    "pattern_scale": (1.0, 0.3, 3.0, "", "Scales every vein spacing and width (bigger = larger pattern)"),
    "width_scale":   (1.0, 0.3, 3.0, "", "Scales vein widths only"),
    "turb_scale":    (1.0, 0.0, 2.5, "", "Scales vein turbulence (0 = straight bands)"),
    "seed":          (0, 0, 9999, "", "Added to every noise seed, for a different slab of the same stone"),
    "halo":          (False, None, None, "", "Grey halo zones along the veins (zones marked halo in the recipe). Softens vein "
                      "edges, but puts the grey tool on most layers: on a Cali Dragon it added about 30% print time"),
    "min_piece":     (4.0, 0.0, 30.0, "mm2", "Vein pieces showing less than this much surface merge into the body. "
                      "Fewer tiny islands means fewer tool changes, blobs and strings"),
    "veins":         (1.0, 0.1, 1.0, "", "How strong the veins are. Lower: thinner, fewer and (below 0.5) grey instead "
                      "of black, toward the near-flawless stone of a fine sculpture"),
    "depth":         (3.5, 2.0, 6.0, "mm", "Depth down to which layers are drawn (deeper is fill)"),
    "body":          ({"stack": [["clear", 0.4]], "fill": "core"}, None, None, "", "Body layers and fill"),
    "features":      ([], None, None, "", "Vein systems"),
    "clouds":        ({}, None, None, "", "Soft cloud patches under the skin: role, skin, thick (mm), scale (mm), "
                      "above, soft, seed; slim: they fade out on limbs about this thin (mm)"),
}


def _ihash(a, b, c, seed):
    """An integer hash of lattice cells (int64 arrays), 0 .. 2**32-1."""
    h = (a * 73856093) ^ (b * 19349663) ^ (c * 83492791) ^ (seed * 2654435761)
    h = h % 4294967296
    h = (h ^ (h >> 16)) * 2246822519 % 4294967296
    h = (h ^ (h >> 13)) * 3266489917 % 4294967296
    return h ^ (h >> 16)


def _cell_seed(net, p):
    return int(net.get("seed", 0) * 1000) + int(p["seed"]) * 7919


def _cells_at(P, net, p):
    """_cells at points P, in small blocks and remembered: a second feature often uses the same cells."""
    size = net["size"] * p["pattern_scale"]
    sd = _cell_seed(net, p)
    fp = (len(P), P[0].tobytes(), P[len(P) // 2].tobytes(), P[-1].tobytes()) if len(P) else (0,)   # these points
    key = (fp, size, sd, tuple(net.get("dir", [1, 0, 0])), net.get("warp", 0.6), net.get("warp_len", 2.5),
           net.get("stretch", 1.0), net.get("turb", 0.25))
    cache = _CELLS.__dict__
    hit = cache.get(key)                     # the same cells for a second feature (a dark line inside a vein)
    if hit is None:
        parts = [_cells(P[i:i + 16384], size, sd, net) for i in range(0, max(len(P), 1), 16384)]   # small blocks
        hit = (np.concatenate([c[0] for c in parts]), np.concatenate([c[1] for c in parts]),        # stay in cache
               [tuple(np.concatenate([c[2][e][k] for c in parts]) for k in range(3)) for e in range(3)])
        if len(cache) >= 6:
            cache.clear()
        cache[key] = hit
    return hit


def _cells_rel(P, net, p, ends=False):
    """Veins along fractures. The stone broke into irregular pieces and the cracks between them filled with vein.
    dir and stretch shape the pieces: stretch below 1 flattens them across dir (layers lying across dir, so cracks
    run as long, roughly parallel lines on any face that cuts them), above 1 lengthens them along dir.
    Real cracks mostly don't close up around a piece: keep leaves some out, cross leaves out more of those that run
    against the flow, open lets each one thin out and stop along its way, and a crack that meets no other tapers off
    over end mm instead of stopping dead. Every crack has its own width (vary)."""
    s = p["pattern_scale"]
    size = net["size"] * s
    sd = _cell_seed(net, p)
    dist, dist3, edges = _cells_at(P, net, p)
    v = p.get("veins", 1.0)
    keep = net.get("keep", 1.0) * (0.35 + 0.65 * v)
    cross, vary = net.get("cross", 1.0), net.get("vary", 0.0)

    def width(edge):
        u, u2, flow = edge
        return np.where(u < keep * (cross + (1 - cross) * flow), 1 + vary * (2 * u2 - 1), 0.0)

    w, w13, w23 = (width(e) for e in edges)
    near = np.clip((dist3 - dist) / (net.get("end", 0.12 * net["size"]) * s), 0, 1)     # 0 where three pieces meet
    w = w * near + (1 - near) * np.minimum(w, np.maximum(w13, w23))   # go on into another crack, or taper off
    w = w * (1 - net.get("neck", 0.0) * (1 - near))       # narrower where cracks join, so they don't pool there
    lo = net.get("pinch", 0.5)
    w = w * v * (lo + (1 - lo) * np.clip(0.5 + 1.6 * vn(P / (size * 0.35), sd % 997 + 71.0), 0, 1))
    if net.get("open"):
        n = vn(P / (net.get("open_len", 0.5 * net["size"]) * s), sd % 997 + 83.0)
        w = w * np.clip((n + 0.6 - net["open"]) / 0.25, 0, 1)
    gate = net.get("gate")                    # only in patches (crushed zones of small pieces)
    if gate:
        g = vn(P / (gate["scale"] * s), gate["seed"] + p["seed"]) - gate["above"]
        w = w * np.clip(g / gate.get("taper", 0.05), 0, 1)
    return _printable(dist, net["width"] * s * p["width_scale"] * w, net, ends)


def _printable(dist, half, net, ends=False):
    """Distance to a vein over its half width. min: the thinnest a vein may get (mm, whatever the pattern's size);
    thinner than that a nozzle leaves a row of dots, so it is drawn at min, and left out where it would be under
    40% of it. ends: also return how far each spot has narrowed toward being left out (0: not at all, 1: gone)."""
    thin = np.clip(2.0 - 5.0 * half / net["min"], 0, 1) if net.get("min") else np.zeros(len(dist))
    if net.get("min"):
        lim = net["min"] / 2
        half = np.where(half >= lim, half, np.where(half > 0.4 * lim, lim, 0.0))
    rel = dist / np.maximum(half, 1e-9)
    return (rel, thin) if ends else rel


_CELLS = threading.local()                    # each thread keeps its own


def _edge(a, b, sd):
    """Two random numbers (0-1) for the crack between pieces a and b, the same from both sides."""
    e = (np.minimum(a, b) * 2654435761 + np.maximum(a, b) * 40503 + sd) % 4294967296
    e = (e ^ (e >> 15)) * 2246822519 % 4294967296
    return (e & 65535) / 65535.0, (e >> 16) / 65535.0


_NEIGHBOURS = sorted(((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)),
                     key=lambda o: o[0] ** 2 + o[1] ** 2 + o[2] ** 2)


def _cells(P, size, sd, net):
    """For _cells_rel: the distance (mm) to the crack between the nearest two pieces and to the one with the third
    nearest, and for the cracks between pieces 1-2, 1-3 and 2-3 two random numbers and how well each follows the
    flow (0-1)."""
    dirv = np.asarray(net.get("dir", [1, 0, 0]), float)
    dirv /= np.linalg.norm(dirv)
    q = P / size
    w = net.get("warp", 0.6)
    if w:                                     # bend the cell lattice: cells grow, shrink and lean
        ws = net.get("warp_len", 2.5)
        q = q + w * np.stack([vn(q / ws, sd % 997 + 11.0 + 7 * i) + 0.5 * vn(q / (ws * 0.4), sd % 997 + 31.0 + 7 * i)
                              for i in range(3)], 1)
    st = net.get("stretch", 1.0)
    q = q + np.outer((q @ dirv) * (1 / st - 1), dirv)     # squeeze or spread the lattice along dir
    q = q + net.get("turb", 0.25) * np.stack([vn(q * 3.0, sd % 997 + 51.0 + 7 * i) for i in range(3)], 1)  # ragged edges
    k = np.floor(q).astype(np.int64)
    fr = (q - k).astype(np.float32)           # position inside the lattice cell
    n = len(q)
    F = [np.full(n, np.inf, np.float32) for _ in range(3)]          # the three nearest centres: squared distance,
    V = [np.zeros((n, 3), np.float32) for _ in range(3)]            # offset from the point
    I = [np.zeros(n, np.int64) for _ in range(3)]                   # and which piece
    lo = np.stack([o + 0.15 - fr for o in (-1, 0, 1)], 2)           # centres keep to the middle 0.7 of their lattice cell:
    gap = np.maximum(np.maximum(lo, -(lo + 0.7)), 0).astype(np.float32) ** 2       # the least they can be away, per axis
    for ox, oy, oz in _NEIGHBOURS:                                  # nearest lattice cells first, so most of the others
        if ox or oy or oz:                                          # can be passed over: too far to be among the nearest
            may = np.flatnonzero(gap[:, 0, ox + 1] + gap[:, 1, oy + 1] + gap[:, 2, oz + 1] < F[2] + 1e-6)
            if not len(may):
                continue
        else:
            may = np.arange(n)
        kk, ff = k[may], fr[may]
        h = _ihash(kk[:, 0] + ox, kk[:, 1] + oy, kk[:, 2] + oz, sd)
        o = np.stack([ox + 0.15 + 0.7 / 1023.0 * (h & 1023), oy + 0.15 + 0.7 / 1023.0 * ((h >> 10) & 1023),
                      oz + 0.15 + 0.7 / 1023.0 * ((h >> 20) & 1023)], 1).astype(np.float32) - ff
        d = np.einsum("ij,ij->i", o, o)
        sel = np.flatnonzero(d < F[2][may])
        hit, dh, oh, hh = may[sel], d[sel], o[sel], h[sel]
        r = (dh < F[1][hit]).astype(int) + (dh < F[0][hit])         # how many places it moves up
        for to in (2, 1, 0):                                        # shift the ones it passes, then put it in
            mv = r > 2 - to
            if to and mv.any():
                a = hit[mv]
                F[to][a], V[to][a], I[to][a] = F[to - 1][a], V[to - 1][a], I[to - 1][a]
            at = r == 2 - to
            a = hit[at]
            F[to][a], V[to][a], I[to][a] = dh[at], oh[at], hh[at]

    def across(a, b):
        """The line between centres a and b back in the stone's own space: its length factor and lean to the flow."""
        c = V[b] - V[a]
        L = np.maximum(np.linalg.norm(c, axis=1), 1e-6)
        c = c / L[:, None]
        m = c + np.outer((c @ dirv) * (1 / st - 1), dirv)
        g = np.maximum(np.linalg.norm(m, axis=1), 1e-6)
        lean = np.abs(m @ dirv) / g
        lean = lean if st <= 1 else np.sqrt(np.maximum(1 - lean ** 2, 0))
        return L, g, np.clip((lean - 0.5) / 0.4, 0, 1)

    L12, g12, l12 = across(0, 1)
    L13, g13, l13 = across(0, 2)
    _, _, l23 = across(1, 2)
    d12 = (F[1] - F[0]) / (2 * L12) * size / g12         # true distance to the crack's plane, so cracks keep their
    d13 = (F[2] - F[0]) / (2 * L13) * size / g13         # width where pieces are close together or stretched
    return d12, d13, [_edge(I[0], I[1], sd) + (l12,), _edge(I[0], I[2], sd) + (l13,), _edge(I[1], I[2], sd) + (l23,)]


def _rel(P, net, p, ends=False):
    if net.get("type") == "cells":
        return _cells_rel(P, net, p, ends)
    s = p["pattern_scale"]
    lam = net["spacing"] * s
    dirv = np.asarray(net["dir"], float)
    dirv /= np.linalg.norm(dirv)
    sd = net.get("seed", 0.0) + p["seed"]
    ph = (P @ dirv) / lam + net.get("turb", 2.6) * p["turb_scale"] / (2 * np.pi) * hash_turb(P / (lam * 0.9), sd)
    if net.get("drift"):                  # slow bends many spacings long: veins wander, fan out and run together
        ws = lam * net.get("drift_len", 3.0)  # instead of repeating as parallel bands
        ph = ph + net["drift"] * (vn(P / ws, sd + 211.0) + 0.5 * vn(P / (ws * 0.45), sd + 307.0))
    dist = np.abs(np.mod(ph, 1.0) - 0.5) * lam
    wl = net.get("wlam", net["spacing"]) * s
    lo = net.get("pinch", 0.35)               # how thin a vein gets along its length (1: never thinner)
    wmod = lo + (1 - lo) * np.clip(0.5 + 1.6 * vn(P / (wl * 0.5), net.get("wseed", 61.0) + p["seed"]), 0, 1)
    v = p.get("veins", 1.0)                   # fainter veins: thinner, and fewer of them
    wmod = wmod * v
    keep = net.get("keep", 1.0) * (0.35 + 0.65 * v)
    if keep < 1 or net.get("vary"):           # each vein its own: some left out (uneven gaps), some bolder
        k = np.floor(ph).astype(np.int64)
        salt = (int(sd * 1000) + int(net.get("keep_seed", 0)) * 7919) * 2246822519 + 12345
        h = (k * 2654435761 + salt) % 4294967296            # a hash per vein: which are left out, how bold each is
        h = (h ^ (h >> 15)) * 2246822519 % 4294967296
        u = h / 4294967296.0
        u2 = ((h ^ (h >> 13)) * 3266489917 % 4294967296) / 4294967296.0
        wmod = wmod * (1 + net.get("vary", 0.0) * (2 * u2 - 1))
        wmod = np.where(u < keep, wmod, 1e-9)
    half = net["width"] * s * p["width_scale"] * wmod
    gate = net.get("gate")
    if gate:
        Pg = P
        if gate.get("lens"):                  # lens-shaped pieces: short across the vein, long within it, like
            Pg = P + (gate["lens"] - 1) * np.outer(P @ dirv, dirv)   # Bardiglio's stretched streaks
        g = vn(Pg / (gate["scale"] * s), gate["seed"] + p["seed"])
        if gate.get("taper"):                 # pieces thin out toward their ends instead of stopping short
            t = np.clip((g - gate["above"]) / gate["taper"], 0, 1)
            half = half * t
        else:
            half = np.where(g > gate["above"], half, 0.0)
    return _printable(dist, half, net, ends)


BIG = 3_000_000            # voxels in the model before it is worth starting extra processes
CHUNK = 2_000_000          # points worked on at once: keeps memory flat however big the model is


LIGHT = {"dark": 0, "accent": 1, "clear": 2, "core": 2}       # how light each filament role looks in marble


def _veins_lighter(f, p):
    """True if this feature's veins are lighter than the body (white veins in black Nero Marquina)."""
    body = p["body"]
    b = min([LIGHT.get(r, 1) for r, _ in body["stack"] if r != "clear"] + [LIGHT.get(body["fill"], 1)])
    inner = [z["layers"][0][0] for z in f.get("zones", []) if z["rel"][0] == 0 and z["layers"]]
    role = inner[0] if inner else (f.get("feather") or {}).get("role", "dark")
    return LIGHT.get(role, 1) > b


def _clouds(P, p):
    """How thick the cloud layer is at points P (0 outside the clouds), or None if the recipe has none."""
    c = p.get("clouds")
    if not c:
        return None
    s = p["pattern_scale"] * c.get("scale", 30.0)
    sd = c.get("seed", 5.0) + p["seed"]
    if c.get("stretch", 1.0) != 1:            # drawn out along the stone's flow: flattened across dir, as the veins are
        d = np.asarray(c.get("dir", [1, 0, 0]), float)
        d /= np.linalg.norm(d)
        P = P + np.outer((P @ d) * (1 / c["stretch"] - 1), d)
    if c.get("warp"):                         # uneven outlines
        P = P + c["warp"] * s * np.stack([vn(P / (s * 0.6), sd + 41.0 + 7 * i) for i in range(3)], 1)
    n = vn(P / s, sd) + 0.5 * vn(P / (s * 0.4), sd + 13.0)        # big soft patches with some smaller ones
    amt = np.clip((n - c.get("above", 0.15)) / c.get("soft", 0.35), 0, 1)
    g = c["thick"] * amt ** 1.5
    if not c.get("edge"):
        g = g + 0.12 * (vn(P / 0.9, sd + 29.0)) * (g > 0)              # a little dither, so 0.2 mm layer steps don't draw contours
    return np.where(g > 0.06, g, 0.0)


class _Slim:
    """How much of a cloud to keep at points P just inside the model: 1 on broad parts, 0 on limbs up to about
    clouds["slim"] mm across. On a thin round part a cloud wraps most of the way round, and the single line of white over it
    prints with gaps, so it shows as dark ticks instead of soft shading.

    Measured as the share of the space within a few mm that is inside the model, against what it would be on a flat side."""

    def __init__(self, grid, size):
        f = max(1, int(round(0.4 / grid.h)))
        self.far, self.near = size * 0.3, size * 0.12
        pad = int(np.ceil(3 * self.far / (f * grid.h))) + 1
        n = [int(np.ceil(s / f)) for s in grid.inside.shape]
        cells = np.zeros([k + 2 * pad for k in n], np.float32)
        full = np.zeros([k * f for k in n[1:]], np.float32)
        for i in range(n[0]):                       # averaged over blocks, a slab at a time
            s = grid.inside[i * f:(i + 1) * f]
            full[:] = 0
            full[:s.shape[1], :s.shape[2]] = s.sum(0)
            cells[pad + i, pad:pad + n[1], pad:pad + n[2]] = full.reshape(n[1], f, n[2], f).sum((1, 3)) / f ** 3
        self.h = f * grid.h
        self.origin = grid.origin + (f - 1) / 2 * grid.h - pad * self.h
        self.blur = [ndimage.gaussian_filter(cells, max(s / self.h, 0.7), truncate=3) for s in (self.near, self.far)]

    def __call__(self, P):
        q = ((P - self.origin) / self.h).T
        a, b = (ndimage.map_coordinates(c, q, order=1, mode="nearest") for c in self.blur)
        flat = ndtr(ndtri(np.clip(a, 0.02, 0.98)) * self.near / self.far)
        return np.clip((b - flat + 0.12) / 0.05, 0, 1)


def _slim(grid, p):
    c = p.get("clouds")
    return _Slim(grid, c["slim"]) if c and c.get("slim") and grid is not None else None


def _thinned(rels, P, p, slim):
    """The pattern at P with its clouds faded out on slim parts, except where "rich" was painted."""
    cl, sinks = rels[-1]
    if slim is None or cl is None or not np.any(cl):
        return rels
    k = np.flatnonzero(cl)
    from ..paint import KEY, fields
    keep = slim(P[k])
    if p.get(KEY):
        keep = np.maximum(keep, fields(P[k], p[KEY])[2])
    cl = cl.copy()
    cl[k] *= keep
    return rels[:-1] + [(np.where(cl > 0.02, cl, 0.0), sinks)]


def _sink(P, f, p, rels=None):
    """How far a soft vein has sunk into the stone at points P: 0 at the skin, 1 gone. It drifts slowly, so a vein
    surfaces, sinks and fades along its length instead of stopping, and it sinks where it narrows toward an end.
    None if the recipe has no "sink". rels: the feature's nets at P, if they are already worked out."""
    s = (f.get("feather") or {}).get("sink")
    if not s:
        return None
    L = p["pattern_scale"] * s.get("scale", 9.0)
    n = vn(P / L, s.get("seed", 17.0) + p["seed"]) + 0.3 * vn(P / (L * 0.4), s.get("seed", 17.0) + p["seed"] + 5.0)
    drift = np.clip((s.get("above", 0.15) - n) / s.get("soft", 0.5), 0, 1)
    rels = rels or [_rel(P, net, p, True) for net in f["nets"]]
    first = np.argmin([r for r, _ in rels], axis=0)                          # the vein each point belongs to
    return np.maximum(drift, np.choose(first, [t for _, t in rels]))


PIECE = 65536              # points given to one processor core at a time


def _pattern(P, p, on=None):
    """_pattern_at for any number of points, shared out over the processor's cores."""
    if len(P) <= PIECE:
        return _pattern_at(P, p, on)
    got = share(_pattern_at, [(P[i:i + PIECE], p, None if on is None else on[:, i:i + PIECE])
                              for i in range(0, len(P), PIECE)])
    join = lambda parts: None if parts[0] is None else np.concatenate(parts)      # noqa: E731
    rels = [join([g[k] for g in got]) for k in range(len(p["features"]))]
    return rels + [(join([g[-1][0] for g in got]), [join([g[-1][1][k] for g in got]) for k in range(len(p["features"]))])]


def _near(P, p, r):
    """For every net of every feature, and then the clouds: which points P may have one of its veins within r mm. A
    quick look at a coarse grid, so each net is worked out only near its own veins. Errs on the side of yes."""
    out = []
    s, v = p["pattern_scale"], p.get("veins", 1.0)
    for f in p["features"]:
        rel = max([1.0] + [z["rel"][1] for z in f.get("zones", []) if p["halo"] or not z.get("halo")])
        for net in f["nets"]:
            half = max(net["width"] * s * p["width_scale"] * (1 + net.get("vary", 0.0)) * max(v, 1.0), net.get("min", 0.0) / 2)
            t = rel * half + 2.5 * r                     # veins bend, so distances can change faster than you move
            keep = net.get("keep", 1.0) * (0.35 + 0.65 * v)
            if net.get("type") == "cells":
                d, d3, (e, _, _) = _cells_at(P, net, p)
                on = ((d < t) & (e[0] < keep * (net.get("cross", 1.0) + (1 - net.get("cross", 1.0)) * e[2] + 0.1))) | (d3 < t + 2.5 * r)
            else:
                on = _rel(P, dict(net, width=1.0 / (s * p["width_scale"]), vary=0.0, pinch=1.0, gate=None, min=0), p) * min(v, 1.0) < t
            gate = net.get("gate")
            if gate and not gate.get("lens"):
                seed = gate["seed"] + p["seed"]
                on &= vn(P / (gate["scale"] * s), seed) > gate["above"] - 3 * r / (gate["scale"] * s)
            out.append(on)
    c = p.get("clouds")
    if c:
        out.append(_clouds(P, dict(p, clouds=dict(c, above=c.get("above", 0.15) - 6 * r / (s * c.get("scale", 30.0) * 0.4)))) > 0)
    return np.array(out)


BLOCK = 4                  # voxels along the side of a block that is looked at, or skipped, as one


def _rel_on(P, net, p, ends, on):
    """_rel, worked out only at the points `on`; the rest are outside any vein of this net."""
    if on is None or on.all():
        return _rel(P, net, p, ends)
    rel, thin = np.full(len(P), np.inf), np.zeros(len(P))
    if on.any():
        got = _rel(P[on], net, p, ends)
        rel[on] = got[0] if ends else got
        if ends:
            thin[on] = got[1]
    return (rel, thin) if ends else rel


def _pattern_at(P, p, on=None):
    """The vein distance field of every feature at points P (the slow part; it doesn't depend on depth).
    Painting: keep clear narrows the veins with the strength (gone at full strength: the plain body). White widens
    veins lighter than the body and narrows darker ones, rich the other way round, so at full strength white gives
    the lightest part of the look and rich the darkest (Nero Marquina: white veins everywhere or plain black)."""
    from ..paint import KEY, fields
    rels, sinks, k = [], [], 0
    for f in p["features"]:
        ends = bool((f.get("feather") or {}).get("sink"))
        nets = [_rel_on(P, net, p, ends, None if on is None else on[k + i]) for i, net in enumerate(f["nets"])]
        k += len(nets)
        rels.append(np.min([n[0] for n in nets] if ends else nets, axis=0))
        sinks.append(_sink(P, f, p, nets) if ends else None)
    if on is None or not p.get("clouds") or on[k].all():
        cl = _clouds(P, p)
    else:
        cl = np.zeros(len(P))
        if on[k].any():
            cl[on[k]] = _clouds(P[on[k]], p)
    if cl is not None and p.get(KEY):         # painting: keep clear and white fade the clouds, rich deepens them
        F = fields(P, p[KEY])
        cl = cl * (1 - np.clip(F[0] + F[1], 0, 1)) + F[2] * p["clouds"]["thick"]
    rels.append((cl, sinks))
    if p.get(KEY):
        F = fields(P, p[KEY])
        if F.any():
            out = []
            for f, r in zip(p["features"], rels[:-1]):
                light = _veins_lighter(f, p)
                narrow = F[0] + (F[2] if light else F[1])
                wide = F[1] if light else F[2]
                k = np.where(narrow >= 1, np.inf, (1 - np.clip(wide, 0, 1)) / np.maximum(1 - narrow, 1e-9))
                out.append(np.where(narrow >= 1, np.inf, r * np.where(np.isinf(k), 0, k)))
            rels = out + [rels[-1]]
    return rels


def _printable_cover(sk, top, line, steep, hidden):
    """Depths sk of a soft vein, moved so the white over it can be printed. On a steep side that white is a strip next
    to the skin in every layer, and a strip narrower than a printed line comes out patchy, with the grey showing as
    dark dashes. A strip gets wider sideways the flatter the surface is, so flat tops keep their thin layers.
    line: the narrowest strip (mm); steep: 0 on a flat top to 1 on an upright wall; hidden: the vein stays under the
    white here, so thin white always grows; otherwise white under half a line goes and the vein sits right at the skin."""
    need, w = line * steep, sk - top
    grow = np.where(w > 1e-6, np.maximum(w, need), w)
    return top + np.where((w < need / 2) & ~np.asarray(hidden), np.minimum(w, 0), grow)


def _steepness(grid, idx):
    """How steep the nearest surface is at voxels idx (flat indices): 0 for a flat top, 1 for an upright wall."""
    t = grid.t
    ii = np.unravel_index(idx, t.shape)
    g = []
    for ax in range(3):
        lo, hi = list(ii), list(ii)
        lo[ax], hi[ax] = np.maximum(ii[ax] - 1, 0), np.minimum(ii[ax] + 1, t.shape[ax] - 1)
        g.append(np.nan_to_num(t[tuple(hi)].astype(float) - t[tuple(lo)]))
    n = np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
    return np.where(n > 1e-9, np.hypot(g[0], g[1]) / np.maximum(n, 1e-9), 0.0)


def _assign(rels, tn, p, steep=None):
    """Turn the vein fields and the depth of each point into materials."""
    body = p["body"]
    rels, (cl, sinks) = rels[:-1], rels[-1]
    m = np.full(len(tn), CODE[body["fill"]], np.int8)
    z = 0.0
    for role, th in body["stack"]:
        m[(tn >= z) & (tn < z + th)] = CODE[role]
        z += th
    if cl is not None:                        # clouds: under the skin, before the veins (veins cross them)
        c = p["clouds"]
        sk = c.get("skin", sum(th for _, th in body["stack"]))
        th = cl
        if c.get("edge"):                     # hidden under white, deeper toward the edge: each white layer over it
            sk = sk + (c["edge"] - sk) * (1 - np.clip(cl / c["thick"], 0, 1))     # halves how much it shows
            th = c["thick"]
        m[(cl > 0) & (tn >= sk) & (tn < sk + th)] = CODE[c.get("role", "accent")]
    grey = p.get("veins", 1.0) < 0.5          # faint veins: black parts print in the grey instead
    taken = np.zeros(len(tn), bool)
    for f, rel, sink in zip(p["features"], rels, sinks):
        if f.get("not_in_previous"):
            rel = np.where(taken, np.inf, rel)
        for zone in f.get("zones", []):
            if zone.get("halo") and not p["halo"]:
                continue
            r0, r1 = zone["rel"]
            sel = (rel >= r0) & (rel < r1)
            for role, a, b in zone["layers"]:
                if grey and role == "dark":
                    role = "accent"
                m[sel & (tn >= a) & (tn < b)] = CODE[role]
        fe = f.get("feather")
        if fe:
            vz = rel < 1
            prof = np.clip(1 - rel, 0, 1)
            c = fe.get("core", 0.0)           # this share of the width lies at skin[0], a line wide enough to print
            sk = fe["skin"][0] + (fe["skin"][1] - fe["skin"][0]) * np.clip((rel - c) / (1 - c), 0, 1)
            g = fe["thick"][0] + (fe["thick"][1] - fe["thick"][0]) * prof ** fe.get("gamma", 0.8)
            g = g * (0.5 + 0.5 * p.get("veins", 1.0))     # fainter veins: a thinner, paler grey
            if sink is not None:              # along its length: dark at the skin, thinner there, then under more white
                up = np.clip(sink / 0.4, 0, 1)
                dn = np.clip((sink - 0.4) / 0.6, 0, 1)
                sk = np.where(sink < 0.4, fe["skin"][0], z + np.maximum((fe["skin"][1] - z) * dn, 0.2))
                g = np.where(sink < 0.4, g * (1 - up) + 0.4 * up, g)
                vz = vz & (sink < 1)
            if steep is not None and fe.get("cover"):
                sk = _printable_cover(sk, z, fe["cover"], steep, fe["skin"][0] > z + 1e-6 if sink is None else sink >= 0.4)
            m[vz & (tn >= sk) & (tn < sk + g)] = CODE[fe["role"]]
        taken |= rel < 1
    return m


def _layers(P, tn, p, steep=None, on=None, slim=None):
    return _assign(_thinned(_pattern(P, p, on), P, p, slim), tn, p, steep)


def needed_depth(p):
    """The deepest any layer in this recipe reaches; below it everything is the body fill."""
    d = sum(th for _, th in p["body"]["stack"])
    for f in p["features"]:
        for zone in f.get("zones", []):
            d = max([d] + [b for _, _, b in zone["layers"]])
        fe = f.get("feather")
        if fe:
            d = max(d, max(fe["skin"]) + max(fe["thick"]))
    c = p.get("clouds")
    if c:
        d = max(d, max(c.get("skin", 0.4), c.get("edge", 0.0)) + c["thick"] + 0.15)
    return d


def used_roles(p):
    """The roles this recipe actually prints (Carrara, for example, never uses dark)."""
    body = p["body"]
    used = {body["fill"]} | {role for role, _ in body["stack"]}
    for f in p["features"]:
        for zone in f.get("zones", []):
            if zone.get("halo") and not p["halo"]:
                continue
            used |= {role for role, _, _ in zone["layers"]}
        if f.get("feather"):
            used.add(f["feather"]["role"])
    if p.get("clouds"):
        used.add(p["clouds"].get("role", "accent"))
    if p.get("veins", 1.0) < 0.5 and "dark" in used and "dark" not in {body["fill"]} | {r for r, _ in body["stack"]}:
        used.discard("dark")                  # faint veins print their black in the grey
        used.add("accent")
    return [r for r in ROLES if r in used]


def sampler(model, p, grid=None):
    """For the preview: (pattern at points, materials from that pattern and depths), no voxel grid needed."""
    slim = _slim(grid, p)
    return (lambda P: _thinned(_pattern(P, p), P, p, slim)), (lambda pat, tn: _assign(pat, tn, p))


def merge_small_pieces(mat, grid, p, log=print):
    """Turn vein fragments with a small surface footprint back into plain body layers.

    Each material other than the skin and the fill is split into connected pieces. A piece's footprint is
    the area of its shallowest voxel layer; pieces under min_piece mm2 are replaced by what the body would
    have at that depth, so no hole or odd layer is left behind.
    """
    from scipy import ndimage
    body = p["body"]
    fill = CODE[body["fill"]]
    clear = CODE["clear"]
    h = grid.h
    total = 0
    for code in (1, 3, 4):
        if code == fill:
            continue
        m = mat == code
        if not m.any():
            continue
        lab, n = ndimage.label(m, structure=np.ones((3, 3, 3)))
        if n == 0:
            continue
        ids = lab[m]
        tm = grid.t[m]
        tmin = np.full(n + 1, np.inf, np.float32)
        np.minimum.at(tmin, ids, tm)                       # shallowest depth of each piece
        top = tm <= tmin[ids] + h * 0.99
        area = np.bincount(ids[top], minlength=n + 1)[1:] * h * h
        small = np.flatnonzero(area < p["min_piece"]) + 1
        if len(small) == 0:
            continue
        sel = np.isin(lab, small)
        del lab
        tn = grid.t[sel] + h / 2
        rep = np.full(tn.shape, fill, np.int8)
        z = 0.0
        for role, th in body["stack"]:
            rep[(tn >= z) & (tn < z + th)] = CODE[role]
            z += th
        mat[sel] = rep
        total += len(small)
    if total:
        log("merged %d small vein pieces into the body" % total)
    del clear


def _by_blocks(P, ii, tn, grid, p, steep, slim=None):
    """_layers, skipping blocks of voxels with no vein or cloud near them: those are just the body's own layers."""
    from ..paint import KEY
    if p.get(KEY):                            # painting can put veins anywhere
        return _layers(P, tn, p, steep, slim=slim)
    B = [i // BLOCK for i in ii]
    lo = [int(b.min()) for b in B]
    B = [b - o for b, o in zip(B, lo)]
    seen = np.zeros([int(b.max()) + 1 for b in B], bool)
    seen[tuple(B)] = True
    at = np.argwhere(seen)
    C = np.stack([a[0] + grid.h * ((at[:, k] + lo[k]) * BLOCK + (BLOCK - 1) / 2) for k, a in
                  enumerate((grid.xs, grid.ys, grid.zs))], 1)
    r = grid.h * BLOCK * 0.87
    near = np.concatenate(share(_near, [(C[i:i + PIECE], p, r) for i in range(0, len(C), PIECE)]), 1)
    number = np.zeros(seen.shape, np.int32)
    number[seen] = np.arange(len(at))         # argwhere and this go through the blocks in the same order
    block = number[tuple(B)]
    some = near.any(0)[block]
    m = _assign([(None, [])], tn, dict(p, features=[], clouds=None))
    if some.any():
        m[some] = _layers(P[some], tn[some], p, steep[some], near[:, block[some]], slim)
    return m


def generate(model, grid, p, log=print):
    fill = CODE[p["body"]["fill"]]
    depth = min(p["depth"], needed_depth(p) + grid.h)
    mat = np.zeros(grid.inside.shape, np.int8)
    mat[grid.inside] = fill
    counts = np.zeros(5)
    slim = _slim(grid, p)
    with crew(np.count_nonzero(grid.inside) > BIG):
        for idx in band_chunks(grid, depth, CHUNK):
            ii = np.unravel_index(idx, grid.inside.shape)
            P = np.stack([grid.xs[ii[0]], grid.ys[ii[1]], grid.zs[ii[2]]], 1)
            tn = grid.t.ravel()[idx] + grid.h / 2      # voxel-centre depth: the convention the stone presets were tuned with
            m = _by_blocks(P, ii, tn, grid, p, _steepness(grid, idx), slim)
            surf = (tn >= 0.3) & (tn < 0.45)
            counts += np.bincount(m[surf], minlength=5)[:5]
            mat.ravel()[idx] = m
    if p["min_piece"] > 0:
        merge_small_pieces(mat, grid, p, log)
    tot = max(counts.sum(), 1)
    log("just under the skin: " + ", ".join("%s %.0f%%" % (r, 100 * counts[CODE[r]] / tot) for r in ROLES if r != "clear"))
    return mat


def build_parts(model, grid, mat, p, log=print):
    """Earlier materials win (dark, accent, core, clear); the body fill takes whatever is left."""
    fill = CODE[p["body"]["fill"]]
    order = [k for k in (1, 4, 3, 2) if k != fill]
    return by_precedence(model, grid, mat, order, fill)
