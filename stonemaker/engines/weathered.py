"""Weathered stone engine: an old garden statue, pale grey with dark folds, rain streaks, fine cracks and small pits.

The only look that follows the model's shape. How closed-in each point of the surface is (how much of the space around
it is inside the model) says where dirt would gather, so folds of cloth and gaps between feathers come out dark and the
raised parts stay pale.

Roles (material codes): 1 dark (black), 2 clear (never used), 3 core (white), 4 accent (translucent grey).
The outside is always grey over white: a thin layer looks like pale stone, a thicker one like dirt. In folds, cracks and
pits there is black just behind the grey. Black comes to the surface only in the deepest creases, and less readily
on upright sides, where its strings show.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..noise import PermNoise
from ..parts import grow_out, mesh_of
from ..voxel import band_chunks, grow

ROLES = ["dark", "clear", "core", "accent"]
NEEDS_NEAREST = True
SURFACE_PATTERN = True             # the pattern is worked out on the surface and goes straight down from there
MIN_BODY = 0.1                     # mm3: the pits are small, but big enough to print
CODE = {r: i + 1 for i, r in enumerate(ROLES)}

PARAMS = {
    "skin":      (0.3, 0.2, 0.8, "mm", "Grey over the plain stone. Thicker makes the whole statue darker"),
    "folds":     (1.0, 0.0, 2.0, "", "How dark the folds and creases get"),
    "fold_size": (1.6, 0.6, 5.0, "mm", "Width of the folds that are darkened. Raise it for big, broad shapes"),
    "dirt":      (0.7, 0.0, 1.0, "", "Uneven grey patches over the whole surface"),
    "streaks":   (1.1, 0.0, 1.5, "", "Streaks running down the sides, as rain leaves them"),
    "cracks":    (0.45, 0.0, 1.0, "", "How many fine cracks and veins there are"),
    "crack_size": (24.0, 8.0, 80.0, "mm", "Distance between the main cracks"),
    "crack_width": (0.45, 0.3, 1.5, "mm", "Width of the main cracks at their widest"),
    "pits":      (0.3, 0.0, 1.0, "", "How many small dark pits there are"),
    "seed":      (7, 0, 9999, "", "Pattern seed"),
}

BLACK_TO = 1.8                     # mm: the black behind the grey reaches this deep everywhere, so that its underside is level.
                                   # Following the grey instead, it broke up into dozens of bits in some layers
HIDES = 1.3                        # mm of grey over which black and white behind it look much the same
EDGE = 0.42                        # how closed-in a fold is where its black starts
FADE = 1.3                         # mm: how far out from the black the grey fades to pale stone
LEAST = 0.45                       # mm: black narrower than this within a level isn't printed, nor are gaps in it
LINE = 2.0                         # mm: unless they are part of a fold at least this tall
SPECK = 0.35                       # mm2: nor are black spots smaller than this
FIELD = 0.3                        # mm: grid the shape is measured on
SCALES = (0.28, 0.44, 1.0, 2.2)    # the shape is looked at over these distances, times fold_size
PIT_CELL = 1.5                     # mm: one possible pit per cube of this size


def _on(p, key):
    return bool(p[key] and p[key] > 0)


def used_roles(p):
    """The roles this recipe actually prints."""
    dark = any(_on(p, k) for k in ("folds", "cracks", "pits")) or bool(p.get("keep_clear"))
    return (["dark"] if dark else []) + ["core", "accent"]


# ---------- the shape ----------
class Shape:
    """How closed-in the surface is: the share of the space around a point that is inside the model, near and far.
    Flat is 0.5, a groove is more, an edge is less."""

    def __init__(self, grid, fold_size):
        f = max(1, int(round(FIELD / grid.h)))
        pad = int(np.ceil(2.5 * SCALES[-1] * fold_size / (f * grid.h))) + 1
        n = [int(np.ceil(s / f)) for s in grid.inside.shape]
        cells = np.zeros([k + 2 * pad for k in n], np.float32)
        full = np.zeros([k * f for k in n[1:]], np.float32)
        for i in range(n[0]):                                      # averaged over blocks, a slab at a time
            s = grid.inside[i * f:(i + 1) * f]
            full[:] = 0
            full[:s.shape[1], :s.shape[2]] = s.sum(0)
            cells[pad + i, pad:pad + n[1], pad:pad + n[2]] = full.reshape(n[1], f, n[2], f).sum((1, 3)) / f ** 3
        self.h = f * grid.h
        self.origin = grid.origin + (f - 1) / 2 * grid.h - pad * self.h
        self.near = [ndimage.gaussian_filter(cells, max(s * fold_size / self.h, 0.8), truncate=3) for s in SCALES]

    def _q(self, P):
        return ((np.asarray(P, float) - self.origin) / self.h).T

    def at(self, P):
        q = self._q(P)
        return [ndimage.map_coordinates(c, q, order=1, mode="nearest") for c in self.near]

    def normals(self, P):
        """Which way the surface faces, smoothed over about a millimetre."""
        q, g = self._q(P), []
        for a in range(3):
            d = np.zeros((3, 1))
            d[a] = 1
            g.append(ndimage.map_coordinates(self.near[1], q - d, order=1, mode="nearest")
                     - ndimage.map_coordinates(self.near[1], q + d, order=1, mode="nearest"))
        g = np.stack(g, 1)
        return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)


def _fold(c):
    """0 on flat and raised parts, 1 and over in deep folds; and how raised a point is, 0-1."""
    c0, c1, c2, c3 = c
    f = np.maximum.reduce([np.clip((c0 - 0.53) / 0.14, 0, 1.3), np.clip((c1 - 0.51) / 0.15, 0, 1.4),
                           np.clip((c2 - 0.50) / 0.17, 0, 1.4)])
    f = 0.6 * f + 0.4 * np.clip((c1 + c2 - 1.0) / 0.3, 0, 1.3) + 0.15 * np.clip((c3 - 0.56) / 0.2, 0, 1)
    return f, np.clip((0.42 - np.minimum(c1, c2)) / 0.15, 0, 1)


def _surface_points(model, spacing=0.22):
    """Points spread over the model's real surface (the same ones every time)."""
    import trimesh.sample
    m = model.to_mesh()
    tm = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)
    n = int(np.clip(tm.area / spacing ** 2, 2000, 6e6))
    return np.asarray(trimesh.sample.sample_surface(tm, n, seed=1)[0])


# ---------- the pattern ----------
class Pattern:
    """Works out, for points on the surface, how deep the grey goes and whether there is black behind it."""

    def __init__(self, model, grid, p):
        self.p, self.shape = p, Shape(grid, float(p["fold_size"]))
        self.nz = PermNoise(int(p["seed"]))
        self.rng = np.random.default_rng(int(p["seed"]))
        bb = np.asarray(model.bounding_box(), float)
        self.lo, self.hi = bb[:3] - 2, bb[3:] + 2
        self.nets = [self._net(*n) for n in ((p["crack_size"], 1.0, 1.0), (p["crack_size"] * 0.46, 0.45, 0.78))]
        self.pits = self._pits() if _on(p, "pits") else None
        self.rims = self._rims(model) if _on(p, "folds") or p.get("keep_clear") else None

    def _rims(self, model):
        """Where the black of the folds is, as points, to fade the grey out around it."""
        P = _surface_points(model, 0.3)
        k = np.concatenate([self._crease(P[i:i + 200_000])[0] > EDGE for i in range(0, len(P), 200_000)])
        return (cKDTree(P[k]), self.shape.normals(P[k])) if k.any() else None

    def _crease(self, P, c=None):
        """How much of a fold a point is in, which decides the black; and how much of the pattern painting leaves there,
        0-1, and the share of painted white."""
        p = self.p
        fold, raised = _fold(self.shape.at(P) if c is None else c)
        keep, white, rich = 1.0, 0.0, 0.0
        if p.get("keep_clear"):
            from ..paint import fields
            kc, white, rich = fields(P, p["keep_clear"])
            keep = 1 - np.maximum(kc, white)
        return (p["folds"] * fold - 0.12 * raised + 0.08 * self.nz.fbm(P / 1.6 + 9, 3)) * keep + 0.8 * rich, keep, white

    def _net(self, size, share, width):
        """Cracks are the walls between warped cells; `share` of the main veins' amount and width for this net."""
        lo, hi = self.lo - 2.5 * size, self.hi + 2.5 * size
        n = max(8, int(np.prod(hi - lo) / size ** 3))
        return size, share, width, cKDTree(self.rng.uniform(lo, hi, (n, 3)) * (1, 1, 0.72)), self.rng.uniform(0, 90)

    def _cracks(self, P, N, net, keep):
        """True on the cracks. Each wall is there in some stretches only, and thins to nothing at its ends."""
        size, share, width, tree, s = net
        fbm, half = self.nz.fbm, self.p["crack_width"] / 2 * width

        def warped(Q):
            U = Q + np.stack([fbm(Q / (size * 0.55) + s + k, 3) for k in (1.3, 5.1, 9.7)], 1) * size * 0.42
            return U * (1, 1, 0.72)

        U = warped(P)
        dd, i = tree.query(U, k=2, workers=-1)
        far = np.linalg.norm(tree.data[i[:, 0]] - tree.data[i[:, 1]], axis=1)
        wall = (dd[:, 1] ** 2 - dd[:, 0] ** 2) / (2 * far)
        a, b = i.min(1).astype(np.int64), i.max(1).astype(np.int64)
        out = np.zeros(len(P), bool)
        near = np.flatnonzero((((a * 7919 + b * 104729) % 1000) / 1000.0 < self.p["cracks"] * share) & (wall < 3 * half))
        if not len(near):
            return out
        P, N, wall, far = P[near], N[near], wall[near], far[near]
        A, B = tree.data[i[near, 0]], tree.data[i[near, 1]]
        # how fast the distance to the wall grows along the surface: a wall that runs nearly level with the surface
        # would otherwise come out as a wide blotch instead of a line
        t1 = np.cross(N, np.where(np.abs(N[:, 2:]) < 0.8, [[0.0, 0, 1]], [[1.0, 0, 0]]))
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True) + 1e-9
        slope = 0.0
        for t in (t1, np.cross(N, t1)):
            Q = warped(P + 0.2 * t)
            slope = slope + ((((Q - B) ** 2).sum(1) - ((Q - A) ** 2).sum(1)) / (2 * far) - wall) ** 2 / 0.04
        slope = np.sqrt(slope)
        thick = half * np.clip(0.55 + 1.6 * fbm(P / (size * 0.6) + s + 20, 2), 0, 1) * (keep if np.ndim(keep) == 0 else keep[near])
        out[near] = (slope > 0.4) & (thick > 0.08) & (wall < thick * slope)
        return out

    def _pits(self):
        """Centres and sizes of the pits: clustered, and more of them where the surface is rough, as on feathers."""
        rng, lo, hi = self.rng, self.lo, self.hi
        ctr, rad = [], []
        for _ in range(max(1, int(np.ceil(np.prod(hi - lo) / PIT_CELL ** 3 / 1e6)))):
            n = int(min(1e6, np.prod(hi - lo) / PIT_CELL ** 3)) + 1
            Q, u, r = rng.uniform(lo, hi, (n, 3)), rng.random(n), rng.random(n)
            c = self.shape.at(Q)
            near = np.abs(c[1] - 0.5) < 0.45                       # only the ones close to the surface matter
            Q, u, r, c = Q[near], u[near], r[near], c[3][near]
            much = np.clip(0.5 + 1.7 * self.nz.fbm(Q / 9.0 + 11, 3), 0, 1) + 0.5 * np.clip((np.abs(c - 0.5) - 0.12) / 0.2, 0, 1)
            k = u < much * self.p["pits"]
            ctr.append(Q[k])
            rad.append(0.34 + 0.45 * r[k] ** 2.5)                  # mostly small, now and then a bigger one
        ctr, rad = np.concatenate(ctr), np.concatenate(rad)
        ok = np.ones(len(ctr), bool)
        if len(ctr):                                               # never close together, which looks like a row of dots
            for a, b in cKDTree(ctr).query_pairs(3.2, output_type="ndarray"):
                if ok[a] and ok[b]:
                    ok[a if rad[a] < rad[b] else b] = False
        if len(ctr) and _on(self.p, "cracks"):                     # nor on a crack, which they would make lumpy
            N = self.shape.normals(ctr)
            for o in np.vstack([np.zeros(3), np.eye(3), -np.eye(3)]) * 0.8:
                for net in self.nets:
                    ok &= ~self._cracks(ctr + o, N, net, 1.0)
        ctr, rad = ctr[ok], rad[ok]
        return (cKDTree(ctr), rad) if len(ctr) else None

    def __call__(self, P, c=None):
        """At surface points P: depth of the grey in mm, the same without the cracks and pits, black behind it or not,
        and that for the folds alone. c: the shape there, if known."""
        n = 200_000
        if len(P) > n:
            parts = [self(P[i:i + n], None if c is None else [x[i:i + n] for x in c]) for i in range(0, len(P), n)]
            return tuple(np.concatenate(x) for x in zip(*parts))
        P, p, fbm = np.asarray(P, float), self.p, self.nz.fbm
        N = self.shape.normals(P)
        crease, keep, white = self._crease(P, c)
        # dirt and streaks only ever thicken the grey: with black behind them they look like spilt paint
        dirt = np.clip(1.3 * fbm(P / 17.0 + 31, 3) + 0.35 * fbm(P / 14.0 + 3, 4), -0.3, 1)
        run = 0.55 * fbm(P / (2.2, 2.2, 22.0) + 5, 3) + 0.75 * fbm(P / (5.0, 5.0, 38.0) + 15, 3)
        side = np.clip((0.85 - np.abs(N[:, 2])) / 0.2, 0, 1)
        s = crease + keep * (p["dirt"] * dirt + p["streaks"] * np.clip(run, -0.05, 1) * side + 0.12 * np.clip(-N[:, 2], 0, 1))
        k = p["skin"] / 0.3
        d = np.interp(s, [0, 0.15, 0.45, 0.9], [0.3, 0.42, 0.9, 1.2])
        # into a fold the grey first thickens, until it hides what is behind it, and only there does the black start. From
        # there on the grey thins out again over the black, so the fold darkens bit by bit and its edge doesn't show
        d = np.maximum(d, np.interp(crease, [0.0, 0.12, 0.27, EDGE], [0.3, 0.42, 0.8, HIDES]))
        if self.rims:
            r, i = self.rims[0].query(P, distance_upper_bound=FADE, workers=-1)
            j = np.flatnonzero(np.isfinite(r))
            j = j[(N[j] * self.rims[1][i[j]]).sum(1) > -0.3]      # not through a thin part from its other side
            fade = np.interp(r[j], [0.15, 0.45 * FADE, FADE], [HIDES, 0.75, 0.3])
            d[j] = np.maximum(d[j], 0.3 + (fade - 0.3) * (keep if np.ndim(keep) == 0 else keep[j]))
        dark = crease > EDGE
        d = np.where(dark, np.interp(crease, [EDGE, 0.54, 0.70, 0.86], [HIDES, 0.9, 0.5, 0.3]), d)
        d0, folds, marks = d, dark, np.zeros(len(P), bool)
        if _on(p, "cracks"):
            for net in self.nets:
                marks |= self._cracks(P, N, net, keep)
        d = np.where(marks & ~dark, np.clip(d, 0.4, 0.5), d)
        if self.pits:
            tree, rad = self.pits
            near, i = tree.query(P, k=min(3, len(rad)), workers=-1)
            i = i.reshape(len(P), -1)
            pit = (near.reshape(len(P), -1) - rad[i] * np.reshape(keep, (-1, 1))).min(1) + 0.35 * fbm(P / 0.7 + 47, 2) + 0.4 * fbm(P / 1.5 + 63, 2) < 0
            pit &= np.asarray(keep) > 0.3
            d = np.where(pit & ~dark, 0.4, d)
            marks |= pit
        dark = dark | marks
        d, d0 = d * k * (1 - white), d0 * k * (1 - white)
        # black at the surface, or a grey too thin to print
        bare = (crease > 1.0 + 0.2 * np.clip((0.9 - np.abs(N[:, 2])) / 0.3, 0, 1)) | (d < 0.12)
        return tuple(np.where(bare, 0.0, x).astype(np.float32) for x in (d, d0)) + (dark, folds)


def black_to(p):
    return BLACK_TO * max(p["skin"] / 0.3, 0.7)


def assign(d, dark, t, deep=BLACK_TO):
    """Materials at depth t (mm) below surface points where the grey is d deep. deep: where the black ends."""
    m = np.full(len(d), CODE["core"], np.int8)
    m[dark & (t < deep)] = CODE["dark"]
    m[t < d] = CODE["accent"]
    return m


def preview_sampler(model, grid, p, log=print):
    """For the preview: the pattern at each point shown, and the layers under it at any depth."""
    return Pattern(model, grid, p), (lambda pat, t: assign(pat[0], pat[2], t, black_to(p)))


def _tidy(d, d0, dark, folds, ii, h):
    """Even out the edges of the folds and take out black spots too small to print well: each separate bit is a start, a
    stop and a string of black across pale stone. ii: the surface voxels' grid indices. The rest as Pattern returns it."""
    lo = [int(i.min()) - 1 for i in ii]
    at = tuple(i - o for i, o in zip(ii, lo))
    here = np.zeros([int(i.max()) + 2 for i in at], np.float32)
    here[at] = 1

    def even(x, s):
        v = np.zeros(here.shape, np.float32)
        v[at] = x
        return ndimage.gaussian_filter(v, s / h, truncate=3)[at] > 0.5 * ndimage.gaussian_filter(here, s / h, truncate=3)[at]

    def pieces(x, near):
        v = np.zeros(here.shape, bool)
        v[at] = x
        lab, n = ndimage.label(v, structure=near)
        return lab[at], n

    level = np.zeros((3, 3, 3), bool)
    level[:, :, 1] = True                    # joined at the same height only: that is how a layer sees it
    new = even(folds, 0.15)
    for black in (True, False):
        lab, n = pieces(new == black, level)
        short = np.ones(n + 1, bool)
        short[0] = False
        for c in (at[0], at[1]):
            a, b = np.full(n + 1, 1 << 30), np.full(n + 1, -1)
            np.minimum.at(a, lab, c)
            np.maximum.at(b, lab, c)
            short &= (b - a + 1) * h < LEAST
        thin = short[lab]
        if black:
            # a long, narrow fold is one line: dropping its thinnest stretches printed it as a row of dashes, so
            # those are kept and made a little wider instead
            whole, k = pieces(new, np.ones((3, 3, 3), bool))
            a, b = np.full(k + 1, 1 << 30), np.full(k + 1, -1)
            np.minimum.at(a, whole, at[2])
            np.maximum.at(b, whole, at[2])
            line = thin & (((b - a + 1) * h >= LINE)[whole])
            v = np.zeros(here.shape, bool)
            v[at] = line
            wider = ndimage.binary_dilation(v, level, iterations=max(1, int(round(0.1 / h))))[at]
            new = (new & ~(thin & ~line)) | wider
        else:
            new = new | thin
    marks = dark & ~folds & ~new
    lab, n = pieces(new | marks, np.ones((3, 3, 3), bool))
    small = np.bincount(lab, minlength=n + 1) * h * h < SPECK * 1.3
    small[0] = False
    new, marks = new & ~small[lab], marks & ~small[lab]
    bare = even(d0 < 0.12, 0.3) & new        # black right at the surface: a ragged edge prints as saw teeth
    d0 = np.where(new & ~folds, np.clip(d0, 0.3, HIDES), np.where(d0 < 0.12, 0.3, d0))
    return np.where(bare, 0.0, np.where(marks, np.maximum(d, 0.3), d0)).astype(np.float32), new | marks


def generate(model, grid, p, log=print):
    pat = Pattern(model, grid, p)
    shell = np.flatnonzero(grow(grid.inside) & ~grid.inside)       # surface voxels: just outside the model
    ii = np.unravel_index(shell, grid.inside.shape)
    SP = np.stack([grid.xs[ii[0]], grid.ys[ii[1]], grid.zs[ii[2]]], 1)
    # their centres are up to a voxel off the real surface, which would pass for a groove or an edge: so the shape is
    # measured at points on the surface itself and carried over
    S = _surface_points(model)
    c = np.stack(pat.shape.at(S), 1)
    r, i = cKDTree(S).query(SP, k=4, workers=-1)
    w = 1 / (r + 0.05)
    w /= w.sum(1, keepdims=True)
    c = list((c[i] * w[:, :, None]).sum(1).T)
    del S, r, i, w
    d, d0, dark, folds = pat(SP, c)
    white = np.zeros(len(d))
    if p.get("keep_clear"):
        from ..paint import fields
        white = fields(SP, p["keep_clear"])[1]
    bare = d < 0.12
    d, dark = _tidy(d, d0, dark, folds, ii, grid.h)
    d = np.where(bare & (white > 0.6), 0.0, d)           # painted white stays white right up to the surface
    del ii
    log("surface: plain %.0f%%, dirt %.0f%%, folds, cracks and pits %.0f%%"
        % tuple(100 * x.mean() for x in (~dark & (d < 0.5), ~dark & (d >= 0.5), dark)))
    mat = np.zeros(grid.inside.shape, np.int8)
    mat[grid.inside] = CODE["core"]
    deep = black_to(p)
    deepest = max(float(d.max(initial=0)), deep if dark.any() else 0) + grid.h
    for idx in band_chunks(grid, deepest, 4_000_000):
        j = np.minimum(np.searchsorted(shell, grid.idx.ravel()[idx]), len(shell) - 1)
        mat.ravel()[idx] = assign(d[j], dark[j], grid.t.ravel()[idx], deep)
    return mat


def build_parts(model, grid, mat, p, log=print):
    """Black first, then the grey, which also takes any sliver between the two; white is the rest."""
    import manifold3d as mf
    parts = {2: mf.Manifold()}
    m = mat == CODE["dark"]
    dark = (mesh_of([grow_out(m, grid.inside)], grid, sigma=0.5, min_vox=1, open_=False) ^ model) if m.sum() > 50 else mf.Manifold()
    dark = mf.Manifold.compose([b for b in dark.decompose() if b.volume() > MIN_BODY])     # smaller ones become grey or white
    a = mat == CODE["accent"]
    a |= grow(a) & m
    del m
    grey = (mesh_of([grow_out(a, grid.inside)], grid, sigma=0.5, min_vox=1, open_=False) ^ model) - dark
    parts.update({1: dark, 4: grey, 3: model - dark - grey})
    return parts
