"""Granite engine: 3D crystal grains (power-weighted Voronoi), each grain a mineral with its own layering,
plus small angular biotite flakes.

Roles (material codes): 1 flake (black), 2 clear (uncoloured), 3 core (white), 4 accent (translucent grey).
Minerals: chalky feldspar (core at the surface), glassy feldspar (thin clear over core),
quartz (thin accent then clear), biotite flakes (dark, optionally under a thin clear skin).
"""
import numpy as np
from scipy.spatial import cKDTree

from ..noise import hash_noise as vn
from ..parts import by_precedence
from ..voxel import band_chunks

ROLES = ["flake", "clear", "core", "accent"]
NEEDS_NEAREST = False
CODE = {r: i + 1 for i, r in enumerate(ROLES)}

PARAMS = {
    "grain":     (2.0, 0.8, 8.0, "mm", "Main crystal size"),
    "flake":     (1.0, 0.4, 4.0, "mm", "Biotite flake size"),
    "flake_share": (0.12, 0.0, 0.4, "", "Share of the surface that is biotite"),
    "chalky":    (0.30, 0.0, 1.0, "", "Share of main grains that are chalky feldspar"),
    "glassy":    (0.25, 0.0, 1.0, "", "Share of main grains that are glassy feldspar (the rest are quartz)"),
    "cluster":   (0.18, 0.0, 1.0, "", "How much grains of a kind clump together"),
    "seed":      (1, 0, 9999, "", "Pattern seed"),
    "depth":     (3.0, 2.0, 6.0, "mm", "Depth down to which layers are drawn (deeper is core)"),
    "wall":      (0.45, 0.0, 1.2, "mm", "Clear wall over everything: smooths the surface and adds a sheen, slightly "
                  "muting the colours. 0 turns it off, but then every grain is its own island at the surface and the "
                  "print feels rough, though it still looks good"),
    "layers": ({
        "chalky": [],
        "glassy": [["clear", 0.0, 0.5]],
        "quartz": [["accent", 0.0, 0.5], ["clear", 0.5, 1.1]],
        "biotite": [["clear", 0.0, 0.4], ["flake", 0.4, 1.4]],
    }, None, None, "", "Layers of each mineral from the surface down: [role, from_mm, to_mm]"),
}


CHUNK = 2_000_000          # points worked on at once: keeps memory flat however big the model is


def _grains(lo, hi, p):
    """Grains and flakes for the whole model box (same random sequence as always)."""
    G, FL, seed = p["grain"], p["flake"], int(p["seed"])
    rng = np.random.default_rng(seed)
    ax = [np.arange(lo[i] - G, hi[i] + G, G) for i in range(3)]
    S = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    S = S + rng.uniform(-0.5, 0.5, S.shape) * G
    w = rng.uniform(0, 0.5, len(S)) * G ** 2                 # power weights: some grains grow larger
    tree = cKDTree(S)
    clu = vn(S / (G * 3.0), 5.0 + seed)
    c = p["cluster"]
    u = rng.uniform(0, 1, len(S)) * (1 - c) + (clu + 0.5) * c
    r = np.empty(len(S))
    r[np.argsort(u)] = np.arange(len(S)) / len(S)
    a = min(p["chalky"], 1.0)
    b = min(p["chalky"] + p["glassy"], 1.0)
    cls = np.where(r < a, 0, np.where(r < b, 1, 2))           # 0 chalky, 1 glassy, 2 quartz
    flakes = None
    if p["flake_share"] > 0:
        n = int(np.prod(hi - lo + 2) / FL ** 3)
        Sb = rng.uniform(lo - 1, hi + 1, (max(n, 1), 3))
        czb = vn(Sb / (G * 0.55), 41.0 + seed) + 0.35 * (rng.uniform(0, 1, len(Sb)) - 0.5)
        pick = czb > np.quantile(czb, 1 - min(1.0, p["flake_share"] * 1.15))
        flakes = (cKDTree(Sb), pick)
    return tree, w, cls, flakes


def _minerals(grains, P, ids=False):
    """Which mineral (0 chalky, 1 glassy, 2 quartz, 3 biotite) each point lies in; with ids, also which grain or flake
    (a number of its own for each)."""
    tree, w, cls, flakes = grains
    dd, nn = tree.query(P, k=6)
    g = nn[np.arange(len(P)), np.argmin(dd ** 2 - w[nn], 1)]
    C = cls[g]
    if ids:
        gid = g.astype(np.int64)
    if flakes is not None:
        _, bi = flakes[0].query(P)
        if ids:
            gid = np.where(flakes[1][bi], len(cls) + bi, gid)
        C = np.where(flakes[1][bi], 3, C)
    return (C, gid) if ids else C


def _plain(C, gid, P, p):
    """Painting, whole grains at a time (each grain has its own fixed random number, so at part strength that share
    of the grains changes and the area stays granite):
    keep clear: quartz and biotite become the recipe's main feldspar (chalky or glassy, whichever there is more of);
    white: every other mineral becomes the white chalky feldspar;
    rich: the feldspars become black biotite."""
    from ..paint import KEY, fields
    if not p.get(KEY):
        return C
    F = fields(P, p[KEY])
    if not F.any():
        return C
    u = ((gid * 2654435761 + 97) % 4294967296) / 4294967296.0
    C0, C = C, C.copy()
    C[(u < F[0]) & (C0 >= 2)] = 0 if p["chalky"] >= p["glassy"] else 1
    C[(u < F[1]) & (C0 != 0)] = 0
    C[(u < F[2]) & (C0 <= 1)] = 3
    return C


def layers(p):
    """Each mineral's layers with the clear wall on top: every mineral starts with at least `wall` mm of clear, and
    whatever was there is pushed down by the difference. One continuous loop of clear at the surface prints smooth;
    without it each grain is a separate island with its own starts, stops and tool-change ooze."""
    w = float(p.get("wall") or 0.0)
    out = {}
    for name, L in p["layers"].items():
        L = [list(x) for x in L]
        if w <= 0:
            out[name] = L
        elif L and L[0][0] == "clear" and L[0][1] == 0:
            shift = max(L[0][2], w) - L[0][2]
            out[name] = [["clear", 0.0, L[0][2] + shift]] + [[r, a + shift, b + shift] for r, a, b in L[1:]]
        else:
            out[name] = [["clear", 0.0, w]] + [[r, a + w, b + w] for r, a, b in L]
    return out


def _assign(C, tn, p):
    m = np.full(len(C), CODE["core"], np.int8)
    stacks = layers(p)
    for k, name in enumerate(("chalky", "glassy", "quartz", "biotite")):
        for role, z0, z1 in stacks.get(name, []):
            m[(C == k) & (tn >= z0) & (tn < z1)] = CODE[role]
    return m


def needed_depth(p):
    return max([z1 for L in layers(p).values() for _, _, z1 in L] + [0.0])


def used_roles(p):
    """The roles this recipe actually prints."""
    used = {"core"} | {role for L in layers(p).values() for role, _, _ in L}
    return [r for r in ROLES if r in used]


def sampler(model, p, grid=None):
    """Material at any points and depths, without a voxel grid (used by the preview)."""
    bb = np.asarray(model.bounding_box(), float)
    grains = _grains(bb[:3], bb[3:], p)
    return (lambda P: _plain(*_minerals(grains, P, ids=True), P, p)), (lambda C, tn: _assign(C, tn, p))


def generate(model, grid, p, log=print):
    grains = _grains(grid.lo, grid.hi, p)
    # ... then the voxels near the surface are labelled a chunk at a time
    mat = np.zeros(grid.inside.shape, np.int8)
    mat[grid.inside] = CODE["core"]
    deepest = needed_depth(p)
    counts = np.zeros(4)
    for idx in band_chunks(grid, min(p["depth"], deepest + grid.h), CHUNK):   # deeper is all core
        ii = np.unravel_index(idx, grid.inside.shape)
        P = np.stack([grid.xs[ii[0]], grid.ys[ii[1]], grid.zs[ii[2]]], 1)
        tn = grid.t.ravel()[idx] + grid.h / 2          # voxel-centre depth: the convention the stone presets were tuned with
        C = _plain(*_minerals(grains, P, ids=True), P, p)
        m = _assign(C, tn, p)
        counts += np.bincount(C[tn < grid.h * 1.6], minlength=4)[:4]
        mat.ravel()[idx] = m
    tot = max(counts.sum(), 1)
    log("surface: chalky %.0f%%, glassy %.0f%%, quartz %.0f%%, biotite %.0f%%" % tuple(100 * counts / tot))
    return mat


def build_parts(model, grid, mat, p, log=print):
    return by_precedence(model, grid, mat, order=[1, 4, 2], fill=3, sigma=0.5)
