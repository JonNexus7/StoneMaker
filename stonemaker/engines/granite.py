"""Granite engine: 3D crystal grains (power-weighted Voronoi), each grain a mineral with its own layering,
plus small angular biotite flakes.

Roles (material codes): 1 flake (black), 2 clear (natural), 3 core (white), 4 accent (translucent grey).
Minerals: chalky feldspar (core at the surface), glassy feldspar (thin clear over core),
quartz (thin accent then clear), biotite flakes (dark, optionally under a thin clear skin).
"""
import numpy as np
from scipy.spatial import cKDTree

from ..noise import hash_noise as vn
from ..parts import by_precedence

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
    "layers": ({
        "chalky": [],
        "glassy": [["clear", 0.0, 0.5]],
        "quartz": [["accent", 0.0, 0.5], ["clear", 0.5, 1.1]],
        "biotite": [["clear", 0.0, 0.4], ["flake", 0.4, 1.4]],
    }, None, None, "", "Layers of each mineral from the surface down: [role, from_mm, to_mm]"),
}


CHUNK = 2_000_000          # points worked on at once: keeps memory flat however big the model is


def generate(model, grid, p, log=print):
    G, FL, seed = p["grain"], p["flake"], int(p["seed"])
    rng = np.random.default_rng(seed)
    lo, hi = grid.lo, grid.hi
    # grains and flakes are decided once for the whole model (same random sequence as always) ...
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
    # ... then the voxels near the surface are labelled a chunk at a time
    mat = np.zeros(grid.inside.shape, np.int8)
    mat[grid.inside] = CODE["core"]
    deepest = max([z1 for layers in p["layers"].values() for _, _, z1 in layers] + [0.0])
    flat = np.flatnonzero(grid.inside & (grid.t < min(p["depth"], deepest + grid.h)))   # deeper is all core
    counts = np.zeros(4)
    for c0 in range(0, len(flat), CHUNK):
        idx = flat[c0:c0 + CHUNK]
        ii = np.unravel_index(idx, grid.inside.shape)
        P = np.stack([grid.xs[ii[0]], grid.ys[ii[1]], grid.zs[ii[2]]], 1)
        dd, nn = tree.query(P, k=6)
        C = cls[nn[np.arange(len(P)), np.argmin(dd ** 2 - w[nn], 1)]]
        if flakes is not None:
            _, bi = flakes[0].query(P)
            C = np.where(flakes[1][bi], 3, C)
        tn = grid.t.ravel()[idx] + grid.h / 2          # voxel-centre depth: the convention the stone presets were tuned with
        m = np.full(len(P), CODE["core"], np.int8)
        for k, name in enumerate(("chalky", "glassy", "quartz", "biotite")):
            for role, z0, z1 in p["layers"].get(name, []):
                m[(C == k) & (tn >= z0) & (tn < z1)] = CODE[role]
        counts += np.bincount(C[tn < grid.h * 1.6], minlength=4)[:4]
        mat.ravel()[idx] = m
    tot = max(counts.sum(), 1)
    log("surface: chalky %.0f%%, glassy %.0f%%, quartz %.0f%%, biotite %.0f%%" % tuple(100 * counts / tot))
    return mat


def build_parts(model, grid, mat, p, log=print):
    return by_precedence(model, grid, mat, order=[1, 4, 2], fill=3, sigma=0.5)
