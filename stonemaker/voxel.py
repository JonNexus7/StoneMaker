"""Mesh loading, voxelisation and depth below the surface."""
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import manifold3d as mf
import numpy as np
import trimesh
from scipy import ndimage


# manifold3d 4 raises ManifoldError for a bad mesh; earlier versions return an object with an error status
_MANIFOLD_ERRORS = (getattr(mf, "ManifoldError", ValueError),)


def _build(V, F):
    """A Manifold from vertices and faces, or None if they don't form a closed solid (any manifold3d version)."""
    try:
        m = mf.Manifold(mf.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(F, np.uint32)))
    except _MANIFOLD_ERRORS:
        return None
    return m if m.status() == mf.Error.NoError else None


def to_manifold(V, F):
    m = _build(V, F)
    if m is None:
        raise ValueError("mesh is not a closed, manifold solid; repair it first")
    return m


class ModelError(ValueError):
    """The file can't be turned into one closed solid, even after repair."""


def _try_manifold(V, F):
    m = _build(V, F)
    if m is not None and m.volume() < 0:
        m = _build(V, np.asarray(F)[:, ::-1])
    return m if m is not None and m.volume() > 0 else None


def _repaired(tm, log):
    """Common fixes: weld split vertices, drop broken and duplicate triangles, fill small holes, fix facing."""
    import warnings
    tm = tm.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tm.merge_vertices(digits_vertex=5)
        tm.update_faces(tm.nondegenerate_faces())
        tm.update_faces(tm.unique_faces())
        tm.remove_unreferenced_vertices()
        trimesh.repair.fill_holes(tm)
        trimesh.repair.fix_normals(tm)
    log("repaired the mesh: welded vertices, removed bad triangles, filled holes")
    return tm


MOST_PATCHED = 0.02          # share of the surface that patches may add: more than this isn't a repair, it's guessing


def _patched(tm, log):
    """The mesh with every remaining gap closed, or None if that would take more than small patches.

    Each triangle side must meet one running the opposite way. The sides left over always form closed loops (even where
    three triangles share an edge, which hole filling gives up on), so each loop gets a patch of its own."""
    V, F = np.asarray(tm.vertices, float), np.asarray(tm.faces, np.int64)
    E = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    n = len(V)
    key, count = np.unique(E[:, 0] * n + E[:, 1], return_counts=True)
    back = (key % n) * n + key // n
    at = np.minimum(np.searchsorted(key, back), len(key) - 1)
    left = count - np.where(key[at] == back, count[at], 0)
    left = np.repeat(key, np.maximum(left, 0))
    if not len(left) or len(left) > 20_000:
        return None
    follow = {}
    for k in left:                                   # a patch runs each loop the other way round
        follow.setdefault(int(k % n), []).append(int(k // n))
    extra, faces = [], []
    while follow:
        path = [next(iter(follow))]
        seen = {path[0]: 0}
        while path:
            nxt = follow.get(path[-1])
            if not nxt:
                return None
            v = nxt.pop()
            if not nxt:
                del follow[path[-1]]
            if v not in seen:
                seen[v] = len(path)
                path.append(v)
                continue
            loop = path[seen[v]:]                    # back where it has been: that much is one closed loop
            for u in loop[1:]:
                del seen[u]
            del path[seen[v] + 1:]
            if len(loop) == 3:
                faces.append(loop)
            elif len(loop) > 3:
                c = n + len(extra)
                extra.append(V[loop].mean(0))
                faces += [[a, b, c] for a, b in zip(loop, loop[1:] + loop[:1])]
            if len(path) == 1 and path[0] not in follow:
                break
    if not faces:
        return None
    V = np.vstack([V] + [np.asarray(extra)] * bool(extra))
    new = trimesh.Trimesh(V, np.asarray(faces), process=False)
    if new.area > MOST_PATCHED * tm.area:
        return None
    log("closed small gaps in the mesh that ordinary repair missed (%d triangles)" % len(faces))
    return trimesh.Trimesh(V, np.vstack([F, faces]), process=False)


def _check_reachable(path):
    """Say plainly why a file can't be read: the mesh reader only says that its name "is not a file"."""
    try:
        with open(path, "rb") as f:
            f.read(1)
    except PermissionError:
        raise ModelError("the file can't be read: this account isn't allowed to open it, or another program has it locked") from None
    except OSError as e:
        raise ModelError("the file can't be reached (%s)" % (e.strerror or e)) from None


def load_model(path, scale=1.0, log=lambda *a: None):
    """Load an STL/OBJ/3MF/PLY as one closed solid, scaled, resting on z=0.

    Meshes with small faults (split vertices, gaps, flipped triangles) are repaired. A file with several bodies,
    such as a multi-part 3MF, is merged into one solid. Raises ModelError if nothing works."""
    _check_reachable(path)
    tm = trimesh.load(path, force="mesh")
    if tm is None or len(getattr(tm, "faces", [])) == 0:
        raise ModelError("the file has no triangles StoneMaker can read")
    tm.vertices = np.asarray(tm.vertices, np.float64) * scale
    tm.vertices[:, 2] -= tm.vertices[:, 2].min()
    model = _try_manifold(tm.vertices, tm.faces)
    if model is None:
        fixed = _repaired(tm, log)
        model = _try_manifold(fixed.vertices, fixed.faces)
        if model is None:
            patched = _patched(fixed, log)
            if patched is not None:
                model = _try_manifold(patched.vertices, patched.faces)
        if model is None:                                     # several bodies, each closed but touching or overlapping
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bodies = [_try_manifold(b.vertices, b.faces) for b in fixed.split(only_watertight=False)]
            if bodies and all(b is not None for b in bodies):
                model = mf.Manifold.batch_boolean(bodies, mf.OpType.Add)
                log("merged %d separate bodies into one solid" % len(bodies))
    if model is None or model.volume() <= 0:
        raise ModelError("this model isn't one closed, watertight solid, and automatic repair couldn't fix it")
    parts = model.decompose()
    if len(parts) > 1:                                        # separate shells may overlap or touch: make one solid
        model = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
        log("joined %d separate shells into one solid" % len(parts))
    return model


@dataclass
class Grid:
    h: float                      # voxel size, mm
    xs: np.ndarray
    ys: np.ndarray
    zs: np.ndarray
    inside: np.ndarray            # bool voxels inside the model
    t: np.ndarray                 # depth below the nearest surface, mm (0 outside)
    lo: np.ndarray
    hi: np.ndarray
    idx: np.ndarray = field(default=None, repr=False)   # flat index of the nearest outside voxel (surface point)

    @property
    def origin(self):
        return np.array([self.xs[0], self.ys[0], self.zs[0]])


def rasterize(polys, xs, ys):
    """Even-odd fill of closed polygons onto the grid of pixel centres xs x ys, vectorised.

    For each row, every edge crossing it toggles the pixels to its right; a running count along x then gives
    inside (odd) and outside (even). Holes and nested islands come out right without knowing which is which.
    """
    nx, ny = len(xs), len(ys)
    h = xs[1] - xs[0]
    out = np.zeros((nx + 1, ny), np.int32)
    segs = []
    for poly in polys:
        p = np.asarray(poly, float)
        if len(p) >= 3:
            segs.append(np.concatenate([p, np.roll(p, -1, axis=0)], axis=1))
    if not segs:
        return np.zeros((nx, ny), bool)
    e = np.concatenate(segs)                                    # x0 y0 x1 y1
    y0, y1 = e[:, 1], e[:, 3]
    ylo, yhi = np.minimum(y0, y1), np.maximum(y0, y1)
    j0 = np.ceil((ylo - ys[0]) / h).astype(np.int64)            # first row centre at or above the low end
    j1 = np.ceil((yhi - ys[0]) / h).astype(np.int64)            # rows j0 .. j1-1 are crossed (half-open)
    j0, j1 = np.clip(j0, 0, ny), np.clip(j1, 0, ny)
    n = j1 - j0
    keep = n > 0
    e, j0, n = e[keep], j0[keep], n[keep]
    if len(e) == 0:
        return np.zeros((nx, ny), bool)
    rep = np.repeat(np.arange(len(e)), n)
    j = j0[rep] + (np.arange(rep.size) - np.repeat(np.cumsum(n) - n, n))
    y = ys[j]
    x0, yy0, x1, yy1 = e[rep, 0], e[rep, 1], e[rep, 2], e[rep, 3]
    x = x0 + (y - yy0) * (x1 - x0) / (yy1 - yy0)
    i = np.clip(np.ceil((x - xs[0]) / h).astype(np.int64), 0, nx)   # first pixel centre right of the crossing
    np.add.at(out, (i, j), 1)
    return (np.cumsum(out[:nx], axis=0) & 1).astype(bool)


def _depth(blk, h):
    """Distance from each inside voxel to the nearest outside voxel, in mm.

    Uses the `edt` package when it is installed: about 5x faster than scipy and far lighter on memory. It gives
    the squared distance in whole voxels; scaling it the same way scipy does makes the result identical, not just
    close."""
    try:
        import edt
    except ImportError:
        return ndimage.distance_transform_edt(blk, sampling=h)
    sq = edt.edtsq(np.ascontiguousarray(blk, dtype=np.uint8), black_border=False, parallel=EDT_THREADS)
    return np.sqrt(sq.astype(np.float64)) * h


EDT_THREADS = min(4, os.cpu_count() or 1)      # whole-number distances: the same on any number of cores


def ball_opening(X, r):
    """ndimage.binary_opening(X, structure=<ball of radius r voxels>), the same result, much faster.

    Eroding by a ball keeps a voxel when no empty voxel lies within distance r; dilating adds a voxel when a kept
    one lies within r. Squared voxel distances are whole numbers, so both tests are exact. Padding with empty
    voxels matches scipy's rule that outside the array counts as empty. Falls back to scipy without `edt`."""
    try:
        import edt
    except ImportError:
        ball = np.linalg.norm(np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1], axis=0) <= r
        return ndimage.binary_opening(X, structure=ball)
    p = r + 1
    Xp = np.pad(np.asarray(X, bool), p)
    er = edt.edtsq(Xp.view(np.uint8), black_border=False, parallel=EDT_THREADS) > r * r
    del Xp
    if not er.any():
        return np.zeros(X.shape, bool)
    di = edt.edtsq((~er).view(np.uint8), black_border=False, parallel=EDT_THREADS) <= r * r
    return np.ascontiguousarray(di[p:-p, p:-p, p:-p])


def slabs(fn, n, step=16):
    """fn(start, stop) over 0..n in slices, a few at a time."""
    with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        list(pool.map(lambda i: fn(i, min(n, i + step)), range(0, n, step)))


def grow(mask, n=1):
    """ndimage.binary_dilation(mask, iterations=n), the same result, on several cores."""
    out = np.empty_like(mask)

    def part(a, b):
        lo, hi = max(0, a - n), min(len(mask), b + n)
        m = mask[lo:hi]
        for _ in range(n):
            o = m.copy()
            o[1:] |= m[:-1]
            o[:-1] |= m[1:]
            o[:, 1:] |= m[:, :-1]
            o[:, :-1] |= m[:, 1:]
            o[:, :, 1:] |= m[:, :, :-1]
            o[:, :, :-1] |= m[:, :, 1:]
            m = o
        out[a:b] = m[a - lo:b - lo]
    slabs(part, len(mask), max(16, 4 * n))
    return out


def voxelize(model, h=0.12, bed_is_surface=True, nearest=True, log=print):
    """Slice the solid layer by layer (exact even-odd fill), then measure depth with a z-chunked EDT.

    bed_is_surface: the bottom face counts as a surface and gets layered like every other face.
    nearest: also return, for every voxel, the index of its nearest surface voxel (needed by the jade engine).
    """
    bb = np.asarray(model.bounding_box(), float)
    lo, hi = bb[:3], bb[3:]
    pad = 6
    xs = np.arange(lo[0] - pad * h, hi[0] + pad * h, h) + h / 2
    ys = np.arange(lo[1] - pad * h, hi[1] + pad * h, h) + h / 2
    zs = np.arange(lo[2] + h / 2 - (2 * pad * h if bed_is_surface else 0), hi[2] + pad * h, h)
    inside = np.zeros((len(xs), len(ys), len(zs)), bool)
    for k, z in enumerate(zs):
        if z <= lo[2]:
            continue
        if z >= hi[2]:
            break
        inside[:, :, k] = rasterize(model.slice(float(z)).to_polygons(), xs, ys)
    log("voxels %s, inside %.0f mm3 (mesh %.0f)" % (inside.shape, inside.sum() * h ** 3, model.volume()))

    # only depth up to a few mm matters (deeper is all core), so chunk along z to bound memory
    ovl = int(np.ceil(5.0 / h))
    ch = max(64, int(25e6 / (inside.shape[0] * inside.shape[1])))
    nz = inside.shape[2]
    dist = np.zeros(inside.shape, np.float32)
    idx = np.zeros(inside.shape, np.int32) if nearest else None

    def measure(z0):
        z1 = min(nz, z0 + ch)
        a0, a1 = max(0, z0 - ovl), min(nz, z1 + ovl)
        blk = inside[:, :, a0:a1]
        pre = 40 if (a0 == 0 and not bed_is_surface) else 0      # mirror the first layer below the bed
        if pre:
            blk = np.concatenate([np.repeat(inside[:, :, :1], pre, 2), blk], 2)
        if nearest:
            dd, ii = ndimage.distance_transform_edt(blk, sampling=h, return_indices=True)
        else:
            dd = _depth(blk, h)
        sl = slice(pre + z0 - a0, pre + z1 - a0)
        dist[:, :, z0:z1] = dd[:, :, sl]
        if nearest:
            iz = np.clip(ii[2][:, :, sl] - pre + a0, 0, nz - 1)
            idx[:, :, z0:z1] = np.ravel_multi_index((ii[0][:, :, sl], ii[1][:, :, sl], iz), inside.shape)
            del ii

    starts = range(0, nz, ch)
    with ThreadPoolExecutor(min(3, max(1, (os.cpu_count() or 1) // 2 + 1), len(starts))) as pool:     # each needs a lot
        list(pool.map(measure, starts))                                                                # of memory
    dist -= h / 2                  # in place: same values as np.where(inside, dist - h / 2, 0), no extra full-size copies
    dist[~inside] = 0
    t = dist
    log("depth done, thickest point %.1f mm below the surface" % t.max())
    return Grid(h, xs, ys, zs, inside, t, lo, hi, idx)


def band_chunks(grid, depth, chunk):
    """Flat indices of the inside voxels shallower than `depth`, about `chunk` at a time, in C order.

    Works slab by slab along x, so the full list of indices (8 bytes a voxel) never exists at once."""
    nx = grid.inside.shape[0]
    plane = grid.inside.shape[1] * grid.inside.shape[2]
    per_x = np.zeros(nx, np.int64)
    for x0 in range(0, nx, 32):
        x1 = min(nx, x0 + 32)
        per_x[x0:x1] = (grid.inside[x0:x1] & (grid.t[x0:x1] < depth)).sum(axis=(1, 2))
    x0 = 0
    while x0 < nx:
        x1, n = x0, 0
        while x1 < nx and (n == 0 or n + per_x[x1] <= chunk):
            n += per_x[x1]
            x1 += 1
        if n:
            yield np.flatnonzero(grid.inside[x0:x1] & (grid.t[x0:x1] < depth)) + x0 * plane
        x0 = x1


def points(grid, mask):
    ii = np.argwhere(mask)
    return np.stack([grid.xs[ii[:, 0]], grid.ys[ii[:, 1]], grid.zs[ii[:, 2]]], 1)
