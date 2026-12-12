"""Turn a voxel material map into closed part meshes that fill the model exactly."""
import manifold3d as mf
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes

from .voxel import to_manifold


def depth_tolerance(mask, grid):
    """How far the simplified mesh may stray from the voxel surface for this material.

    Boundaries within half a millimetre of the surface sit under thin skins (0.3-0.4 mm): 0.04 mm keeps
    those skins within a few percent of their thickness and never lets an inner layer reach the surface. Deeper boundaries are seen through more filament,
    which scatters light and blurs them, and nothing finer than about 0.05 mm prints anyway: 0.05 mm from
    0.5 mm deep, rising to 0.15 mm at 3 mm and below. The depth used is where the material starts (its
    shallowest few percent of voxels), which is where its visible boundary lies.
    """
    t = grid.t[mask]
    if t.size == 0:
        return 0.04
    d = float(np.percentile(t, 5))
    if d < 0.5:
        return 0.04
    return float(np.clip(0.05 + 0.04 * (d - 0.5), 0.05, 0.15))


def _signed_volume(V, F, step=1_000_000):
    total = 0.0
    for i in range(0, len(F), step):
        f = F[i:i + step]
        total += float(np.einsum("ij,ij->", V[f[:, 0]], np.cross(V[f[:, 1]], V[f[:, 2]])))
    return total / 6


def mesh_of(mask, grid, sigma=0.7, min_vox=300, open_=True, simplify=None):
    """Smooth iso-surface of a voxel mask as a Manifold (empty if nothing is left).

    simplify: allowed deviation in mm; None picks it from the material's depth (see depth_tolerance).
    Works on the mask's bounding box only, to keep memory down on big models. Pass the mask inside a list
    ([mask]) to hand it over: the full-size array is then freed as soon as it has been cropped."""
    if isinstance(mask, list):
        mask = mask.pop()
        owned = True
    else:
        owned = False
    if simplify is None:
        simplify = depth_tolerance(mask & grid.inside, grid)
    nz = [np.flatnonzero(mask.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1))]
    if any(len(a) == 0 for a in nz):
        return mf.Manifold()
    pad = 4
    sl = tuple(slice(max(a[0] - pad, 0), a[-1] + pad + 1) for a in nz)
    mask = mask[sl].copy() if owned else mask[sl]
    off = np.array([s.start for s in sl]) * grid.h
    if open_:
        mask = ndimage.binary_opening(mask, iterations=1)
    if min_vox > 1:
        lab, n = ndimage.label(mask)
        if n:
            s = ndimage.sum(mask, lab, range(1, n + 1))
            mask = np.isin(lab, 1 + np.nonzero(s >= min_vox)[0])
        del lab
    if mask.sum() < max(min_vox, 8):
        return mf.Manifold()
    v = np.zeros(tuple(n + 4 for n in mask.shape), np.float32)     # same as np.pad(mask.astype(float32), 2),
    v[2:-2, 2:-2, 2:-2] = mask                                        # without a second full-size copy
    del mask
    ndimage.gaussian_filter(v, sigma, output=v)          # in place: identical result, half the memory
    verts, faces, _, _ = marching_cubes(v, 0.5, spacing=(grid.h,) * 3)
    del v
    verts = verts - 2 * grid.h + grid.origin + off
    # marching cubes faces point inwards here; check the signed volume first so the mesh is built only once
    if _signed_volume(verts, faces) < 0:
        faces = faces[:, ::-1]
    m = to_manifold(verts, faces)
    if m.volume() < 0:
        m = to_manifold(verts, faces[:, ::-1])
    return m.simplify(simplify)


def grow_out(mask, inside, n=2):
    """Let a material overshoot past the surface so the cut against the model lands exactly on the skin."""
    return mask | (ndimage.binary_dilation(mask, iterations=n) & ~inside)


def by_precedence(model, grid, mat, order, fill, sigma=0.6, min_vox=200):
    """Build parts in order (earlier wins), the fill material takes whatever is left."""
    parts, taken = {}, mf.Manifold()
    for code in order:
        m = mat == code
        if m.sum() < min_vox:
            parts[code] = mf.Manifold()
            continue
        box = [grow_out(m, grid.inside)]
        del m
        p = (mesh_of(box, grid, sigma=sigma, min_vox=1, open_=False) ^ model) - taken
        parts[code] = p
        taken = taken + p
    parts[fill] = model - taken
    return parts


def to_arrays(m, min_body=0.05):
    """Manifold -> (V, F), dropping specks smaller than min_body mm3.

    Gives exactly what splitting with trimesh and joining the kept bodies gives (same bodies, same order, same
    vertex numbering), without building a mesh object per body: granite has tens of thousands of flakes."""
    import trimesh
    from trimesh.graph import connected_components
    mesh = m.to_mesh()
    V = np.asarray(mesh.vert_properties)[:, :3]
    F = np.asarray(mesh.tri_verts)
    if len(F) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    tm = trimesh.Trimesh(V, F, process=False)
    V, F = tm.vertices.view(np.ndarray), tm.faces.view(np.ndarray)
    comps = connected_components(edges=tm.face_adjacency, nodes=np.arange(len(F)), min_len=1)
    label = np.empty(len(F), np.int64)
    for i, c in enumerate(comps):
        label[c] = i
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = np.bincount(label, weights=np.einsum("ij,ij->i", a, np.cross(b, c)), minlength=len(comps)) / 6.0
    del a, b, c
    keep = [c for i, c in enumerate(comps) if abs(vol[i]) > min_body]
    if not keep:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    faces = np.concatenate(keep)
    rank = np.repeat(np.arange(len(keep), dtype=np.int64), [len(c) for c in keep])
    key = rank[:, None] * len(V) + F[faces]            # each body numbers its own vertices, in original order
    uniq, inv = np.unique(key, return_inverse=True)
    return V[uniq % len(V)], inv.reshape(-1, 3)
