"""Turn a voxel material map into closed part meshes that fill the model exactly."""
import manifold3d as mf
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes

from .voxel import to_manifold


def mesh_of(mask, grid, sigma=0.7, min_vox=300, open_=True, simplify=0.02):
    """Smooth iso-surface of a voxel mask as a Manifold (empty if nothing is left)."""
    if open_:
        mask = ndimage.binary_opening(mask, iterations=1)
    lab, n = ndimage.label(mask)
    if n:
        s = ndimage.sum(mask, lab, range(1, n + 1))
        mask = np.isin(lab, 1 + np.nonzero(s >= min_vox)[0])
    if mask.sum() < max(min_vox, 8):
        return mf.Manifold()
    v = ndimage.gaussian_filter(np.pad(mask.astype(np.float32), 2), sigma)
    verts, faces, _, _ = marching_cubes(v, 0.5, spacing=(grid.h,) * 3)
    verts = verts - 2 * grid.h + grid.origin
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
        p = (mesh_of(grow_out(m, grid.inside), grid, sigma=sigma, min_vox=1, open_=False) ^ model) - taken
        parts[code] = p
        taken = taken + p
    parts[fill] = model - taken
    return parts


def to_arrays(m, min_body=0.05):
    """Manifold -> (V, F), dropping specks smaller than min_body mm3."""
    import warnings

    import trimesh
    mesh = m.to_mesh()
    V = np.asarray(mesh.vert_properties)[:, :3]
    F = np.asarray(mesh.tri_verts)
    if len(F) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    tm = trimesh.Trimesh(V, F, process=False)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        bodies = [b for b in tm.split(only_watertight=False) if abs(b.volume) > min_body]
    if not bodies:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    tm = trimesh.util.concatenate(bodies) if len(bodies) > 1 else bodies[0]
    return np.asarray(tm.vertices), np.asarray(tm.faces)
