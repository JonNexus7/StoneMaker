"""Mesh loading, voxelisation and depth below the surface."""
from dataclasses import dataclass, field

import manifold3d as mf
import numpy as np
import trimesh
from scipy import ndimage
from skimage.draw import polygon as fill_poly


def to_manifold(V, F):
    m = mf.Manifold(mf.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(F, np.uint32)))
    if m.status() != mf.Error.NoError:
        raise ValueError("mesh is not a closed, manifold solid (%s); repair it first" % m.status())
    return m


def load_model(path, scale=1.0):
    """Load an STL/OBJ/3MF/PLY as one closed solid, scaled, resting on z=0."""
    tm = trimesh.load(path, force="mesh")
    V = np.asarray(tm.vertices, np.float64) * scale
    V[:, 2] -= V[:, 2].min()
    model = to_manifold(V, tm.faces)
    if model.volume() < 0:
        model = to_manifold(V, np.asarray(tm.faces)[:, ::-1])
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
        layer = np.zeros((len(xs), len(ys)), bool)
        for poly in model.slice(float(z)).to_polygons():
            p = np.asarray(poly)
            rr, cc = fill_poly((p[:, 0] - xs[0]) / h, (p[:, 1] - ys[0]) / h, shape=layer.shape)
            layer[rr, cc] ^= True
        inside[:, :, k] = layer
    log("voxels %s, inside %.0f mm3 (mesh %.0f)" % (inside.shape, inside.sum() * h ** 3, model.volume()))

    # only depth up to a few mm matters (deeper is all core), so chunk along z to bound memory
    ovl = int(np.ceil(5.0 / h))
    ch = max(64, int(25e6 / (inside.shape[0] * inside.shape[1])))
    nz = inside.shape[2]
    dist = np.zeros(inside.shape, np.float32)
    idx = np.zeros(inside.shape, np.int32) if nearest else None
    for z0 in range(0, nz, ch):
        z1 = min(nz, z0 + ch)
        a0, a1 = max(0, z0 - ovl), min(nz, z1 + ovl)
        blk = inside[:, :, a0:a1]
        pre = 40 if (a0 == 0 and not bed_is_surface) else 0      # mirror the first layer below the bed
        if pre:
            blk = np.concatenate([np.repeat(inside[:, :, :1], pre, 2), blk], 2)
        if nearest:
            dd, ii = ndimage.distance_transform_edt(blk, sampling=h, return_indices=True)
        else:
            dd = ndimage.distance_transform_edt(blk, sampling=h)
        sl = slice(pre + z0 - a0, pre + z1 - a0)
        dist[:, :, z0:z1] = dd[:, :, sl]
        if nearest:
            iz = np.clip(ii[2][:, :, sl] - pre + a0, 0, nz - 1)
            idx[:, :, z0:z1] = np.ravel_multi_index((ii[0][:, :, sl], ii[1][:, :, sl], iz), inside.shape)
            del ii
        del dd, blk
    t = np.where(inside, dist - h / 2, 0).astype(np.float32)
    log("depth done, thickest point %.1f mm below the surface" % t.max())
    return Grid(h, xs, ys, zs, inside, t, lo, hi, idx)


def points(grid, mask):
    ii = np.argwhere(mask)
    return np.stack([grid.xs[ii[:, 0]], grid.ys[ii[:, 1]], grid.zs[ii[:, 2]]], 1)
