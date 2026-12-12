"""Fast approximate preview: run the engine on a coarse grid, then estimate the colour each surface
point shows by looking down through the layers beneath it.

The colour model is deliberately simple. Each filament is treated as a coloured, partly clear
medium: light passing through a thickness x keeps a share exp(-k x) of its strength, and each thin
slice gives back its own colour in proportion to the light it stops. TD is measured with light shining
through a sample from behind; seen from the front, colour builds up much faster (the swatches showed
translucent grey of TD 11.5 reaching full colour by about 1.2 mm), so k = ln(10) / (TD * REFLECT). That is enough to
judge pattern, scale and roughly how deep and how white an area will look. It is not a render.
"""
from dataclasses import dataclass

import numpy as np
import trimesh

from . import engines
from .voxel import load_model, voxelize

# TD guesses for roles a recipe gives no TD for (mm): opaque things stop light fast, natural barely
DEFAULT_TD = {"skin": 12.0, "clear": 100.0, "core": 3.5, "accent": 6.0, "dark": 1.0, "flake": 1.0}
REFLECT = 0.12           # front-lit colour saturates at roughly this share of the TD
CLEAR_TD = 15.0          # at or above this TD a filament counts as clear
MAX_DEPTH = 3.5          # mm looked into; anything deeper counts as the last material seen


@dataclass
class Preview:
    vertices: np.ndarray       # (N, 3) display mesh
    faces: np.ndarray          # (M, 3)
    colors: np.ndarray         # (N, 3) uint8 sRGB
    voxel: float


def _srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _hex(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0


def preview_voxel(model, target=2.5e6):
    """Grid size so the box holds about `target` voxels, never finer than 0.15 mm."""
    bb = np.asarray(model.bounding_box(), float)
    vol = np.prod(bb[3:] - bb[:3] + 1.0)
    return float(max(0.15, (vol / target) ** (1 / 3)))


def display_mesh(path, scale=1.0, max_faces=150_000):
    tm = trimesh.load(path, force="mesh")
    tm.vertices = np.asarray(tm.vertices) * scale
    tm.vertices[:, 2] -= tm.vertices[:, 2].min()
    if len(tm.faces) > max_faces:
        try:
            tm = tm.simplify_quadric_decimation(face_count=max_faces)
        except Exception:
            pass
    return tm


def surface_colors(grid, mat, recipe, V, N):
    """Composite the layers under each display vertex into one sRGB colour."""
    roles = engines.get(recipe.engine).ROLES
    col = np.zeros((5, 3))
    kk = np.zeros(5)
    for code, role in enumerate(roles, 1):
        f = recipe.filaments[role]
        col[code] = _srgb_to_lin(_hex(f.get("color") or "#808080"))
        td = f.get("td") or DEFAULT_TD.get(role, 5.0)
        # clear filaments (natural, TD around 20) pass light without much scattering: the natural-over-black
        # swatch stayed black from the top, so they don't get the front-lit speed-up that tinted ones do
        kk[code] = np.log(10) / (td * (1.0 if td >= CLEAR_TD else REFLECT))
    step = grid.h / 2
    depths = np.arange(step / 2, MAX_DEPTH, step)
    out = np.zeros((len(V), 3))
    T = np.ones(len(V))
    origin, h, shape = grid.origin, grid.h, np.array(mat.shape)
    last = np.zeros(len(V), np.int8)
    for d in depths:
        P = V - N * d
        ijk = np.rint((P - origin) / h).astype(int)
        ijk = np.clip(ijk, 0, shape - 1)
        m = mat[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        m = np.where(m > 0, m, last)              # outside (thin parts, grid edge): keep the last material
        last = m
        a = 1 - np.exp(-kk[m] * step)
        a[m == 0] = 0
        out += (T * a)[:, None] * col[m]
        T *= 1 - a
    out += T[:, None] * col[last]                 # whatever light is left sees the deepest material
    return (_lin_to_srgb(out) * 255).astype(np.uint8)


def make_preview(model_path, recipe, scale=1.0, voxel=None, log=lambda *a: None, display=None):
    eng = engines.get(recipe.engine)
    model = load_model(model_path, scale, log=log)
    h = voxel or preview_voxel(model)
    grid = voxelize(model, h, bed_is_surface=recipe.params.get("bed_skin", True), nearest=eng.NEEDS_NEAREST, log=log)
    mat = eng.generate(model, grid, recipe.params, log=log)
    tm = display if display is not None else display_mesh(model_path, scale)
    V = np.asarray(tm.vertices)
    Nn = np.asarray(tm.vertex_normals)
    colors = surface_colors(grid, mat, recipe, V, Nn)
    return Preview(V, np.asarray(tm.faces), colors, h)
