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
# Printed and front-lit, a filament uses light up faster than its TD suggests: light goes in and back out, and line
# boundaries and voids scatter it. From calibration coupons printed on a Snapmaker U1 (December 2026): Translucent
# Jade (TD 20) and Translucent Grey (TD 11.5) need 0.045 and 0.077, so this is their geometric mean, within about 30%
# of both; TD alone doesn't predict printed density well, which is what calibrating is for. Translucent Natural (TD 21)
# measured the same on two coupons and gives CLEAR_REFLECT.
REFLECT = 0.059          # tinted filaments: reach = ln10 / (TD x REFLECT)
CLEAR_REFLECT = 0.63     # clear (uncoloured) filaments
CLEAR_TD = 15.0          # at or above this TD an uncoloured filament counts as clear
CLEAR_CHROMA = 0.2       # ...if its colour is this close to grey (max - min of its sRGB, 0-1); natural is about 0.09
MAX_DEPTH = 3.5          # mm looked into; anything deeper counts as the last material seen


@dataclass
class Preview:
    vertices: np.ndarray       # (N, 3) display mesh
    faces: np.ndarray          # (M, 3)
    colors: np.ndarray         # (N, 3) uint8 sRGB
    voxel: float
    normals: np.ndarray = None    # (N, 3), only for a refined mesh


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
    return _voxel_for(bb[3:] - bb[:3], target)


def _voxel_for(size, target):
    vol = np.prod(np.asarray(size, float) + 1.0)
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


_MEASURED = None


def measured_optics(name):
    """Optics measured from a printed calibration coupon for a filament name, or None (see data/optics.json)."""
    global _MEASURED
    if _MEASURED is None:
        import json
        from pathlib import Path
        _MEASURED = json.loads((Path(__file__).parent / "data" / "optics.json").read_text("utf-8"))["filaments"]
    words = set((name or "").lower().split())
    for m in _MEASURED:
        if set(m["match"].split()) <= words and not words & set(m.get("not", "").split()):
            return m
    return None


def measurement(f):
    """A filament's measured optics (its own, else a built-in one for its name), or None. A colour picked by hand
    ("own_color") wins: the measurement was of a filament of another colour."""
    return None if f.get("own_color") else f.get("optics") or measured_optics(f.get("name"))


def _likely_td(f, rgb, role):
    """A TD for a filament that has none: the usual one for its role, unless it's plainly something else. Without this,
    black used for a clear layer was previewed as clear."""
    td = DEFAULT_TD.get(role, 5.0)
    if max(rgb) < 0.2:
        return min(td, DEFAULT_TD["dark"])
    if role == "clear":
        from .match import see_through
        if not see_through(f):
            return DEFAULT_TD["core"]
    return td


def filament_optics(f, role):
    """(linear colour a filament tends to when thick, reach for red, green and blue in 1/mm) for the preview.
    Measured optics (the filament's own "optics", else a built-in measurement for its name) give each channel its
    own reach; otherwise all three come from the TD."""
    m = measurement(f)
    if m:
        return _srgb_to_lin(_hex(m["color"])), np.asarray(m["k"], float)
    rgb = _hex(f.get("color") or "#808080")
    td = f.get("td") or _likely_td(f, rgb, role)
    # clear filaments (natural, TD around 20) pass light without much scattering: the natural-over-black swatch
    # stayed black from the top, so they don't get the front-lit speed-up that tinted ones do. Only an uncoloured
    # filament counts as clear: Translucent Jade measures TD 20 but is strongly tinted, and treated as clear it
    # previewed almost white.
    clear = td >= CLEAR_TD and (max(rgb) - min(rgb)) < CLEAR_CHROMA
    return _srgb_to_lin(rgb), np.full(3, np.log(10) / (td * (CLEAR_REFLECT if clear else REFLECT)))


def _optics(recipe):
    """Per material code: the linear colour it tends to when thick, and its reach for red, green and blue (1/mm)."""
    roles = engines.get(recipe.engine).ROLES
    col = np.zeros((5, 3))
    kk = np.zeros((5, 3))
    for code, role in enumerate(roles, 1):
        col[code], kk[code] = filament_optics(recipe.filaments[role], role)
    return col, kk


def _composite(material_at, depths, n, col, kk):
    """Walk down through the slices at `depths` (mm, increasing), stacking each slice's colour."""
    out = np.zeros((n, 3))
    T = np.ones((n, 3))
    last = np.zeros(n, np.int8)
    prev = 0.0
    for d in depths:
        step = 2 * (d - prev)                     # slice thickness: depths are slice centres
        prev = d + (d - prev)
        m = material_at(d)
        m = np.where(m > 0, m, last)              # outside (thin parts, grid edge): keep the last material
        last = m
        a = 1 - np.exp(-kk[m] * step)
        a[m == 0] = 0
        out += T * a * col[m]
        T *= 1 - a
    out += T * col[last]                 # whatever light is left sees the deepest material
    return (_lin_to_srgb(out) * 255).astype(np.uint8)


def _lookup(grid, arr, P):
    ijk = np.clip(np.rint((P - grid.origin) / grid.h).astype(int), 0, np.array(arr.shape) - 1)
    return arr[ijk[:, 0], ijk[:, 1], ijk[:, 2]]


def surface_colors(grid, mat, recipe, V, N):
    """Composite the layers under each display vertex into one sRGB colour (materials from a voxel grid)."""
    col, kk = _optics(recipe)
    step = grid.h / 2
    depths = np.arange(step / 2, MAX_DEPTH, step)
    return _composite(lambda d: _lookup(grid, mat, V - N * d), depths, len(V), col, kk)


FINE_DEPTHS = np.concatenate([np.arange(0.05, 1.0, 0.1), np.arange(1.125, MAX_DEPTH, 0.25)])
PATTERN_DEPTHS = np.array([0.2, 0.7, 1.3, 2.1, 3.0])     # where the (slow) pattern itself is worked out


def sampled_colors(grid, sampler, recipe, V, N, surface=False):
    """Like surface_colors, but the materials are worked out at each point and depth instead of read from the
    coarse grid, so layers thinner than the preview voxels still show (big models get coarse voxels).

    The pattern (veins, grains) changes slowly with depth, so it is worked out at a few depths and each fine
    depth slice uses the nearest one; the layering by depth is exact at every slice. The coarse grid only says
    whether a point is still inside the model, and only below the first voxel or two."""
    pattern, assign = sampler
    col, kk = _optics(recipe)
    near = 1.5 * grid.h
    if surface:                                  # a pattern worked out on the surface goes straight down from there
        pats = [pattern(V)] * len(PATTERN_DEPTHS)
    else:
        pats = [pattern(V - N * d) for d in PATTERN_DEPTHS]

    def at(d):
        m = assign(pats[int(np.argmin(np.abs(PATTERN_DEPTHS - d)))], np.full(len(V), d))
        if d > near:
            m = np.where(_lookup(grid, grid.inside, V - N * d), m, 0)
        return m
    return _composite(at, FINE_DEPTHS, len(V), col, kk)


def refine_mesh(V, F, N, longest):
    """Split edges longer than `longest` (mm) until none are left, so colours can change in smaller steps. The shape
    stays the same, the mesh stays closed, and the normals are blended so the shading stays smooth."""
    V, F, N = np.asarray(V, float), np.asarray(F, np.int64), np.asarray(N, float)
    while True:
        E = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        u, inv = np.unique(E[:, 0] * len(V) + E[:, 1], return_inverse=True)
        a, b = u // len(V), u % len(V)
        cut = np.linalg.norm(V[a] - V[b], axis=1) > longest
        if not cut.any() or len(F) + cut[inv].sum() > MOST_FACES:
            return V, F, N
        new = np.where(cut, len(V) + np.cumsum(cut) - 1, -1)
        a, b = a[cut], b[cut]
        n = N[a] + N[b]
        V = np.concatenate([V, (V[a] + V[b]) / 2])
        N = np.concatenate([N, n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)])
        mid = new[inv].reshape(-1, 3)             # the new point on each side of each triangle (0-1, 1-2, 2-0), or -1
        count = (mid >= 0).sum(1)

        def turned(k, first):
            """The triangles with k cut sides, turned so side `first` comes first."""
            i = np.flatnonzero(count == k)
            o = (first(mid[i])[:, None] + np.arange(3)) % 3
            return F[i[:, None], o].T, mid[i[:, None], o].T

        out = [F[count == 0].T]
        (p, q, r), (x, _, _) = turned(1, lambda m: np.argmax(m >= 0, 1))              # one side cut: two triangles
        out += [(p, x, r), (x, q, r)]
        (p, q, r), (x, y, _) = turned(2, lambda m: (np.argmin(m, 1) + 1) % 3)         # two: three (the uncut side last)
        out += [(p, x, r), (x, y, r), (x, q, y)]
        (p, q, r), (x, y, z) = turned(3, lambda m: np.zeros(len(m), int))             # all: four
        out += [(p, x, z), (x, q, y), (z, y, r), (x, y, z)]
        F = np.concatenate([np.stack(tuple(c), 1) for c in out])


FINE_VOXELS = 20e6       # the finer preview's grid (about 2 GB of memory while it's worked out)
FINE_FACES = 800_000     # about how many triangles it shows
MOST_FACES = 1_200_000


def fine_preview(model_path, recipe, scale=1.0, display=None):
    """The preview again in finer detail, for when there's time. Marble and granite are worked out exactly at every
    point shown, so they only need more points. Jade's surface look comes from the grid, so it needs a finer grid too."""
    tm = display if display is not None else display_mesh(model_path, scale)
    longest = max(0.25, (2.6 * float(tm.area) / FINE_FACES) ** 0.5)
    V, F, N = refine_mesh(tm.vertices, tm.faces, tm.vertex_normals, longest)
    fine = trimesh.Trimesh(V, F, vertex_normals=N, process=False)
    h = _voxel_for(tm.extents, FINE_VOXELS) if hasattr(engines.get(recipe.engine), "preview_sampler") else None
    p = make_preview(model_path, recipe, scale, voxel=h, display=fine)
    p.normals = N
    return p


def make_preview(model_path, recipe, scale=1.0, voxel=None, log=lambda *a: None, display=None):
    eng = engines.get(recipe.engine)
    model = load_model(model_path, scale, log=log)
    on_surface = getattr(eng, "SURFACE_PATTERN", False)
    h = voxel or preview_voxel(model, 12e6 if on_surface else 2.5e6)     # a shape-following look needs to see the folds
    grid = voxelize(model, h, bed_is_surface=recipe.params.get("bed_skin", True), nearest=eng.NEEDS_NEAREST and not on_surface,
                    log=log)
    tm = display if display is not None else display_mesh(model_path, scale)
    V = np.asarray(tm.vertices)
    Nn = np.asarray(tm.vertex_normals)
    if hasattr(eng, "preview_sampler"):
        colors = sampled_colors(grid, eng.preview_sampler(model, grid, recipe.params, log=log), recipe, V, Nn,
                                getattr(eng, "SURFACE_PATTERN", False))
    elif hasattr(eng, "sampler"):
        colors = sampled_colors(grid, eng.sampler(model, recipe.params, grid), recipe, V, Nn)
    else:
        mat = eng.generate(model, grid, recipe.params, log=log)
        colors = surface_colors(grid, mat, recipe, V, Nn)
    return Preview(V, np.asarray(tm.faces), colors, h)
