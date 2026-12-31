"""A rendered picture of the printed stone: light followed through the actual layers of filament, on the graphics card.

The preview guesses each point's colour from the layers straight beneath it. Here light enters the surface, scatters
from speck to speck, crosses into other filaments, is partly absorbed, and leaves somewhere else, as in the print. The
simulation (data/stone.cl, OpenCL) was fitted to photos of the printed calibration coupon, and checked against Monte
Carlo eXtreme (mcx.space). It treats every part as solid plastic: infill is not modelled.
"""
import os
import time
from pathlib import Path

import numpy as np

from . import engines
from .preview import filament_optics
from .voxel import load_model, voxelize

SAMPLES = 2048             # light paths per pixel at most
CLEAN = 3.5                # the picture is finished when its grain is down to this many of the 255 brightness steps
SKY, ZENITH, LAMP = 0.32, 0.26, 2.4      # the light: from all round, extra from overhead, and a large lamp for the shadow
FLOOR = 0.6                # how much light the floor gives back (as in stone.cl)
GAIN = 1.2                 # brightness of the picture: white stone comes out light, but not burnt out
WHITE = 0.88               # the diffuse reflectance of thick white PLA, which measured colours are relative to
# thick plastic's diffuse reflectance for its scattering share (scattering / (scattering + absorption)), simulated
SHARE = np.array([0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.88, 0.93, 0.96, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9999, 1.0])
GLOSS = 0.007              # part of any listed or photographed colour is gloss on the surface, which is rendered separately:
                           # without this a printed black came out several times too light in the shade
REFL = np.array([0.0, 0.013, 0.0324, 0.0651, 0.0925, 0.1363, 0.1996, 0.2739, 0.3554, 0.4561, 0.55, 0.6321, 0.719, 0.7689,
                 0.851, 0.8661])
_READY = {}                # the last stone prepared,
_SHAPE = {}                # the last shape,
_TOOK = {}                 # and how long each part took
_SIZES = {}


class NoGraphicsCard(OSError):
    pass


def scattering(color, k):
    """(absorption, scattering) per mm, for each of red, green and blue, from the preview's optics: the linear colour a
    filament tends to when thick, and k, how fast it hides what lies below. Light goes down and back up, so k is twice
    the one-way loss of diffuse light, sqrt(3 a (a + s)). Whites lose almost nothing, so there scattering itself does the
    hiding: 6 k matches the white measured on the coupon."""
    color = np.asarray(color, float)
    color = np.maximum(color - GLOSS, 0.3 * color)
    share = np.interp(np.clip(color * WHITE, REFL[0], REFL[-2]), REFL, SHARE)
    k = np.minimum(np.asarray(k, float), 12.0)               # beyond this a 0.2 mm layer is opaque anyway
    total = np.minimum(k / 2 / np.sqrt(3 * (1 - share)), 6 * k)
    return np.stack([(1 - share) * total, share * total], -1)


def optics(recipe):
    """[channel][material code - 1] (absorption, scattering) per mm."""
    roles = engines.get(recipe.engine).ROLES
    return np.stack([scattering(*filament_optics(recipe.filaments[r], r)) for r in roles], 1).astype(np.float32)


def devices():
    """OpenCL devices, best first: graphics cards with the most memory, then anything else."""
    try:
        import pyopencl as cl
    except ImportError as e:
        raise NoGraphicsCard("Rendering needs OpenCL, which comes with the graphics card's driver (%s). Installing the latest "
                             "driver from NVIDIA, AMD or Intel usually fixes this." % e) from None
    found = []
    try:
        platforms = cl.get_platforms()
    except cl.Error:
        platforms = []
    for pf in platforms:
        try:
            found += pf.get_devices()
        except cl.Error:
            pass
    if not found:
        raise NoGraphicsCard("No graphics card that can run OpenCL was found. Installing the latest driver from NVIDIA, AMD "
                             "or Intel usually fixes this.")
    return sorted(found, key=lambda d: (bool(d.type & cl.device_type.GPU), not d.host_unified_memory, d.global_mem_size), reverse=True)


def built_in(dev):
    """Whether this is the graphics built into the processor (or the processor itself), far slower than a graphics card."""
    import pyopencl as cl
    return not dev.type & cl.device_type.GPU or bool(dev.host_unified_memory)


def voxel_size(model, target=60e6):
    bb = np.asarray(model.bounding_box(), float)
    return float(max(0.1, (np.prod(bb[3:] - bb[:3] + 2.0) / target) ** (1 / 3)))


def distance_field(model, grid, origin, samples=1_500_000):
    """Signed distance to the surface (inside positive) in 1/4096 mm. Within a few voxels of the surface it is measured to
    the real mesh, so gentle slopes don't show the voxels as steps. Deeper in, it is the grid's own depth. Further out it only
    tells a ray how far it can safely jump, so it comes from a grid four times as coarse."""
    import trimesh
    import trimesh.sample
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    from .voxel import _depth
    h, inside = grid.h, grid.inside
    pad = [(0, -n % 4) for n in inside.shape]
    c = np.pad(inside, pad).reshape(
        [v for n, p in zip(inside.shape, pad) for v in ((n + p[1]) // 4, 4)]).any((1, 3, 5))
    c = np.pad(~c, 1, constant_values=True)
    far = np.maximum((_depth(c, 4 * h)[1:-1, 1:-1, 1:-1] - 7 * h), 1.9 * h).astype(np.float32)
    far = np.minimum(far, 7.9)
    nx, ny, nz = inside.shape
    d = -far.repeat(4, 0)[:nx].repeat(4, 1)[:, :ny].repeat(4, 2)[:, :, :nz]
    np.copyto(d, grid.t, where=inside)
    d = nd.gaussian_filter(d, 1.0, truncate=2.5)
    np.minimum(d, -1.9 * h, out=d, where=~inside)
    D = (np.clip(d, -7.9, 7.9) * 4096).astype(np.int16)
    del d
    m = model.to_mesh()
    tm = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)
    P, f = trimesh.sample.sample_surface(tm, samples, seed=1)
    N = tm.face_normals[f]
    tree = cKDTree(P)
    band = nd.binary_dilation(inside, iterations=3) & ~nd.binary_erosion(inside, iterations=3)
    near = np.flatnonzero(band.ravel())
    flat, solid = D.reshape(-1), inside.reshape(-1)
    for i in range(0, len(near), 1_000_000):
        idx = near[i:i + 1_000_000]
        q = origin + (np.stack(np.unravel_index(idx, D.shape), 1) + 0.5) * h
        r, j = tree.query(q, k=3, workers=-1)
        s = -np.einsum("ijk,ijk->ij", q[:, None] - P[j], N[j]).mean(1)       # to the planes of the nearest bits of surface
        rough = np.where(solid[idx], r[:, 0], -r[:, 0])
        flat[idx] = (np.where(np.abs(s - rough) < 1.5 * h, s, rough) * 4096).astype(np.int16)
    return D


def smooth_depth(grid, D, less):
    """Give the grid depths measured to the real surface. Counted in whole voxels, they climb in steps, and layers thinner
    than a few voxels break up into speckles. less: taken off, so that layers come out as thick as in Make 3MF, whose
    0.1 mm voxels count as 0.05 mm deeper than they are (the stone looks were tuned with that).
    The depths are also staggered by up to half a voxel, evenly among neighbours, so that a boundary sloping gently through
    the grid is right on average everywhere, where whole voxels would show it as bands."""
    nx, ny, nz = D.shape
    yz = np.arange(ny)[:, None] * 0.6710436067037893 + np.arange(nz) * 0.5497004779019703
    for i in range(0, D.shape[0], 32):                # in slabs, to keep memory down
        t, true = grid.t[i:i + 32], D[i:i + 32] / 4096.0
        ok = grid.inside[i:i + 32] & (np.abs(true - t) < 1.5 * grid.h) & (true < 7.5)
        stagger = ((np.arange(i, min(i + 32, nx))[:, None, None] * 0.8191725133961645 + yz) % 1 - 0.5) * grid.h
        t[ok] = np.maximum((true - less + stagger)[ok], 1e-3)


def spread(mat, n=3):
    """Carry the skin's materials a few voxels outward, so every point just inside the smooth surface has one."""
    for _ in range(n):
        grown = mat.copy()
        for ax in range(3):
            a, b = [slice(None)] * 3, [slice(None)] * 3
            a[ax], b[ax] = slice(1, None), slice(None, -1)
            for to, fr in ((tuple(a), tuple(b)), (tuple(b), tuple(a))):
                empty = mat[to] == 0
                grown[to] = np.where(empty, np.maximum(grown[to], mat[fr]), grown[to])
        mat = grown
    return mat


def _tallest(model_path, scale):
    key = (str(model_path), os.path.getmtime(model_path))
    if key not in _SIZES:
        bb = load_model(model_path, 1.0, log=lambda *a: None).bounding_box()
        _SIZES[key] = max(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2])
    return _SIZES[key] * scale


def _shape(model_path, scale, voxel, bed, nearest, log, stop):
    """The model on its grid, and the distances to its surface. Remembered: it is the same for every look."""
    key = (str(model_path), os.path.getmtime(model_path), scale, voxel, bed, nearest)
    if key not in _SHAPE:
        _SHAPE.clear()                                # before making the new one: they are large
        t = time.time()
        log("Reading the model")
        model = load_model(model_path, scale, log=log)
        h = voxel_size(model, voxel[1]) if isinstance(voxel, tuple) else voxel or voxel_size(model)
        grid = voxelize(model, h, bed_is_surface=bed, nearest=nearest, log=log)
        if stop and os.path.exists(stop):
            return None
        _TOOK["model"], t = time.time() - t, time.time()
        log("Measuring the surface")
        origin = np.array([grid.xs[0], grid.ys[0], grid.zs[0]]) - h / 2
        D = distance_field(model, grid, origin)
        _TOOK["surface"] = time.time() - t
        _SHAPE[key] = model, grid, D, origin
    return _SHAPE[key]


def prepare(model_path, recipe, scale=1.0, voxel=None, log=lambda *a: None, stop=None):
    """The stone as the renderer needs it: materials and distance on a grid whose floor is z = 0. Remembered, so looking
    at the same stone from another side is quick."""
    key = (str(model_path), os.path.getmtime(model_path), scale, voxel, recipe.engine, repr(sorted(recipe.params.items(), key=str)))
    _TOOK.clear()
    if key in _READY:
        return _READY[key]
    _READY.clear()
    eng = engines.get(recipe.engine)
    p = recipe.params
    shape = _shape(model_path, scale, voxel, p.get("bed_skin", True), eng.NEEDS_NEAREST, log, stop)
    if shape is None or (stop and os.path.exists(stop)):
        return None
    model, grid, D, origin = shape
    h, t = grid.h, time.time()
    log("Laying out the stone")
    smooth_depth(grid, D, 0.0 if recipe.engine == "jade" else h / 2 - 0.05)
    mat = eng.generate(model, grid, p, log=log)
    k = int(np.argmax(grid.zs > model.bounding_box()[2]))
    _READY[key] = (spread(mat[:, :, k:].astype(np.uint8)), D[:, :, k:], h, origin + np.array([0, 0, k * h]))
    _TOOK["stone"] = time.time() - t
    return _READY[key]


LIGHTS = {"Left": (-0.8, 0.3, 0.8), "Right": (0.8, 0.3, 0.8), "Front": (-0.15, 0.95, 0.6), "Behind": (-0.45, -0.8, 0.7),
          "Overhead": (0.0, 0.0, 1.0), "Even": None}         # to the viewer's right, towards the viewer, up


def lamp(fwd, right, light="Left"):
    """(direction to the lamp, its strength, how much brighter the sky is). The lamp goes with the viewer, so the light
    comes from the same side whichever way the model is turned. "Even" has no lamp: a soft, cloudy-day light."""
    right = np.asarray(right, float)
    near = np.cross((0.0, 0.0, 1.0), right) * -1.0           # level, from the model towards the viewer
    if LIGHTS[light] is None:
        return np.array([0.0, 0.0, 1.0]), 0.0, 1.7
    r, n, u = LIGHTS[light]
    d = r * right + n * near / max(np.linalg.norm(near), 1e-9) + np.array([0, 0, u])
    return d / np.linalg.norm(d), LAMP, 1.0


def floor_light(key, strength=LAMP, sky=1.0, n=400):
    """The light an empty floor gives off under this sky and lamp."""
    z = np.sqrt((np.arange(n) + 0.5) / n)[:, None]                  # directions weighted by the cosine
    a = (np.arange(n) + 0.5)[None] / n * 2 * np.pi
    r = np.sqrt(1 - z * z)
    c = np.clip(r * np.cos(a) * key[0] + r * np.sin(a) * key[1] + z * key[2], 0, None)
    return float(FLOOR * (sky * (SKY + ZENITH * z) + strength * c ** 8).mean())


def to_picture(light):
    """Linear light to 8-bit sRGB."""
    x = np.clip(light * GAIN, 0, 1)
    return (255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055) + 0.5).astype(np.uint8)


def picture(light, count):
    share = np.clip(light[..., 4:5] / count, 0, 1)
    return np.concatenate([to_picture(light[..., :3] / count), (255 * share + 0.5).astype(np.uint8),
                           to_picture(light[..., 5:] / count)], -1)


def finish(im, power=1.0, shine=1.0):
    """The finished picture in 3 channels: the reflections, as strong as wanted (1: as simulated), then the contrast. In that
    order, because on black stone nearly all the light is reflected."""
    if shine <= 0 or not im[..., 4].any():
        return contrast(im, power)
    v = np.arange(256) / 255
    linear = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)
    out, on = im[..., :4].copy(), im[..., 4] > 0
    out[on, :3] = to_picture((linear[im[..., :3][on]] + shine * linear[im[..., 4][on]][:, None]) / GAIN)
    return contrast(out, power)


def contrast(im, power):
    """The picture (as from render) in 3 channels, with a gamma curve on the stone alone: the floor and backdrop stay as they
    are. It turns about the stone's brightest parts, so white stone stays white while everything darker deepens."""
    rgb, stone = im[..., :3], im[..., 3]
    if power == 1 or not (stone > 250).any():
        return rgb.copy()
    top = max(np.percentile(rgb[stone > 250].max(-1), 99), 1.0)
    x = np.arange(256) / top
    curve = top * np.where(x < 1, np.minimum(x, 1) ** power, x)
    a = stone[..., None] / 255.0
    return (curve[rgb] * a + rgb * (1 - a) + 0.5).astype(np.uint8)


def grain(half, now, seen=False):
    """How grainy a picture is, in brightness steps, from the same picture at half as many samples: the change between the
    two is as large as the grain that is left. Taken where it is grainiest, as a dark stone on a clean floor would hide it.
    seen: as it looks, not as it measures. The same grain shows less on dark, mottled stone than on pale stone, so there it
    counts for less; without this, dark looks went on for three or more times as long as pale ones, looking finished."""
    change = (now - half).mean(-1) ** 2
    h, w = (n // 16 * 16 for n in change.shape)
    if not h or not w:
        return float(np.sqrt(change.mean()))
    tiles = change[:h, :w].reshape(h // 16, 16, w // 16, 16).mean((1, 3))
    if seen:
        light = now.mean(-1)[:h, :w].reshape(h // 16, 16, w // 16, 16).mean((1, 3))
        tiles = tiles / np.interp(light, [90, 190], [1.7, 1.0]) ** 2
    return float(np.sqrt(np.percentile(tiles, 95)))


def smooth(rgb, strength):
    """Takes off the last faint grain. Kept to half of the grain's own size: that removes about half of it, while more
    would wipe out faint veins and clouds along with it."""
    try:
        import cv2
    except ImportError:
        return rgb
    clean = cv2.fastNlMeansDenoisingColored(np.ascontiguousarray(rgb), None, strength, strength, 3, 15).astype(np.float32)
    # It works in whole brightness steps, which draws rings in a soft shadow. So put back the gentle change it rounded away,
    # and round with a trace of noise.
    clean += cv2.GaussianBlur(rgb.astype(np.float32) - clean, (0, 0), 6)
    dice = np.random.default_rng(1).random(rgb.shape[:2], np.float32)[..., None]
    return np.clip(clean + dice, 0, 255).astype(np.uint8)


def render(model_path, recipe, camera, size, scale=1.0, voxel=None, layer=0.2, samples=SAMPLES, clean=CLEAN, stop=None, show=None,
           log=lambda *a: None, device=None, light_from="Left"):
    """A picture (height, width, 5) of the stone: red, green, blue, how much of each pixel is stone, and the reflections in
    its surface, still to be added (finish does that). camera: (eye, target, up, vertical view angle in degrees) in the model's
    coordinates; size: (width, height); samples: at most this many per pixel, fewer once the grain is below clean; stop: a file whose appearance ends the render early, keeping the picture so far;
    light_from: one of LIGHTS;
    show: called with (picture, samples done, samples wanted) now and then. Returns (picture, a line about how it went)."""
    dev = device or devices()[0]
    import pyopencl as cl
    if voxel is None:                                 # close-ups get a finer grid
        eye, target, _, angle = camera
        seen = 2 * np.linalg.norm(np.subtract(eye, target)) * np.tan(np.radians(angle) / 2)
        voxel = ("close", 130e6) if seen < 0.6 * _tallest(model_path, scale) else ("whole", 60e6)
    ready = prepare(model_path, recipe, scale, voxel, log, stop)
    if ready is None or (stop and os.path.exists(stop)):
        return None, ""                               # stopped before there was a picture
    mat, D, h, origin = ready
    on = dev.name.strip() + (" (built-in graphics, so slower)" if built_in(dev) else "")
    log("Rendering on " + on)
    if built_in(dev):
        log("Only built-in graphics were found. If this computer has a separate graphics card, its driver may have stopped: "
            "restart StoneMaker, and if that doesn't help, the computer.")
    ctx = cl.Context([dev])
    q = cl.CommandQueue(ctx)
    try:
        prg = cl.Program(ctx, (Path(__file__).parent / "data" / "stone.cl").read_text("utf-8"))
        kernel = cl.Kernel(prg.build("-cl-fast-relaxed-math -cl-mad-enable"), "sample")
        ro = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
        W, H = int(size[0]), int(size[1])
        eye, target, up, angle = camera
        eye, target = np.asarray(eye, float) - origin, np.asarray(target, float) - origin
        fwd = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        tv = np.tan(np.radians(angle) / 2)
        key, strength, sky = lamp(fwd, right, light_from)
        cam = np.r_[eye, fwd, right, np.cross(right, fwd), tv * W / H, tv, key, strength, floor_light(key, strength, sky)].astype(np.float32)
        light = np.zeros((H, W, 6), np.float32)
        bufs = [cl.Buffer(ctx, ro, hostbuf=np.ascontiguousarray(a)) for a in (D, mat, optics(recipe), cam)]
        out = cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=light)
        i32, f32 = np.int32, np.float32
        kernel.set_args(bufs[0], bufs[1], i32(mat.shape[0]), i32(mat.shape[1]), i32(mat.shape[2]), f32(h), bufs[2], bufs[3],
                        i32(W), i32(H), i32(0), f32(SKY * sky), f32(ZENITH * sky), f32(0.25), f32(layer), f32(0), i32(-1), out)
        t0 = shown = time.time()
        rows, done = min(16, H), 0                    # Windows resets a graphics card that is busy for 2 s: small bites
        halted, half, wanted, look, g = False, None, samples, 8, None
        while done < wanted and not halted:
            kernel.set_arg(10, i32(done))
            y = 0
            while y < H:
                n = min(rows, H - y)
                t = time.time()
                cl.enqueue_nd_range_kernel(q, kernel, (W, n), None, global_work_offset=(0, y))
                q.finish()
                t = time.time() - t
                y += n
                if t > 0.3:
                    rows = max(1, rows // 2)
                elif t < 0.08 and rows < H:
                    rows = min(H, rows * 2)
                if stop and os.path.exists(stop):
                    halted = True
                    break
            else:
                done += 1
            if done == look and not halted:           # has the grain gone? if not, how many more will it take?
                cl.enqueue_copy(q, light, out)
                now = to_picture((light[..., :3] + light[..., 5:]) / done).astype(np.float32)
                if half is not None:
                    g = grain(half, now) * done ** 0.5            # the grain of one sample: it falls with the root
                    look_g = grain(half, now, seen=True) * done ** 0.5
                    wanted = min(samples, max(done, int(np.ceil((look_g / clean) ** 2)))) if clean else samples
                half, look = now, done * 2
            if show and (time.time() - shown > (1.0 if done < 16 else 3.0)) and done and not halted:
                cl.enqueue_copy(q, light, out)
                show(picture(light, done), done, wanted)
                shown = time.time()
        cl.enqueue_copy(q, light, out)
    except cl.Error as e:
        raise OSError("The graphics card couldn't finish the render (%s)." % str(e).splitlines()[0]) from None
    el = max(time.time() - t0, 1e-3)
    count = np.full((H, 1, 1), max(done, 1), np.float32)
    if halted:
        count[:y] = done + 1                          # rows that got one more sample before the stop
    note = "%d samples in %.0f s on %s (%.0f million light steps a second)" % (done, el, on, light[..., 3].sum() / el / 1e6)
    if _TOOK:
        note += ". Before that: " + ", ".join("%s %.0f s" % (k, v) for k, v in _TOOK.items())
    log(note)
    im = picture(light, count)
    if clean and g and done:
        left = 0.5 * g / done ** 0.5
        im = np.concatenate([smooth(im[..., :3], left), im[..., 3:4], smooth(im[..., 4:].repeat(3, 2), left)[..., :1]], -1)
    return im, note
