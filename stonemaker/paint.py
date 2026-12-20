"""Painted areas of a model: "keep clear" means no veins, flakes or spots there, just the plain look.

The painting is a list of brush dabs [x, y, z, radius] in the model's own frame (scaled, resting on z = 0, as both
the voxel grid and the preview use it). It belongs to the model, not the look: the app keeps it per model and adds it
to the recipe it hands to the preview and Make 3MF as params["keep_clear"].
"""
import numpy as np
from scipy.spatial import cKDTree

from .noise import PermNoise

KEY = "keep_clear"
MAX_DABS = 20000
SOLID = 0.6          # inside this share of a dab's radius it's fully clear; beyond it the clear area frays out


def valid(dabs):
    """True if dabs is a list of [x, y, z, r] with r > 0, small enough to keep in a recipe."""
    try:
        a = np.asarray(dabs, float)
    except (TypeError, ValueError):
        return False
    return (a.ndim == 2 and a.shape[1] == 4 and len(a) <= MAX_DABS and np.isfinite(a).all() and (a[:, 3] > 0).all()) \
        or (a.size == 0)


def mask(P, dabs):
    """True where points P (n, 3) are kept clear. The edge is irregular, so veins and flakes thin out and stop at a
    natural-looking boundary instead of a hard circle."""
    P = np.asarray(P, float)
    out = np.zeros(len(P), bool)
    if dabs is None or len(dabs) == 0 or len(P) == 0:
        return out
    D = np.asarray(dabs, float)
    rmax = D[:, 3].max()
    lo, hi = D[:, :3].min(0) - rmax, D[:, :3].max(0) + rmax
    near = np.nonzero(((P >= lo) & (P <= hi)).all(1))[0]          # only points near the painting are worked out
    if not len(near):
        return out
    Q = P[near]
    k = min(8, len(D))
    dist, i = cKDTree(D[:, :3]).query(Q, k=k, distance_upper_bound=rmax)
    dist, i = dist.reshape(len(Q), k), i.reshape(len(Q), k)
    hit = i < len(D)
    r = np.where(hit, D[np.minimum(i, len(D) - 1), 3], 1.0)
    s = np.where(hit, np.clip((1 - dist / r) / (1 - SOLID), 0, 1), 0).max(1)      # 1 well inside, 0 at the rim
    wobble = 0.5 + 0.45 * np.clip(PermNoise(97).fbm(Q / 1.6, 3) * 1.8, -1, 1)
    out[near] = (s >= 1) | (s > wobble)
    return out


# ---------- kept per model, in the user folder ----------
def _file(model_path):
    """Where a model's painting is kept: named after its contents, so it follows the model if the file moves."""
    import hashlib
    from .filamentdb import user_dir
    h = hashlib.sha1()
    with open(model_path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return user_dir() / "paint" / (h.hexdigest() + ".json")


def load(model_path):
    """The model's painting at 100% scale ([x, y, z, r] list), or [] if there is none."""
    import json
    try:
        d = json.loads(_file(model_path).read_text("utf-8"))
        return d["keep_clear"] if valid(d["keep_clear"]) else []
    except (OSError, ValueError, KeyError, TypeError):
        return []


def save(model_path, dabs):
    """Keep the model's painting (at 100% scale); an empty one removes the file."""
    import json
    f = _file(model_path)
    if not len(dabs):
        try:
            f.unlink()
        except OSError:
            pass
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"model": str(model_path), "keep_clear": [[round(float(v), 3) for v in d] for d in dabs]}),
                   "utf-8")
    tmp.replace(f)


def scaled(dabs, scale):
    """Dabs at 100% scale -> at the model's current scale (positions and radii both scale)."""
    return [[float(v) * scale for v in d] for d in dabs]
