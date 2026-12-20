"""Painted areas of a model: "keep clear" means no veins, flakes or spots there, just the plain look.

The painting is a list of brush dabs [x, y, z, radius, nx, ny, nz] (n: which way the surface faces) in the model's own frame (scaled, resting on z = 0, as both
the voxel grid and the preview use it). It belongs to the model, not the look: the app keeps it per model and adds it
to the recipe it hands to the preview and Make 3MF as params["keep_clear"].
"""
import numpy as np
from scipy.spatial import cKDTree

from .noise import PermNoise

KEY = "keep_clear"
MAX_DABS = 20000
FRAY = 0.35          # beyond a dab's radius the clear area frays out over this share of the radius
REACH = 6.0          # how deep a dab clears straight into the model (mm): below every look's layers


def valid(dabs):
    """True if dabs is a list of [x, y, z, r] or [x, y, z, r, nx, ny, nz] (n: which way the surface faces there), with
    r > 0, small enough to keep in a recipe."""
    try:
        a = np.asarray(dabs, float)
    except (TypeError, ValueError):
        return False
    if a.size == 0:
        return True
    return a.ndim == 2 and a.shape[1] in (4, 7) and len(a) <= MAX_DABS and np.isfinite(a).all() and (a[:, 3] > 0).all()


def mask(P, dabs):
    """True where points P (n, 3) are kept clear.

    A dab with a surface direction clears a column straight into the model under the painted surface, down to REACH,
    so layers under the surface (a black flake under the clear wall) are cleared as well as the surface itself.
    Fully clear within the dab's radius (what the brush shows); beyond it the clear area frays out over FRAY of the
    radius, so veins and flakes thin out and stop at a natural-looking edge instead of a hard circle."""
    P = np.asarray(P, float)
    out = np.zeros(len(P), bool)
    if dabs is None or len(dabs) == 0 or len(P) == 0:
        return out
    D = np.asarray(dabs, float)
    if D.shape[1] == 4:                                           # older paintings: no surface direction, a ball
        D = np.hstack([D, np.zeros((len(D), 3))])
    reach = np.where(np.abs(D[:, 4:]).sum(1) > 0, REACH, 0.0)
    span = (D[:, 3] * (1 + FRAY) + reach).max()
    lo, hi = D[:, :3].min(0) - span, D[:, :3].max(0) + span
    near = np.nonzero(((P >= lo) & (P <= hi)).all(1))[0]          # only points near the painting are worked out
    if not len(near):
        return out
    Q = P[near]
    k = min(24, len(D))
    _, idx = cKDTree(D[:, :3]).query(Q, k=k, distance_upper_bound=span)
    idx = idx.reshape(len(Q), k)
    hit = idx < len(D)
    j = np.minimum(idx, len(D) - 1)
    rel = Q[:, None, :] - D[j, :3]                                # (points, dabs, 3)
    n = D[j, 4:]
    along = -(rel * n).sum(2)                                     # depth below the painted surface, along its normal
    tang = np.sqrt(np.maximum((rel ** 2).sum(2) - along ** 2, 0))
    col = (np.abs(n).sum(2) > 0) & (along > -0.5) & (along < REACH)
    dist = np.where(col, tang, np.linalg.norm(rel, axis=2))
    r = D[j, 3]
    s = np.where(hit, np.clip((1 + FRAY - dist / r) / FRAY, 0, 1), 0).max(1)    # 1 within the radius, 0 past the fray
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
    """Dabs at 100% scale -> at the model's current scale (positions and radii scale; surface directions don't)."""
    return [[float(v) * scale for v in d[:4]] + [float(v) for v in d[4:]] for d in dabs]
