"""Painted areas of a model, three brushes: "keep clear" (no veins, flakes or spots there, just the plain look),
"white" (toward the look's lightest part) and "rich" (more of the pattern, deeper colour).

The painting is a list of brush dabs [x, y, z, radius, nx, ny, nz, strength, brush] (n: which way the surface faces;
strength 0-1; brush 0 keep clear, 1 white, 2 rich, 3 an eraser) in the model's own frame (scaled, resting on z = 0, as both the
voxel grid and the preview use it). Older paintings have fewer columns: keep clear at full strength. It belongs to the
model, not the look: the app keeps it per model and adds it to the recipe it hands to the preview and Make 3MF as
params["keep_clear"].
"""
import numpy as np
from scipy.spatial import cKDTree


KEY = "keep_clear"
MAX_DABS = 20000
FRAY = 0.35          # beyond a dab's radius the clear area frays out over this share of the radius
CLEAR, WHITE, RICH, ERASE = 0, 1, 2, 3     # ERASE: an eraser dab, taking away what earlier dabs painted
BRUSHES = ("Keep clear", "White", "Rich")
REACH = 6.0          # how deep a dab clears straight into the model (mm): below every look's layers


def full(dabs):
    """The dabs as an (n, 9) array, older ones filled in (a painting can mix them: one painted before brushes had a
    strength or a type, carried on with today's): no surface direction (a ball), full strength, keep clear."""
    if dabs is None or len(dabs) == 0:
        return np.zeros((0, 9))
    pad = (0.0, 0.0, 0.0, 1.0, CLEAR)                             # nx, ny, nz, strength, brush
    rows = []
    for d in dabs:
        d = [float(v) for v in d]
        if len(d) not in (4, 7, 8, 9):
            raise ValueError("a dab has %d numbers" % len(d))
        rows.append(d + list(pad[len(d) - 4:]))
    return np.array(rows, float)


def valid(dabs):
    """True if dabs is a list of [x, y, z, r], [x, y, z, r, nx, ny, nz], [..., strength] or [..., strength, brush]
    (n: which way the surface faces; strength 0-1; brush 0, 1 or 2), with r > 0, small enough to keep in a recipe.
    Rows of different lengths may be mixed."""
    try:
        if len(dabs) == 0:
            return True
        a = full(dabs)
    except (TypeError, ValueError):
        return False
    return (len(a) <= MAX_DABS and np.isfinite(a).all() and (a[:, 3] > 0).all()
            and ((a[:, 7] > 0) & (a[:, 7] <= 1)).all() and np.isin(a[:, 8], (CLEAR, WHITE, RICH, ERASE)).all())


def fields(P, dabs):
    """How strongly each brush paints points P (n, 3): an array (3, n) of 0-1, one row per brush (CLEAR, WHITE, RICH).

    A dab with a surface direction reaches straight into the model under the painted surface, down to REACH, so
    layers under the surface go with it. It paints at its strength within its radius (what the brush shows); beyond
    it, it fades out over FRAY of the radius. The last stroke wins: a dab replaces what earlier dabs left there, in
    proportion to how fully it covers the point, so painting white over rich turns that spot white."""
    P = np.asarray(P, float)
    out = np.zeros((3, len(P)))
    if dabs is None or len(dabs) == 0 or len(P) == 0:
        return out
    D = full(dabs)
    reach = np.where(np.abs(D[:, 4:7]).sum(1) > 0, REACH, 0.0)
    span = (D[:, 3] * (1 + FRAY) + reach).max()
    lo, hi = D[:, :3].min(0) - span, D[:, :3].max(0) + span
    near = np.nonzero(((P >= lo) & (P <= hi)).all(1))[0]          # only points near the painting are worked out
    if not len(near):
        return out
    tree = cKDTree(D[:, :3])
    k = min(32, len(D))
    for c0 in range(0, len(near), 50000):                         # in blocks, to keep memory down
        sel = near[c0:c0 + 50000]
        Q = P[sel]
        _, idx = tree.query(Q, k=k, distance_upper_bound=span)
        idx = np.sort(idx.reshape(len(Q), k), axis=1)             # oldest dab first (misses sort to the end)
        hit = idx < len(D)
        j = np.minimum(idx, len(D) - 1)
        rel = Q[:, None, :] - D[j, :3]                            # (points, dabs, 3)
        n = D[j, 4:7]
        along = -(rel * n).sum(2)                                 # depth below the painted surface, along its normal
        tang = np.sqrt(np.maximum((rel ** 2).sum(2) - along ** 2, 0))
        col = (np.abs(n).sum(2) > 0) & (along > -0.5) & (along < REACH)
        dist = np.where(col, tang, np.linalg.norm(rel, axis=2))
        fall = np.where(hit, np.clip((1 + FRAY - dist / D[j, 3]) / FRAY, 0, 1), 0)   # 1 within the radius
        st, br = D[j, 7], D[j, 8].astype(int)
        S = np.zeros((3, len(Q)))
        for c in range(k):                                        # each dab in turn, oldest first
            f = fall[:, c]
            if not f.any():
                continue
            rub = br[:, c] == ERASE           # an eraser takes away its strength's share of everything there
            for b in range(3):
                mine = br[:, c] == b
                S[b] = np.where(mine, S[b] + f * (st[:, c] - S[b]), S[b] * (1 - f * np.where(rub, st[:, c], 1)))
        out[:, sel] = S
    return out


def prune(dabs):
    """The painting without dabs that no longer do anything: painting dabs an eraser at full strength later covered
    completely (with all of their fade, on much the same side of the model), and erasers with nothing left to take
    away. Keeps a long session of painting and erasing from piling up dabs."""
    if not len(dabs):
        return []
    D = full(dabs)
    keep = np.ones(len(D), bool)
    for e in np.nonzero((D[:, 8] == ERASE) & (D[:, 7] >= 1))[0]:
        older = np.nonzero(keep[:e] & (D[:e, 8] != ERASE))[0]
        if len(older):
            d = np.linalg.norm(D[older, :3] - D[e, :3], axis=1)
            same_side = (D[older, 4:7] * D[e, 4:7]).sum(1) > 0.8
            keep[older[(d + D[older, 3] * (1 + FRAY) <= D[e, 3]) & same_side]] = False
    paints = np.nonzero(keep & (D[:, 8] != ERASE))[0]
    for e in np.nonzero(D[:, 8] == ERASE)[0]:                      # erasers with no earlier painting in reach
        older = paints[paints < e]
        reach = D[older, 3] * (1 + FRAY) + D[e, 3] * (1 + FRAY) + 2 * REACH
        if not len(older) or (np.linalg.norm(D[older, :3] - D[e, :3], axis=1) > reach).all():
            keep[e] = False
    return [list(map(float, dabs[i])) if len(dabs[i]) == 9 else D[i].tolist() for i in np.nonzero(keep)[0]]


def strength(P, dabs):
    """How strongly points P are kept clear, 0 to 1 (the keep-clear row of fields())."""
    return fields(P, dabs)[CLEAR]


def mask(P, dabs):
    """True where points are fully kept clear."""
    return strength(P, dabs) >= 1


# ---------- kept per model, in the user folder ----------
def _file(model_path):
    """Where a model's painting is kept: named after its contents, so it follows the model if the file moves."""
    import hashlib
    from .filamentdb import user_dir
    h = hashlib.sha1(usedforsecurity=False)      # a fingerprint to recognise the file, not for security
    with open(model_path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return user_dir() / "paint" / (h.hexdigest() + ".json")


def load(model_path):
    """The model's painting at 100% scale ([x, y, z, r] list), or [] if there is none."""
    import json
    try:
        d = json.loads(_file(model_path).read_text("utf-8"))
        return full(d["keep_clear"]).tolist() if valid(d["keep_clear"]) else []   # every dab with all 9 numbers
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
