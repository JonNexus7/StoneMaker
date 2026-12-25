"""Seeded value noise used by every engine.

Two flavours are kept because the tested presets were tuned with them:
``PermNoise`` (permutation-table value noise, used by the jade engine) and
``hash_noise`` (sine-hash value noise, used by the marble and granite engines).
Changing either changes how every existing preset looks.
"""
import numpy as np


class PermNoise:
    """Quintic-smoothed 3D value noise from a seeded permutation table, range about -1..1."""

    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(256)
        self.perm = np.concatenate([perm, perm])
        self.val = rng.uniform(-1, 1, 256)

    def __call__(self, p):
        """In small pieces: they stay in the processor's cache, and Windows is slow to hand out big blocks of memory."""
        p = np.asarray(p, dtype=np.float64)
        n = 16384
        if len(p) <= n:
            return self._at(p)
        out = np.empty(len(p))
        for i in range(0, len(p), n):
            out[i:i + n] = self._at(p[i:i + n])
        return out

    def _at(self, p):
        pi = np.floor(p).astype(np.int64)
        pf = p - pi
        u = pf ** 3 * (pf * (pf * 6 - 15) + 10)
        xi, yi, zi = pi[:, 0] & 255, pi[:, 1] & 255, pi[:, 2] & 255
        P, V = self.perm, self.val

        def h(dx, dy, dz):
            return V[P[P[P[xi + dx] + yi + dy] + zi + dz]]

        def lerp(a, b, s):
            return a + (b - a) * s

        return lerp(
            lerp(lerp(h(0, 0, 0), h(1, 0, 0), u[:, 0]), lerp(h(0, 1, 0), h(1, 1, 0), u[:, 0]), u[:, 1]),
            lerp(lerp(h(0, 0, 1), h(1, 0, 1), u[:, 0]), lerp(h(0, 1, 1), h(1, 1, 1), u[:, 0]), u[:, 1]),
            u[:, 2],
        )

    def fbm(self, p, octaves=4):
        s, a, tot = 0.0, 1.0, 0.0
        for k in range(octaves):
            s = s + a * self(p * 2 ** k + k * 17.3)
            tot += a
            a *= 0.5
        return s / tot

    def turb(self, p, seed, octaves=4):
        t = np.zeros(len(p))
        a = 1.0
        for o in range(octaves):
            t += np.abs(self(p * (2 ** o) + seed)) * a
            a *= 0.5
        return t


LATTICE_MAX = 8_000_000     # lattice corners hashed at once (64 MB); larger requests are hashed per point


def _hash(a, b, c, seed):
    return (np.sin(a * 127.1 + b * 311.7 + c * 74.7 + seed) * 43758.5453) % 1.0


def hash_noise(q, seed):
    """Smoothstep 3D value noise from a sine hash, range -0.5..0.5.

    The sine hash is the slow part. Points are much denser than lattice corners (a voxel is 0.1 mm, a lattice
    cell is usually 0.5 mm or more), so the corners of the points' bounding box are hashed once into a table and
    looked up. The table holds exactly the values the per-point formula gives, so the result is identical."""
    q = np.asarray(q, dtype=np.float64)
    k = np.floor(q).astype(np.int64)
    f = q - k
    f = f * f * (3 - 2 * f)
    lo = k.min(axis=0) if len(k) else np.zeros(3, np.int64)
    span = (k.max(axis=0) - lo + 2) if len(k) else np.ones(3, np.int64)
    table = None
    if len(k) and int(np.prod(span)) <= min(LATTICE_MAX, 4 * len(k)):
        a = np.arange(lo[0], lo[0] + span[0])[:, None, None]
        b = np.arange(lo[1], lo[1] + span[1])[None, :, None]
        c = np.arange(lo[2], lo[2] + span[2])[None, None, :]
        table = _hash(a, b, c, seed).ravel()
        base = ((k[:, 0] - lo[0]) * span[1] + (k[:, 1] - lo[1])) * span[2] + (k[:, 2] - lo[2])
        steps = (span[1] * span[2], span[2], 1)
    w = [[np.ascontiguousarray(1 - f[:, d]), np.ascontiguousarray(f[:, d])] for d in range(3)]
    out = np.zeros(len(q))
    for i in (0, 1):
        for j in (0, 1):
            for l in (0, 1):
                if table is not None:
                    h = np.take(table, base + (i * steps[0] + j * steps[1] + l * steps[2]), mode="wrap")   # in range; skips a check
                else:
                    h = _hash(k[:, 0] + i, k[:, 1] + j, k[:, 2] + l, seed)
                h *= w[0][i]          # same products, in the same order, as h * wx * wy * wz
                h *= w[1][j]
                h *= w[2][l]
                out += h
    return out - 0.5


def hash_turb(q, seed, octaves=4):
    t = np.zeros(len(q))
    a = 1.0
    for o in range(octaves):
        t += np.abs(hash_noise(q * (2 ** o), seed + o * 7.7)) * a
        a *= 0.5
    return t
