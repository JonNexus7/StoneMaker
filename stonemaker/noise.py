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
        p = np.asarray(p, dtype=np.float64)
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


def hash_noise(q, seed):
    """Smoothstep 3D value noise from a sine hash, range -0.5..0.5."""
    q = np.asarray(q, dtype=np.float64)
    k = np.floor(q).astype(np.int64)
    f = q - k
    f = f * f * (3 - 2 * f)
    out = 0.0
    for i in (0, 1):
        for j in (0, 1):
            for l in (0, 1):
                h = (np.sin((k[:, 0] + i) * 127.1 + (k[:, 1] + j) * 311.7 + (k[:, 2] + l) * 74.7 + seed) * 43758.5453) % 1.0
                out = out + h * (f[:, 0] if i else 1 - f[:, 0]) * (f[:, 1] if j else 1 - f[:, 1]) * (f[:, 2] if l else 1 - f[:, 2])
    return out - 0.5


def hash_turb(q, seed, octaves=4):
    t = np.zeros(len(q))
    a = 1.0
    for o in range(octaves):
        t += np.abs(hash_noise(q * (2 ** o), seed + o * 7.7)) * a
        a *= 0.5
    return t
