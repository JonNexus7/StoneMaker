"""The jade engine's quicker blur must average like the plain one it replaced."""
import numpy as np
from scipy import ndimage

from stonemaker.engines.jade import _blur, _gradient


def test_blur_matches_a_plain_gaussian():
    x = np.indices((90, 90, 90)) - 45
    r = np.sqrt((x ** 2).sum(0))
    shell = (r > 29) & (r < 30.5)
    at = np.stack(np.nonzero(shell))
    v = np.sin(at[0] / 5.0) + np.cos(at[2] / 7.0)
    for sigma in (1.5, 4.0, 5.0, 10.0):
        a, w = np.zeros(shell.shape), np.zeros(shell.shape)
        a[shell], w[shell] = v, 1
        want = ndimage.gaussian_filter(a, sigma)[shell] / ndimage.gaussian_filter(w, sigma)[shell]
        assert np.abs(_blur(v, at, shell.shape, sigma) - want).max() < 0.03 * np.ptp(want), sigma


def test_gradient_at_points():
    a = np.random.default_rng(1).random((9, 8, 7))
    at = np.stack(np.nonzero(a > 0.3))
    assert np.allclose(_gradient(a, at), np.stack([g[tuple(at)] for g in np.gradient(a)], 1))
