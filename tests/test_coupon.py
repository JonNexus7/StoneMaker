import numpy as np

from stonemaker import coupon as C


def test_marker_ids_map_to_tiles():
    assert C.which_marker(0) == ("jade", "top", 0)
    assert C.which_marker(7) == ("jade", "wall", 3)
    assert C.which_marker(10) == ("stone", "top", 2)
    assert C.which_marker(40) is None


def test_fit_recovers_a_clear_filament_with_both_backings():
    d = np.asarray(C.STEPS)
    col, k = C.srgb_to_lin([0.91, 0.90, 0.82]), 0.15
    t = np.exp(-k * d)[:, None]
    back = np.array([0.05, 0.25, 0.08])                      # a dark green backing
    white_row = col * (1 - t) + t
    dark_row = col * (1 - t) + back * t
    got_col, got_k, rms = C._fit([(white_row, white_row[0]), (dark_row, dark_row[0])])
    assert abs(got_k - k) < 1e-3 and np.allclose(got_col, col, atol=1e-3) and rms < 1e-4
