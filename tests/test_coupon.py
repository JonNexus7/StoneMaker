import pytest
import numpy as np

from stonemaker import coupon as C


def test_marker_ids_map_to_tiles():
    assert C.which_marker(0) == ("jade", "top", 0)
    assert C.which_marker(7) == ("jade", "wall", 3)
    assert C.which_marker(12) == ("stone", "top", 2)
    assert C.which_marker(40) is None
    ids = [i for v in C.MARKER_IDS.values() for i in v]
    assert len(ids) == len(set(ids)) == 16


def test_markers_are_mirror_safe():
    """A mirrored marker must not read as any valid code, so mirrored photos can't be misread."""
    import pytest
    cv2 = pytest.importorskip("cv2")
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    for mid in [i for v in C.MARKER_IDS.values() for i in v]:
        img = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, mid, 120, borderBits=1), 40, 40, 40, 40,
                                 cv2.BORDER_CONSTANT, value=255)
        _, ids, _ = det.detectMarkers(img)
        assert ids is not None and ids.ravel().tolist() == [mid]
        _, ids, _ = det.detectMarkers(cv2.flip(img, 1))
        assert ids is None, "marker %d reads as %s when mirrored" % (mid, ids.ravel().tolist())


def test_fit_recovers_a_clear_filament_with_both_backings():
    d = np.asarray(C.STEPS)
    col, k = C.srgb_to_lin([0.91, 0.90, 0.82]), 0.15
    t = np.exp(-k * d)[:, None]
    back = np.array([0.05, 0.25, 0.08])                      # a dark green backing
    white_row = col * (1 - t) + t
    dark_row = col * (1 - t) + back * t
    got_col, got_k, rms = C._fit([(white_row, white_row[0]), (dark_row, dark_row[0])])
    assert abs(got_k - k) < 1e-3 and np.allclose(got_col, col, atol=1e-3) and rms < 1e-4


def test_rescue_one_bad_bit():
    """A marker with any one misprinted bit is either read as itself, corners in the right order, or not at all."""
    cv2 = pytest.importorskip("cv2")
    from stonemaker.coupon import _rescue
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    cell, pad = 20, 40
    rescued = total = 0
    for mid in [i for ids in C.MARKER_IDS.values() for i in ids]:
        base = cv2.aruco.generateImageMarker(d, mid, 6 * cell)
        for bi in range(16):
            m = base.copy()
            y, x = (1 + bi // 4) * cell, (1 + bi % 4) * cell
            m[y:y + cell, x:x + cell] = 255 - m[y:y + cell, x:x + cell]
            img = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
            s = 6 * cell
            q = np.float32([[pad, pad], [pad + s, pad], [pad + s, pad + s], [pad, pad + s]])
            for r in range(4):
                out = _rescue(img, [np.roll(q, r, axis=0).reshape(1, 4, 2)])
                total += 1
                if out:
                    assert out[0][1] == mid
                    assert np.allclose(out[0][0].reshape(4, 2), q)
                    rescued += 1
    assert rescued > 0.9 * total
