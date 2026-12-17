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
