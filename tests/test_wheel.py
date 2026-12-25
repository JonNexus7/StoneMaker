"""Scrolling the panel must not change settings on the way past (a layer height once went to 0.12 mm unnoticed)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    from stonemaker.gui import app as A
except ImportError as e:
    pytest.skip("no Qt here: %s" % e, allow_module_level=True)


def test_wheel_leaves_boxes_and_sliders_alone():
    app = QApplication.instance() or QApplication([])
    box = A.ComboBox()
    box.addItems(["a", "b", "c"])
    spin, dspin, slider = A.SpinBox(), A.DoubleSpinBox(), A.Slider(Qt.Horizontal)
    for w, get in ((box, box.currentIndex), (spin, spin.value), (dspin, dspin.value), (slider, slider.value)):
        w.show()
        before = get()
        for up in (120, -120, -120):
            e = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, up), Qt.NoButton, Qt.NoModifier,
                            Qt.NoScrollPhase, False)
            app.sendEvent(w, e)
            assert not e.isAccepted()             # goes on to the panel, which scrolls
        assert get() == before
