"""The window that shows a rendered picture as it comes together."""
import os
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy, QVBoxLayout

LONGEST = 1100             # pixels along the picture's longer side


class Picture(QLabel):
    """A picture that fits the space it has."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet("background:#ececec")
        self.full = None

    def show_array(self, im):
        im = im.copy(order="C")
        self.full = QPixmap.fromImage(QImage(im.data, im.shape[1], im.shape[0], 3 * im.shape[1], QImage.Format_RGB888).copy())
        self._fit()

    def _fit(self):
        if self.full is not None:
            self.setPixmap(self.full.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        self._fit()
        super().resizeEvent(e)


class RenderWindow(QDialog):
    def __init__(self, win):
        super().__init__(win, Qt.Window)
        self.win = win
        self.setWindowTitle("Render")
        self.resize(900, 760)
        self.busy = False
        self.stop_file = None
        self.status = "Starting…"
        lay = QVBoxLayout(self)
        self.picture = Picture()
        lay.addWidget(self.picture, 1)
        self.line = QLabel()
        self.line.setWordWrap(True)
        lay.addWidget(self.line)
        row = QHBoxLayout()
        self.again = QPushButton("Render the current view")
        self.again.setToolTip("Turn the model in the main window, then press this for a picture from there")
        self.again.clicked.connect(self.start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setToolTip("Stop here and keep the picture as it is")
        self.stop_btn.clicked.connect(self.stop)
        self.save_btn = QPushButton("Save picture…")
        self.save_btn.clicked.connect(self.save)
        for b in (self.again, self.stop_btn, self.save_btn):
            b.setAutoDefault(False)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self._tick)
        self._buttons()

    def _buttons(self):
        self.again.setEnabled(not self.busy)
        self.stop_btn.setEnabled(self.busy)
        self.save_btn.setEnabled(self.picture.full is not None)

    def start(self):
        w = self.win
        if self.busy or not w.model_path or w.display is None:
            return
        cam = w.plotter.camera
        vw, vh = w.plotter.window_size
        s = LONGEST / max(vw, vh, 1)
        size = (max(16, int(vw * s)), max(16, int(vh * s)))
        view = (tuple(cam.position), tuple(cam.focal_point), tuple(cam.up), float(cam.view_angle))
        self.stop_file = os.path.join(tempfile.gettempdir(), "stonemaker-stop-%d-%d" % (os.getpid(), time.monotonic_ns()))
        self.busy = True
        self.status = "Starting…"
        self.t0 = time.time()
        self.timer.start()
        self._buttons()
        self._tick()
        w.workers.submit("render", "render", (w.model_path, w._matched(), view, size, w.scale_spin.value() / 100,
                                              w.layer_box.currentData(), self.stop_file), self._done, self._failed)

    def _tick(self):
        el = int(time.time() - self.t0)
        self.line.setText("%s  %d:%02d" % (self.status, el // 60, el % 60))

    def progress(self, msg):
        """From the worker: a line of text, or (picture, samples done, samples wanted)."""
        if not self.busy:
            return
        if isinstance(msg, tuple):
            im, done, wanted = msg
            self.picture.show_array(im)
            self.status = "Collecting light: %d of %d. The grain fades as it goes; press Stop when it looks good." % (done, wanted)
            self._buttons()
        else:
            self.win.log("Render: " + msg)
            if msg.startswith(("Reading", "Laying", "Measuring", "Rendering")):
                self.status = msg + "…"
        self._tick()

    def stop(self):
        if self.busy and self.stop_file:
            self.status = "Stopping…"
            Path(self.stop_file).touch()
            self._tick()

    def _finish(self):
        self.busy = False
        self.timer.stop()
        try:
            os.unlink(self.stop_file)
        except OSError:
            pass
        self._buttons()

    def _done(self, res):
        im, note = res
        el = int(time.time() - self.t0)
        if note:
            self.picture.show_array(im)
            self.line.setText("Done in %d:%02d: %s" % (el // 60, el % 60, note))
        else:
            self.line.setText("Stopped.")
        self._finish()

    def _failed(self, msg):
        self._finish()
        self.win.log("Render failed:\n" + msg)
        last = msg.strip().splitlines()[-1]
        self.line.setText("The render failed.")
        QMessageBox.warning(self, "Render", "The render failed:\n\n" + last)

    def save(self):
        w = self.win
        d = w.settings.value("out_dir", str(Path(w.model_path).parent) if w.model_path else "")
        name = "".join(ch for ch in "%s - %s render" % (Path(w.model_path or "Stone").stem, w.recipe.name) if ch.isalnum() or ch in " -_")
        out, _ = QFileDialog.getSaveFileName(self, "Save picture", str(Path(d) / (name + ".png")), "PNG picture (*.png)")
        if out and not self.picture.full.save(out, "PNG"):
            QMessageBox.warning(self, "Render", "The picture couldn't be saved there.")

    def closeEvent(self, e):
        self.stop()
        super().closeEvent(e)
