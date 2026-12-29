"""The window that shows a rendered picture as it comes together."""
import os
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy, QVBoxLayout

LONGEST = 1600             # pixels along the picture's longer side


class Picture(QLabel):
    """A picture that fits the space it has."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet("background:#ececec")
        self.full = None
        self.light = None                  # the picture as rendered, before contrast
        self.power = self.shine = 1.0

    def show_array(self, im):
        self.light = im
        self.redraw()

    def forget(self):
        self.light = self.full = None
        self.clear()

    def set_contrast(self, percent):
        self.power = 1 + 0.8 * percent / 100
        self.redraw()

    def set_shine(self, percent):
        self.shine = percent / 100
        self.redraw()

    def redraw(self):
        """The picture with the contrast applied to the stone."""
        if self.light is None:
            return
        from ..render import finish
        im = finish(self.light, self.power, self.shine).copy(order="C")
        self.setStyleSheet("background:rgb(%d,%d,%d)" % tuple(int(v) for v in im[0].mean(0)))   # any space left blends in
        self.full = QPixmap.fromImage(QImage(im.data, im.shape[1], im.shape[0], 3 * im.shape[1], QImage.Format_RGB888).copy())
        self._fit()

    def _fit(self):
        if self.full is not None:
            r = self.devicePixelRatioF()
            pm = self.full.scaled(self.size() * r, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pm.setDevicePixelRatio(r)
            self.setPixmap(pm)

    def resizeEvent(self, e):
        self._fit()
        super().resizeEvent(e)


class RenderWindow(QDialog):
    def __init__(self, win):
        super().__init__(win, Qt.Window)
        self.win = win
        self.setWindowTitle("Render")
        self.resize(900, 760)
        g = win.settings.value("render/window")
        if g is not None:
            self.restoreGeometry(g)
        self.busy = False
        self.stop_file = None
        self.last_view = None
        self.again_after = False           # start over when this one has stopped (the light was changed)
        self.status = "Starting…"
        self.where = ""                    # said while rendering, when it isn't on a graphics card
        lay = QVBoxLayout(self)
        self.picture = Picture()
        lay.addWidget(self.picture, 1)
        self.line = QLabel()
        self.line.setWordWrap(True)
        self.line.setFixedHeight(2 * self.line.fontMetrics().lineSpacing() + 4)     # steady while the text changes
        lay.addWidget(self.line)
        row = QHBoxLayout()
        self.again = QPushButton("Render the main window's view")
        self.again.setToolTip("For another angle: turn or zoom the model in the main window, then press this")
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
        from ..render import LIGHTS
        from .app import ComboBox, Slider
        row.addWidget(QLabel("Light"))
        self.light = ComboBox()
        self.light.addItems(list(LIGHTS))
        self.light.setCurrentText(win.settings.value("render/light", "Left", type=str))
        self.light.setToolTip("Where the lamp is, as you look at the picture. Behind shows best how light glows through the stone; "
                              "Even is a cloudy day, with hardly any shadow. Changing it renders the same view again.")
        self.light.currentIndexChanged.connect(self.relight)
        row.addWidget(self.light)
        row.addWidget(QLabel("Contrast"))
        self.contrast = Slider(Qt.Horizontal)
        self.contrast.setRange(0, 100)
        self.contrast.setFixedWidth(110)
        self.contrast.setToolTip("Deepens the stone's darker parts; the background stays as it is. Changes the picture at once, without "
                                 "rendering again. 0 is the light as simulated.")
        self.contrast.valueChanged.connect(self.picture.set_contrast)
        self.contrast.valueChanged.connect(lambda v: win.settings.setValue("render/contrast", v))
        self.contrast.setValue(win.settings.value("render/contrast", 30, type=int))
        self.picture.set_contrast(self.contrast.value())
        row.addWidget(self.contrast)
        row.addWidget(QLabel("Shine"))
        self.shine = Slider(Qt.Horizontal)
        self.shine.setRange(0, 300)
        self.shine.setFixedWidth(110)
        self.shine.setToolTip("How strongly the surface mirrors the lamp and the room. A third of the way is smooth plastic as "
                              "simulated, 0 is matt, and further right is like varnish. Changes the picture at once.")
        self.shine.valueChanged.connect(self.picture.set_shine)
        self.shine.valueChanged.connect(lambda v: win.settings.setValue("render/shine", v))
        self.shine.setValue(win.settings.value("render/shine", 100, type=int))
        self.picture.set_shine(self.shine.value())
        row.addWidget(self.shine)
        lay.addLayout(row)
        self.aspect = None                 # the picture's width / height
        self.fit_timer = QTimer(self)      # after a resize settles, take away empty space above and below the picture
        self.fit_timer.setSingleShot(True)
        self.fit_timer.setInterval(150)
        self.fit_timer.timeout.connect(self._fit_window)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self._tick)
        self._buttons()

    def _fit_window(self):
        """Make the window as tall as the picture needs at its present width (narrower if that is too tall for the screen)."""
        if self.aspect is None or self.isMaximized() or self.isFullScreen():
            return
        rest_w, rest_h = self.width() - self.picture.width(), self.height() - self.picture.height()
        room = self.screen().availableGeometry().height() - 60 - rest_h
        w = min(self.picture.width(), int(room * self.aspect))
        w, h = w + rest_w, int(round(w / self.aspect)) + rest_h
        if abs(w - self.width()) > 2 or abs(h - self.height()) > 2:
            self.resize(w, h)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit_timer.start()

    def _buttons(self):
        self.again.setEnabled(not self.busy)
        self.stop_btn.setEnabled(self.busy)
        self.save_btn.setEnabled(self.picture.full is not None)

    def relight(self):
        """The same view again, with the light just picked."""
        self.win.settings.setValue("render/light", self.light.currentText())
        if self.busy:
            self.again_after = True
            self.stop()
        elif self.last_view is not None:
            self.start(same_view=True)

    def start(self, *_, same_view=False):
        w = self.win
        if self.busy or not w.model_path or w.display is None:
            return
        cam = w.plotter.camera
        vw, vh = w.plotter.window_size
        s = LONGEST / max(vw, vh, 1)
        size = (max(16, int(vw * s)), max(16, int(vh * s)))
        self.fit_timer.start()
        view = (tuple(cam.position), tuple(cam.focal_point), tuple(cam.up), float(cam.view_angle))
        if same_view and self.last_view is not None:
            view, size = self.last_view
        else:
            self.picture.forget()          # a new angle or a changed stone: don't leave the old picture up meanwhile
        self.last_view = view, size
        self.aspect = size[0] / size[1]
        self.stop_file = os.path.join(tempfile.gettempdir(), "stonemaker-stop-%d-%d" % (os.getpid(), time.monotonic_ns()))
        w.stop_fine(again=True)              # the render needs the computer more; the finer preview comes after it
        self.busy = True
        self.status = "Starting…"
        self.t0 = time.time()
        self.timer.start()
        self._buttons()
        self._tick()
        w.workers.submit("render", "render", (w.model_path, w._matched(), view, size, w.scale_spin.value() / 100,
                                              w.layer_box.currentData(), self.stop_file, self.light.currentText()), self._done, self._failed)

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
            self.status = "Collecting light%s: %d of %d. The grain fades as it goes; press Stop when it looks good." % (self.where, done, wanted)
            self._buttons()
        else:
            self.win.log("Render: " + msg)
            if msg.startswith("Rendering on "):
                self.where = " on built-in graphics" if "built-in" in msg else ""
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
        if self.again_after:
            self.again_after = False
            QTimer.singleShot(0, lambda: self.start(same_view=True))
        else:
            self.win.resume_fine()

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
        self.again_after = False
        self.stop()
        self.win.settings.setValue("render/window", self.saveGeometry())
        super().closeEvent(e)
