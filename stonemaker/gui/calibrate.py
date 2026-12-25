"""Calibrate filaments: print a coupon, photograph it, and keep what it shows for the preview."""
import datetime
from pathlib import Path

import numpy as np
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
                               QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from .. import coupon as C
from ..preview import _lin_to_srgb, filament_optics

ROLE_WORDS = {"skin": "jade skin", "clear": "clear", "core": "white core (the reference)", "accent": "accent",
              "dark": "dark veins and markers", "flake": "flakes and markers"}
SW, SH = 22, 16                  # size of one step in the swatch strips (px)


def _strip(colours):
    """A row of sRGB swatches, one per step, from linear colours (9, 3)."""
    rgb = (_lin_to_srgb(np.asarray(colours, float)) * 255).astype(np.uint8)
    img = np.ascontiguousarray(np.repeat(np.repeat(rgb[None], SH, 0), SW, 1))
    q = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(q.copy())


def _predict(col, k, steps, backing):
    t = np.exp(-np.outer(steps, k))
    return col * (1 - t) + backing * t


class CalibrateDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.family = C.FAMILY_OF_ENGINE[win.recipe.engine]
        self.roles = list(win.recipe.roles)
        self.found = {}                           # coupon position -> (RowResult, tile)
        self.use = {}                             # coupon position -> QCheckBox
        self.setWindowTitle("Calibrate filaments")
        self.resize(720, 640)
        lay = QVBoxLayout(self)
        intro = QLabel(
            "Translucent filaments print darker and less clear than their TD suggests, and every printer and setting "
            "differs. A small coupon printed with your filaments, and one photo of it, tells StoneMaker how they "
            "really look, so the preview matches your prints.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        box = QGroupBox("1. Print the coupon")
        g = QVBoxLayout(box)
        tools = QLabel(self._tool_list())
        tools.setWordWrap(True)
        g.addWidget(tools)
        row = QHBoxLayout()
        save = QPushButton("Save coupon 3MF…")
        save.clicked.connect(self.save_coupon)
        row.addWidget(save)
        how = QLabel("Print it with your usual settings for StoneMaker prints. "
                     "Snap the support fins off the standing tile.")
        how.setWordWrap(True)
        row.addWidget(how, 1)
        g.addLayout(row)
        lay.addWidget(box)

        box = QGroupBox("2. Photograph it")
        g = QVBoxLayout(box)
        shoot = QLabel("Lay both tiles flat, face up and side by side, on a plain surface. Shoot from straight above in "
                       "soft, even light: shade, an overcast day or near a window. No direct sun and no flash, "
                       "which glint off the layers. Both tiles should fill most of the picture.")
        shoot.setWordWrap(True)
        g.addWidget(shoot)
        lay.addWidget(box)

        box = QGroupBox("3. Load the photo")
        g = QVBoxLayout(box)
        row = QHBoxLayout()
        self.open_btn = QPushButton("Open photo…")
        self.open_btn.clicked.connect(self.open_photo)
        row.addWidget(self.open_btn)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        row.addWidget(self.status, 1)
        g.addLayout(row)
        self.results = QWidget()
        self.grid = QGridLayout(self.results)
        self.grid.setContentsMargins(0, 6, 0, 0)
        g.addWidget(self.results)
        g.addStretch(1)
        lay.addWidget(box, 1)

        self.buttons = QDialogButtonBox()
        self.apply_btn = self.buttons.addButton("Use these measurements", QDialogButtonBox.AcceptRole)
        self.apply_btn.setEnabled(False)
        self.buttons.addButton(QDialogButtonBox.Close)
        self.buttons.accepted.connect(self.apply)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)

    # ---------- the tools the coupon is printed with ----------
    def _tools(self):
        """{coupon position: (tool number, filament name)} from the roles' current tools."""
        out = {}
        for pos, role in enumerate(self.roles, 1):
            t = self.win.assignment[role][0]
            out[pos] = (t, self.win.tools[t - 1].get("name") or "")
        return out

    def _tool_list(self):
        kind = "jade" if self.family == "jade" else "marble and granite"
        lines = ["The %s coupon is printed with the filaments loaded for %s looks:" % (self.family, kind)]
        for pos, (t, name) in sorted(self._tools().items()):
            lines.append("&nbsp;&nbsp;Tool %d: %s <span style='color:#666'>(%s)</span>"
                         % (t, name or "unnamed", ROLE_WORDS.get(self.roles[pos - 1], self.roles[pos - 1])))
        shared = self._shared()
        if shared:
            lines.append("<span style='color:#b35c00'>⚠ %s. The coupon needs four different filaments: change the "
                         "tools under Used by this look first.</span>" % shared)
        return "<br>".join(lines)

    def _shared(self):
        tools = self._tools()
        for a in tools:
            for b in tools:
                if a < b and tools[a][0] == tools[b][0]:
                    return "%s and %s share Tool %d" % (self.roles[a - 1], self.roles[b - 1], tools[a][0])
        return None

    def save_coupon(self):
        if self._shared():
            QMessageBox.warning(self, "Calibrate filaments", self._shared() + ". The coupon needs four different "
                                "filaments: pick a different tool for one of them under Used by this look.")
            return
        start = str(Path(self.win.settings.value("out_dir", str(Path.home()))) /
                    ("StoneMaker %s coupon.3mf" % self.family))
        path, _ = QFileDialog.getSaveFileName(self, "Save calibration coupon", start, "3MF project (*.3mf)")
        if not path:
            return
        try:
            C.write_coupon(path, self.family, self._tools())
        except Exception as e:
            QMessageBox.warning(self, "Calibrate filaments", "Couldn't save the coupon: %s" % e)
            return
        self.win.settings.setValue("out_dir", str(Path(path).parent))
        self.win.log("Saved the %s calibration coupon to %s" % (self.family, path))
        self.status.setText("Coupon saved. Print it, then come back and load a photo of it.")

    # ---------- reading the photo ----------
    def open_photo(self):
        start = self.win.settings.value("last_photo_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Photo of the coupon", start,
                                              "Photos (*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG);;All files (*)")
        if not path:
            return
        self.win.settings.setValue("last_photo_dir", str(Path(path).parent))
        self.open_btn.setEnabled(False)
        self.apply_btn.setEnabled(False)
        self.status.setText("Reading the photo…")
        self.win.workers.submit("calibrate", "read_coupon", (path,), self._read, self._failed, tag="calibrate")

    def _failed(self, msg):
        self.open_btn.setEnabled(True)
        self.status.setText("<span style='color:#b00'>%s</span>" % msg)

    def _read(self, results):
        self.open_btn.setEnabled(True)
        fams = {fam for fam, _ in results}
        if not results:
            self._failed("No coupon found in this photo. Check that all four corner squares of each tile are in the "
                         "picture, sharp and not in glare.")
            return
        if self.family not in fams:
            other = sorted(fams)[0]
            self._failed("This is the %s coupon. To use it, switch to a %s look first (the coupon measures the "
                         "filaments loaded for those looks)." % (other, "jade" if other == "jade" else "marble or granite"))
            return
        tiles = sorted(t.upper() for fam, t in results if fam == self.family)
        missing = {"TOP", "WALL"} - set(tiles)
        note = "Found the %s tile%s." % (" and ".join(tiles), "s" if len(tiles) > 1 else "")
        if "TOP" in missing:
            note += " The flat TOP tile wasn't found, so the WALL tile is used: include both for the best result."
        self.found = C.measured_rows(results)[self.family]
        self.status.setText(note)
        self._show()

    def _show(self):
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w:
                w.deleteLater()
        tools = self._tools()
        heads = ["", "Filament", "Your coupon", "Preview now", "Measured", ""]
        for c, h in enumerate(heads):
            self.grid.addWidget(QLabel("<b>%s</b>" % h), 0, c)
        self.use = {}
        r = 0
        for pos, (row, tile) in sorted(self.found.items()):
            role = self.roles[pos - 1]
            t, name = tools[pos]
            r += 1
            steps = np.asarray(C.STEPS_BY_TILE[tile])
            white = row.measured.get("white")
            seen = white if white is not None else next(iter(row.measured.values()))
            back = seen[0]
            f = dict(self.win.tools[t - 1])
            if "was" in f:                        # recoloured by hand
                f["own_color"] = True
            f.pop("optics", None)                 # what the preview shows without a measurement of its own
            col0, k0 = filament_optics(f, role)
            use = QCheckBox("Tool %d" % t)
            warn = C.check(row)
            use.setChecked(warn is None)
            self.use[pos] = use
            self.grid.addWidget(use, r, 0)
            lab = QLabel("%s<br><span style='color:#666'>%s</span>" % (name or "unnamed", ROLE_WORDS.get(role, role)))
            self.grid.addWidget(lab, r, 1)
            for c, cols in ((2, seen), (3, _predict(col0, k0, steps, back)), (4, _predict(row.colour, row.k, steps, back))):
                pic = QLabel()
                pic.setPixmap(_strip(cols))
                pic.setToolTip("Steps from %s to %s mm of filament over the %s"
                               % (0, steps[-1], "white" if white is not None else "black"))
                self.grid.addWidget(pic, r, c)
            st = QLabel("<span style='color:#b35c00'>⚠ check</span>" if warn else "<span style='color:#1f6f43'>✓</span>")
            st.setToolTip(warn or "The steps follow a smooth curve (fit error %.3f)" % row.rms)
            self.grid.addWidget(st, r, 5)
        self.grid.setColumnStretch(1, 1)
        hint = QLabel("<span style='color:#666'>Each strip runs from no filament to the thickest step, over white (the "
                      "white itself is measured over black: how well it covers). \"Measured\" is "
                      "what the preview will show with these measurements; it should look like your coupon.</span>")
        hint.setWordWrap(True)
        self.grid.addWidget(hint, r + 1, 0, 1, 6)
        self.apply_btn.setEnabled(bool(self.found))

    def apply(self):
        tools = self._tools()
        source = "calibration coupon, %s" % datetime.date.today().isoformat()
        done = []
        for pos, (row, tile) in self.found.items():
            if self.use.get(pos) and self.use[pos].isChecked():
                t = tools[pos][0]
                own = (self.win.tools[t - 1].get("color") or "#FFFFFF") if pos == C.WHITE else None
                self.win.tools[t - 1]["optics"] = C.optics_of(row, source, own)
                self.win.tools[t - 1].pop("was", None)          # measured as it is now, whatever its colour was before
                done.append(t)
        if not done:
            self.reject()
            return
        self.win.optics_changed()
        self.win.log("Measured filaments saved for Tool %s. The preview now uses them."
                     % ", ".join(str(t) for t in sorted(done)))
        self.accept()
