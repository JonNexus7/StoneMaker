"""StoneMaker desktop app: pick a look, tune it with sliders, preview it on your model, make the 3MF."""
import json
import copy
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QGuiApplication, QIcon, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox,
    QSplitter, QToolBar, QVBoxLayout, QWidget,
)

from .. import __version__, engines
from ..presets import list_presets
from ..recipe import Recipe, RecipeError
from ..threemf import LAYER, LAYER_HEIGHTS, made_here

APP = "StoneMaker"
KOFI = "https://ko-fi.com/jons618960"
REPO = "https://github.com/JonNexus7/StoneMaker"

# Friendly names for the settings people touch most; anything else falls back to its key.
LABELS = {
    "veins": "Vein strength", "wall": "Clear wall", "nat_share": "Waxy white share", "nat_skin": "Clear over white", "min_w": "Narrowest white patch",
    "min_patch": "Smallest white patch", "feather": "Feather toward white", "dither": "Speckled edge width",
    "flat_deg": "Flat-top angle", "size_mm": "Cloud size", "size_frac": "Cloud size (share of model)",
    "grad": "Whiter low, greener high", "veinw": "Soft veining", "core_min": "Core no shallower than",
    "core_role": "Deep core material", "bed_skin": "Layer the bottom face", "vmode": "Accent style",
    "vshare": "Accent share", "vskin": "Skin over accent", "vskin_max": "Wandering skin over accent (max)",
    "vmin": "Accent thinnest", "vmax": "Accent thickest", "vminarea": "Smallest accent piece",
    "vnear": "Accent keeps clear of white", "vedge": "Accent edge softening", "vwid": "Main vein width",
    "vwid2": "Second vein width", "vlambda": "Main vein spacing", "vlambda2": "Second vein spacing",
    "vturb": "Vein turbulence", "vsec": "Second veins present", "seed": "Pattern seed",
    "pattern_scale": "Pattern size", "width_scale": "Vein width", "turb_scale": "Vein turbulence",
    "depth": "Layering depth", "grain": "Crystal size", "flake": "Flake size", "flake_share": "Black flake share",
    "chalky": "Chalky feldspar share", "halo": "Grey halo around veins", "min_piece": "Smallest vein piece", "glassy": "Glassy feldspar share", "cluster": "Clumping",
    "skin": "Grey over the stone", "folds": "Dark folds", "fold_size": "Fold width", "dirt": "Dirt", "streaks": "Rain streaks",
    "cracks": "Cracks", "crack_size": "Crack spacing", "crack_width": "Crack width", "pits": "Pits",
}
CHOICES = {"vmode": ["ridge", "spots", "all", "sheet", "marble"], "core_role": ["core", "clear"]}
ADVANCED = {"depth_u", "depth_mm", "body", "features", "layers", "clouds"}      # edited as text
SECTIONS = {"nat_share": "Waxy-white patches", "flat_deg": "Jade depth and clouds", "core_min": "Core",
            "vmode": "Accent (veins, moss)", "vwid": "Sheet and marble accent styles", "seed": "Pattern",
            "pattern_scale": "Veins", "grain": "Crystals", "skin": "Weathering", "cracks": "Cracks and pits"}
ROLE_HELP = {
    "skin": "Translucent jade-green filament: the skin over everything",
    "clear": "Clear, uncoloured filament with high optical clarity: clear layers and waxy-white patches. Ordinary natural PLA is often too cloudy",
    "core": "Opaque white filament: the core. In thin layers even an opaque white lets some light through, which is how "
            "marble's soft veins and clouds show. Whites differ, so for the best marble, measure yours with Calibrate…",
    "accent": "Darker translucent filament: veins and moss (jade) or grey layers (stone)",
    "dark": "Black filament: dark body, vein spines, or the dark in folds and cracks",
    "flake": "Black filament: biotite flakes",
}


# ------------------------------------------------------------------ background work
class _NoWheel:
    """The wheel scrolls the panel; it never changes the box or slider that happens to be under the mouse."""
    def wheelEvent(self, event):
        event.ignore()


class ComboBox(_NoWheel, QComboBox):
    pass


class DoubleSpinBox(_NoWheel, QDoubleSpinBox):
    pass


class SpinBox(_NoWheel, QSpinBox):
    pass


class Slider(_NoWheel, QSlider):
    pass


class Workers:
    """Two single-process pools (preview, make) so heavy maths never blocks the window, and a crash
    or out-of-memory in a worker can't take the app down. Results are picked up by a timer."""

    def __init__(self, on_log):
        import multiprocessing as mp
        self.ctx = mp.get_context("spawn")
        self.q = self.ctx.Queue()
        self.pools = {}
        self.pending = []
        self.on_log = on_log
        self.timer = QTimer()
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._poll)
        self.timer.start()

    def _pool(self, name):
        from concurrent.futures import ProcessPoolExecutor
        from . import worker
        if name not in self.pools:
            self.pools[name] = ProcessPoolExecutor(1, mp_context=self.ctx, initializer=worker.init_worker, initargs=(self.q,))
        return self.pools[name]

    def submit(self, pool, job, args, on_done=None, on_fail=None, tag=None):
        from . import worker
        fut = self._pool(pool).submit(worker.run, job, args, {}, tag or job)
        self.pending.append((fut, pool, on_done, on_fail))

    def _poll(self):
        import queue
        while True:
            try:
                tag, msg = self.q.get_nowait()
            except (queue.Empty, OSError, EOFError):
                break
            self.on_log(tag, msg)
        for item in list(self.pending):
            fut, pool, on_done, on_fail = item
            if not fut.done() or item not in self.pending:      # (a message box opened below lets this run again inside itself)
                continue
            self.pending.remove(item)
            try:
                status, res = fut.result()
            except Exception as e:                      # the worker process died (often out of memory)
                self.pools.pop(pool, None)
                status, res = "err", "The background worker stopped unexpectedly (%s). This usually means the " \
                                     "computer ran out of memory." % e.__class__.__name__
            cb = on_done if status == "ok" else on_fail
            if cb:
                cb(res)

    def cancel(self, pool):
        """Stop whatever runs in this pool now: its worker process is ended and a fresh one starts next time."""
        ex = self.pools.pop(pool, None)
        self.pending = [item for item in self.pending if item[1] != pool]
        if ex is not None:
            procs = list(getattr(ex, "_processes", {}).values())
            ex.shutdown(wait=False, cancel_futures=True)
            for p in procs:
                try:
                    p.terminate()
                except Exception:
                    pass

    def shutdown(self):
        self.timer.stop()
        for name in list(self.pools):
            self.cancel(name)


def _esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _test_dome():
    import manifold3d as mf
    import trimesh
    p = Path(tempfile.gettempdir()) / "stonemaker-test-dome.stl"
    if not p.exists():
        R = 13.0
        dome = mf.Manifold.sphere(1.0, 160).scale([R, R, R]) ^ mf.Manifold.cube([4 * R, 4 * R, 2 * R]).translate([-2 * R, -2 * R, 0])
        m = dome.to_mesh()
        trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)).export(p)
    return str(p)


# ------------------------------------------------------------------ widgets
HINT = ("Preview is approximate: it shows pattern, scale and roughly how deep and how white areas look. "
        "Judge final colours on a test print.")
PAINT_HINT = "Drag to paint, Shift-drag to erase. Right-drag turns the view, Ctrl + wheel sizes the brush."
STATUS_BUSY = "background:#fff4cc; color:#5a4500; padding:4px; font-weight:600;"
STATUS_IDLE = "color:#666; padding:4px;"


class NumberRow(QWidget):
    """Slider plus spin box for one numeric setting; optional on/off box for settings that can be unset."""
    changed = Signal()

    def __init__(self, key, spec, value):
        super().__init__()
        dflt, lo, hi, unit, _ = spec
        self.key, self.lo, self.hi = key, lo, hi
        self.is_int = isinstance(dflt, int) and not isinstance(dflt, bool)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.toggle = None
        if dflt is None:
            self.toggle = QCheckBox()
            self.toggle.setToolTip("Off: not used")
            self.toggle.setChecked(value is not None)
            self.toggle.toggled.connect(self._toggled)
            lay.addWidget(self.toggle)
        self.slider = Slider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.spin = SpinBox() if self.is_int else DoubleSpinBox()
        self.spin.setRange(lo, hi)
        if not self.is_int:
            self.spin.setDecimals(2)
            self.spin.setSingleStep(self._step())
        if unit:
            self.spin.setSuffix(" " + unit)
        self.spin.setFixedWidth(92)
        if not self.is_int:
            lay.addWidget(self.slider, 1)
        else:
            lay.addStretch(1)
        lay.addWidget(self.spin)
        self.set_value(value)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def _step(self):
        span = self.hi - self.lo
        return 0.01 if span <= 2 else (0.05 if span <= 10 else 0.5)

    def _toggled(self, on):
        self.slider.setEnabled(on)
        self.spin.setEnabled(on)
        self.changed.emit()

    def set_value(self, v):
        on = v is not None
        if self.toggle:
            self.toggle.setChecked(on)
            self.slider.setEnabled(on)
            self.spin.setEnabled(on)
        if v is None:
            v = self.lo
        self.spin.blockSignals(True)
        self.slider.blockSignals(True)
        self.spin.setValue(v)
        self.slider.setValue(int(round(1000 * (v - self.lo) / max(self.hi - self.lo, 1e-9))))
        self.spin.blockSignals(False)
        self.slider.blockSignals(False)

    def _from_slider(self, i):
        v = self.lo + (self.hi - self.lo) * i / 1000
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)
        self.changed.emit()

    def _from_spin(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(1000 * (v - self.lo) / max(self.hi - self.lo, 1e-9))))
        self.slider.blockSignals(False)
        self.changed.emit()

    def value(self):
        if self.toggle and not self.toggle.isChecked():
            return None
        v = self.spin.value()
        return int(v) if self.is_int else round(float(v), 3)


class ColorButton(QPushButton):
    changed = Signal(str)

    def __init__(self, hexc):
        super().__init__()
        self.setFixedSize(34, 24)
        self.set_color(hexc)
        self.clicked.connect(self._pick)

    def set_color(self, hexc):
        self.hexc = hexc or "#808080"
        # the selector keeps the colour on this button only; an unscoped style also painted the colour
        # picker (a child of the button) in the filament colour, so dark filaments made it unreadable
        self.setStyleSheet("ColorButton{background:%s; border:1px solid #777; border-radius:3px;}" % self.hexc)

    def _pick(self):
        c = QColorDialog.getColor(QColor(self.hexc), self.window(), "Filament colour")
        if c.isValid():
            self.set_color(c.name().upper())
            self.changed.emit(self.hexc)


class TextDialog(QDialog):
    def __init__(self, parent, title, text, hint="", readonly=False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(560, 420)
        lay = QVBoxLayout(self)
        if hint:
            lab = QLabel(hint)
            lab.setWordWrap(True)
            lay.addWidget(lab)
        self.edit = QPlainTextEdit(text)
        self.edit.setFont(QFont("Consolas" if sys.platform == "win32" else "Monospace", 10))
        self.edit.setReadOnly(readonly)
        lay.addWidget(self.edit)
        bb = QDialogButtonBox(QDialogButtonBox.Close if readonly else QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class LooksDialog(QDialog):
    """A photo of every preset, printed on a test dome or tile."""

    def __init__(self, parent, presets, current):
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QListView, QListWidget, QListWidgetItem
        super().__init__(parent)
        self.setWindowTitle("Choose a look")
        self.resize(900, 700)
        self.choice = None
        lay = QVBoxLayout(self)
        lab = QLabel("Each photo shows the preset printed on a 26 mm test dome or a 40 mm tile. Double-click to use one.")
        lab.setStyleSheet("color:#555;")
        lay.addWidget(lab)
        self.list = QListWidget()
        self.list.setViewMode(QListView.IconMode)
        self.list.setIconSize(QSize(190, 190))
        self.list.setGridSize(QSize(214, 246))
        self.list.setResizeMode(QListView.Adjust)
        self.list.setMovement(QListView.Static)
        self.list.setWordWrap(True)
        for name, path in presets.items():
            r = Recipe.load(path)
            photo = Path(path).with_suffix(".jpg")
            pm = QPixmap(str(photo)) if photo.exists() else QPixmap(190, 190)
            if not photo.exists():
                pm.fill(QColor("#dddddd"))
            text = r.name + ("  (draft)" if r.status == "draft" else "")
            it = QListWidgetItem(QIcon(pm), text)
            it.setData(Qt.UserRole, name)
            it.setToolTip("<b>%s</b><br>%s" % (_esc(r.name), _esc(r.notes or "")))
            self.list.addItem(it)
            if name == current:
                self.list.setCurrentItem(it)
        self.list.itemDoubleClicked.connect(self._accept)
        lay.addWidget(self.list, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _accept(self, *_):
        it = self.list.currentItem()
        if it:
            self.choice = it.data(Qt.UserRole)
            self.accept()


class SwatchModel(QAbstractTableModel):
    """The filament list for the library table. A model keeps typing fast: a new search swaps the list in one go
    instead of building thousands of table cells."""
    HEADERS = ["", "Maker", "Filament", "Colour", "TD", "Source"]

    def __init__(self):
        super().__init__()
        self.rows = []

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return self.HEADERS[section]
        return None

    def data(self, index, role=Qt.DisplayRole):
        sw = self.rows[index.row()]
        c = index.column()
        if role == Qt.BackgroundRole and c == 0:
            return QColor(sw["hex"])
        if role == Qt.DisplayRole:
            if c == 1:
                return sw.get("maker", "")
            if c == 2:
                return sw.get("type", "")
            if c == 3:
                return sw.get("name", "")
            if c == 4:
                return "" if sw.get("td") is None else "%.1f" % sw["td"]
            if c == 5:
                return "Polymaker" if sw.get("source") == "polymaker" else "FilamentColors"
        if role == Qt.TextAlignmentRole and c == 4:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None


class LibraryDialog(QDialog):
    """Search FilamentColors.xyz swatches and pick one for a tool."""

    def __init__(self, win, workers):
        from .. import filamentdb
        super().__init__(win)
        self.db = filamentdb
        self.win, self.workers, self.choice = win, workers, None
        self.setWindowTitle("Filament library")
        self.resize(760, 560)
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search, e.g. polymaker translucent grey")
        # wait for a pause in typing before searching
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.setInterval(150)
        self.search_timer.timeout.connect(self.refresh)
        self.search.textChanged.connect(self.search_timer.start)
        self.with_td = QCheckBox("Only with TD")
        self.with_td.setChecked(True)
        self.with_td.toggled.connect(self.refresh)
        top.addWidget(self.search, 1)
        top.addWidget(self.with_td)
        lay.addLayout(top)
        from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableView
        self.model = SwatchModel()
        self.rows = self.model.rows
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setDefaultSectionSize(self.table.fontMetrics().height() + 8)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 34)
        for c in (1, 2, 3):
            hh.setSectionResizeMode(c, QHeaderView.Stretch)
        # fixed widths: sizing to contents re-measures every row on each search, which made typing slow
        fm = self.table.fontMetrics()
        for c, sample in ((4, "TD 99.9"), (5, "FilamentColors")):
            hh.setSectionResizeMode(c, QHeaderView.Fixed)
            self.table.setColumnWidth(c, fm.horizontalAdvance(sample) + 24)
        self.table.doubleClicked.connect(self.accept_choice)
        lay.addWidget(self.table, 1)
        bottom = QHBoxLayout()
        self.status = QLabel()
        self.status.setTextFormat(Qt.RichText)
        self.status.setOpenExternalLinks(True)
        self.status.setWordWrap(True)
        bottom.addWidget(self.status, 1)
        self.update_btn = QPushButton("Download latest")
        self.update_btn.setToolTip("Fetch the current list from FilamentColors.xyz (about 2,300 filaments; takes a few minutes)")
        self.update_btn.clicked.connect(self.download)
        use = QPushButton("Use this filament")
        use.setDefault(True)
        use.clicked.connect(self.accept_choice)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        for w in (self.update_btn, use, cancel):
            bottom.addWidget(w)
        lay.addLayout(bottom)
        self.doc = filamentdb.load()
        self.refresh()

    def refresh(self):
        if not self.doc:
            self.model.set_rows([])
            self.rows = self.model.rows
            self.status.setText("No filament library found. Click <b>Download latest</b> to fetch it from "
                                "<a href='https://filamentcolors.xyz'>FilamentColors.xyz</a> (needs internet).")
            return
        hits = self.db.search(self.doc, self.search.text(), with_td=self.with_td.isChecked())
        shown = hits[:1000]
        self.model.set_rows(shown)
        self.rows = shown
        if shown:
            self.table.selectRow(0)
        more = "" if len(hits) <= len(shown) else " (first %d shown; type more to narrow)" % len(shown)
        fc = ("<a href='https://filamentcolors.xyz'>FilamentColors.xyz</a> (CC BY 4.0, updated %s)" % self.doc["fetched"]
              if self.doc.get("fetched") else "FilamentColors.xyz not downloaded yet")
        self.status.setText("%d matches%s. Data: %s; Polymaker filaments courtesy of "
                            "<a href='%s'>Polymaker</a>." % (len(hits), more, fc, self.db.POLYMAKER_URL))

    def accept_choice(self, *_):
        r = self.table.currentIndex().row()
        if not self.doc or r < 0 or r >= len(self.rows):
            return
        self.choice = self.rows[r]
        self.accept()

    def download(self):
        self.update_btn.setEnabled(False)
        self.status.setText("Downloading from FilamentColors.xyz…")
        self.win.library_dialog = self
        self.workers.submit("library", "fetch_library", (), self._downloaded, self._failed, tag="library")

    def progress(self, msg):
        self.status.setText("Downloading from FilamentColors.xyz… %s" % _esc(msg))

    def _downloaded(self, _):
        self.update_btn.setEnabled(True)
        self.doc = self.db.load()
        self.refresh()

    def _failed(self, msg):
        self.update_btn.setEnabled(True)
        self.status.setText("<span style='color:#a33'>Download failed:</span> %s" % _esc(msg.strip().splitlines()[-1]))


# ------------------------------------------------------------------ main window
class MainWindow(QMainWindow):
    update_signal = Signal(object)       # the latest release, from the background update check

    def __init__(self):
        super().__init__()
        self.update_signal.connect(self._update_checked)
        from .painting import Painter
        self.painter = Painter(self)
        self.setWindowTitle("%s %s" % (APP, __version__))
        self.resize(1400, 900)
        self.settings = QSettings(APP, APP)
        self.workers = Workers(self._worker_log)
        self.workers.submit("preview", "warm_up", ())   # start loading the maths libraries now
        self.presets = list_presets()
        self.tools = self._load_tools()
        self.recipe = None
        self.model_path = None
        self.display = None
        self.preview_busy = False
        self.preview_dirty = False
        self.making = False
        self.first_view = True
        self.param_rows = {}

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(600)
        self.timer.timeout.connect(self.start_preview)
        self.panel_timer = QTimer(self)
        self.panel_timer.setSingleShot(True)
        self.panel_timer.setInterval(1500)
        self.panel_timer.timeout.connect(self._build_filaments)
        self.fine_wanted = False           # the quick preview is on show and could still be refined
        self.fine_busy = False
        self.fine_result = None            # finished, waiting for the mouse to be let go
        self.fine_timer = QTimer(self)     # a short wait first, in case another change follows
        self.fine_timer.setSingleShot(True)
        self.fine_timer.setInterval(800)
        self.fine_timer.timeout.connect(self._start_fine)

        self._build_toolbar()
        self._build_body()
        self.statusBar().showMessage("Open a model, or try the test dome.")
        self.load_preset(self.settings.value("preset", "jade/icy"))

    # ---------- layout
    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.addToolBar(tb)

        def act(text, slot, key=None, tip=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if key:
                a.setShortcut(QKeySequence(key))
            if tip:
                a.setToolTip(tip)
            tb.addAction(a)
            return a

        act("Open model…", self.open_model, "Ctrl+O", "Open an STL, OBJ, 3MF or PLY of one closed solid")
        tb.addSeparator()
        act("Open recipe…", self.open_recipe, tip="Load a saved .stone.json recipe")
        act("Save recipe…", self.save_recipe, "Ctrl+S", "Save these settings and filaments as a recipe file")
        act("Copy share code", self.copy_code, tip="Copy a one-line code anyone can paste into StoneMaker")
        act("Paste share code…", self.paste_code, tip="Load settings from a share code someone posted")
        self.make_action = QAction("Make 3MF…", self)          # shortcut only; the button is in the side panel
        self.make_action.setShortcut(QKeySequence("Ctrl+M"))
        self.make_action.triggered.connect(self.make_3mf)
        self.addAction(self.make_action)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.update_action = act("Update available", self.show_update)
        self.update_action.setVisible(False)
        btn = tb.widgetForAction(self.update_action)
        if btn is not None:
            btn.setStyleSheet("color:#1f6f43; font-weight:bold")
        act("About", self.about)

    def _build_body(self):
        split = QSplitter()
        # left: controls
        self.side = QWidget()
        side_lay = QVBoxLayout(self.side)
        side_lay.setContentsMargins(8, 8, 8, 8)

        pr = QGroupBox("1   Model")
        pf = QFormLayout(pr)
        btns = QHBoxLayout()
        ob = QPushButton("Open model…")
        ob.clicked.connect(self.open_model)
        tb_ = QPushButton("Use test dome")
        tb_.setFlat(True)
        tb_.setStyleSheet("QPushButton{color:#1f6f43; text-decoration:underline; border:none; padding:4px;}")
        tb_.setToolTip("Swap in a 26 mm dome to try looks quickly")
        tb_.clicked.connect(self.use_test_dome)
        btns.addWidget(ob, 2)
        btns.addWidget(tb_, 1)
        pf.addRow(btns)
        self.model_label = QLabel("No model yet")
        self.model_label.setWordWrap(True)
        pf.addRow(self.model_label)
        self.scale_spin = DoubleSpinBox()
        self.scale_spin.setRange(1, 1000)
        self.scale_spin.setValue(100)
        self.scale_spin.setSuffix(" %")
        self.scale_spin.editingFinished.connect(self._scale_changed)
        pf.addRow("Scale", self.scale_spin)
        self.size_label = QLabel("")
        pf.addRow("Size", self.size_label)
        self.voxel_spin = DoubleSpinBox()
        self.voxel_spin.setRange(0.0, 0.3)
        self.voxel_spin.setSingleStep(0.01)
        self.voxel_spin.setDecimals(2)
        self.voxel_spin.setSpecialValueText("Automatic")
        self.voxel_spin.setSuffix(" mm")
        self.voxel_spin.setToolTip("Grid size for Make 3MF. Automatic is 0.1 mm (0.12 mm for big jade models). "
                                   "Larger is faster and uses less memory but loses fine detail.")
        pf.addRow("Detail (Make 3MF)", self.voxel_spin)
        self.layer_box = ComboBox()
        for x in LAYER_HEIGHTS:
            self.layer_box.addItem("%.2f mm%s" % (x, " (standard)" if x == LAYER else ""), x)
        try:
            i = LAYER_HEIGHTS.index(float(self.settings.value("layer_height", LAYER)))
        except ValueError:
            i = 0
        self.layer_box.setCurrentIndex(i)
        self.layer_box.currentIndexChanged.connect(
            lambda _: self.settings.setValue("layer_height", self.layer_box.currentData()))
        self.layer_box.setToolTip("Saved in the 3MF, so your slicer prints the model at this layer height. Thinner layers "
                                  "give smoother slopes and fades but need more tool changes: 0.10 mm takes about twice "
                                  "as many as 0.20 mm. The looks were tuned and test-printed at 0.20 mm.")
        pf.addRow("Layer height", self.layer_box)
        self.bed_edit = QLineEdit(self.settings.value("bed", "135,135"))
        self.bed_edit.setToolTip("x,y of the bed centre in mm, where the model is placed (135,135 for a 270 mm bed)")
        pf.addRow("Bed centre", self.bed_edit)
        side_lay.addWidget(pr)

        look = QGroupBox("2   Look")
        f = QFormLayout(look)
        self.preset_box = ComboBox()
        for name, path in self.presets.items():
            r = Recipe.load(path)
            label = "%s  (%s)" % (r.name, name.split("/")[0]) + ("  draft" if r.status == "draft" else "")
            self.preset_box.addItem(label, name)
        self.preset_box.activated.connect(lambda i: self.load_preset(self.preset_box.itemData(i)))
        row = QHBoxLayout()
        row.addWidget(self.preset_box, 1)
        browse = QPushButton("Browse looks…")
        browse.setToolTip("See a photo of each preset, printed on a test dome or tile")
        browse.clicked.connect(self.browse_looks)
        row.addWidget(browse)
        f.addRow("Preset", row)
        self.name_edit = QLineEdit()
        self.name_edit.textEdited.connect(self._name_changed)
        f.addRow("Name", self.name_edit)
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setStyleSheet("color:#555;")
        f.addRow(self.notes)
        side_lay.addWidget(look)

        self.fil_box = QGroupBox("3   Filaments")
        self.fil_grid = QGridLayout(self.fil_box)
        side_lay.addWidget(self.fil_box)

        self.set_box = QGroupBox("4   Settings")
        self.set_form = QFormLayout(self.set_box)
        self.set_form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        side_lay.addWidget(self.set_box)

        side_lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.side)
        scroll.setMinimumWidth(430)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        ll.addWidget(scroll, 1)
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(10, 8, 10, 10)
        self.make_button = QPushButton("5   Make 3MF…")
        self.make_button.setMinimumHeight(48)
        self.make_button.setToolTip("Build the full-quality multi-part 3MF for your slicer (Ctrl+M)")
        self.make_button.setStyleSheet(
            "QPushButton{background:#2E8B57;color:white;font-size:16px;font-weight:600;border:none;border-radius:6px;}"
            "QPushButton:hover{background:#34A065;} QPushButton:pressed{background:#267349;}"
            "QPushButton:disabled{background:#9DBFAA;color:#EEF5F0;}")
        self.make_button.clicked.connect(self.make_3mf)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setMinimumHeight(48)
        self.cancel_button.setFixedWidth(110)
        self.cancel_button.setToolTip("Stop making the 3MF. Nothing is saved.")
        self.cancel_button.setStyleSheet(
            "QPushButton{background:white;color:#a33;font-size:15px;font-weight:600;border:2px solid #c44;border-radius:6px;}"
            "QPushButton:hover{background:#fbeaea;}")
        self.cancel_button.clicked.connect(self.cancel_make)
        self.cancel_button.hide()
        row = QHBoxLayout()
        row.addWidget(self.make_button, 1)
        row.addWidget(self.cancel_button)
        bl.addLayout(row)
        self.make_status = QLabel()
        self.make_status.setWordWrap(True)
        self.make_status.setTextFormat(Qt.RichText)
        self.make_status.setOpenExternalLinks(False)
        self.make_status.linkActivated.connect(lambda _: self._show_folder())
        bl.addWidget(self.make_status)
        self._make_hint()
        ll.addWidget(bottom)
        split.addWidget(left)

        # right: 3D view and log
        right = QSplitter(Qt.Vertical)
        view_holder = QWidget()
        vl = QVBoxLayout(view_holder)
        vl.setContentsMargins(0, 0, 0, 0)
        from pyvistaqt import QtInteractor
        vbar = QHBoxLayout()
        vbar.setContentsMargins(6, 4, 6, 0)
        for text, tip, fn in (("Fit", "Zoom so the model fills the view", lambda: self.fit_view()),
                              ("Iso", "Corner view", lambda: self.set_view("iso", animate=True)),
                              ("Front", "Look from the front", lambda: self.set_view("front", animate=True)),
                              ("Side", "Look from the right", lambda: self.set_view("side", animate=True)),
                              ("Top", "Look straight down", lambda: self.set_view("top", animate=True))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setFixedHeight(26)
            b.setFocusPolicy(Qt.NoFocus)          # clicking a view button must not end editing elsewhere first
            b.clicked.connect(fn)
            vbar.addWidget(b)
        vbar.addStretch(1)
        self.colours_btn = QPushButton("Colours")
        self.colours_btn.setToolTip("Show the stone colours (off: plain shape, easier to judge the model's detail)")
        self.shadows_btn = QPushButton("Shadows")
        self.shadows_btn.setToolTip("Darken creases and hollows so the shape reads better (uses the graphics card)")
        for b, key in ((self.colours_btn, "view/colours"), (self.shadows_btn, "view/shadows")):
            b.setCheckable(True)
            b.setChecked(self.settings.value(key, True, type=bool))
            b.setFixedHeight(26)
            b.setFocusPolicy(Qt.NoFocus)
            b.toggled.connect(lambda on, k=key: (self.settings.setValue(k, on), self.redraw()))
            vbar.addWidget(b)
        self.render_btn = QPushButton("Render…")
        self.render_btn.setToolTip("A realistic picture from this angle: light is followed through the layers of filament on "
                                   "the graphics card. Getting a new look ready takes a minute or so for a big model; after "
                                   "that, other angles start quickly.")
        self.render_btn.setFixedHeight(26)
        self.render_btn.setFocusPolicy(Qt.NoFocus)
        self.render_btn.clicked.connect(self.open_render)
        vbar.addWidget(self.render_btn)
        self.paint_btn = QPushButton("Paint")
        self.paint_btn.setCheckable(True)
        self.paint_btn.setFixedHeight(26)
        self.paint_btn.setFocusPolicy(Qt.NoFocus)
        self.paint_btn.setToolTip("Paint where the look should change: Keep clear for plain areas with no veins, black "
                                  "flakes or spots (a face, eyes, hands), White toward the look's lightest part, Rich "
                                  "for more pattern and deeper colour. Drag on the model to paint, Shift-drag to erase, "
                                  "Ctrl + wheel or [ and ] change the brush size. Right-drag (or Alt + drag) turns the "
                                  "view; the wheel zooms.")
        self.paint_btn.toggled.connect(self._paint_mode)
        vbar.addWidget(self.paint_btn)
        self.paint_row = QWidget()            # the brush controls: beside the line under the view while painting
        prow = QHBoxLayout(self.paint_row)
        prow.setContentsMargins(6, 0, 6, 0)
        from ..paint import BRUSHES
        from .painting import TINTS
        from PySide6.QtGui import QPixmap
        self.brush_box = ComboBox()
        for name, tint in zip(BRUSHES, TINTS):
            pm = QPixmap(12, 12)
            pm.fill(QColor(*[int(v) for v in tint]))
            self.brush_box.addItem(QIcon(pm), name)
        pm = QPixmap(12, 12)
        pm.fill(QColor(217, 51, 51))
        self.brush_box.addItem(QIcon(pm), "Erase")
        self.brush_box.setToolTip("Which brush: Keep clear (plain: no veins, flakes or spots), White (toward the "
                                  "look's lightest: white feldspar, the lighter of marble's body and veins, jade's "
                                  "waxy white) or Rich (more pattern: black grains, wider veins, deeper green jade). "
                                  "The last stroke wins where brushes overlap. Erase takes away any painting (as Shift-drag "
                                  "does with any brush). Keys C, W, R and E pick them.")
        self.brush_box.setFixedHeight(26)
        self.brush_box.setFocusPolicy(Qt.NoFocus)
        self.brush_box.hide()
        prow.addWidget(self.brush_box)
        self.brush_box.currentIndexChanged.connect(lambda i: self.painter.refresh_ring())
        self.brush_spin = DoubleSpinBox()
        self.brush_spin.setRange(0.5, 50)
        self.brush_spin.setDecimals(1)
        self.brush_spin.setSuffix(" mm")
        self.brush_spin.setValue(4.0)
        self.brush_spin.setToolTip("Brush size (radius). Ctrl + mouse wheel, or [ and ], make it smaller and bigger.")
        self.brush_spin.setFixedHeight(26)
        self.brush_spin.hide()
        prow.addWidget(self.brush_spin)
        self.strength_spin = SpinBox()
        self.strength_spin.setRange(10, 100)
        self.strength_spin.setSingleStep(10)
        self.strength_spin.setValue(100)
        self.strength_spin.setSuffix(" %")
        self.strength_spin.setPrefix("Strength ")
        self.strength_spin.setToolTip("How far the brush moves the look. Keep clear at 100%: no pattern left (plain); "
                                      "less leaves some (granite keeps that share of its dark grains, veins get "
                                      "thinner). White and Rich likewise go part of the way. Keys 1-9 set 10-90%, 0 "
                                      "sets 100%, as in Photoshop.")
        self.strength_spin.setFixedHeight(26)
        self.strength_spin.hide()
        prow.addWidget(self.strength_spin)
        self.paint_clear_btn = QPushButton("Clear painting")
        self.paint_clear_btn.setFixedHeight(26)
        self.paint_clear_btn.setFocusPolicy(Qt.NoFocus)
        self.paint_clear_btn.clicked.connect(self._clear_painting)
        self.paint_clear_btn.hide()
        prow.addWidget(self.paint_clear_btn)
        from PySide6.QtGui import QShortcut
        for key, f in (("[", 1 / 1.15), ("]", 1.15)):        # brush size, as in Photoshop
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(lambda f=f: self._brush_step(f))
        for k in range(10):                                   # strength: 1-9 for 10-90%, 0 for 100%, as in Photoshop
            sc = QShortcut(QKeySequence(str(k)), self)
            sc.activated.connect(lambda k=k: self._strength_key(k))
        for i, key in enumerate("CWRE"):                      # brush: C keep clear, W white, R rich, E erase
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(lambda i=i: self._brush_key(i))
        vl.addLayout(vbar)
        self.paint_row.hide()
        self.plotter = QtInteractor(view_holder)
        self.plotter.set_background("#ececec")
        self._set_lights()
        vl.addWidget(self.plotter.interactor)
        from .viewcube import ViewCube
        self.viewcube = ViewCube(self.plotter, self.animate_to, None)
        self.mesh_bounds = None
        self.anim = None
        self.hint = QLabel(HINT)              # under the view; also shows Loading model… / Updating preview…
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(STATUS_IDLE)
        self.hint.setFixedHeight(2 * self.hint.fontMetrics().lineSpacing() + 12)   # the same height either way
        self.view_status = self.hint
        foot = QHBoxLayout()                  # one height with or without the brush controls, so painting never resizes the view
        foot.setContentsMargins(0, 0, 0, 0)
        foot.setSpacing(0)
        foot.addWidget(self.hint, 1)
        foot.addWidget(self.paint_row)
        vl.addLayout(foot)
        right.addWidget(view_holder)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        self.log_view.setFont(QFont("Consolas" if sys.platform == "win32" else "Monospace", 9))
        right.addWidget(self.log_view)
        right.setSizes([700, 160])
        split.addWidget(right)
        split.setSizes([460, 940])
        self.setCentralWidget(split)

        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setRange(0, 0)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self._show_empty()

    def _show_empty(self):
        self.plotter.clear()
        self.plotter.add_text("Open a model (STL, OBJ, 3MF, PLY)\nor click Test dome", position="upper_left",
                              font_size=12, color="#555555")
        self.plotter.render()

    # ---------- recipe <-> widgets
    def set_recipe(self, recipe):
        self.recipe = recipe
        key = self._setup_for(recipe.engine)
        if key != self.setup_key:                  # jade <-> stone: switch to the filaments loaded for that kind of look
            self.setups[self.setup_key] = self.tools
            self.setup_key = key
            self.tools = self.setups[key]
        self.wanted = copy.deepcopy(recipe.filaments)          # what the look was designed with
        self._assign()
        self._sync_recipe_filaments()
        self.name_edit.setText(recipe.name)
        self.name_edit.setCursorPosition(0)
        self.notes.setText(recipe.notes or "")
        self._build_filaments()
        self._build_settings()
        self.request_preview()

    def load_preset(self, name):
        if name not in self.presets:
            name = next(iter(self.presets))
        i = self.preset_box.findData(name)
        self.preset_box.setCurrentIndex(i)
        self.settings.setValue("preset", name)
        self.set_recipe(Recipe.load(self.presets[name]))

    def browse_looks(self):
        dlg = LooksDialog(self, self.presets, self.preset_box.currentData())
        if dlg.exec() == QDialog.Accepted and dlg.choice:
            self.load_preset(dlg.choice)

    def _name_changed(self, text):
        self.recipe.name = text

    def _touched(self):
        if self.recipe.status != "custom":
            self.recipe.status = "custom"
            self.preset_box.setToolTip("Changed from the preset")

    # ---------- filaments: what is loaded on the printer, and which tool each role uses
    # Two printer setups are remembered: one for jade looks, one for stone (marble and granite) looks, because the
    # filaments are swapped on the printer between them. Picking a look switches to its setup; edits stay with it.
    SETUP_PRESET = {"jade": "jade/icy", "stone": "marble/nero-marquina"}
    SETUP_NAME = {"jade": "jade setup", "stone": "stone setup"}

    @staticmethod
    def _setup_for(engine):
        return "jade" if engine == "jade" else "stone"

    def _default_tools(self, key):
        r = Recipe.load(self.presets.get(self.SETUP_PRESET[key]) or next(iter(self.presets.values())))
        return [dict({k: f.get(k) for k in ("name", "color", "td")}, loaded=True)
                for f in sorted(r.filaments.values(), key=lambda f: f["slot"])]

    @staticmethod
    def _guess_setup(tools):
        """A filament list with a clearly green filament in it is a jade setup; anything else is a stone setup."""
        for t in tools:
            c = (t.get("color") or "#808080").lstrip("#")
            try:
                r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
            except ValueError:
                continue
            if g > r + 25 and g > b + 10:
                return "jade"
        return "stone"

    def _reset_tools(self):
        kind = "jade" if self.setup_key == "jade" else "stone"
        if QMessageBox.question(self, APP, "Put back the default filaments for %s looks?\n\nThe filaments you set for "
                                "%s looks are replaced; the other setup is kept." % (kind, kind)) != QMessageBox.Yes:
            return
        self.tools = self._default_tools(self.setup_key)
        self._save_tools()
        self._assign()
        self._sync_recipe_filaments()
        self._build_filaments()
        self.request_preview()

    def _load_tools(self):
        """The filaments loaded on the printer for each setup, kept between sessions in the StoneMaker data folder."""
        import json
        from ..filamentdb import user_dir
        self.tools_file = user_dir() / "tools.json"

        from ..recipe import _optics_ok

        def clean(tools):
            if isinstance(tools, list) and tools and all(isinstance(t, dict) for t in tools):
                out = [dict({"name": t.get("name") or "", "color": t.get("color") or "#808080", "td": t.get("td"),
                             "loaded": t.get("loaded", True) is not False},
                            **({"optics": t["optics"]} if _optics_ok(t.get("optics")) else {}),
                            **({"was": t["was"]} if isinstance(t.get("was"), str) else {}))
                       for t in tools][:16]
                while len(out) < 4:                  # older lists could be shorter; the extra tools start empty
                    out.append({"name": "", "color": "#808080", "td": None, "loaded": False})
                return out
            return None

        self.setups = {}
        try:
            doc = json.loads(self.tools_file.read_text(encoding="utf-8"))
            for key, tools in (doc.get("setups") or {}).items():
                if key in self.SETUP_PRESET and clean(tools):
                    self.setups[key] = clean(tools)
            if not self.setups and clean(doc.get("tools")):          # older single list: jade or stone, by its colours
                self.setups[self._guess_setup(clean(doc["tools"]))] = clean(doc["tools"])
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        for key in self.SETUP_PRESET:
            usual = {t["name"]: t["color"] for t in self._default_tools(key)}
            for t in self.setups.setdefault(key, self._default_tools(key)):
                old = usual.get(t["name"])           # recoloured before the app kept track of that
                if t.get("optics") and "was" not in t and old and old.upper() != t["color"].upper():
                    t["was"] = old
        self.setup_key = "jade"
        self._save_tools()
        return self.setups["jade"]

    def _save_tools(self):
        import json
        if hasattr(self, "setup_key") and hasattr(self, "tools"):
            self.setups[self.setup_key] = self.tools
        try:
            self.tools_file.write_text(json.dumps({"setups": self.setups}, indent=2), encoding="utf-8")
        except OSError as e:
            self.log("Couldn't save your filament list: %s" % e)

    def _assign(self):
        """Match the loaded filaments to the roles this look prints. Roles it doesn't print (Carrara's dark,
        Nero Marquina's accent with the halo off) get no say, so they can't take a filament a used role needs."""
        from ..recipe import assign_tools, _warning
        self.used = self.recipe.used_roles()
        loaded = self._loaded()
        self.assignment = assign_tools({r: self.wanted[r] for r in self.used}, [self.tools[n - 1] for n in loaded], loaded)
        for role in self.recipe.roles:
            if role not in self.assignment:                       # left out of the file (or nothing loaded)
                t = self.wanted[role].get("slot", 1)
                self.assignment[role] = (t if t in loaded or not loaded else loaded[0],
                                         None if loaded or role not in self.used else "no tool is ticked as loaded")
        self.clear_by_hand = False
        self.no_clear = bool(loaded) and self._lacks_clear()

    def _lacks_clear(self):
        """True if this look needs a clear filament and the tool found for it can't stand in for one."""
        from ..match import lacks_clear
        if "clear" not in self.used:
            return False
        t = min(self.assignment["clear"][0], len(self.tools))
        shared = any(self.assignment[r][0] == t for r in self.used if r != "clear")
        return lacks_clear(self.wanted["clear"], dict(self.tools[t - 1], slot=t), shared)

    def _recheck_clear(self):
        """After a filament's details change: is there a clear one now, or no longer?"""
        if self.clear_by_hand or not (self.no_clear or self._lacks_clear()):
            return
        was = self.no_clear
        self._assign()
        if self.no_clear != was:
            self.panel_timer.start()             # after the typing, or the box being typed in would vanish

    NO_CLEAR = {"jade": "The white patches will be solid white, without the clear layer over them.",
                "marble": "The clear outer layer will be left out, so the stone will have less depth and shine.",
                "granite": "The clear outer layer will be left out. It will still look good, but feel rougher."}

    def _no_clear_text(self):
        return ("This look needs a clear filament (uncoloured, with high optical clarity), and none is loaded. %s If you do have one loaded, "
                "check its TD in the Filaments box, or choose its tool next to Clear." % self.NO_CLEAR.get(self.recipe.engine, ""))

    def _loaded(self):
        """Tool numbers that have a filament loaded."""
        return [i + 1 for i, t in enumerate(self.tools) if t.get("loaded", True)]

    def _sync_recipe_filaments(self):
        """Point every role at its tool's filament (what the 3MF, recipes and share codes record)."""
        from ..recipe import _warning
        for role, (t, _) in list(self.assignment.items()):
            t = min(t, len(self.tools))
            if role == "clear" and self.no_clear:       # left out: the recipe keeps asking for what it was made with
                self.recipe.filaments[role] = copy.deepcopy(self.wanted[role])
                self.assignment[role] = (t, self._no_clear_text())
                continue
            tool = self.tools[t - 1]
            self.recipe.filaments[role] = {"slot": t, "name": tool["name"], "color": tool["color"], "td": tool["td"]}
            if "was" in tool:                     # recoloured by hand: use that colour, not a measurement of the old one
                self.recipe.filaments[role]["own_color"] = True
            elif tool.get("optics"):              # measured from the user's calibration coupon: the preview uses it
                self.recipe.filaments[role]["optics"] = tool["optics"]
            self.assignment[role] = (t, _warning(self.wanted[role], tool))
        used = [r for r in getattr(self, "used", self.recipe.roles) if not (r == "clear" and self.no_clear)]
        for role in used:                         # two roles on one tool print as one: their layers merge
            t, warn = self.assignment[role]
            others = [o for o in used if o != role and self.assignment[o][0] == t]
            if others:
                share = "shares Tool %d with %s, so those layers merge" % (t, " and ".join(others))
                self.assignment[role] = (t, share if not warn else warn + "; " + share)

    def _build_filaments(self):
        self.match_note = None                   # rebuilt below
        while self.fil_grid.count():
            item = self.fil_grid.takeAt(0)
            if item.widget():
                item.widget().hide()             # gone at once, even before Qt gets round to deleting it
                item.widget().deleteLater()
        g = self.fil_grid
        head = QLabel("<b>Loaded on your printer</b> <span style='color:#666'>(%s, kept between sessions)</span>"
                      % self.SETUP_NAME[self.setup_key])
        head.setToolTip("StoneMaker remembers one set of filaments for jade looks and one for marble and granite looks, "
                        "since you swap spools between them. Edits stay with the set shown here.")
        g.addWidget(head, 0, 0, 1, 5)
        self.tool_widgets = []
        for i, tool in enumerate(self.tools):
            r = i + 1
            on = tool.get("loaded", True)
            lab = QCheckBox("Tool %d" % (i + 1))
            lab.setChecked(on)
            lab.setToolTip("Ticked: this tool has the filament below loaded. Untick an empty tool; its details are "
                           "kept for when you load the spool again.")
            lab.toggled.connect(lambda v, i=i: self._tool_loaded(i, v))
            col = ColorButton(tool["color"])
            name = QLineEdit(tool["name"])
            name.setPlaceholderText("Filament name")
            name.setToolTip(tool["name"])
            name.setCursorPosition(0)              # show the start of a long name, not its end
            td = DoubleSpinBox()
            td.setRange(0, 100)
            td.setDecimals(1)
            td.setSpecialValueText("TD ?")
            td.setPrefix("TD ")
            td.setValue(tool["td"] or 0)
            td.setToolTip("Transmission distance (HueForge TD). Low = opaque, high = clear. ? = unknown.")
            lib = QPushButton("Library…")
            lib.setToolTip("Pick this filament from the FilamentColors.xyz library (colour and TD)")
            col.changed.connect(lambda v, i=i: self._tool_set(i, "color", v))
            name.editingFinished.connect(lambda i=i, w=name: (self._tool_set(i, "name", w.text()), w.setToolTip(w.text()),
                                                              w.setCursorPosition(0)))
            td.valueChanged.connect(lambda v, i=i: self._tool_set(i, "td", float(v) or None))
            lib.clicked.connect(lambda _=False, i=i: self.pick_from_library(i))
            if tool.get("optics") and "was" not in tool:      # measured: the preview doesn't use the TD, so show that instead
                td = QPushButton("Measured")
                td.setStyleSheet("color:#1f6f43")
                td.setToolTip("The preview uses this filament's colour and clarity as measured from your calibration "
                              "coupon (%s), not its TD. Click to forget the measurement."
                              % (tool["optics"].get("source") or "photo"))
                td.clicked.connect(lambda _=False, i=i: self._forget_optics(i))
            for c, w in enumerate([lab, col, name, td, lib]):
                g.addWidget(w, r, c)
                if w is not lab:
                    w.setEnabled(on)
            self.tool_widgets.append((col, name, td))
        r = len(self.tools) + 1
        cnt = SpinBox()
        cnt.setRange(1, 16)
        cnt.setValue(len(self.tools))
        cnt.setPrefix("Tools: ")
        cnt.setToolTip("How many tools or filament slots your printer has (tick the ones that have a filament loaded)")
        cnt.valueChanged.connect(self._tool_count)
        g.addWidget(cnt, r, 0, 1, 2)
        auto = QPushButton("Auto-match roles")
        auto.setToolTip("Choose the best tool for each role from the filaments loaded")
        auto.clicked.connect(lambda: (self._assign(), self._sync_recipe_filaments(), self._build_filaments(), self.request_preview()))
        g.addWidget(auto, r, 2)
        reset = QPushButton("Defaults")
        reset.setToolTip("Put back the default filaments for this kind of look (jade or stone)")
        reset.clicked.connect(self._reset_tools)
        g.addWidget(reset, r, 3)
        cal = QPushButton("Calibrate…")
        cal.setToolTip("Print a small coupon with these filaments and photograph it, so the preview shows their real "
                       "colour and clarity on your printer")
        cal.clicked.connect(self.calibrate)
        g.addWidget(cal, r, 4)
        r += 1
        g.addWidget(QLabel("<b>Used by this look</b>"), r, 0, 1, 5)
        self.role_status = {}
        for role in self.recipe.roles:
            r += 1
            t, warn = self.assignment[role]
            lab = QLabel(role.capitalize())
            if role not in self.used:
                lab.setEnabled(False)
                note = QLabel("<span style='color:#888'>not used by this look</span>")
                note.setToolTip("These settings print no %s part, so it doesn't need a tool." % role)
                g.addWidget(lab, r, 0)
                g.addWidget(note, r, 1, 1, 4)
                continue
            lab.setToolTip(ROLE_HELP.get(role, ""))
            box = ComboBox()
            missing = role == "clear" and self.no_clear
            if missing:
                box.addItem("None loaded", 0)
            for n in self._loaded():
                box.addItem("Tool %d  %s" % (n, self.tools[n - 1]["name"]), n)
            box.setCurrentIndex(0 if missing else max(0, box.findData(t)))
            box.setToolTip("The look was designed with: %s" % (self.wanted[role].get("name") or self.wanted[role].get("color")))
            box.currentIndexChanged.connect(lambda i, role=role, box=box: self._role_tool(role, box.itemData(i)))
            st = QLabel()
            self.role_status[role] = st
            g.addWidget(lab, r, 0)
            g.addWidget(box, r, 1, 1, 3)
            g.addWidget(st, r, 4)
            self._show_status(role)
        if self.no_clear:
            r += 1
            note = QLabel("<span style='color:#b35c00'>%s</span>" % self._no_clear_text())
            note.setWordWrap(True)
            g.addWidget(note, r, 0, 1, 5)
        r += 1
        match = QCheckBox("Match this look to my filaments")
        match.setChecked(self._matching())
        match.setToolTip("This look was tuned with particular filaments. If yours are clearer or denser (measured with "
                         "Calibrate…), the translucent layers are made thicker or thinner so the look keeps the same "
                         "depth. Colours stay your filaments' own.")
        match.toggled.connect(self._set_matching)
        g.addWidget(match, r, 0, 1, 5)
        r += 1
        self.match_note = QLabel()
        self.match_note.setWordWrap(True)
        g.addWidget(self.match_note, r, 0, 1, 5)
        self._show_match()
        g.setColumnStretch(2, 1)

    # ---------- matching the look to the loaded filaments
    MATCH_WORDS = {"skin": "jade skin", "clear": "clear", "accent": "accent", "core": "white", "dark": "dark",
                   "flake": "flakes"}

    def _matching(self):
        return str(self.settings.value("match", "true")).lower() == "true"

    def _set_matching(self, on):
        self.settings.setValue("match", "true" if on else "false")
        self._show_match()
        self.request_preview()

    def _match_factors(self):
        from ..match import factors, hides_under_white
        return factors(self.wanted, self.recipe.filaments, [r for r in self.used if not (r == "clear" and self.no_clear)],
                       hides_under_white(self.recipe.engine, self.recipe.params))

    def _show_match(self):
        from ..match import describe
        note = getattr(self, "match_note", None)
        if note is None:
            return
        fs = self._match_factors()
        if not fs:
            text = "Your filaments match the ones this look was made with: nothing to change."
        else:
            text = describe(fs, self.MATCH_WORDS)
            text = text[0].upper() + text[1:] + "."
            if not self._matching():
                text = "Off. With it on: " + text[0].lower() + text[1:]
        note.setText("<span style='color:#666'>%s</span>" % text)

    def _matched(self, name=None):
        """The recipe to preview or make: with the look matched to the loaded filaments, if that's on."""
        from ..match import apply, scale
        params = copy.deepcopy(self.recipe.params)
        if self._matching():
            params = apply(self.recipe.engine, params, scale(self._match_factors()))
        if self.painter.dabs:
            from ..paint import KEY
            params[KEY] = self.painter.dabs_now()
        rec = Recipe(self.recipe.engine, params, copy.deepcopy(self.recipe.filaments))
        if name is not None:
            rec.name = name
        if self.no_clear:
            from ..match import without_clear
            rec = without_clear(rec)
        return rec

    def _show_status(self, role):
        t, warn = self.assignment[role]
        st = self.role_status.get(role)
        if st is None:
            return
        if warn:
            st.setText("<span style='color:#b35c00'>⚠ check</span>")
            st.setToolTip(warn)
        else:
            st.setText("<span style='color:#1f6f43'>✓</span>")
            st.setToolTip("Good match for this look")

    def _tool_set(self, i, key, value):
        if self.tools[i].get(key) == value:
            return
        tool = self.tools[i]
        if key == "color":
            from ..preview import measured_optics
            if "was" in tool:
                if value.upper() == tool["was"].upper():
                    del tool["was"]
                    self.log("Tool %d has its measured colour back, so its measurement is used again." % (i + 1))
                    QTimer.singleShot(0, self._build_filaments)
            elif tool.get("optics") or measured_optics(tool["name"]):
                tool["was"] = tool["color"]
                self.log("Tool %d has a new colour, so the measurement made with %s is set aside: the preview works from the "
                         "new colour and the TD. Put %s back to use it again." % (i + 1, tool["was"], tool["was"]))
                QTimer.singleShot(0, self._build_filaments)
        tool[key] = value
        if key == "name":
            tool.pop("was", None)
        if key == "name" and self.tools[i].pop("optics", None):      # a different filament: the measurement was
            self.log("Tool %d's measurement was for another filament, so it's forgotten." % (i + 1))   # for the old one
            QTimer.singleShot(0, self.request_preview)
        self._save_tools()
        self._recheck_clear()
        self._sync_recipe_filaments()
        for role in self.used:
            self._show_status(role)
        self._show_match()
        if key == "name":
            QTimer.singleShot(0, self._build_filaments)        # not while the edit box is still emitting
        else:
            self.request_preview()

    def _tool_count(self, n):
        while len(self.tools) < n:
            self.tools.append({"name": "", "color": "#808080", "td": None, "loaded": False})
        del self.tools[n:]
        self._save_tools()
        self._assign()
        self._sync_recipe_filaments()
        QTimer.singleShot(0, self._build_filaments)
        self.request_preview()

    def _tool_loaded(self, i, on):
        if self.tools[i].get("loaded", True) == on:
            return
        self.tools[i]["loaded"] = on
        self._save_tools()
        self._assign()
        self._sync_recipe_filaments()
        QTimer.singleShot(0, self._build_filaments)
        self.request_preview()

    def _role_tool(self, role, t):
        if not t:                                # "None loaded" picked again
            return
        if role == "clear":                      # chosen by hand: use it as asked
            self.clear_by_hand = True
            if self.no_clear:
                self.no_clear = False
                QTimer.singleShot(0, self._build_filaments)
        self.assignment[role] = (t, None)
        self._sync_recipe_filaments()
        self._show_status(role)
        self._show_match()
        self._touched()
        self.request_preview()

    def pick_from_library(self, i):
        from ..filamentdb import label
        dlg = LibraryDialog(self, self.workers)
        if dlg.exec() == QDialog.Accepted and dlg.choice:
            sw = dlg.choice
            self.tools[i] = {"name": label(sw), "color": sw["hex"], "td": sw.get("td"), "loaded": True}
            self._assign()
            self._save_tools()
            self._sync_recipe_filaments()
            self._build_filaments()
            self.request_preview()

    # ---------- keep-clear painting
    def _paint_mode(self, on):
        if on and not self.model_path:
            self.paint_btn.setChecked(False)
            return
        if on and self.brush_spin.value() == 4.0 and self.mesh_bounds is not None:
            self.brush_spin.setValue(round(max(1.0, 0.03 * self._model_size()), 1))   # about 3% of the model
        self.paint_row.setVisible(on)
        self.brush_box.setVisible(on)
        self.brush_spin.setVisible(on)
        self.strength_spin.setVisible(on)
        self.paint_clear_btn.setVisible(on)
        self.painter.set_on(on)
        if self.view_status.styleSheet() == STATUS_IDLE:       # (not while it says what the app is busy with)
            self._status_idle()
        if on:
            self.statusBar().showMessage("Painting: drag to paint with the chosen brush (C, W, R; E erases), Shift-drag to erase, "
                                         "Ctrl + wheel for the brush size, right-drag (or Alt + drag) to turn the view.")

    def _brush_step(self, f):
        if self.paint_btn.isChecked():
            self.brush_spin.setValue(round(self.brush_spin.value() * f, 1))
            self.statusBar().showMessage("Brush %.1f mm" % self.brush_spin.value(), 1500)
            self.painter.refresh_ring()

    def _strength_key(self, k):
        if self.paint_btn.isChecked() and not isinstance(QApplication.focusWidget(), (QLineEdit, QSpinBox, QDoubleSpinBox)):
            self.strength_spin.setValue(100 if k == 0 else 10 * k)
            self.statusBar().showMessage("Brush strength %d%%" % self.strength_spin.value(), 1500)

    def _brush_key(self, i):
        if self.paint_btn.isChecked() and not isinstance(QApplication.focusWidget(), (QLineEdit, QSpinBox, QDoubleSpinBox)):
            self.brush_box.setCurrentIndex(i)
            self.statusBar().showMessage("Brush: %s" % self.brush_box.currentText(), 1500)

    def _clear_painting(self):
        if self.painter.dabs and QMessageBox.question(self, APP, "Clear the painting on this model?") == QMessageBox.Yes:
            self.painter.clear()

    def painting_changed(self):
        n = len(self.painter.dabs)
        self.paint_btn.setText("Paint •" if n else "Paint")
        self.request_preview()

    def calibrate(self):
        from .calibrate import CalibrateDialog
        CalibrateDialog(self).exec()

    def optics_changed(self):
        """A tool's measured optics were added or forgotten: save, and show them in the panel and the preview."""
        self._save_tools()
        self._sync_recipe_filaments()
        QTimer.singleShot(0, self._build_filaments)
        self.request_preview()

    def _forget_optics(self, i):
        if QMessageBox.question(self, APP, "Forget Tool %d's measurement?\n\nThe preview goes back to working from "
                                "its colour and TD." % (i + 1)) != QMessageBox.Yes:
            return
        self.tools[i].pop("optics", None)
        self.optics_changed()

    def _build_settings(self):
        while self.set_form.rowCount():
            self.set_form.removeRow(0)
        self.param_rows = {}
        spec = engines.get(self.recipe.engine).PARAMS
        for key, s in spec.items():
            if key in ADVANCED:
                continue
            if key in SECTIONS:
                head = QLabel(SECTIONS[key])
                head.setStyleSheet("font-weight:600; color:#333; margin-top:8px;")
                self.set_form.addRow(head)
            label = QLabel(LABELS.get(key, key.replace("_", " ").capitalize()))
            label.setToolTip(s[4])
            v = self.recipe.params[key]
            if key in CHOICES:
                w = ComboBox()
                w.addItems(CHOICES[key])
                w.setCurrentText(str(v))
                w.currentTextChanged.connect(lambda t, k=key: self._param_set(k, t))
            elif isinstance(s[0], bool):
                w = QCheckBox()
                w.setChecked(bool(v))
                w.toggled.connect(lambda b, k=key: self._param_set(k, bool(b)))
            else:
                w = NumberRow(key, s, v)
                w.changed.connect(lambda k=key, ww=w: self._param_set(k, ww.value()))
            w.setToolTip(s[4])
            self.param_rows[key] = w
            self.set_form.addRow(label, w)
        adv = [k for k in spec if k in ADVANCED]
        if adv:
            b = QPushButton("Advanced layers…")
            b.setToolTip("Edit the layer structure (%s) as text" % ", ".join(adv))
            b.clicked.connect(self.edit_advanced)
            self.set_form.addRow(b)
        reset = QPushButton("Reset to preset")
        reset.clicked.connect(lambda: self.load_preset(self.preset_box.currentData()))
        self.set_form.addRow(reset)

    def _param_set(self, key, value):
        self.recipe.params[key] = value
        if self.recipe.used_roles() != getattr(self, "used", None):    # e.g. the halo adds or drops the accent
            self._assign()
            self._sync_recipe_filaments()
            self._build_filaments()
        self._touched()
        self.request_preview()

    def edit_advanced(self):
        import json
        spec = engines.get(self.recipe.engine).PARAMS
        keys = [k for k in spec if k in ADVANCED]
        text = json.dumps({k: self.recipe.params[k] for k in keys}, indent=2)
        dlg = TextDialog(self, "Advanced layers", text,
                         "Layer structure as JSON. Roles: %s. Depths are in mm from the surface." % ", ".join(self.recipe.roles))
        if dlg.exec() != QDialog.Accepted:
            return
        try:
            new = json.loads(dlg.edit.toPlainText())
            params = copy.deepcopy(self.recipe.params)
            params.update({k: v for k, v in new.items() if k in keys})
            Recipe(self.recipe.engine, params, self.recipe.filaments)          # validates
        except (ValueError, RecipeError) as e:
            QMessageBox.warning(self, APP, "Those layers aren't valid:\n%s" % e)
            return
        self.recipe.params = params
        if self.recipe.used_roles() != getattr(self, "used", None):
            self._assign()
            self._sync_recipe_filaments()
            self._build_filaments()
        self._touched()
        self.request_preview()

    # ---------- model
    def open_model(self):
        d = self.settings.value("model_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Open model", d, "3D models (*.stl *.obj *.3mf *.ply);;All files (*)")
        if path:
            self.settings.setValue("model_dir", str(Path(path).parent))
            self.open_checked(path)

    def open_checked(self, path):
        """Open a model the user picked, asking first if it's one of StoneMaker's own prints."""
        if made_here(path):
            box = QMessageBox(QMessageBox.Warning, APP, "%s was made by StoneMaker, so it already has a look." % Path(path).name,
                              parent=self)
            box.setInformativeText("To make a different look, open the original model instead.\n\nThis file holds all the "
                                   "layers of filament as separate parts, so it can take a very long time to open and use a "
                                   "lot of memory, and the new look may not come out right.")
            other = box.addButton("Choose another file…", QMessageBox.AcceptRole)
            anyway = box.addButton("Open it anyway", QMessageBox.DestructiveRole)
            cancel = box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(other)
            box.setEscapeButton(cancel)
            box.exec()
            if box.clickedButton() is other:
                self.open_model()
            if box.clickedButton() is not anyway:
                return
        self.set_model(path)

    def use_test_dome(self):
        if self.model_path and not self.model_path.endswith("stonemaker-test-dome.stl"):
            if QMessageBox.question(self, APP, "Replace %s with the test dome?\n\nYour settings stay as they are; "
                                    "you can open the model again afterwards." % Path(self.model_path).name) != QMessageBox.Yes:
                return
        self.set_model(_test_dome(), "Test dome (26 mm)")

    def _status_idle(self):
        self.view_status.setText(PAINT_HINT if self.paint_btn.isChecked() else HINT)
        self.view_status.setStyleSheet(STATUS_IDLE)

    def set_model(self, path, label=None):
        self.model_path = path
        self.painter.open(path)
        self.paint_btn.setText("Paint •" if self.painter.dabs else "Paint")
        self.model_label.setText(label or Path(path).name)
        self.first_view = True
        self.load_display()

    def _keep_model(self):
        """Remember the model on show, to go back to if the next one can't be used."""
        self.last_good = dict(path=self.model_path, label=self.model_label.text(), scale=self.scale_spin.value())

    def _scale_changed(self):
        v = self.scale_spin.value()
        if self.model_path and v != getattr(self, "loaded_scale", None):
            self.load_display()

    def load_display(self):
        self.loaded_scale = self.scale_spin.value()
        self.stop_fine()
        self.display = None
        self.busy("Loading model…")
        self.view_status.setText("Loading model…")
        self.view_status.setStyleSheet(STATUS_BUSY)
        self.load_id = n = getattr(self, "load_id", 0) + 1        # only the newest request counts, if several overlap
        self.workers.submit("preview", "display", (self.model_path, self.scale_spin.value() / 100),
                            lambda tm: n == self.load_id and self._display_ready(tm),
                            lambda msg: n == self.load_id and self._model_failed(msg))

    def _display_ready(self, tm):
        self.display = tm
        self._keep_model()
        ext = np.ptp(np.asarray(tm.vertices), axis=0)
        self.size_label.setText("%.1f × %.1f × %.1f mm" % tuple(ext))
        self.idle()
        self.show_mesh(np.asarray(tm.vertices), np.asarray(tm.faces), None)
        self.request_preview(now=True)

    def _model_failed(self, msg):
        self._status_idle()
        self.idle()
        failed, back = self.model_path, getattr(self, "last_good", None)
        self.last_good = None                    # tried once: if it fails too, the window goes back to empty
        if back and os.path.exists(back["path"]) and (back["path"], back["scale"]) != (failed, self.scale_spin.value()):
            self.scale_spin.blockSignals(True)
            self.scale_spin.setValue(back["scale"])
            self.scale_spin.blockSignals(False)
            self.set_model(back["path"], back["label"])
        else:
            back = None
            self.model_path = None
            self.model_label.setText("No model yet")
            self._show_empty()
        # shown once this has returned, so the window carries on behind it
        QTimer.singleShot(0, lambda: self._say_model_failed(msg, "\n\n%s is still open." % back["label"] if back else ""))

    def _say_model_failed(self, msg, after):
        last = msg.strip().splitlines()[-1]
        if "closed, watertight" in last or "no triangles" in last:
            QMessageBox.warning(self, APP, "That model can't be used: %s.\n\nStoneMaker needs one closed, watertight "
                                "solid. Try repairing it in your slicer (right-click the model → Fix model) or in "
                                "Meshmixer, export it as STL and open that.%s" % (last.split(": ", 1)[-1].rstrip("."), after))
        elif "the file can't be" in last:
            self.log("Opening the model failed:\n" + msg)
            QMessageBox.warning(self, APP, "StoneMaker couldn't open that model: %s.\n\nIf it's on a network drive, check that "
                                "the drive is connected and that you can open the file from File Explorer. If StoneMaker is "
                                "running as administrator, close it and start it normally: Windows doesn't show mapped "
                                "network drives to programs run as administrator. Copying the file to this computer also "
                                "works.%s" % (last.split(": ", 1)[-1].rstrip("."), after))
        else:
            self.log("Opening the model failed:\n" + msg)
            QMessageBox.warning(self, APP, "StoneMaker couldn't open that file:\n\n%s\n\nDetails are in the log "
                                "panel. If it's a 3MF, try exporting the model as STL from your slicer.%s" % (last, after))

    # ---------- preview
    def request_preview(self, now=False):
        if not self.model_path or self.display is None:
            return
        self.stop_fine()
        if now:
            self.timer.stop()
            self.start_preview()
        else:
            self.timer.start()

    def start_preview(self):
        if self.preview_busy:
            self.preview_dirty = True
            return
        if not self.model_path or self.display is None:
            return
        self.preview_busy = True
        self.preview_dirty = False
        self.busy("Updating preview…")
        self.view_status.setText("Updating preview…")
        self.view_status.setStyleSheet(STATUS_BUSY)
        rec = self._matched()
        self.workers.submit("preview", "preview", (self.model_path, rec, self.scale_spin.value() / 100, self.display),
                            self._preview_ready, self._preview_failed)

    def _preview_ready(self, p):
        self.preview_busy = False
        self._status_idle()
        self.show_mesh(p.vertices, p.faces, p.colors)
        self.idle("Preview updated (grid %.2f mm)." % p.voxel)
        if self.preview_dirty:
            self.start_preview()
        elif not self.timer.isActive():
            self.fine_wanted = True
            self.fine_timer.start()

    # The finer preview: worked out in its own process once nothing has changed for a moment, and dropped at the next change.
    def stop_fine(self, again=False):
        """Drop the finer preview being worked out. again: it's still wanted, once whatever needs the computer is done."""
        self.fine_timer.stop()
        self.fine_wanted = again and self.fine_wanted
        self.fine_result = None
        if self.fine_busy:
            self.fine_busy = False
            self.workers.cancel("fine")
            self._status_idle()

    def resume_fine(self):
        if self.fine_wanted and not self.fine_busy:
            self.fine_timer.start()

    def _start_fine(self):
        rendering = getattr(getattr(self, "render_window", None), "busy", False)
        if not self.fine_wanted or self.fine_busy or self.preview_busy or self.making or rendering or self.display is None:
            return
        self.fine_busy = True
        self.statusBar().showMessage("Adding finer detail to the preview…")
        if not self.paint_btn.isChecked():       # (that line shows how to paint, then)
            self.view_status.setText("Adding finer detail…")
        self.workers.submit("fine", "fine_preview", (self.model_path, self._matched(), self.scale_spin.value() / 100, self.display),
                            self._fine_ready, self._fine_failed)

    def _fine_ready(self, p):
        self.fine_busy = False
        self._status_idle()
        self.fine_result = p
        self._show_fine()

    def _show_fine(self):
        if self.fine_result is None:             # something changed meanwhile
            return
        if QApplication.mouseButtons() != Qt.NoButton or self.anim is not None:      # not while painting or turning the view
            QTimer.singleShot(200, self._show_fine)
            return
        p, self.fine_result, self.fine_wanted = self.fine_result, None, False
        self.show_mesh(p.vertices, p.faces, p.colors, p.normals)
        self.statusBar().showMessage("Preview updated in finer detail.")

    def _fine_failed(self, msg):
        """The quick preview stays, which is all that's lost (a computer short of memory may not manage the finer one)."""
        self.fine_busy = self.fine_wanted = False
        self._status_idle()
        self.statusBar().showMessage("The preview stays at its quick version; see the log below.")
        self.log("The finer preview couldn't be made: " + msg.strip().splitlines()[-1])

    def _preview_failed(self, msg):
        self.preview_busy = False
        self._status_idle()
        self.idle()
        self.log("Preview failed:\n" + msg)
        self.statusBar().showMessage("Preview failed; see the log below.")

    def _set_lights(self):
        """A key light from the upper left, a soft fill from the right and a little headlight. They move with
        the view, so the model is always lit from the same side as you turn it."""
        import pyvista as pv
        self.plotter.remove_all_lights()
        for light in (pv.Light(position=(-1, 1.2, 1.5), light_type="camera light", intensity=0.7),
                      pv.Light(position=(1, -0.3, 0.6), light_type="camera light", intensity=0.3),
                      pv.Light(light_type="headlight", intensity=0.35)):
            self.plotter.add_light(light)

    def _set_shadows(self, on):
        try:
            self.plotter.disable_ssao()            # the radius follows the model's size, so set it afresh
            if on:
                size = self._model_size()
                self.plotter.enable_ssao(radius=max(1.0, 0.012 * size), bias=max(0.05, 0.004 * size), kernel_size=32, blur=True)
        except Exception as e:                  # some graphics drivers don't support it: just go without
            self.log("Shadows are not available on this graphics card (%s)" % e)
            self.shadows_btn.blockSignals(True)
            self.shadows_btn.setChecked(False)
            self.shadows_btn.blockSignals(False)

    def _model_size(self):
        b = self.mesh_bounds
        return 100.0 if b is None else float(max(b[1] - b[0], b[3] - b[2], b[5] - b[4]))

    def redraw(self):
        if getattr(self, "shown", None):
            self.show_mesh(*self.shown)

    def show_mesh(self, V, F, colors, normals=None):
        import pyvista as pv
        self.shown = (V, F, colors, normals)
        mesh = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
        cam = None if self.first_view else self.plotter.camera_position
        self.plotter.clear()                     # (this also removes the lights)
        self._set_lights()
        # bright enough that the preview colours read true (a dimmer setup greyed the pale jades), with a soft highlight
        look = dict(ambient=0.15, diffuse=0.8, specular=0.2, specular_power=30)
        if colors is None or not self.colours_btn.isChecked():
            base = np.tile(np.array([217, 217, 217], np.uint8), (len(V), 1))
        else:
            base = np.asarray(colors)[:, :3]
        mesh["rgb"] = base
        # Smooth shading is worked out here, once. Left to add_mesh, it was worked out again at every brush movement.
        if normals is None:
            mesh = mesh.compute_normals(cell_normals=False, split_vertices=False, consistent_normals=False)
        else:                                    # a refined mesh: worked out afresh, its normals would show every triangle
            mesh.point_data.active_normals = np.asarray(normals, np.float32)
        actor = self.plotter.add_mesh(mesh, scalars="rgb", rgb=True, **look)
        actor.prop.interpolation = "Gouraud"
        try:
            self.painter.shown(actor.mapper.dataset, base)     # what's drawn, which may be a copy
        except Exception as e:                                  # painting must never stop the model showing
            self.log("Keep-clear painting isn't available: %s" % e)
        self.mesh_bounds = np.array(mesh.bounds)
        self._add_floor()
        self._set_shadows(self.shadows_btn.isChecked())
        if cam is None:
            self.first_view = False
            self.set_view("iso")
        else:
            self.plotter.camera_position = cam
            self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def _add_floor(self):
        """A light bed under the model with a 10 mm grid, so its size and the bed face are easy to read."""
        import pyvista as pv
        x0, x1, y0, y1, z0, _ = self.mesh_bounds
        size = max(x1 - x0, y1 - y0) * 1.6 + 10
        size = 10 * np.ceil(size / 10)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        n = int(size / 10)
        plane = pv.Plane(center=(cx, cy, z0 - 0.05), direction=(0, 0, 1), i_size=size, j_size=size, i_resolution=n, j_resolution=n)
        self.plotter.add_mesh(plane, color="#f7f7f7", ambient=0.4, diffuse=0.6, specular=0, pickable=False,
                              show_edges=True, edge_color="#c8c8c8", line_width=1)

    def animate_to(self, direction, up, ms=280):
        """Swing the camera smoothly to look at the model from `direction` (pointing from model to camera)."""
        if self.mesh_bounds is None:
            return
        cam = self.plotter.camera
        foc = np.array(cam.focal_point)
        pos = np.array(cam.position)
        dist = np.linalg.norm(pos - foc)
        d0 = (pos - foc) / dist
        u0 = np.array(cam.up)
        d1 = np.asarray(direction, float) / np.linalg.norm(direction)
        u1 = np.asarray(up, float)
        if self.anim is not None:
            self.anim.stop()
        steps = max(1, ms // 16)
        state = {"i": 0}

        def slerp(a, b, t):
            c = np.clip(a @ b, -1, 1)
            if c > 0.9995:
                v = a + (b - a) * t
            elif c < -0.9995:                       # opposite: go round via any perpendicular
                p = np.cross(a, [0, 0, 1] if abs(a[2]) < 0.9 else [1, 0, 0])
                p /= np.linalg.norm(p)
                v = slerp(a, p, min(1, 2 * t)) if t < 0.5 else slerp(p, b, 2 * t - 1)
            else:
                w = np.arccos(c)
                v = (np.sin((1 - t) * w) * a + np.sin(t * w) * b) / np.sin(w)
            return v / np.linalg.norm(v)

        def step():
            state["i"] += 1
            t = state["i"] / steps
            t = t * t * (3 - 2 * t)                 # ease in and out
            d = slerp(d0, d1, t)
            u = slerp(u0, u1, t)
            u = u - d * (u @ d)
            if np.linalg.norm(u) < 1e-6:
                u = u1
            cam.position = tuple(foc + d * dist)
            cam.up = tuple(u / np.linalg.norm(u))
            if state["i"] >= steps:
                self.anim.stop()
                self.anim = None
                self.fit_view()
            else:
                self.plotter.reset_camera_clipping_range()
                self.plotter.render()

        self.anim = QTimer(self)
        self.anim.timeout.connect(step)
        self.anim.start(16)

    def set_view(self, which, animate=False):
        if self.mesh_bounds is None:
            return
        if animate:
            d = {"iso": (1, -1.25, 0.9), "front": (0, -1, 0.08), "side": (1, 0, 0.08), "top": (0, 0, 1)}[which]
            self.animate_to(np.array(d, float), (0, 1, 0) if which == "top" else (0, 0, 1))
            return
        x0, x1, y0, y1, z0, z1 = self.mesh_bounds
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
        d = {"iso": (1, -1.25, 0.9), "front": (0, -1, 0.08), "side": (1, 0, 0.08), "top": (0, -0.0001, 1)}[which]
        up = (0, 1, 0) if which == "top" else (0, 0, 1)
        self.plotter.camera_position = [tuple(c + np.array(d) * 100), tuple(c), up]
        self.fit_view()

    def fit_view(self, fill=0.8):
        """Move the camera along its current direction until the model fills `fill` of the view."""
        if self.mesh_bounds is None:
            return
        cam = self.plotter.camera
        pos, foc = np.array(cam.position), np.array(cam.focal_point)
        x0, x1, y0, y1, z0, z1 = self.mesh_bounds
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
        fwd = foc - pos
        fwd /= np.linalg.norm(fwd)
        up = np.array(cam.up)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        tv = np.tan(np.radians(cam.view_angle) / 2)
        w, h = self.plotter.window_size
        th = tv * (w / max(h, 1))
        corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]) - c
        need = 0.0
        for o in corners:
            depth = o @ fwd
            need = max(need, abs(o @ right) / (fill * th) - depth, abs(o @ up) / (fill * tv) - depth)
        cam.focal_point = tuple(c)
        cam.position = tuple(c - fwd * need)
        cam.up = tuple(up)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # ---------- recipes
    def open_recipe(self):
        d = self.settings.value("recipe_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Open recipe", d, "StoneMaker recipes (*.stone.json *.json)")
        if not path:
            return
        try:
            r = Recipe.load(path)
        except RecipeError as e:
            QMessageBox.warning(self, APP, str(e))
            return
        self.settings.setValue("recipe_dir", str(Path(path).parent))
        self.set_recipe(r)
        self.statusBar().showMessage("Loaded recipe %s" % r.name)

    def save_recipe(self):
        d = self.settings.value("recipe_dir", str(Path.home()))
        safe = "".join(ch for ch in self.recipe.name if ch.isalnum() or ch in " -_").strip() or "recipe"
        path, _ = QFileDialog.getSaveFileName(self, "Save recipe", str(Path(d) / (safe + ".stone.json")),
                                              "StoneMaker recipes (*.stone.json)")
        if not path:
            return
        try:
            Recipe.from_dict(self.recipe.to_dict())
            self.recipe.save(path)
        except (RecipeError, OSError) as e:
            QMessageBox.warning(self, APP, str(e))
            return
        self.settings.setValue("recipe_dir", str(Path(path).parent))
        self.statusBar().showMessage("Saved %s" % path)

    def copy_code(self):
        try:
            code = Recipe.from_dict(self.recipe.to_dict()).share_code()
        except RecipeError as e:
            QMessageBox.warning(self, APP, str(e))
            return
        QGuiApplication.clipboard().setText(code)
        self.statusBar().showMessage("Share code copied (%d characters). Paste it anywhere." % len(code))

    def paste_code(self):
        clip = QGuiApplication.clipboard().text().strip()
        text, ok = QInputDialog.getMultiLineText(self, "Paste share code", "Share code (starts with SM1:)",
                                                 clip if clip.startswith("SM1:") else "")
        if not ok or not text.strip():
            return
        try:
            r = Recipe.from_share_code(text)
        except RecipeError as e:
            QMessageBox.warning(self, APP, str(e))
            return
        self.set_recipe(r)
        fil = "\n".join("  %s: %s (slot %s)" % (role, f.get("name"), f.get("slot")) for role, f in r.filaments.items())
        QMessageBox.information(self, APP, "Loaded \"%s\"%s.\n\nIt was made with these filaments:\n%s\n\n"
                                "Change them to yours in the Filaments box if they differ."
                                % (r.name, (" by " + r.author) if r.author else "", fil))

    # ---------- make
    def make_3mf(self):
        if self.making:
            return
        if not self.model_path:
            QMessageBox.information(self, APP, "Open a model first.")
            return
        try:
            bed = tuple(float(x) for x in self.bed_edit.text().split(","))
            assert len(bed) == 2
        except (ValueError, AssertionError):
            QMessageBox.warning(self, APP, "Bed centre should look like 135,135")
            return
        if self.no_clear and QMessageBox.question(
                self, APP, self._no_clear_text() + "\n\nMake the 3MF anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.settings.setValue("bed", self.bed_edit.text())
        d = self.settings.value("out_dir", str(Path(self.model_path).parent))
        stem = Path(self.model_path).stem
        safe = "".join(ch for ch in "%s - %s" % (stem, self.recipe.name) if ch.isalnum() or ch in " -_").strip()
        out, _ = QFileDialog.getSaveFileName(self, "Save 3MF", str(Path(d) / (safe + ".3mf")), "3MF (*.3mf)")
        if not out:
            return
        self.settings.setValue("out_dir", str(Path(out).parent))
        self.making = True
        self.stop_fine(again=True)
        self.make_action.setEnabled(False)
        self.make_button.setEnabled(False)
        self.make_out = out
        self.make_layer = self.layer_box.currentData()
        self.make_step = "Starting…"
        self.make_t0 = time.time()
        self.make_timer = QTimer(self)
        self.make_timer.timeout.connect(self._make_tick)
        self.make_timer.start(1000)
        self.cancel_button.show()
        self._make_tick()
        self.busy("Making 3MF… this takes from half a minute to several minutes")
        rec = self._matched(self.recipe.name)
        fs = self._match_factors()
        if self._matching() and fs:
            from ..match import describe
            self.log("Matched to your filaments: %s" % describe(fs, self.MATCH_WORDS))
        self.workers.submit("make", "make", (self.model_path, rec, out, self.scale_spin.value() / 100,
                                             self.voxel_spin.value() or None, bed,
                                             self.layer_box.currentData()), self._made, self._make_failed)

    def _made(self, out):
        self.making = False
        self.last_out = out
        el = int(time.time() - self.make_t0)
        self.make_status.setText("<b style='color:#1f6f43'>✓ Saved %s</b> in %d:%02d. <a href='folder'>Show in folder</a><br>"
                                 "<span style='color:#666'>Open it in your slicer, press Sync, and check each part is on its tool. "
                                 "The model's %.2f mm layer height overrides Orca's Global one.</span>"
                                 % (_esc(Path(out).name), el // 60, el % 60, self.make_layer))
        self._make_reset()
        self.idle("Saved %s" % out)

    def _make_failed(self, msg):
        self.making = False
        self.make_status.setText("<b style='color:#a33'>Making the 3MF failed.</b> See the log on the right.")
        self._make_reset()
        self.idle()
        self.log("Make 3MF failed:\n" + msg)
        hint = ""
        if "Memory" in msg:
            hint = "\n\nThe computer ran out of memory. Try a larger Detail value (for example 0.14 mm) or a smaller scale."
        QMessageBox.warning(self, APP, "Making the 3MF failed:\n\n%s%s" % (msg.strip().splitlines()[-1], hint))

    def _make_reset(self):
        self.make_action.setEnabled(True)
        self.make_button.setEnabled(True)
        self.make_button.setText("5   Make 3MF…")
        self.cancel_button.hide()
        self.make_timer.stop()
        self.resume_fine()

    def cancel_make(self):
        if not self.making:
            return
        self.workers.cancel("make")
        self.making = False
        try:
            Path(self.make_out + ".part").unlink(missing_ok=True)       # the half-written file, if it got that far
        except OSError:
            pass
        self.log("Make 3MF cancelled.")
        self.make_status.setText("<b>Cancelled.</b> Nothing was saved.")
        self._make_reset()
        self.idle("Make 3MF cancelled")

    def open_render(self):
        if not self.model_path or self.display is None:
            QMessageBox.information(self, APP, "Open a model first.")
            return
        from .renderwindow import RenderWindow
        if getattr(self, "render_window", None) is None:
            self.render_window = RenderWindow(self)
        self.render_window.show()
        self.render_window.raise_()
        self.render_window.start()

    # ---------- misc
    def log(self, msg):
        if getattr(self, "log_view", None) is None:          # still starting up: nowhere to show it yet
            print(msg, file=sys.stderr) if sys.stderr else None
            return
        self.log_view.appendPlainText(msg)

    def _worker_log(self, tag, msg):
        if tag == "render":
            if getattr(self, "render_window", None) is not None:
                self.render_window.progress(msg)
            return
        if tag == "library":
            dlg = getattr(self, "library_dialog", None)
            if dlg is not None and dlg.isVisible():
                dlg.progress(msg)
            return
        if tag == "make" and self.making:
            el = int(time.time() - self.make_t0)
            self.log("[%d:%02d] %s" % (el // 60, el % 60, msg))
        elif tag in ("make", "display"):
            self.log(msg)
        if tag == "make" and msg.startswith("Step "):
            self.make_step = msg
            self._make_tick()

    def _make_tick(self):
        el = int(time.time() - self.make_t0)
        self.make_button.setText("Making 3MF…  %d:%02d" % (el // 60, el % 60))
        self.make_status.setText("<b>Saving %s</b><br>%s<br><span style='color:#666'>You can keep adjusting settings; "
                                 "they apply to the next Make 3MF.</span>" % (_esc(Path(self.make_out).name), _esc(self.make_step)))

    def _make_hint(self):
        self.make_status.setText("<span style='color:#666; font-size:11px'>Builds the print file at full detail: about "
                                 "half a minute for a small model, several minutes for a big one.</span>")

    def _show_folder(self):
        if getattr(self, "last_out", None):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.last_out).parent)))

    def busy(self, msg):
        self.statusBar().showMessage(msg)
        self.progress.show()

    def idle(self, msg=None):
        if not (self.preview_busy or self.making):
            self.progress.hide()
        if msg:
            self.statusBar().showMessage(msg)

    def about(self):
        box = QMessageBox(self)
        box.setWindowTitle("About " + APP)
        box.setTextFormat(Qt.RichText)
        box.setText("<b>StoneMaker %s</b><br>Layered-filament jade, marble and granite looks for multi-tool printers."
                    "<br><br>Free and open source under GPL-3.0.<br><a href='%s'>%s</a><br><br>"
                    "If it's useful to you, you can <a href='%s'>support it on Ko-fi</a>." % (__version__, REPO, REPO, KOFI))
        check = QCheckBox("Check for new versions (asks GitHub once a day; nothing about you is sent)")
        check.setChecked(self._checking_updates())
        box.setCheckBox(check)
        box.exec()
        if check.isChecked() != self._checking_updates():
            self.settings.setValue("check_updates", "true" if check.isChecked() else "false")
            if check.isChecked():
                self.check_updates(force=True)

    # ---------- new versions
    def _checking_updates(self):
        return str(self.settings.value("check_updates", "true")).lower() == "true"

    def check_updates(self, force=False):
        """Ask GitHub for the latest release in the background, at most once a day, and show the toolbar button if
        it's newer than this one (and not skipped). Offline or blocked: nothing happens."""
        import threading
        import time
        from .. import updates
        try:                                      # known from an earlier check: show it straight away
            self._update_found(json.loads(self.settings.value("update_latest") or "null"))
        except ValueError:
            pass
        if not self._checking_updates():
            return
        last = float(self.settings.value("update_checked", 0) or 0)
        if not force and time.time() - last < 24 * 3600:
            return

        def run():
            try:
                rel = updates.latest()
            except Exception:
                return
            self.update_signal.emit(rel)
        threading.Thread(target=run, daemon=True).start()

    def _update_checked(self, rel):
        import time
        self.settings.setValue("update_checked", time.time())
        self.settings.setValue("update_latest", json.dumps(rel))
        self._update_found(rel)

    def _update_found(self, rel):
        from .. import updates
        try:
            tag = rel["tag"]
        except (TypeError, KeyError):
            return
        if not updates.newer(tag) or self.settings.value("update_skip") == tag:
            self.update_action.setVisible(False)
            return
        self.update = rel
        self.update_action.setText("Update available: %s" % tag.lstrip("v"))
        self.update_action.setToolTip("StoneMaker %s is out (you have %s). Click for the download." % (tag.lstrip("v"), __version__))
        if not self.update_action.isVisible():
            self.update_action.setVisible(True)
            self.log("StoneMaker %s is available (you have %s): click Update available at the top right."
                     % (tag.lstrip("v"), __version__))

    def show_update(self):
        rel = getattr(self, "update", None)
        if not rel:
            return
        box = QMessageBox(self)
        box.setWindowTitle("New version")
        box.setTextFormat(Qt.RichText)
        box.setText("<b>%s</b> is available. You have StoneMaker %s.<br><br>Download the new installer from its release "
                    "page and run it: it replaces this version and keeps your settings and filaments."
                    % (rel.get("name") or rel["tag"], __version__))
        get = box.addButton("Download", QMessageBox.AcceptRole)
        skip = box.addButton("Skip this version", QMessageBox.DestructiveRole)
        box.addButton("Later", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is get:
            QDesktopServices.openUrl(QUrl(rel.get("url") or REPO + "/releases/latest"))
        elif box.clickedButton() is skip:
            self.settings.setValue("update_skip", rel["tag"])
            self.update_action.setVisible(False)

    def restore_window(self):
        """Open at the size and place it was closed at, full screen if it was (Qt brings it back if that screen is gone)."""
        g = self.settings.value("window")
        if g is not None:
            self.restoreGeometry(g)

    def closeEvent(self, e):
        if self.making and QMessageBox.question(self, APP, "A 3MF is still being made. Quit anyway?") != QMessageBox.Yes:
            e.ignore()
            return
        self.settings.setValue("window", self.saveGeometry())
        self.workers.shutdown()
        self.plotter.close()
        super().closeEvent(e)


_RUNNING_MUTEX = None
_CRASH_LOG = None


def keep_crash_log(say):
    """Write errors nobody caught to crash.log in the StoneMaker data folder: the installed app has no console, so
    otherwise a crash leaves nothing to go by. Hard crashes (in the graphics driver, say) are written there too."""
    global _CRASH_LOG
    import faulthandler
    from ..filamentdb import user_dir
    path = user_dir() / "crash.log"
    try:
        old = path.stat().st_size if path.exists() else 0
        _CRASH_LOG = open(path, "a" if old < 200_000 else "w", encoding="utf-8", buffering=1)
        _CRASH_LOG.write("--- StoneMaker %s started %s\n" % (__version__, time.strftime("%Y-%m-%d %H:%M:%S")))
        faulthandler.enable(_CRASH_LOG)
    except (OSError, ValueError):
        return

    def hook(kind, e, tb):
        text = "".join(traceback.format_exception(kind, e, tb))
        try:
            _CRASH_LOG.write(text)
            say("Something went wrong, but StoneMaker is still running. Details are in %s:\n%s" % (path, text.splitlines()[-1]))
        except Exception:
            pass
    sys.excepthook = hook


def use_light_theme(app):
    """Always use a light look. Following Windows dark mode left some text dark-on-dark, and the preview and
    filament swatches are easier to judge against a light background anyway."""
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)      # Qt 6.8+
    except AttributeError:
        pass
    app.setStyle("Fusion")
    p = QPalette()
    colors = {
        QPalette.Window: "#efefef", QPalette.WindowText: "#1e1e1e", QPalette.Base: "#ffffff",
        QPalette.AlternateBase: "#f5f5f5", QPalette.ToolTipBase: "#ffffe8", QPalette.ToolTipText: "#1e1e1e",
        QPalette.PlaceholderText: "#8a8a8a", QPalette.Text: "#1e1e1e", QPalette.Button: "#e6e6e6",
        QPalette.ButtonText: "#1e1e1e", QPalette.BrightText: "#ffffff", QPalette.Highlight: "#2E8B57",
        QPalette.HighlightedText: "#ffffff", QPalette.Link: "#1f6f43",
    }
    for role, c in colors.items():
        p.setColor(role, QColor(c))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor("#9a9a9a"))
    app.setPalette(p)


def selftest():
    """Import everything the app loads lazily, so a bundled build that is missing a module fails here (exit 1)."""
    import importlib
    for m in ("stonemaker.gui.viewcube", "stonemaker.gui.worker", "stonemaker.gui.renderwindow", "stonemaker.render", "stonemaker.preview", "stonemaker.pipeline",
              "stonemaker.filamentdb", "pyvista", "pyvistaqt", "manifold3d", "skimage.measure", "scipy.ndimage",
              "trimesh", "vtkmodules.vtkRenderingOpenGL2", "networkx", "lxml.etree", "edt"):
        importlib.import_module(m)
    from ..presets import list_presets
    from ..recipe import Recipe
    from .worker import run as worker_run
    for p in list_presets().values():
        Recipe.load(p)
    if (os.cpu_count() or 1) > 1:            # a worker process, and its own helpers for big models
        w = Workers(lambda tag, msg: None)
        try:
            got = w._pool("make").submit(worker_run, "helpers", (), {}, "selftest").result(timeout=180)
        finally:
            w.shutdown()
        if got != ("ok", True):
            raise RuntimeError("helper processes don't start: %r" % (got,))
    return 0


def main():
    if "--selftest" in sys.argv:
        app = QApplication.instance() or QApplication(sys.argv[:1])       # noqa: F841  (the workers use a timer)
        try:
            return selftest()
        except Exception:
            traceback.print_exc()
            return 1
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("StoneMaker.App")   # same as the installer's shortcuts
            # while this exists the installer (AppMutex in installer.iss) knows StoneMaker is running and asks for
            # it to be closed first, instead of failing to close it and its helper processes
            global _RUNNING_MUTEX
            _RUNNING_MUTEX = ctypes.windll.kernel32.CreateMutexW(None, False, "StoneMakerRunning")
        except Exception:
            pass
    import multiprocessing
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    app.setApplicationName(APP)
    use_light_theme(app)
    icon = Path(__file__).with_name("icon.ico" if sys.platform == "win32" else "icon.png")   # .ico: sharp at every taskbar size
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    w = MainWindow()
    keep_crash_log(w.log)
    w.restore_window()
    w.show()
    QTimer.singleShot(4000, w.check_updates)      # after the window is up; quietly does nothing when offline
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        QTimer.singleShot(0, lambda: w.open_checked(sys.argv[1]))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
