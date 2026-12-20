"""Keep-clear painting on the 3D preview: drag to paint, Shift-drag to erase.

While painting, left-drag paints instead of turning the view (the mouse wheel still zooms, the middle button still
pans); painted areas show as a blue tint. On release the painting is saved for the model and the preview updates.
"""
import numpy as np
from scipy.spatial import cKDTree

from .. import paint

TINT = np.array([70, 140, 235], float)    # painted areas while painting
TINT_SHARE = 0.45


class Painter:
    def __init__(self, win):
        self.win = win
        self.dabs = []                   # [x, y, z, r] at 100% scale
        self.model = None
        self.on = False
        self.stroke = None               # last point of the current stroke (at the current scale)
        self.erasing = False
        self._pressed = False
        self.mesh = None                 # the pyvista mesh on show, and its colours without the tint
        self.base = None
        self.vtree = None
        self.painted = None
        self.style = None
        self.old_style = None

    # ---------- per model
    def open(self, model_path):
        self.model = model_path
        self.dabs = paint.load(model_path) if model_path else []

    def scale(self):
        return self.win.scale_spin.value() / 100

    def dabs_now(self):
        """The painting at the model's current scale, for the recipe handed to the preview and Make."""
        return paint.scaled(self.dabs, self.scale())

    def clear(self):
        self.dabs = []
        self._changed()

    # ---------- the mesh on show
    def shown(self, mesh, base_rgb):
        """show_mesh() calls this with the mesh it just added and the colours it shows without the tint."""
        self.mesh = mesh
        self.base = np.asarray(base_rgb, float)
        self.vtree = cKDTree(np.asarray(mesh.points))
        self._recolour()

    def _recolour(self):
        if self.mesh is None:
            return
        self.painted = np.zeros(self.mesh.n_points, bool)
        if self.on and self.dabs:
            for d in self.dabs_now():
                self.painted[self.vtree.query_ball_point(d[:3], d[3] * 0.8)] = True
        self._apply()

    def _apply(self):
        c = self.base.copy()
        if self.on:
            c[self.painted] = c[self.painted] * (1 - TINT_SHARE) + TINT * TINT_SHARE
        arr = self.mesh.point_data["rgb"]           # change the drawn colours in place: a new array isn't redrawn
        arr[:] = c.astype(np.uint8)
        self.mesh.GetPointData().GetArray("rgb").Modified()
        self.win.plotter.render()

    # ---------- painting mode
    def set_on(self, on):
        import vtk
        self.on = on
        iren = self.win.plotter.iren.interactor
        if on:
            self.old_style = iren.GetInteractorStyle()
            self.style = vtk.vtkInteractorStyleTrackballCamera()
            self.style.AddObserver("LeftButtonPressEvent", self._down)
            self.style.AddObserver("MouseMoveEvent", self._move)
            self.style.AddObserver("LeftButtonReleaseEvent", self._up)
            iren.SetInteractorStyle(self.style)
        elif self.old_style is not None:
            iren.SetInteractorStyle(self.old_style)
            self.style = None
        self._recolour()

    def _pick(self):
        import vtk
        iren = self.win.plotter.iren.interactor
        x, y = iren.GetEventPosition()
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        if not picker.Pick(x, y, 0, self.win.plotter.renderer) or self.mesh is None:
            return None
        if picker.GetDataSet() is None or picker.GetDataSet().GetNumberOfPoints() != self.mesh.n_points:
            return None                  # the floor, not the model
        return np.array(picker.GetPickPosition())

    def _down(self, obj, event):
        iren = self.win.plotter.iren.interactor
        self.erasing = bool(iren.GetShiftKey())
        self.stroke = None
        self._dab(self._pick())

    def _move(self, obj, event):
        if self.stroke is None and not getattr(self, "_pressed", False):
            obj.OnMouseMove()            # not painting: let the view respond as usual (highlights, wheel)
            return
        self._dab(self._pick())

    def _up(self, obj, event):
        self._pressed = False
        if self.stroke is not None or self.erasing:
            self.stroke = None
            self._changed()

    def _dab(self, p):
        self._pressed = True
        if p is None:
            return
        r = self.win.brush_spin.value()
        s = self.scale()
        if self.erasing:
            keep = [d for d in self.dabs if np.linalg.norm(np.array(d[:3]) * s - p) > r]
            if len(keep) != len(self.dabs):
                self.dabs = keep
                self._recolour()
            self.stroke = p
            return
        pts = [p]
        if self.stroke is not None:              # fill the gap from a quick mouse move
            gap = np.linalg.norm(p - self.stroke)
            if gap < r * 0.3:
                return
            n = int(gap / (r * 0.4))
            pts = [self.stroke + (p - self.stroke) * (k + 1) / (n + 1) for k in range(n)] + [p]
        for q in pts:
            if len(self.dabs) >= paint.MAX_DABS:
                break
            self.dabs.append([float(q[0] / s), float(q[1] / s), float(q[2] / s), float(r / s)])
            self.painted[self.vtree.query_ball_point(q, r * 0.8)] = True
        self.stroke = p
        self._apply()

    def _changed(self):
        if self.model:
            paint.save(self.model, self.dabs)
        self._recolour()
        self.win.painting_changed()
