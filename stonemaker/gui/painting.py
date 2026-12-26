"""Painting on the 3D preview (keep clear, white, rich): drag to paint, Shift-drag to erase, Ctrl + wheel or [ ] for
the brush size.

While painting, left-drag paints; right-drag (or Alt + left-drag) turns the view, the wheel zooms, the middle button
pans and the view cube works as usual. A ring on the surface shows the brush, and painted areas show tinted in the
brush's colour (blue keep clear, amber white, magenta rich), lighter for a weaker brush. On release the painting is saved
for the model and the preview updates.
"""
import numpy as np
from PySide6.QtCore import QTimer
from scipy.spatial import cKDTree
# only the VTK modules used here: 'import vtk' loads every module, and the Windows build leaves unused ones out
from vtkmodules.vtkCommonDataModel import vtkCellLocator
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
try:
    from vtkmodules.vtkCommonCore import reference as _ref
except ImportError:                      # older VTK
    from vtkmodules.vtkCommonCore import mutable as _ref

from .. import paint

ERASE = paint.ERASE                     # the brush picker's last entry: erase any painting
TINTS = np.array([[70, 140, 235], [245, 185, 40], [215, 60, 200]], float)   # keep clear, white, rich
TINT_SHARE = 0.45


class Painter:
    def __init__(self, win):
        self.win = win
        self.dabs = []                   # [x, y, z, r, nx, ny, nz, strength, brush] at 100% scale
        self.model = None
        self.on = False
        self.stroke = None               # last point of the current stroke (at the current scale)
        self.erasing = False
        self._pressed = False
        self.mesh = None                 # the pyvista mesh on show, and its colours without the tint
        self.base = None
        self.vtree = None
        self.painted = None
        self.dirty = []                  # (point, radius) changed by the current stroke, to redraw the tint there
        self.style = None
        self.old_style = None
        self.locator = None              # fast lookups of the surface under the cursor
        self.last_hit = None             # the surface point under the cursor, for redrawing the ring
        self._cube = False               # this press went to the view cube
        self._rotating = False           # this press turns the view (right button, or Alt + left)
        self.ring = None                 # brush outline on the surface
        self.ring_actor = None
        self.draw_timer = None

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
        self.locator = vtkCellLocator()
        self.locator.SetDataSet(mesh)
        self.locator.BuildLocator()
        self.ring_actor = None           # the view was cleared with the old mesh
        self._recolour()

    def _draw(self):
        """Redraw the view shortly: several changes in a row (each mouse move makes two) become one redraw, so the brush
        keeps up with the mouse on a big model."""
        if self.draw_timer is None:
            self.draw_timer = QTimer()
            self.draw_timer.setSingleShot(True)
            self.draw_timer.setInterval(12)
            self.draw_timer.timeout.connect(self.win.plotter.render)
        if not self.draw_timer.isActive():
            self.draw_timer.start()

    def _recolour(self, region=None):
        """Work out the tint from the painting: everywhere, or only around region (a list of (point, radius) where
        dabs were added or taken away since the last time), which is much quicker after a stroke."""
        self.dirty = []
        if self.mesh is None:
            return
        i = None                                 # the points to colour again: all of them
        if region is None or self.painted is None or len(self.painted) != self.mesh.n_points:
            self.painted = np.zeros((self.mesh.n_points, 3))       # strength per vertex and brush, 0-1
            if self.on and self.dabs:
                self.painted = paint.fields(np.asarray(self.mesh.points), self.dabs_now()).T
        elif region:
            c = np.array([q for q, _ in region])
            rad = np.array([r for _, r in region])
            i = np.unique(np.concatenate([np.asarray(j, int) for j in self.vtree.query_ball_point(c, rad)]))
            if len(i):
                self.painted[i] = paint.fields(np.asarray(self.mesh.points)[i], self.dabs_now()).T
        self._apply(i)

    def _reach(self, r):
        """How far from a dab's centre its painting can reach: the fray, and the column straight into the model."""
        return r * (1 + paint.FRAY) + paint.REACH

    def _apply(self, i=None):
        """Put the tint on the model: everywhere, or only on points i."""
        i = slice(None) if i is None else i
        c = self.base[i]
        if self.on:                       # tinted in each brush's colour, lighter for a weaker brush
            for b in range(3):
                a = (self.painted[i, b] * TINT_SHARE)[:, None]
                c = c * (1 - a) + TINTS[b] * a
        arr = self.mesh.point_data["rgb"]           # change the drawn colours in place: a new array isn't redrawn
        arr[i] = c.astype(np.uint8)
        self.mesh.GetPointData().GetArray("rgb").Modified()
        self._draw()

    # ---------- painting mode
    def set_on(self, on):
        self.on = on
        iren = self.win.plotter.iren.interactor
        if on:
            self.old_style = iren.GetInteractorStyle()
            self.style = vtkInteractorStyleTrackballCamera()
            self.style.AddObserver("LeftButtonPressEvent", self._down)
            self.style.AddObserver("MouseMoveEvent", self._move)
            self.style.AddObserver("LeftButtonReleaseEvent", self._up)
            self.style.AddObserver("RightButtonPressEvent", self._rot_down)       # right-drag turns the view
            self.style.AddObserver("RightButtonReleaseEvent", self._rot_up)
            self.style.AddObserver("MouseWheelForwardEvent", lambda o, e: self._wheel(o, 1.15))
            self.style.AddObserver("MouseWheelBackwardEvent", lambda o, e: self._wheel(o, 1 / 1.15))
            iren.SetInteractorStyle(self.style)
        elif self.old_style is not None:
            iren.SetInteractorStyle(self.old_style)
            self.style = None
        self._show_ring(None)
        self._recolour()

    def _wheel(self, style, f):
        """Ctrl + wheel changes the brush size, as in Orca; the wheel alone zooms."""
        if self.win.plotter.iren.interactor.GetControlKey():
            self.win._brush_step(f)
            self.last_hit = self._pick(normal=True)
            self._show_ring(self.last_hit)
        elif f > 1:
            style.OnMouseWheelForward()
        else:
            style.OnMouseWheelBackward()

    def _show_ring(self, hit):
        """The brush outline: a ring on the surface under the cursor, tilted to the surface, in the brush's colour;
        red while erasing."""
        import pyvista as pv
        if hit is None or not self.on:
            if self.ring_actor is not None:
                self.ring_actor.SetVisibility(False)
                self._draw()
            return
        p, n = hit
        r = self.win.brush_spin.value()
        n = n / (np.linalg.norm(n) + 1e-9)
        a = np.cross(n, [0, 0, 1] if abs(n[2]) < 0.9 else [1, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        t = np.linspace(0, 2 * np.pi, 65)
        pts = p + n * 0.05 * r + r * (np.outer(np.cos(t), a) + np.outer(np.sin(t), b))
        erasing = bool(self.win.plotter.iren.interactor.GetShiftKey()) or self._erase_brush()
        if self.ring_actor is None:
            self.ring = pv.lines_from_points(pts)
            self.ring_actor = self.win.plotter.add_mesh(self.ring, color="#2f6fd6", line_width=2, pickable=False,
                                                        lighting=False, reset_camera=False)
        else:
            self.ring.points[:] = pts
            self.ring.Modified()
        tint = TINTS[min(self.win.brush_box.currentIndex(), 2)] * 0.8 / 255   # the brush's colour, red erasing
        self.ring_actor.GetProperty().SetColor((0.85, 0.2, 0.2) if erasing else tuple(tint))
        self.ring_actor.SetVisibility(True)
        self._draw()

    def _pick(self, normal=False):
        """The point on the model under the cursor (and the surface normal there), or None. Casts the ray from the
        camera through the cursor into the mesh's index: about 0.1 ms even on a 350,000-face statue, so the brush
        outline keeps up with the mouse (VTK's own picker took about 40 ms)."""
        if self.locator is None or self.mesh is None:
            return None
        ren = self.win.plotter.renderer
        x, y = self.win.plotter.iren.interactor.GetEventPosition()

        def world(z):
            ren.SetDisplayPoint(x, y, z)
            ren.DisplayToWorld()
            w = ren.GetWorldPoint()
            return np.array(w[:3]) / w[3]
        p0, p1 = world(0.0), world(1.0)
        t, X, pc, sub, cid = _ref(0.0), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], _ref(0), _ref(0)
        if not self.locator.IntersectWithLine(p0, p1, 1e-6, t, X, pc, sub, cid):
            return None
        p = np.array(X)
        if not normal:
            return p
        tri = np.asarray(self.mesh.get_cell(cid.get()).points)
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if np.dot(n, p0 - p) < 0:
            n = -n
        return p, n / (np.linalg.norm(n) + 1e-12)

    def _erase_brush(self):
        """True if the Erase brush is picked (Shift-drag erases with any brush)."""
        return self.win.brush_box.currentIndex() == ERASE

    def refresh_ring(self):
        """Redraw the brush outline where the cursor last was (after the size changes from the keyboard)."""
        self._show_ring(self.last_hit)

    def _rot_down(self, obj, event):
        self._rotating = True
        self._show_ring(None)
        obj.OnLeftButtonDown()           # the trackball's own rotate (Shift: pan), started from the right button

    def _rot_up(self, obj, event):
        self._rotating = False
        obj.OnLeftButtonUp()

    def _down(self, obj, event):
        iren = self.win.plotter.iren.interactor
        cube = getattr(self.win, "viewcube", None)
        x, y = iren.GetEventPosition()
        if cube is not None and cube._hit(x, y) is not None:     # a click in the view cube's corner is for the cube
            self._cube = True
            cube._press()
            return
        if iren.GetAltKey():                                       # Alt + left-drag turns the view (trackpads)
            self._rot_down(obj, event)
            return
        self.erasing = bool(iren.GetShiftKey()) or self._erase_brush()
        self.stroke = None
        self.win.stop_fine(again=True)   # leave the computer to the brush
        self._dab(self._pick(normal=True))

    def _move(self, obj, event):
        if self._rotating or self._cube:
            obj.OnMouseMove()            # turning the view (the cube turns it itself)
            return
        hit = self._pick(normal=True)
        self.last_hit = hit
        self._show_ring(hit)
        if self.stroke is None and not self._pressed:
            obj.OnMouseMove()            # not painting: let the view respond as usual (the middle button pans)
            return
        self._dab(hit)

    def _up(self, obj, event):
        if self._cube:
            self._cube = False
            self.win.viewcube._release()
            return
        if self._rotating:
            self._rot_up(obj, event)
            return
        self._pressed = False
        if self.stroke is not None or self.erasing:
            self.stroke = None
            self._changed()
        else:
            self.win.resume_fine()

    def _dab(self, hit):
        """hit: (point, surface normal) under the cursor, or None."""
        self._pressed = True
        if hit is None:
            return
        p, n = hit
        r = self.win.brush_spin.value()
        st = self.win.strength_spin.value() / 100
        br = self.win.brush_box.currentIndex()
        s = self.scale()
        if self.erasing:                         # an eraser dab, like painting: rubs out what's under the ring
            br = paint.ERASE
        pts = [p]
        if self.stroke is not None:              # fill the gap from a quick mouse move
            gap = np.linalg.norm(p - self.stroke)
            if gap < r * 0.3:
                return
            steps = int(gap / (r * 0.4))         # (not n: that's the surface normal)
            pts = [self.stroke + (p - self.stroke) * (k + 1) / (steps + 1) for k in range(steps)] + [p]
        touched = [np.zeros(0, int)]
        for q in pts:
            if len(self.dabs) >= paint.MAX_DABS:
                break
            self.dabs.append([float(q[0] / s), float(q[1] / s), float(q[2] / s), float(r / s)] + [float(v) for v in n]
                             + [st, float(br)])
            i = np.asarray(self.vtree.query_ball_point(q, r), int)
            touched.append(i)
            if br == paint.ERASE:
                self.painted[i] *= 1 - st
            else:
                self.painted[i] = 0              # the last stroke wins
                self.painted[i, br] = st
            self.dirty.append((q, self._reach(r)))
        self.stroke = p
        self._apply(np.concatenate(touched))

    def _changed(self):
        self.dabs = paint.prune(self.dabs)
        if self.model:
            paint.save(self.model, self.dabs)
        self._recolour(self.dirty if self.dabs else None)   # only around this stroke
        self.win.painting_changed()
