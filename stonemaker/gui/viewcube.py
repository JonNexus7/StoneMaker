"""A CAD-style ViewCube for a PyVista/VTK view.

A small labelled cube sits in the top-right corner and turns with the camera. Click a face to look straight at it,
an edge for a view between two faces, or a corner for a three-quarter view; or drag the cube to turn the view
freely (in Autodesk's study, people preferred dragging and were almost twice as fast with it). The part under the
pointer lights up.
Z is up, the front face looks along +Y, so FRONT is the -Y side, RIGHT is +X and TOP is +Z (the usual slicer layout).
"""
import numpy as np
# import only the VTK modules used here: 'import vtk' loads every module, and the Windows build leaves unused ones out
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints, vtkUnsignedCharArray
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
from vtkmodules.vtkRenderingCore import vtkActor, vtkCellPicker, vtkPolyDataMapper, vtkRenderer
from vtkmodules.vtkRenderingFreeType import vtkVectorText

FACE_LABELS = {(1, 0, 0): "RIGHT", (-1, 0, 0): "LEFT", (0, -1, 0): "FRONT", (0, 1, 0): "BACK",
               (0, 0, 1): "TOP", (0, 0, -1): "BOTTOM"}
SIZE_PX = 120
BAND = 0.22                           # width of the edge and corner strips, as a share of the cube's edge


def _regions():
    """The cube's surface as quads, each tagged with the view direction it stands for (face, edge or corner)."""
    cuts = np.array([-0.5, -0.5 + BAND, 0.5 - BAND, 0.5])
    pts, quads, dirs = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            u, v = [a for a in range(3) if a != axis]
            for i in range(3):
                for j in range(3):
                    corners = []
                    for (a, b) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                        p = [0.0, 0.0, 0.0]
                        p[axis] = 0.5 * sign
                        p[u], p[v] = cuts[a], cuts[b]
                        corners.append(p)
                    if sign < 0:
                        corners.reverse()
                    base = len(pts)
                    pts.extend(corners)
                    quads.append([4, base, base + 1, base + 2, base + 3])
                    d = [0, 0, 0]
                    d[axis] = sign
                    d[u] = (i - 1)
                    d[v] = (j - 1)
                    dirs.append(tuple(d))
    return np.array(pts), np.array(quads), dirs


class ViewCube:
    def __init__(self, plotter, on_pick, on_drag=None):
        """plotter: a pyvistaqt QtInteractor. on_pick(direction, up): called when a part of the cube is clicked.
        on_drag(): called after the cube has been dragged (the camera has already been turned)."""
        self.plotter, self.on_pick, self.on_drag = plotter, on_pick, on_drag
        self.pressed = None                       # (x, y, cell) while the button is held on the cube
        self.dragging = False
        self.main = plotter.renderer
        self.win = plotter.render_window
        self.win.SetNumberOfLayers(max(2, self.win.GetNumberOfLayers()))
        self.ren = vtkRenderer()
        self.ren.SetLayer(1)
        self.ren.InteractiveOff()
        self.win.AddRenderer(self.ren)

        pts, quads, self.dirs = _regions()
        self.poly = vtkPolyData()
        vp = vtkPoints()
        vp.SetData(numpy_to_vtk(pts.astype(np.float64), deep=True))
        self.poly.SetPoints(vp)
        cells = vtkCellArray()
        for q in quads:
            cells.InsertNextCell(4, q[1:])
        self.poly.SetPolys(cells)
        self.kind = np.array([sum(1 for c in d if c) for d in self.dirs])     # 1 face, 2 edge, 3 corner
        self.colors = vtkUnsignedCharArray()
        self.colors.SetNumberOfComponents(3)
        self.colors.SetNumberOfTuples(len(self.dirs))
        self.poly.GetCellData().SetScalars(self.colors)
        self.hover = -1
        self._paint()
        m = vtkPolyDataMapper()
        m.SetInputData(self.poly)
        m.SetScalarModeToUseCellData()
        self.cube = vtkActor()
        self.cube.SetMapper(m)
        prop = self.cube.GetProperty()
        prop.SetAmbient(0.55)
        prop.SetDiffuse(0.5)
        prop.SetSpecular(0.0)
        prop.EdgeVisibilityOn()
        prop.SetEdgeColor(0.62, 0.66, 0.70)
        prop.SetLineWidth(1.0)
        self.ren.AddActor(self.cube)
        for d, text in FACE_LABELS.items():
            self.ren.AddActor(self._label(np.array(d, float), text))
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.0005)
        self.picker.PickFromListOn()
        self.picker.AddPickList(self.cube)

        cam = self.ren.GetActiveCamera()
        cam.SetViewAngle(30)
        self.main.AddObserver("StartEvent", self._sync)
        iren = plotter.interactor
        self.iren = iren
        style = iren.GetInteractorStyle()
        self.style = style
        # an observer on the style replaces its own button handling: pass presses through unless they hit the cube
        style.AddObserver("LeftButtonPressEvent", self._press)
        style.AddObserver("LeftButtonReleaseEvent", self._release)
        iren.AddObserver("MouseMoveEvent", self._move, 1.0)

    # ---------- drawing
    def _paint(self):
        base = {1: (236, 239, 242), 2: (222, 226, 231), 3: (210, 215, 221)}
        for i, k in enumerate(self.kind):
            c = (120, 190, 150) if i == self.hover else base[k]
            self.colors.SetTuple3(i, *c)
        self.colors.Modified()

    def _label(self, d, text):
        src = vtkVectorText()
        src.SetText(text)
        src.Update()
        b = np.array(src.GetOutput().GetBounds())
        w, h = b[1] - b[0], b[3] - b[2]
        s = 0.62 / max(w, 1e-6) if len(text) > 4 else 0.5 / max(w, 1e-6)
        s = min(s, 0.24 / max(h, 1e-6))
        # place the flat text on the face, reading upright when the face is viewed with Z (or +Y for top/bottom) up
        n = d
        up = np.array([0, 0, 1.0]) if abs(n[2]) < 0.5 else np.array([0, 1.0 if n[2] > 0 else -1.0, 0])
        right = np.cross(up, n)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2] = right * s, up * s, n * s
        m[:3, 3] = n * 0.503 - right * s * (b[0] + w / 2) - up * s * (b[2] + h / 2)
        t = vtkTransform()
        t.SetMatrix(m.flatten())
        tf = vtkTransformPolyDataFilter()
        tf.SetInputConnection(src.GetOutputPort())
        tf.SetTransform(t)
        mp = vtkPolyDataMapper()
        mp.SetInputConnection(tf.GetOutputPort())
        a = vtkActor()
        a.SetMapper(mp)
        a.GetProperty().SetColor(0.24, 0.27, 0.31)
        a.GetProperty().SetAmbient(1.0)
        a.GetProperty().SetDiffuse(0.0)
        a.PickableOff()
        return a

    def _layout(self):
        w, h = self.win.GetSize()
        if w <= 0 or h <= 0:
            return
        sx, sy = SIZE_PX / w, SIZE_PX / h
        self.ren.SetViewport(1 - sx - 8 / w, 1 - sy - 8 / h, 1 - 8 / w, 1 - 8 / h)

    def _sync(self, *_):
        """Turn the cube with the main camera."""
        self._layout()
        mc = self.main.GetActiveCamera()
        d = np.array(mc.GetDirectionOfProjection())
        cam = self.ren.GetActiveCamera()
        cam.SetFocalPoint(0, 0, 0)
        cam.SetPosition(*(-d * 3.1))
        cam.SetViewUp(*mc.GetViewUp())
        cam.OrthogonalizeViewUp()
        self.ren.ResetCameraClippingRange()

    # ---------- interaction
    def _hit(self, x, y):
        self._layout()
        if not self.ren.IsInViewport(x, y):
            return None
        if self.picker.Pick(x, y, 0, self.ren) and self.picker.GetActor() is self.cube:
            return self.picker.GetCellId()
        return -1                                  # inside the corner but not on the cube

    def _move(self, *_):
        x, y = self.iren.GetEventPosition()
        if self.pressed is not None:
            px, py, _ = self.pressed
            if self.dragging or abs(x - px) + abs(y - py) > 3:
                self.dragging = True
                cam = self.main.GetActiveCamera()
                cam.Azimuth(-(x - px) * 1.2)              # drag left/right: turn around the vertical
                cam.Elevation(-(y - py) * 1.2)            # drag up/down: tilt
                cam.OrthogonalizeViewUp()
                self.main.ResetCameraClippingRange()
                self.pressed = (x, y, self.pressed[2])
                self.plotter.render()
            return
        hit = self._hit(x, y)
        new = hit if hit is not None and hit >= 0 else -1
        if new != self.hover:
            self.hover = new
            self._paint()
            self.plotter.render()

    def _press(self, *_):
        x, y = self.iren.GetEventPosition()
        hit = self._hit(x, y)
        if hit is None:
            self.style.OnLeftButtonDown()           # not on the cube: rotate, pan and zoom as usual
            return
        if hit < 0:
            return
        self.pressed = (x, y, hit)                  # decide on release: a click snaps, a drag turns
        self.dragging = False

    def _release(self, *_):
        if self.pressed is None:
            self.style.OnLeftButtonUp()
            return
        hit = self.pressed[2]
        self.pressed = None
        if self.dragging:
            self.dragging = False
            if self.on_drag:
                self.on_drag()
            return
        d = np.array(self.dirs[hit], float)
        d /= np.linalg.norm(d)
        if abs(d[2]) > 0.99:
            up = (0, 1, 0) if d[2] > 0 else (0, -1, 0)
        else:
            up = (0, 0, 1)
        self.on_pick(d, up)

    def click(self, direction):
        """Simulate a click on the part of the cube for `direction` (used by tests)."""
        i = self.dirs.index(tuple(int(c) for c in direction))
        d = np.array(self.dirs[i], float)
        d /= np.linalg.norm(d)
        self.on_pick(d, (0, 1, 0) if abs(d[2]) > 0.99 and d[2] > 0 else ((0, -1, 0) if abs(d[2]) > 0.99 else (0, 0, 1)))
