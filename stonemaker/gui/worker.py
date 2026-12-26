"""Work that runs in a separate process, so long calculations never freeze the window.

Kept free of Qt imports: worker processes only load the numeric libraries.
"""
import traceback

_LOGQ = None


def init_worker(q):
    global _LOGQ
    _LOGQ = q
    import threading

    from ..cores import allow_processes, exit_with_parent
    allow_processes()                    # a big model may use helpers of its own, which end with this worker
    threading.Thread(target=exit_with_parent, daemon=True).start()


def run(fn_name, args, kw, tag):
    from ..recipe import RecipeError

    def log(msg):
        if _LOGQ is not None:
            _LOGQ.put((tag, msg))

    try:
        return "ok", JOBS[fn_name](*args, log=log, **kw)
    except (RecipeError, ValueError, OSError, MemoryError) as e:
        return "err", str(e) or e.__class__.__name__
    except Exception:
        return "err", traceback.format_exc(limit=6)


def warm_up(log):
    import importlib
    for m in ("manifold3d", "scipy.ndimage", "trimesh", "stonemaker.pipeline", "stonemaker.preview"):
        importlib.import_module(m)
    return True


def display(model_path, scale, log):
    from ..preview import display_mesh
    from ..voxel import load_model
    load_model(model_path, scale, log=log)        # fails early with a clear message if the mesh is not a solid
    return display_mesh(model_path, scale)


def preview(model_path, recipe, scale, display, log):
    from ..preview import make_preview
    return make_preview(model_path, recipe, scale, log=log, display=display)


def fine_preview(model_path, recipe, scale, display, log):
    """The finer preview. Runs below normal priority, and never logs: it is often ended halfway, and a process ended while
    it writes to the shared log could leave the log locked for the others."""
    _low_priority()
    from ..preview import fine_preview as fine
    return fine(model_path, recipe, scale, display=display)


def _low_priority():
    import os
    try:
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)      # below normal
        elif os.getpriority(os.PRIO_PROCESS, 0) < 10:
            os.setpriority(os.PRIO_PROCESS, 0, 10)
    except OSError:
        pass


def make(model_path, recipe, out, scale, voxel, bed, layer, log):
    from ..pipeline import make as _make
    return _make(model_path, recipe, out, scale=scale, voxel=voxel, bed_center=bed, log=log, layer=layer)


def fetch_library(log):
    from ..filamentdb import fetch
    return str(fetch(log=log))


def read_coupon(photo, log):
    """Measure a photo of a calibration coupon: {(family, tile): [RowResult, ...]}."""
    import cv2
    import numpy as np
    from ..coupon import read_photo
    img = cv2.imdecode(np.fromfile(photo, np.uint8), cv2.IMREAD_COLOR)    # (cv2.imread can't open every Windows path)
    if img is None:
        raise ValueError("couldn't open that picture. Use a JPEG or PNG photo (iPhones can save HEIC: "
                         "set Camera > Formats > Most Compatible, or export the photo as JPEG).")
    s = 3000 / max(img.shape[:2])
    if s < 1:                                    # plenty for the markers and steps, and much faster
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return read_photo(img, log=log)


def render(model_path, recipe, camera, size, scale, layer, stop, light, log):
    from ..render import render as draw
    return draw(model_path, recipe, camera, size, scale, layer=layer, stop=stop, light_from=light, log=log, show=lambda *a: log(a))


def helpers(log):
    from ..cores import check
    return check(log)


JOBS = {"render": render, "helpers": helpers, "read_coupon": read_coupon, "fetch_library": fetch_library, "warm_up": warm_up, "display": display, "preview": preview, "fine_preview": fine_preview, "make": make}
