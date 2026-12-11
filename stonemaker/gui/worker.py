"""Work that runs in a separate process, so long calculations never freeze the window.

Kept free of Qt imports: worker processes only load the numeric libraries.
"""
import traceback

_LOGQ = None


def init_worker(q):
    global _LOGQ
    _LOGQ = q
    import threading
    threading.Thread(target=_exit_with_parent, daemon=True).start()


def _exit_with_parent():
    """If the app is closed abruptly (crash, task manager), don't leave this worker running."""
    import multiprocessing
    import os
    import time
    parent = multiprocessing.parent_process()
    while parent is None or parent.is_alive():
        time.sleep(2)
    os._exit(0)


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


def make(model_path, recipe, out, scale, voxel, bed, log):
    from ..pipeline import make as _make
    return _make(model_path, recipe, out, scale=scale, voxel=voxel, bed_center=bed, log=log)


def fetch_library(log):
    from ..filamentdb import fetch
    return str(fetch(log=log))


JOBS = {"fetch_library": fetch_library, "warm_up": warm_up, "display": display, "preview": preview, "make": make}
