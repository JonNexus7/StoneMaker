"""Model in, layered multi-part 3MF out."""
import os
import time

import numpy as np

from . import engines
from .parts import to_arrays
from .threemf import LAYER, avoid_cuts, check_layer, write_3mf
from .voxel import load_model, voxelize



def default_voxel(engine, model):
    """0.1 mm for small models (how the presets were tuned), 0.12 mm for big ones to keep memory in check."""
    bb = model.bounding_box()
    big = max(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]) > 60
    if engine == "weathered":                 # this look suits tall statues: keep them to about 6 GB, up to 0.2 mm
        return float(np.clip((np.prod(np.subtract(bb[3:], bb[:3]) + 1) / 5e8) ** (1 / 3), 0.12 if big else 0.1, 0.2))
    return 0.12 if (big and engine == "jade") else 0.1


def fill_code(recipe):
    p = recipe.params
    if recipe.engine == "jade":
        return 3 if p["core_role"] == "core" else 2
    if recipe.engine == "marble":
        return engines.marble.CODE[p["body"]["fill"]]
    return 3


def make(model_path, recipe, out_path, scale=1.0, voxel=None, bed_center=(135.0, 135.0), title=None, log=None,
         layer=LAYER):
    layer = check_layer(layer)
    t0 = time.time()
    if log is None:
        def log(msg):
            print("[%6.1fs] %s" % (time.time() - t0, msg), flush=True)
    eng = engines.get(recipe.engine)
    p = recipe.params
    log("Step 1 of 4: reading the model and measuring depth")
    model = load_model(model_path, scale, log=log)
    h = voxel or default_voxel(recipe.engine, model)
    grid = voxelize(model, h, bed_is_surface=p.get("bed_skin", True), nearest=eng.NEEDS_NEAREST, log=log)
    log("Step 2 of 4: laying out the pattern")
    mat = eng.generate(model, grid, p, log=log)
    grid.idx = None                        # only the pattern step needs these at full precision: free memory for meshing
    grid.t = grid.t.astype(np.float16)
    log("materials: " + ", ".join("%s %.0f mm3" % (eng.ROLES[c - 1], (mat == c).sum() * h ** 3) for c in (1, 2, 3, 4)))
    log("Step 3 of 4: building the parts (the longest step)")
    built = eng.build_parts(model, grid, mat, p, log=log)
    del grid, mat
    fill = fill_code(recipe)
    parts = []
    for code in (1, 2, 3, 4):
        role = eng.ROLES[code - 1]
        V, F = to_arrays(built[code], min_body=0.05 if code == 2 else getattr(eng, "MIN_BODY", 0.5)) if code in built else ([], [])
        f = recipe.filaments[role]
        label = "%s - %s (slot %d)" % (role.capitalize(), f.get("name") or role, f["slot"])
        if len(F):
            log("%-40s %8d faces" % (label, len(F)))
        else:
            log("%-40s not used by this recipe, left out of the file" % label)
        parts.append({"name": label, "slot": f["slot"], "V": V, "F": F,
                      "infill": "15%" if code == fill else "100%", "pattern": "lightning" if code == fill else None})
    log("Step 4 of 4: writing the 3MF")
    avoid_cuts(parts, layer=layer)                # flat colour boundaries off the heights where slicers cut their layers
    tmp = str(out_path) + ".part"          # write beside it, then swap in, so a stopped run never leaves half a file
    size = write_3mf(tmp, parts, title or "%s (StoneMaker)" % recipe.name, bed_center, layer)
    os.replace(tmp, out_path)
    log("wrote %s, size %.1f x %.1f x %.1f mm" % ((out_path,) + tuple(size)))
    return out_path
