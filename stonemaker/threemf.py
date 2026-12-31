"""Write the parts as one multi-part object in a 3MF that Orca-family slicers (Snapmaker Orca,
OrcaSlicer, Bambu Studio) open with each part already assigned to its tool.

Only geometry, per-part tool/infill settings and a few object settings the stone layers need (the
Arachne wall generator and the layer height) are written. Printer, filament and other process settings come from whatever
profiles are selected in the slicer.
"""
import re
import uuid
import zipfile
# (bandit B406: escapes text we write, parses nothing)
from xml.sax.saxutils import quoteattr  # nosec B406

import numpy as np

# Set on the object, so the slicer uses them whatever process profile is picked (shown there as the
# object's own settings). The skins over the stone layers are 0.25-0.4 mm, thinner than one line from a
# 0.4 mm nozzle: the Classic wall generator drops them and the layer under shows through in patches;
# Arachne varies the line width to print them.
OBJECT_SETTINGS = {"wall_generator": "arachne"}

# Layer heights the app offers. The chosen one is set on the object, because avoid_cuts depends on it. The first layer's
# height can't be set per object, so both common ones are allowed for.
LAYER_HEIGHTS, LAYER = (0.2, 0.16, 0.12, 0.1, 0.08), 0.2
FIRST_LAYERS, CLEARANCE = (0.2, 0.25), 0.04


def check_layer(layer):
    """The layer height as a number, or a ValueError in plain words."""
    layer = float(layer)
    if not any(abs(layer - x) < 1e-6 for x in LAYER_HEIGHTS):
        raise ValueError("layer height must be one of %s mm" % ", ".join("%g" % x for x in LAYER_HEIGHTS))
    return layer


def _cuts(layer):
    """Where slicers cut, the middle of each layer, as heights within one layer; and how far to stay clear of them:
    CLEARANCE, or for thin layers as far as the two first layers' cuts leave room for."""
    cuts = sorted(round((f + layer / 2) % layer, 6) % layer for f in FIRST_LAYERS)
    gap = max(cuts[1] - cuts[0], layer - (cuts[1] - cuts[0]))
    return cuts, min(CLEARANCE, gap / 2)


def _cut_shift(z, layer):
    """How far to move a flat surface at height z (mm above the bed) so that no layer is cut right at it."""
    cuts, clear = _cuts(layer)
    room = lambda x: min(abs((x - c + layer / 2) % layer - layer / 2) for c in cuts)      # noqa: E731
    r = z % layer
    if room(r) >= clear - 1e-6:
        return 0.0
    spots = [c + s * clear + k * layer for c in cuts for s in (-1, 1) for k in (-1, 0, 1)]
    return min((x - r for x in spots if room(x) >= clear - 1e-6), key=abs)


def avoid_cuts(parts, min_area=10.0, layer=LAYER):
    """Move flat colour boundaries off the heights where a slicer cuts its layers, in place; returns how many moved.

    Under a flat top the boundary between two filaments is a level sheet. If a layer is cut exactly at that height,
    rounding decides which filament each spot gets, and the layer prints as jagged shards of both. So any height with
    at least min_area mm2 of level surface on or next to a cut moves a few hundredths of a mm. All parts go through
    the same smooth stretch of z, so they still fit together, and nothing further than 0.15 mm away moves."""
    used = [p for p in parts if len(p["F"])]
    if not used:
        return 0
    bed = min(p["V"][:, 2].min() for p in used)
    zs, areas = [], []
    for p in used:
        T = np.asarray(p["V"], float)[np.asarray(p["F"])]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        a = np.linalg.norm(n, axis=1)
        level = np.abs(n[:, 2]) > 0.995 * np.maximum(a, 1e-12)
        zs.append(T[level][:, :, 2].mean(1) - bed)
        areas.append(a[level] / 2)
    zs, areas = np.concatenate(zs), np.concatenate(areas)
    if not len(zs):
        return 0
    idx = np.rint(zs / 0.01).astype(int)
    hist = np.bincount(np.maximum(idx, 0), areas)
    moment = np.convolve(np.bincount(np.maximum(idx, 0), areas * zs), np.ones(3), "same")
    sheet = np.convolve(hist, np.ones(3), "same")            # area within 0.015 mm of each height
    knots = {}                                               # height -> shift, biggest sheets first
    for i in np.argsort(-sheet, kind="stable"):
        if sheet[i] < min_area:
            break
        z = moment[i] / sheet[i]                             # its exact height, not the 0.01 mm step it falls in
        if z < 0.1 or any(abs(z - k) < 0.03 for k in knots):
            continue                                         # the bed face stays put; next to a sheet already placed
        d = _cut_shift(z, layer)
        if all(z - k + d - knots[k] > 0.3 * (z - k) if z > k else k - z + knots[k] - d > 0.3 * (k - z) for k in knots):
            knots[z] = d                                     # never squeezes what lies between two sheets to nothing
    moved = {z: d for z, d in knots.items() if d}
    if not moved:
        return 0
    pts = dict(knots)
    for z in moved:
        for e in (z - 0.15, z + 0.15):                       # back to no shift 0.15 mm away
            if all(abs(e - k) >= 0.15 - 1e-9 for k in knots):
                pts[e] = 0.0
    pts[0.0] = 0.0
    x = np.array(sorted(pts))
    y = np.array([pts[k] for k in x])
    for p in used:
        V = np.array(p["V"], float)
        V[:, 2] += np.interp(V[:, 2] - bed, x, y)
        p["V"] = V
    return len(moved)


CT = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="png" ContentType="image/png"/>
</Types>"""
RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""
MODEL_RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/Objects/object_1.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""
NS = ('xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
      'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" '
      'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" unit="millimeter" xml:lang="en-US" requiredextensions="p"')


def _rows(fmt, A, block=100_000):
    """Format every row of A with fmt, a block at a time (one string operation per block, not per row)."""
    A = np.asarray(A)
    for i in range(0, len(A), block):
        part = A[i:i + block]
        yield (fmt * len(part)) % tuple(part.ravel().tolist())


def _mesh_xml(V, F):
    out = ["  <mesh>\n   <vertices>\n"]
    out.extend(_rows('    <vertex x="%.4f" y="%.4f" z="%.4f"/>\n', V))
    out.append("   </vertices>\n   <triangles>\n")
    out.extend(_rows('    <triangle v1="%d" v2="%d" v3="%d"/>\n', F))
    out.append("   </triangles>\n  </mesh>\n")
    return "".join(out)


def write_3mf(path, parts, title="StoneMaker print", bed_center=(135.0, 135.0), layer=LAYER):
    """parts: list of dicts {name, slot, V, F, infill (e.g. '100%'), pattern and settings (optional: {Orca key: value})};
    empty parts are skipped. layer: the layer height to print at (mm), set on the object."""
    parts = [p for p in parts if len(p["F"])]
    if not parts:
        raise ValueError("nothing to write")
    allv = np.concatenate([p["V"] for p in parts])
    off = np.array([-(allv[:, 0].min() + allv[:, 0].max()) / 2, -(allv[:, 1].min() + allv[:, 1].max()) / 2, -allv[:, 2].min()])
    obj_id = len(parts) + 1
    objs = ['<?xml version="1.0" encoding="UTF-8"?>\n<model %s>\n <metadata name="BambuStudio:3mfVersion">1</metadata>\n <resources>\n' % NS]
    comps = []
    for i, p in enumerate(parts, 1):
        u = uuid.uuid4()
        objs.append(' <object id="%d" p:UUID="%s" type="model">\n' % (i, u))
        objs.append(_mesh_xml(p["V"] + off, p["F"]))
        objs.append(" </object>\n")
        comps.append('    <component p:path="/3D/Objects/object_1.model" objectid="%d" p:UUID="%s" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n' % (i, uuid.uuid4()))
    objs.append(" </resources>\n <build/>\n</model>\n")
    bx, by = bed_center
    tf = "1 0 0 0 1 0 0 0 1 %.3f %.3f 0" % (bx, by)
    main = ('<?xml version="1.0" encoding="UTF-8"?>\n<model %s>\n <metadata name="Application">StoneMaker</metadata>\n'
            ' <metadata name="BambuStudio:3mfVersion">1</metadata>\n <metadata name="Title">%s</metadata>\n <resources>\n'
            '  <object id="%d" p:UUID="%s" type="model">\n   <components>\n%s   </components>\n  </object>\n </resources>\n'
            ' <build p:UUID="%s">\n  <item objectid="%d" p:UUID="%s" transform="%s" printable="1"/>\n </build>\n</model>\n'
            % (NS, _esc(title), obj_id, uuid.uuid4(), "".join(comps), uuid.uuid4(), obj_id, uuid.uuid4(), tf))
    cfg = ['<?xml version="1.0" encoding="UTF-8"?>\n<config>\n  <object id="%d">\n' % obj_id,
           '    <metadata key="name" value=%s/>\n' % quoteattr(title),
           '    <metadata key="extruder" value="%d"/>\n' % parts[0]["slot"]]
    for key, value in dict(OBJECT_SETTINGS, layer_height="%g" % layer).items():
        cfg.append('    <metadata key=%s value=%s/>\n' % (quoteattr(key), quoteattr(value)))
    cfg.append('    <metadata face_count="%d"/>\n' % sum(len(p["F"]) for p in parts))
    for i, p in enumerate(parts, 1):
        cfg.append('    <part id="%d" subtype="normal_part" uuid="%s">\n' % (i, uuid.uuid4()))
        cfg.append('      <metadata key="name" value=%s/>\n' % quoteattr(p["name"]))
        cfg.append('      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n')
        cfg.append('      <metadata key="extruder" value="%d"/>\n' % p["slot"])
        cfg.append('      <metadata key="sparse_infill_density" value="%s"/>\n' % p.get("infill", "100%"))
        if p.get("pattern"):
            cfg.append('      <metadata key="sparse_infill_pattern" value="%s"/>\n' % p["pattern"])
        for key, value in (p.get("settings") or {}).items():     # any other per-part slicer setting
            cfg.append('      <metadata key=%s value=%s/>\n' % (quoteattr(key), quoteattr(str(value))))
        cfg.append('      <mesh_stat face_count="%d" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n' % len(p["F"]))
        cfg.append("    </part>\n")
    cfg.append('  </object>\n  <plate>\n    <metadata key="plater_id" value="1"/>\n    <metadata key="plater_name" value=""/>\n'
               '    <metadata key="locked" value="false"/>\n    <model_instance>\n      <metadata key="object_id" value="%d"/>\n'
               '      <metadata key="instance_id" value="0"/>\n      <metadata key="identify_id" value="%d"/>\n    </model_instance>\n'
               '  </plate>\n  <assemble>\n   <assemble_item object_id="%d" instance_id="0" transform="%s" offset="0 0 0" />\n'
               '  </assemble>\n</config>\n' % (obj_id, 100 + obj_id, obj_id, tf))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CT)            # must be first
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", main)
        z.writestr("3D/_rels/3dmodel.model.rels", MODEL_RELS)
        z.writestr("3D/Objects/object_1.model", "".join(objs))
        z.writestr("Metadata/model_settings.config", "".join(cfg))
    return np.ptp(allv, 0)


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def made_here(path):
    """Whether this file is a 3MF that StoneMaker made: a finished print, not a plain model to put a look on. Reads only a
    few lines of it, so it is quick however big the file is. A slicer that saves the file again puts its own name on it,
    but keeps the names of the parts."""
    try:
        with zipfile.ZipFile(path) as z:
            with z.open("3D/3dmodel.model") as f:
                if re.search(rb'<metadata name="Application">\s*StoneMaker', f.read(20_000)):
                    return True
            with z.open("Metadata/model_settings.config") as f:
                return len(re.findall(rb'value="[^"]* - [^"]* \(slot \d\)"', f.read(1_000_000))) >= 2
    except (OSError, KeyError, zipfile.BadZipFile, RuntimeError, NotImplementedError):
        return False                       # not a 3MF, or not one like ours: opening it says what is wrong, if anything
