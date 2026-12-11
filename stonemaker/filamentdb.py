"""Filament library: colours and TD values from FilamentColors.xyz.

Data: FilamentColors.xyz (https://filamentcolors.xyz), licensed CC BY 4.0. Credit it wherever the data is shown.

StoneMaker ships a snapshot taken when the app was built (stonemaker/data/filamentcolors.json, if the build
could reach the site) and can download a fresh copy into the user's data folder. The newer of the two is used.
Only the Python standard library is needed here.
"""
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import __version__

API = "https://filamentcolors.xyz/api/swatch/?page={}"
SITE = "https://filamentcolors.xyz"
CREDIT = "Filament data: FilamentColors.xyz (CC BY 4.0)"
BUNDLED = Path(__file__).parent / "data" / "filamentcolors.json"


def user_dir():
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    d = base / "StoneMaker"
    d.mkdir(parents=True, exist_ok=True)
    return d


def user_db():
    return user_dir() / "filamentcolors.json"


def _compact(s):
    """One API swatch -> {maker, type, name, hex, td, slug}."""
    mfr = s.get("manufacturer") or {}
    ft = s.get("filament_type") or {}
    hexc = (s.get("hex_color") or "").strip().lstrip("#")
    return {
        "maker": mfr.get("name") or "",
        "type": ft.get("name") or "",
        "name": s.get("color_name") or "",
        "hex": ("#" + hexc.upper()) if len(hexc) == 6 else None,
        "td": s.get("td"),
        "slug": s.get("slug") or str(s.get("id") or ""),
    }


def fetch(out=None, log=print, delay=0.25, opener=None):
    """Download every swatch, page by page, and save the library. Returns the path written."""
    opener = opener or (lambda url: urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "StoneMaker/%s (+https://github.com/JonNexus7/StoneMaker)" % __version__}),
        timeout=30))
    rows, page, total = [], 1, None
    while True:
        with opener(API.format(page)) as r:
            data = json.load(r)
        total = data.get("count", total)
        rows.extend(_compact(s) for s in data.get("results", []))
        if page == 1 or page % 20 == 0 or not data.get("next"):
            log("downloaded %d of %s swatches" % (len(rows), total or "?"))
        if not data.get("next"):
            break
        page += 1
        time.sleep(delay)
    rows = [r for r in rows if r["hex"]]
    rows.sort(key=lambda r: (r["maker"].lower(), r["type"].lower(), r["name"].lower()))
    doc = {"source": SITE, "license": "CC BY 4.0", "credit": CREDIT,
           "fetched": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "swatches": rows}
    out = Path(out or user_db())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out)
    log("saved %d swatches (%d with TD) to %s" % (len(rows), sum(r["td"] is not None for r in rows), out))
    return out


def load():
    """The newest library available: {'fetched', 'swatches', 'credit'} or None if there is none."""
    best = None
    for p in (user_db(), BUNDLED):
        try:
            doc = json.loads(Path(p).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict) or not isinstance(doc.get("swatches"), list):
            continue
        if best is None or doc.get("fetched", "") > best.get("fetched", ""):
            best = doc
    return best


def label(s):
    """Human name for a swatch: maker, type and colour."""
    return " ".join(x for x in (s.get("maker"), s.get("type"), s.get("name")) if x)


def search(doc, text="", with_td=True, limit=None):
    words = text.lower().split()
    out = []
    for s in doc.get("swatches", []) if doc else []:
        if with_td and s.get("td") is None:
            continue
        hay = label(s).lower()
        if all(w in hay for w in words):
            out.append(s)
            if limit and len(out) >= limit:
                break
    return out
