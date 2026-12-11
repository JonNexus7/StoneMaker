"""Convert Polymaker's 'Hex and TD Info.xlsx' into stonemaker/data/polymaker.json.

Polymaker publishes this table (https://wiki.polymaker.com/polymaker-products/more-about-our-products/
hex-codes-and-transmission-distances) and gave permission to include it in StoneMaker (see docs/data-permissions.md).
Usage: python scripts/polymaker_to_json.py "Hex and TD Info.xlsx"     (needs openpyxl)
"""
import json
import re
import sys
from datetime import date
from pathlib import Path

import openpyxl

src = Path(sys.argv[1])
out = Path(__file__).resolve().parent.parent / "stonemaker" / "data" / "polymaker.json"
wb = openpyxl.load_workbook(src, read_only=True, data_only=True)
rows = list(wb.worksheets[0].iter_rows(values_only=True))
head = [str(h).strip().lower() for h in rows[0]]
col = {k: head.index(k) for k in ("sku", "product name", "color name", "hex code", "td")}
swatches, skipped = [], 0
for r in rows[1:]:
    hexes = re.findall(r"#?([0-9A-Fa-f]{6})\b", str(r[col["hex code"]] or ""))
    if not hexes:
        skipped += 1
        continue
    td = r[col["td"]]
    td = float(td) if isinstance(td, (int, float)) and td > 0 else None     # 0 marks multi-colour filaments: no TD
    swatches.append({"maker": "Polymaker", "type": str(r[col["product name"]] or "").strip(),
                     "name": str(r[col["color name"]] or "").strip(), "hex": "#" + hexes[0].upper(), "td": td,
                     "slug": str(r[col["sku"]] or "").strip(), "source": "polymaker"})
doc = {"source": "https://wiki.polymaker.com/polymaker-products/more-about-our-products/hex-codes-and-transmission-distances",
       "credit": "Polymaker filament colours and TD values courtesy of Polymaker", "fetched": date.today().isoformat(),
       "swatches": swatches}
out.write_text(json.dumps(doc, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
print("wrote %d Polymaker filaments (%d with TD, %d rows without a colour skipped) to %s"
      % (len(swatches), sum(s["td"] is not None for s in swatches), skipped, out))
