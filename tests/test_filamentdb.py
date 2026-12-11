import io
import json

from stonemaker import filamentdb


def fake_api(pages):
    def opener(url):
        n = int(url.rsplit("=", 1)[1])
        return io.BytesIO(json.dumps(pages[n - 1]).encode())
    return opener


def swatch(i, maker, typ, name, hexc, td):
    return {"id": i, "slug": "s%d" % i, "manufacturer": {"name": maker}, "filament_type": {"name": typ},
            "color_name": name, "hex_color": hexc, "td": td}


def test_fetch_load_and_search(tmp_path, monkeypatch):
    pages = [
        {"count": 3, "next": "p2", "results": [swatch(1, "Polymaker", "Panchroma Translucent PLA", "Grey", "9199a4", 11.5),
                                                swatch(2, "Inland", "PLA", "White", "F7F7F7", 3.7)]},
        {"count": 3, "next": None, "results": [swatch(3, "Acme", "PLA", "Mystery", "112233", None)]},
    ]
    out = tmp_path / "lib.json"
    filamentdb.fetch(out, log=lambda *a: None, delay=0, opener=fake_api(pages))
    monkeypatch.setattr(filamentdb, "user_db", lambda: out)
    monkeypatch.setattr(filamentdb, "BUNDLED", tmp_path / "none.json")
    monkeypatch.setattr(filamentdb, "POLYMAKER", tmp_path / "none2.json")
    doc = filamentdb.load()
    assert len(doc["swatches"]) == 3 and doc["fetched"]
    hits = filamentdb.search(doc, "polymaker grey")
    assert [h["hex"] for h in hits] == ["#9199A4"] and hits[0]["td"] == 11.5
    assert len(filamentdb.search(doc, "")) == 2            # the one without TD is hidden by default
    assert len(filamentdb.search(doc, "", with_td=False)) == 3


def test_polymaker_values_win(tmp_path, monkeypatch):
    fc = {"fetched": "2026-12-11", "swatches": [
        {"maker": "Polymaker", "type": "Panchroma Translucent PLA", "name": "Translucent Grey", "hex": "#8A8A8A", "td": 9.0},
        {"maker": "Inland", "type": "PLA", "name": "White", "hex": "#FFFFFF", "td": 3.7}]}
    p = tmp_path / "fc.json"
    p.write_text(json.dumps(fc))
    monkeypatch.setattr(filamentdb, "user_db", lambda: p)
    monkeypatch.setattr(filamentdb, "BUNDLED", tmp_path / "none.json")
    doc = filamentdb.load()                       # the real bundled Polymaker table
    greys = [s for s in filamentdb.search(doc, "panchroma translucent grey")]
    assert len(greys) == 1 and greys[0]["source"] == "polymaker" and greys[0]["td"] == 11.5
    assert filamentdb.search(doc, "inland white")[0]["source"] == "filamentcolors"
    assert len(doc["credits"]) == 2
