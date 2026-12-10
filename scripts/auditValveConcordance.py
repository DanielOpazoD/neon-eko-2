"""Check matched B/colour and spectral acquisitions; export one CSV row per attempt."""

import csv
import json
import sys
from pathlib import Path

from analyzeCavalRvMitral import Cine, verify

root = Path(sys.argv[1])
out = root / "resultados"
out.mkdir(exist_ok=True)
positive = {"hocm-sam", "hfref-severe-mr", "mvp-primary-mr"}
regions = []
for path in sorted((root / "despues-flujo").glob("*/*/*/*/cine.json")):
    cine = Cine(path.parent)
    d = cine.data
    row = dict(
        caso=d["id"],
        anatomia=d["anatomy"],
        tipo=d["group"],
        vista=d["view"],
        **verify(cine),
    )
    if d["group"] == "mitral":
        assert row["cuadrosColorRevisados"] == row["pares"] == 24, path
        assert row["colocacionesErroneasRechazadas"] == 3 * row["pares"], path
        assert (row["colocacionesCorrectasAceptadas"] > 0) == (d["id"] in positive), (
            path
        )
    regions.append(row)
assert len(regions) == 120
(out / "flujo-vd.json").write_text(json.dumps(regions, ensure_ascii=False))

rows = []
for path in sorted((root / "duplex-entrega").glob("*/*/duplex.json")):
    d = json.loads(path.read_text())
    for r in d["data"]:
        target = r["target"]
        trace = r.get("trace", target)
        frames = r.get("frames", [])
        assert bool(frames) == target["ok"], path
        assert all(f["column"] and f["column"]["beat"] == f["beat"] for f in frames), (
            path
        )
        deltas = [abs(f["column"]["time"] - f["colorTime"]) * 1000 for f in frames]
        if deltas:
            assert max(deltas) < 25, path
        if r["name"] == "desviado14" or (
            not r["name"].startswith("pw-") and d["id"] not in positive
        ):
            assert not trace["ok"], path
        if r["name"] in ["cuello", "ganancia", "nyquist"] and d["id"] in [
            "hfref-severe-mr",
            "mvp-primary-mr",
        ]:
            assert trace["ok"] and r["selected"]["ok"], path
        if d["id"] == "aortic-regurgitation-severe" and r["name"] == "cuello":
            assert not trace["ok"] and r["selected"]["ok"] is False, path
        rows.append(
            {
                "caso": d["id"],
                "anatomia": d["anatomy"],
                "condicion": r["name"],
                "estacion": r.get("station"),
                "cursor_rad": r.get("angle"),
                "profundidad_cm": r.get("depth"),
                "nyquist_color_m_s": r.get("nyquist"),
                "ganancia_color_db": r.get("colorGain"),
                "ventana_adquirida": target["ok"],
                "trazo_aceptado": trace["ok"],
                "motivo": trace.get("reason"),
                "vmax_m_s": trace.get("vmax"),
                "vti_cm": trace.get("vti"),
                "dos_puntos": (r.get("selected") or {}).get("ok"),
                "pares": len(deltas),
                "desfase_max_ms": round(max(deltas), 3) if deltas else None,
            }
        )
assert len(rows) == 60 and len({(r["caso"], r["anatomia"]) for r in rows}) == 20
with (out / "duplex.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print(
    "Intentos",
    len(rows),
    "con tira",
    sum(r["ventana_adquirida"] for r in rows),
    "pares temporales",
    sum(r["pares"] for r in rows),
)
