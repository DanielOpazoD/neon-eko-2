"""Compare matched PLAX cines for the false rim under the left ventricle."""
import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter1d

from atrialCapture import Track
from auditRvFreeWall import beat_indices
from auditRvOutflow import measurements, render
from renderRvFreeWall import font, small

CASE = "pulmonary-hypertension-rv"
CROP = (140, 199, 334, 299)
ANATOMIES = ("analytic", "rodero")
MARGIN = (57, 28)
CARDIAC = (*range(1, 23), 31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 45, 47, 52, 53)
MATCHED = ("frames", "settings", "ctrl", "device", "sector", "polar", "quality", "backend", "display")

def exact_rim(a, b):
    i = next(i for i, f in enumerate(a.d["frames"]) if f["id"] == 13)
    x = np.arange(205, 276)
    y = np.argmax(a.gray[i, 247:280, x], axis=1) + 247
    results = []
    for t in (a, b):
        g = t.gray[i]
        results.append(dict(gris_mediana=float(np.median(g[y, x])),
                            gris_p90=float(np.percentile(g[y, x], 90)),
                            zona_superior_gris_p90=float(np.percentile(g[205:245, 170:276], 90))))
    return i, results

def image(a, b, i, target):
    width, height = 480, 248
    panel = Image.new("RGB", (2 * width, 2 * height + 74), "#15222c")
    draw = ImageDraw.Draw(panel)
    colors = {5: (90, 224, 112), 21: (226, 106, 193), 28: (98, 151, 237), 57: (230, 132, 86)}
    for j, (track, title) in enumerate(((a,"Antes"), (b,"Después"))):
        rgb = np.repeat(track.gray[i, :, :, None], 3, axis=2)
        draw.text((12 + j * width, 5), f"{title} · PLAX · HTP analítica · cuadro 13 · 0°", font=font)
        patch = Image.fromarray(rgb).crop(CROP).resize((width, height), Image.Resampling.BICUBIC)
        panel.paste(patch, (j * width, 30))
        for code, color in colors.items():
            mask = track.labels[i] == code
            rgb[mask] = 0.52 * np.array(color) + 0.48 * rgb[mask]
        patch = Image.fromarray(rgb).crop(CROP).resize((width, height), Image.Resampling.NEAREST)
        panel.paste(patch, (j * width, height + 38))
    draw.text((12, 2 * height + 48), "Pared inferior del VI en verde · Pericardio en rosa · Grasa pericárdica en naranja · Pulmón en azul",
              font=small)
    panel.save(target, quality=95)

def rim_frames(a, b):
    rows = []
    for angle_index, stage in enumerate(a.d["viewStages"]):
        for i in beat_indices(a.d, stage):
            lab = a.labels[i, 222:305, 180:300]
            fat_ahead = maximum_filter1d(lab == MARGIN[0], size=5, axis=0)
            lung_behind = maximum_filter1d(lab == MARGIN[1], size=5, axis=0)
            contour = fat_ahead & lung_behind
            cols = np.nonzero(contour.any(axis=0))[0]
            if len(cols) < 20:
                continue
            ga, gb = a.gray[i, 222:305, 180:300], b.gray[i, 222:305, 180:300]
            rp = np.argmax(np.where(contour, ga.astype(np.int16), -1), axis=0)[cols]
            pa, pb = (float(np.median(maximum_filter1d(gray, size=5, axis=0)[rp, cols])) for gray in (ga, gb))
            rows.append(dict(caso=a.d["id"], anatomia=a.d["anatomy"], estacion=angle_index, grados=stage["degrees"],
                             cuadro=a.d["frames"][i]["id"], fase=a.d["frames"][i]["phase"],
                             columnas=len(cols), mediana_antes=pa, mediana_despues=pb, cambio=pb-pa))
    return rows

def rows_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def audit(baseline, revised, out, export):
    out.mkdir(parents=True, exist_ok=True)
    runs, records, rim, titles = [], [], [], {}
    stats = dict(cines=0, cuadros_por_version=0, cuadros_en_latidos_estables=0,
                 etiquetas_cardiacas_cambiadas=0, etiquetas_totales_cambiadas=0, mediciones_pareadas=0,
                 mediciones_cambiadas=0, comparaciones_completas=0, comparaciones_completas_cambiadas=0)
    for f in sorted(revised.glob("*/*/plax/captura.json")):
        key = f.parent.relative_to(revised)
        case, anatomy, _ = key.parts
        a, b = Track(baseline / key), Track(f.parent)
        for field in MATCHED:
            assert a.d[field] == b.d[field], (key, field)
        assert "Metal" in a.d["device"]
        assert a.d["frames"][0]["beam"] == a.d["frames"][-1]["beam"]
        assert [p["degrees"] for p in b.d["viewStages"]] == [0, 4, -4, 0]
        changed = a.polar != b.polar
        stats["etiquetas_totales_cambiadas"] += int(np.count_nonzero(changed))
        stats["etiquetas_cardiacas_cambiadas"] += int(np.count_nonzero(changed & (np.isin(a.polar, CARDIAC) | np.isin(b.polar, CARDIAC))))
        stats["cuadros_por_version"] += len(a.gray)
        stats["cines"] += 1
        for index, (sa, sb) in enumerate(zip(a.d["viewStages"], b.d["viewStages"], strict=True)):
            assert all(sa[k] == sb[k] for k in ("first", "last", "degrees"))
            stats["cuadros_en_latidos_estables"] += len(beat_indices(a.d, sa))
            stats["comparaciones_completas"] += 1
            stats["comparaciones_completas_cambiadas"] += int(sa["result"] != sb["result"])
            ma, mb = (measurements(stage["result"]) for stage in (sa, sb))
            for name in sorted(ma.keys() | mb.keys()):
                before = ma.get(name, (None, None, "ausente"))
                after = mb.get(name, (None, None, "ausente"))
                stats["mediciones_pareadas"] += 1
                stats["mediciones_cambiadas"] += int(before != after)
                records.append(dict(caso=case, anatomia=anatomy, estacion=index, grados=sa["degrees"],
                                    medicion=name, antes=before[0], despues=after[0], cuadro_antes=before[1],
                                    cuadro_despues=after[1], estado_antes=before[2], estado_despues=after[2]))
        if case == CASE:
            rim.extend(rim_frames(a,b))
            if anatomy == "analytic":
                i, stats["cuadro_13_antes_despues"] = exact_rim(a, b)
                image(a, b, i, out / "mismo-cuadro.jpg")
        path = Path("cines") / case / anatomy / "plax.mp4"
        runs.append((baseline / key, f.parent, path))
        titles.setdefault(a.d["title"], {})[anatomy] = path
    assert stats["cines"] == 20
    assert stats["mediciones_cambiadas"] == 0
    rows_csv(out / "mediciones.csv", records)
    rows_csv(out / "borde-hipertension-pulmonar.csv", rim)
    (out / "verificacion.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)
    if not export:
        return
    for a, b, path in runs:
        render(Track(a), Track(b), out / path, crop=(55, 60, 485, 376))
    rows = []
    for title, links in titles.items():
        cells = "".join(f'<td><a href="{link}">Ver cine</a></td>' for link in (links[a] for a in ANATOMIES))
        rows.append(f'<tr><th scope="row">{html.escape(title)}</th>{cells}</tr>')
    (out / "index.html").write_text("""<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Falso borde bajo el VI en PLAX</title>
<style>body{font:17px system-ui;margin:2rem auto;max-width:1024px;padding:0 16px;color:#193140}a{color:#075983}video{width:100%}table{border-collapse:collapse}td,th{padding:.5rem;text-align:left;border-bottom:1px solid #cbd5da}</style>
<h1>Falso borde bajo el VI en PLAX</h1>
<p>Antes y después con la misma sonda, fase y ajustes. El barrido recorre 0°, +4°, −4° y el regreso a 0°.</p>
<video controls playsinline loop preload="metadata" src="cines/pulmonary-hypertension-rv/analytic/plax.mp4#t=.6"></video>
<p><a href="mismo-cuadro.jpg">El mismo cuadro con el mapa de tejidos</a> · <a href="mediciones.csv">Mediciones automáticas</a> · <a href="borde-hipertension-pulmonar.csv">Contraste del borde por fase e inclinación</a></p>
<table><thead><tr><th scope="col">Caso</th><th scope="col">Analítica</th><th scope="col">Rodero</th></tr></thead><tbody>"""
        + "".join(rows) + "</tbody></table></html>", encoding="utf-8")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("antes", "despues", "salida"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--solo-auditar", action="store_true")
    opts = ap.parse_args()
    audit(opts.antes, opts.despues, opts.salida, not opts.solo_auditar)
