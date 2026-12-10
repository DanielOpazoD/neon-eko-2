"""Audit the straight gastric gas interface on paired apical WebGL2 cines."""

import argparse
import csv
import html
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter1d

from atrialCapture import Track
from auditRvFreeWall import beat_indices
from auditRvOutflow import render
from renderRvFreeWall import font, small

VIEWS = ("a2c", "a4c")
ANATOMIES = ("rodero", "analytic")
ANGLES = [0, 4, -4, 0]
LUNG, LIVER, STOMACH = 28, 29, 46
LV_WALL = (2, 3, 4, 5, 6)
CARDIAC = (*range(1, 21), 31, 33, 34, 35, 36, 37, 41, 52, 53)
REGION = 115, 90, 229, 209
CROP = 105, 57, 285, 216
INDEX_CASES = ("pulmonary-hypertension-rv", "hocm-sam")
MATCHED = ("frames", "settings", "ctrl", "device", "sector", "polar", "quality", "backend", "display")
CLINICAL = {
    "edvMl", "esvMl", "efPct", "facPct", "edAreaCm2", "esAreaCm2",
    "areaCm2", "volumeMl", "longAxisCm",
}


def region(a):
    x, y, right, bottom = REGION
    return a[y:bottom, x:right]


def stomach_edge(labels):
    # The old plane becomes visible where simulated gas borders both liver and lung.
    # Match each retained column at the scale of the polar-to-image sampling.
    beside_liver = maximum_filter1d(labels == LIVER, 5, axis=0)
    beside_lung = maximum_filter1d(labels == LUNG, 7, axis=0)
    return beside_liver & beside_lung & (labels == STOMACH)


def back_project(track, frame, x, y):
    beam = frame["beam"]
    sector = track.s
    u = (x - sector["apexX"]) / sector["pxPerCm"] * (-1 if sector["invertLR"] else 1)
    v = (y - sector["apexY"]) / sector["pxPerCm"]
    return (np.asarray(beam["origin"]) + u[:, None] * np.asarray(beam["lateral"])
            + v[:, None] * np.asarray(beam["forward"]))


def frame_row(before, after, index, leg, stable):
    a, b = before.gray[index], after.gray[index]
    old_labels, new_labels = before.labels[index], after.labels[index]
    old_support, new_support = (stomach_edge(region(labels)) for labels in (old_labels, new_labels))
    columns = np.flatnonzero(old_support.any(axis=0))
    new_columns = np.count_nonzero(new_support.any(axis=0))
    f = before.d["frames"][index]
    stable_wall = np.isin(old_labels, LV_WALL) & (old_labels == new_labels)
    row = dict(caso=before.d["id"], anatomia=before.d["anatomy"], vista=before.d["view"],
               cuadro=f["id"], fase=f["phase"], grados=f["tilt"], estacion=leg, latido_estable=stable,
               columnas_antes=len(columns), columnas_despues=int(new_columns),
               ancho_proyectado_antes_cm=round(len(columns) / before.s["pxPerCm"], 3),
               ancho_proyectado_despues_cm=round(int(new_columns) / before.s["pxPerCm"], 3),
               gris_miocardio_antes=float(np.median(a[stable_wall])) if stable_wall.any() else None,
               gris_miocardio_despues=float(np.median(b[stable_wall])) if stable_wall.any() else None,
               gris_linea_antes=None, gris_linea_despues=None, contraste_local_antes=None, contraste_local_despues=None,
               linea_sobre_miocardio_antes=None, linea_sobre_miocardio_despues=None,
               pixeles_gas_en_borde_original_antes=int(np.count_nonzero(old_support)),
               pixeles_gas_en_borde_original_despues=int(np.count_nonzero(old_support & (region(new_labels) == STOMACH))),
               z_centro_cm=None, z_rango_cm=None)
    if not len(columns):
        return row
    # Fix the sampling positions from the original structure map. Use one sample
    # per column, with a two-pixel allowance for the rasterized acoustic response.
    locations = np.argmax(np.where(old_support, region(a).astype(np.int16), -1), axis=0)[columns]
    x, y = columns + REGION[0], locations + REGION[1]
    coordinates = back_project(before, f, x, y)
    row.update(z_centro_cm=round(float(np.median(coordinates[:, 2])), 3),
               z_rango_cm=round(float(np.ptp(coordinates[:, 2])), 3))
    flank_offsets = np.array([-9, -8, -7, -6, 6, 7, 8, 9])
    for side, image in (("antes", a), ("despues", b)):
        peak = float(np.median(maximum_filter1d(region(image), 7, axis=0)[locations, columns]))
        flank = float(np.median(image[y[None, :] + flank_offsets[:, None], x[None, :]]))
        row[f"gris_linea_{side}"] = peak
        row[f"contraste_local_{side}"] = round(peak - flank, 2)
        wall = row[f"gris_miocardio_{side}"]
        if wall:
            row[f"linea_sobre_miocardio_{side}"] = round(peak / wall, 3)
    return row


def measurement_frames(value):
    if "ed" in value and "es" in value:
        return f'{value["ed"]["frameId"]}/{value["es"]["frameId"]}'
    return value.get("frameId")


def audit_measurements(before, after, track, leg, degrees):
    result = []
    for name in sorted(before.keys() | after.keys()):
        a, b = before.get(name, {}), after.get(name, {})
        status_a = "válida" if a.get("ok") else a.get("reason", "ausente")
        status_b = "válida" if b.get("ok") else b.get("reason", "ausente")
        fields = sorted(CLINICAL.intersection(a.keys() | b.keys()))
        for field in fields or ["estado"]:
            x, y = a.get(field), b.get(field)
            result.append(dict(caso=track.d["id"], anatomia=track.d["anatomy"], vista=track.d["view"],
                               posicion=leg, grados=degrees, organo=name, medicion=field,
                               antes=x, despues=y, estado_antes=status_a, estado_despues=status_b,
                               cuadros_antes=measurement_frames(a), cuadros_despues=measurement_frames(b),
                               diferencia=y - x if x is not None and y is not None else None,
                               adquisicion_y_trazado_identicos=a == b))
    return result


def diagnostic(before, after, index, target):
    f = before.d["frames"][index]
    width, height = 450, 398
    panel = Image.new("RGB", (2 * width, 2 * height + 73), "#15222c")
    draw = ImageDraw.Draw(panel)
    palette = {LIVER: (89, 198, 102), LUNG: (112, 132, 245), STOMACH: (255, 183, 69),
               21: (236, 105, 162), 44: (226, 225, 124)}
    for c, (track, title) in enumerate(((before, "Antes"), (after, "Después"))):
        rgb = np.repeat(track.gray[index, :, :, None], 3, axis=2)
        draw.text((c * width + 10, 5),
                  f"{title} · {track.d['anatomy']} · {f['tilt']:+g}° · cuadro {f['id']}",
                  font=font, fill="white")
        panel.paste(Image.fromarray(rgb).crop(CROP).resize((width, height), Image.Resampling.BICUBIC),
                    (c * width, 30))
        for label, color in palette.items():
            mask = track.labels[index] == label
            rgb[mask] = 0.57 * np.asarray(color) + 0.43 * rgb[mask]
        panel.paste(Image.fromarray(rgb).crop(CROP).resize((width, height), Image.Resampling.NEAREST),
                    (c * width, 38 + height))
    draw.text((10, 2 * height + 49),
              "Hígado en verde · Pulmón o sombra en azul · Gas gástrico en naranja · Pericardio en rosa · Diafragma en amarillo",
              font=small, fill="white")
    panel.save(target, quality=94)


def write_rows(target, rows):
    if not rows:
        return
    with target.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_gallery(out, catalogue, example):
    rows = []
    for title, links in catalogue.items():
        cells = "".join(
            f'<td><a href="{html.escape(links[anatomy, view], quote=True)}">Ver cine</a></td>'
            for anatomy in ANATOMIES for view in VIEWS
        )
        rows.append(f'<tr><th scope="row">{html.escape(title)}</th>{cells}</tr>')
    case, anatomy = INDEX_CASES[0], "rodero"
    start = max(0, (example[(case, anatomy)]["cuadro"] - 4) / 15)
    (out / "index.html").write_text("""<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>La línea gástrica en apical</title>
<style>body{font:17px system-ui;margin:2rem auto;max-width:1024px;padding:0 16px;color:#193140}a{color:#075983}video{width:100%}table{border-collapse:collapse}td,th{padding:.5rem;text-align:left;border-bottom:1px solid #cbd5da}</style>
<h1>La línea gástrica en apical</h1>
<p>Antes y después con la misma sonda, fase y ajustes. Las guías están apagadas. El barrido recorre 0°, +4°, −4° y el regreso a 0°.</p>
""" + f'<video controls playsinline loop preload="metadata" src="cines/{case}/{anatomy}/a2c.mp4#t={start:.3f}"></video>'
        + f'<p><a href="cuadro-{case}-{anatomy}.jpg">Hipertensión pulmonar con Rodero</a> · '
        + f'<a href="cuadro-{INDEX_CASES[1]}-rodero.jpg">Miocardiopatía hipertrófica con Rodero</a> · '
        + '<a href="cuadros.csv">Análisis por cuadro</a> · <a href="extremos-del-latido.csv">TD y TS</a> · <a href="mediciones.csv">Mediciones</a></p>'
        + """<table><thead><tr><th scope="col" rowspan="2">Caso</th><th scope="colgroup" colspan="2">Rodero</th><th scope="colgroup" colspan="2">Analítica</th></tr>
<tr><th scope="col">A2C</th><th scope="col">A4C</th><th scope="col">A2C</th><th scope="col">A4C</th></tr></thead><tbody>"""
        + "".join(rows) + "</tbody></table></html>", encoding="utf-8")


def audit(pairs, out, only_audit):
    out.mkdir(parents=True, exist_ok=True)
    gallery, cines, samples, clinical, examples = {}, [], [], [], {}
    stable_frames = labels_changed = cardiac_changed = 0
    stops = []
    pixel_identical = Counter()
    cardiac_transitions = Counter()
    for view, (baseline, corrected) in zip(VIEWS, pairs, strict=True):
        old_paths = {p.parent.relative_to(baseline) for p in baseline.glob(f"*/*/{view}/captura.json")}
        new_paths = {p.parent.relative_to(corrected) for p in corrected.glob(f"*/*/{view}/captura.json")}
        assert old_paths == new_paths and len(old_paths) == 20, (view, old_paths ^ new_paths)
        for path in sorted(old_paths):
            case, anatomy, _ = path.parts
            a, b = Track(baseline / path), Track(corrected / path)
            for field in MATCHED:
                assert a.d[field] == b.d[field], (path, field)
            assert "Metal" in a.d["device"], (path, a.d["device"])
            if anatomy == "rodero":
                assert "GPU" in a.d["backend"], (path, a.d["backend"])
            assert [s["degrees"] for s in a.d["viewStages"]] == ANGLES, path
            assert a.d["frames"][0]["beam"] == b.d["frames"][-1]["beam"], path
            pixel_identical[view] += int(np.array_equal(a.gray, b.gray))
            changed = a.polar != b.polar
            labels_changed += int(changed.sum())
            cardiac = changed & (np.isin(a.polar, CARDIAC) | np.isin(b.polar, CARDIAC))
            cardiac_changed += int(cardiac.sum())
            cardiac_transitions.update((int(old), int(new)) for old, new in zip(a.polar[cardiac], b.polar[cardiac]))
            legs = {}
            stable = set()
            for leg, (old, new) in enumerate(zip(a.d["viewStages"], b.d["viewStages"], strict=True)):
                assert all(old[k] == new[k] for k in ("first", "last", "degrees")), (path, leg)
                legs.update({i: leg for i in range(old["first"], old["last"] + 1)})
                stable.update(beat_indices(a.d, old))
                clinical.extend(audit_measurements(old["result"], new["result"], a, leg, old["degrees"]))
            stable_frames += len(stable)
            track_rows = [frame_row(a, b, i, legs.get(i), i in stable) for i in range(len(a.gray))]
            samples.extend(track_rows)
            if view == "a2c" and case in INDEX_CASES:
                for stage in a.d["viewStages"]:
                    indices = beat_indices(a.d, stage)
                    ed = min(indices, key=lambda i: a.d["frames"][i]["phase"])
                    es = min(indices, key=lambda i: abs(a.d["frames"][i]["phase"]
                                                       - a.d["frames"][i]["phaseMarks"]["endSystole"]))
                    stops.extend(dict(**track_rows[i], momento=moment) for i, moment in ((ed, "TD"), (es, "TS")))
                    if stage is a.d["viewStages"][0]:
                        examples[case, anatomy] = track_rows[ed]
                        diagnostic(a, b, ed, out / f"cuadro-{case}-{anatomy}.jpg")
            href = Path("cines") / case / anatomy / (view + ".mp4")
            gallery.setdefault(a.d["title"], {})[anatomy, view] = href.as_posix()
            cines.append((baseline / path, corrected / path, out / href))
    assert len(gallery) == 10 and len(cines) == 40 and len(examples) == 4
    write_rows(out / "cuadros.csv", samples)
    write_rows(out / "mediciones.csv", clinical)
    write_rows(out / "extremos-del-latido.csv", stops)
    tally = {}
    for view in VIEWS:
        population = [r for r in samples if r["vista"] == view]
        tally[view] = dict(cuadros=len(population), videos_identicos=pixel_identical[view],
                           cuadros_con_20_columnas_antes=sum(r["columnas_antes"] >= 20 for r in population),
                           cuadros_con_20_columnas_despues=sum(r["columnas_despues"] >= 20 for r in population))
    summary = dict(cines=len(cines), cuadros_por_version=len(samples), cuadros_estables=stable_frames,
                   muestras_polares_cambiadas=labels_changed, muestras_polares_cardiacas_cambiadas=cardiac_changed,
                   transiciones_cardiacas={f"{old}→{new}": count for (old, new), count in sorted(cardiac_transitions.items())},
                   mediciones_con_cambio_numerico=sum(r["diferencia"] not in (None, 0) for r in clinical),
                   mediciones_con_cambio_de_estado=sum(r["estado_antes"] != r["estado_despues"] for r in clinical),
                   mediciones_con_cambio_de_cuadro=sum(r["cuadros_antes"] != r["cuadros_despues"] for r in clinical),
                   mediciones_con_metadatos_distintos=sum(not r["adquisicion_y_trazado_identicos"] for r in clinical),
                   vistas=tally, ejemplos=list(examples.values()))
    serialized = json.dumps(summary, ensure_ascii=False, indent=2)
    (out / "verificacion.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)
    if not only_audit:
        for baseline, corrected, target in cines:
            render(Track(baseline), Track(corrected), target, crop=CROP if target.stem == "a2c" else None)
        write_gallery(out, gallery, examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("a2c_antes", "a2c_despues", "a4c_antes", "a4c_despues", "salida"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--solo-auditar", action="store_true", help="omitir la codificación de los MP4")
    args = parser.parse_args()
    audit(((args.a2c_antes, args.a2c_despues), (args.a4c_antes, args.a4c_despues)),
          args.salida, args.solo_auditar)
