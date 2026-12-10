"""Verify the apical costal correction and FAC in matched physical WebGL2 acquisitions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont

from atrialCapture import Track
from auditApicalJunction import external_width, LEFT_WALL
from auditRvFreeWall import beat_indices

LIVER_DIAPHRAGM = (29, 44)
VENTRICLES = (1, 7, 8, 20, 36, 41, *LEFT_WALL)
INDEX = ("pulmonary-hypertension-rv", "rodero", "a4c")
MARKED_FRAME = 122


def compare_spur(a, b, out):
    i = next(i for i, f in enumerate(a.d["frames"]) if f["id"] == MARKED_FRAME)
    f = a.d["frames"][i]
    stage = a.d["viewStages"][-1]
    assert stage["first"] <= i <= stage["last"] and f["tilt"] == 0
    # Fixed coordinates of the annotated A4C crop. The sampling band contains the
    # extracardiac step, above the continuous RV–LV myocardial roof.
    y, x = slice(62, 78), slice(205, 235)
    pixels = [int(np.isin(t.labels[i, y, x], LIVER_DIAPHRAGM).sum()) for t in (a, b)]
    assert pixels[0] > 200 and pixels[1] < pixels[0] * 0.1, pixels
    p90 = [float(np.percentile(t.gray[i, 62:76, 212:229], 90)) for t in (a, b)]
    assert p90[1] < p90[0] - 20, p90

    box, scale = (175, 48, 295, 117), 5
    width, height = (box[2] - box[0]) * scale, (box[3] - box[1]) * scale
    board = Image.new("RGB", (2 * width, 2 * height + 82), "#15222c")
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype(findfont("DejaVu Sans"), 17)
    colors = {29: (237, 179, 111), 44: (245, 111, 68), 8: (65, 206, 147), 21: (207, 115, 209)}
    colors.update({code: (243, 215, 106) for code in LEFT_WALL})
    for col, (t, title) in enumerate(zip((a, b), ("Antes", "Después"), strict=True)):
        rgb = np.repeat(t.gray[i, :, :, None], 3, axis=2)
        raw = Image.fromarray(rgb).crop(box).resize((width, height), Image.Resampling.BICUBIC)
        for code, color in colors.items():
            mask = t.labels[i] == code
            rgb[mask] = 0.6 * np.array(color) + 0.4 * rgb[mask]
        labeled = Image.fromarray(rgb).crop(box).resize((width, height), Image.Resampling.NEAREST)
        draw.text((col * width + 12, 7), f"{title} · A4C · regreso a 0° · cuadro {f['id']}", font=font)
        board.paste(raw, (col * width, 32))
        board.paste(labeled, (col * width, height + 44))
    draw.text((12, 2 * height + 54),
              "Diafragma e hígado en naranja   ·   Paredes del VD y VI en verde y amarillo   ·   Pericardio en violeta",
              font=font)
    board.save(out / "mismo-cuadro.jpg", quality=96)
    return dict(caso=INDEX[0], anatomia=INDEX[1], vista=INDEX[2], cuadro=f["id"], fase=f["phase"],
                pixeles_diafragma_higado=pixels, percentil_90_gris=p90)


def measure(result):
    if not result["ok"]:
        return {"estado": result["reason"], "FAC": "", "TD_cm2": "", "TS_cm2": "", "cuadro_TD": "", "cuadro_TS": ""}
    ed, es = (result[k] for k in ("edAreaCm2", "esAreaCm2"))
    fac = 100 * (ed - es) / ed
    assert abs(fac - result["facPct"]) < 1e-9
    return {"estado": "válida", "FAC": fac, "TD_cm2": ed, "TS_cm2": es,
            "cuadro_TD": result["ed"]["frameId"], "cuadro_TS": result["es"]["frameId"]}


def verify(before, after, out):
    out.mkdir(parents=True, exist_ok=True)
    positions, cases = [], set()
    clips = frames = stable = identical = 0
    for path in sorted(after.glob("*/*/*/captura.json")):
        key = path.parent.relative_to(after)
        case, anatomy, view = key.parts
        a, b = Track(before / key), Track(path.parent)
        for field in ("frames", "settings", "ctrl", "device", "sector", "polar", "quality", "backend"):
            assert a.d[field] == b.d[field], (key, field)
        assert "Metal" in a.d["device"], a.d["device"]
        changed = a.polar != b.polar
        assert not np.any(changed & (np.isin(a.polar, VENTRICLES) | np.isin(b.polar, VENTRICLES))), key
        identical += int(np.array_equal(a.gray, b.gray))
        if key.parts == INDEX:
            target = compare_spur(a, b, out)
        cases.add(case)
        clips += 1
        frames += len(a.gray)
        assert [stage["degrees"] for stage in b.d["viewStages"]] == [0, 4, -4, 0], key
        assert a.d["frames"][0]["beam"] == a.d["frames"][-1]["beam"], key
        for station, (s, t) in enumerate(zip(a.d["viewStages"], b.d["viewStages"], strict=True)):
            for field in ("first", "last", "degrees"):
                assert s[field] == t[field], (key, field)
            ids = beat_indices(a.d, s)
            stable += len(ids)
            before_fac, after_fac = (measure(stage["result"]["vd"]) for stage in (s, t))
            assert before_fac == after_fac, (key, station, before_fac, after_fac)
            if before_fac["estado"] == "válida":
                captured = a.d["frames"][s["first"]:s["last"] + 1]
                for phase in ("cuadro_TD", "cuadro_TS"):
                    assert any(f["id"] == before_fac[phase] for f in captured), (key, phase)
            gaps = [
                [v for i in ids if (v := external_width(track.labels[i], a.s["pxPerCm"])) is not None]
                for track in (a, b)
            ]
            areas = {f"{k}_{tag}": v for tag, row in [("antes", before_fac), ("despues", after_fac)] for k, v in row.items()}
            positions.append(dict(caso=case, anatomia=anatomy, vista=view, etapa=station, grados=s["degrees"],
                                  **areas, hendidura_antes_cm=max(gaps[0], default=""),
                                  hendidura_despues_cm=max(gaps[1], default="")))
    assert len(cases) == 10 and clips == 40 and len(positions) == 160
    valid = sum(r["estado_antes"] == "válida" for r in positions)
    summary = dict(casos=len(cases), cines=clips, cuadros=frames, cuadros_en_latidos_estables=stable,
                   cines_sin_cambios_de_gris=identical, posiciones=len(positions), FAC_identicas=valid,
                   FAC_bloqueadas_en_ambas=len(positions) - valid, caso_indice=target)
    with (out / "fac.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(positions[0]))
        writer.writeheader()
        writer.writerows(positions)
    (out / "verificacion.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("antes", "despues", "salida"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    verify(args.antes, args.despues, args.salida)
