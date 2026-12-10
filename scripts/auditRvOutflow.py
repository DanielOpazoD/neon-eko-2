"""Compare the RV outflow contour and automatic measurements on matched clean WebGL2 cines."""

import argparse
import csv
import html
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from atrialCapture import Track
from auditRvFreeWall import beat_indices
from renderRvFreeWall import apical_crop_box, paired_panels, font, small

INDEX = "aortic-regurgitation-severe"
FRAME = 31
VIEWS = ("a4c", "plax")
WALL = (8, 21)
ANGLES = [0, 4, -4, 0]


def spike(a, b, out):
    i = next(i for i, f in enumerate(a.d["frames"]) if f["id"] == FRAME)
    f = a.d["frames"][i]
    x, y = slice(271, 284), slice(58, 79)
    mask = np.isin(a.labels[i, y, x], WALL)
    count = [int(np.isin(t.labels[i, y, x], WALL).sum()) for t in (a, b)]
    gray = [float(np.percentile(t.gray[i, y, x][mask], 90)) for t in (a, b)]
    assert count[0] > 90 and count[1] < 0.2 * count[0], count
    assert gray[1] < gray[0] - 20, gray
    box = (200, 40, 340, 161)
    width, height = 560, 484
    board = Image.new("RGB", (2 * width, 2 * height + 70), "#15222c")
    draw = ImageDraw.Draw(board)
    colors = {7: (92, 166, 231), 8: (86, 234, 133), 21: (225, 112, 192), 40: (247, 189, 95)}
    for j, (t, title) in enumerate(zip((a, b), ("Antes", "Después"), strict=True)):
        rgb = np.repeat(t.gray[i, :, :, None], 3, axis=2)
        board.paste(Image.fromarray(rgb).crop(box).resize((width, height), Image.Resampling.BICUBIC),
                    (j * width, 30))
        for code, color in colors.items():
            use = t.labels[i] == code
            rgb[use] = .58 * np.array(color) + .42 * rgb[use]
        board.paste(Image.fromarray(rgb).crop(box).resize((width, height), Image.Resampling.NEAREST),
                    (j * width, 30 + height + 8))
        draw.text((12 + j * width, 5), f"{title} · PLAX · cuadro {FRAME} · 0° · 46 % del ciclo", font=font)
    draw.text((12, 2 * height + 48),
              "Pared del VD en verde · Pericardio en violeta · Sangre del VD en azul · Arteria pulmonar en ocre",
              font=small)
    board.save(out / "mismo-cuadro.jpg", quality=95)
    return dict(cuadro=FRAME, fase=f["phase"], grados=f["tilt"], pixeles_de_pared_y_pericardio=count, gris_p90=gray)


def measurements(result):
    rows = {}
    for organ, measure in result.items():
        if not measure["ok"]:
            rows[organ] = (None, None, measure.get("reason", "sin medición"))
            continue
        for line in measure.get("calipers", ()):
            rows[line["measurementId"]] = (line["valueCm"], line["frameId"], "válida")
        for field in ("facPct", "edAreaCm2", "esAreaCm2", "areaCm2"):
            if field not in measure:
                continue
            if "ed" in measure and "es" in measure:
                ed, es = (measure[name]["frameId"] for name in ("ed", "es"))
                frame = (ed, es) if field == "facPct" else ed if field == "edAreaCm2" else es
            else:
                frame = measure.get("frameId")
            rows[f"{organ}-{field}"] = (measure[field], frame, "válida")
    return rows


def render(a, b, target, crop=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    is_plax = a.d["view"] == "plax"
    first = a.d["viewStages"][0]
    i0 = first["first"] + 3
    if crop is None:
        # Include the proximal RV and its basal bend beside the aortic root in PLAX.
        crop = (148, 38, 380, 175) if is_plax else apical_crop_box(a, i0)
    first_frame = paired_panels(a, b, i0, crop)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{first_frame.width}x{first_frame.height}", "-framerate", "15", "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt",
           "yuv420p", "-movflags", "+faststart", str(target)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for i in range(i0, len(a.gray)):
            frame = first_frame if i == i0 else paired_panels(a, b, i, crop)
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"Falló la exportación de {target}")


def verify(args):
    out = args.salida
    out.mkdir(parents=True, exist_ok=True)
    records, catalogue, runs = [], {}, []
    frames = stable_frames = 0
    control_source = {"plax": (args.plax_antes, args.plax_despues), "a4c": (args.a4c_antes, args.a4c_despues)}
    for view, (before, after) in control_source.items():
        for p in sorted(after.glob(f"*/*/{view}/captura.json")):
            key = p.parent.relative_to(after)
            case, anatomy, _ = key.parts
            a, b = Track(before / key), Track(p.parent)
            for field in ("frames", "settings", "ctrl", "device", "sector", "polar", "quality", "backend"):
                assert a.d[field] == b.d[field], (key, field)
            assert "Metal" in a.d["device"]
            assert [stage["degrees"] for stage in b.d["viewStages"]] == ANGLES
            assert a.d["frames"][0]["beam"] == a.d["frames"][-1]["beam"]
            if anatomy == "analytic":
                assert np.array_equal(a.gray, b.gray) and np.array_equal(a.polar, b.polar), key
            if case == INDEX and anatomy == "rodero" and view == "plax":
                target = spike(a, b, out)
            frames += len(a.gray)
            for stop, (sa, sb) in enumerate(zip(a.d["viewStages"], b.d["viewStages"], strict=True)):
                assert all(sa[k] == sb[k] for k in ("first", "last", "degrees"))
                stable_frames += len(beat_indices(a.d, sa))
                ma, mb = [measurements(s["result"]) for s in (sa, sb)]
                for measure in sorted(ma.keys() | mb.keys()):
                    x, ix, sa_status = ma.get(measure, (None, None, "ausente"))
                    y, iy, sb_status = mb.get(measure, (None, None, "ausente"))
                    records.append(dict(caso=case, anatomia=anatomy, vista=view, posicion=stop,
                                        grados=sa["degrees"], medicion=measure, antes=x, despues=y,
                                        cuadro_antes=ix, cuadro_despues=iy, estado_antes=sa_status,
                                        estado_despues=sb_status,
                                        diferencia=y-x if x is not None and y is not None else None))
            href = Path("cines") / case / anatomy / (view + ".mp4")
            runs.append((before / key, p.parent, out / href))
            catalogue.setdefault(a.d["title"], {})[anatomy, view] = href.as_posix()
    assert len(catalogue) == 10 and len(runs) == 40
    with (out / "mediciones.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = dict(cines=len(runs), cuadros_por_version=frames, cuadros_en_latidos_estables=stable_frames,
                   controles_analiticos_identicos=20, caso_indice=target)
    (out / "verificacion.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if args.solo_auditar:
        return
    for before, after, path in runs:
        render(Track(before), Track(after), path)
    rows = []
    for title, links in catalogue.items():
        cells = "".join(f'<td><a href="{links[anatomy, view]}">Ver cine</a></td>'
                        for anatomy in ("rodero", "analytic") for view in VIEWS)
        rows.append(f'<tr><th scope="row">{html.escape(title)}</th>{cells}</tr>')
    (out / "index.html").write_text("""<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Borde del tracto de salida derecho</title>
<style>body{font:17px system-ui;margin:2rem auto;max-width:1024px;padding:0 16px;color:#193140}a{color:#075983}video{width:100%}table{border-collapse:collapse}td,th{padding:.5rem;text-align:left;border-bottom:1px solid #cbd5da}</style>
<h1>Borde del tracto de salida derecho</h1>
<p>Antes y después con la misma sonda, el mismo latido y las guías apagadas. El barrido recorre 0°, +4°, −4° y el regreso a 0°.</p>
<video controls playsinline loop preload="metadata" src="cines/aortic-regurgitation-severe/rodero/plax.mp4#t=1.8"></video>
<p><a href="mismo-cuadro.jpg">Insuficiencia aórtica severa con Rodero, cuadro 31</a> · <a href="mediciones.csv">Mediciones automáticas pareadas</a></p>
<table><thead><tr><th scope="col" rowspan="2">Caso</th><th scope="colgroup" colspan="2">Rodero</th><th scope="colgroup" colspan="2">Analítica</th></tr>
<tr><th scope="col">A4C</th><th scope="col">PLAX</th><th scope="col">A4C</th><th scope="col">PLAX</th></tr></thead><tbody>"""
        + "".join(rows) + "</tbody></table></html>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plax_antes", "plax_despues", "a4c_antes", "a4c_despues", "salida"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--solo-auditar", action="store_true")
    verify(parser.parse_args())
