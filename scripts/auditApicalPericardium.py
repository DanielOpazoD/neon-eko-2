"""Compare the posterior pericardial contour on matched physical WebGL2 cines."""
import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from atrialCapture import Track
from auditRvFreeWall import beat_indices
from auditRvOutflow import measurements, render
from renderRvFreeWall import font, small

CASE = "pericardial-effusion-tamponade"
VIEWS = ("a4c", "a2c")
CROP = (123, 172, 379, 331)
ROI = (265, 270, 300, 292)
FLUID = 22


def diagnostic(a, b, out):
    rows = []
    box = (136, 170, 380, 328)
    width, height = 524, 339
    summary = Image.new("RGB", (2 * width, 2 * height + 65), "#15222c")
    draw = ImageDraw.Draw(summary)
    colors = {21: (233, 100, 175), FLUID: (84, 145, 224), 23: (237, 174, 105),
              54: (230, 194, 127), 55: (210, 168, 123), 56: (210, 168, 123)}
    x, y, xmax, ymax = ROI
    for position, stage in enumerate(a.d["viewStages"]):
        stable = beat_indices(a.d, stage)
        i = min(stable, key=lambda n: abs(a.d["frames"][n]["phase"] - .05))
        f = a.d["frames"][i]
        patches = [t.labels[i, y:ymax, x:xmax] == FLUID for t in (a, b)]
        gained = patches[1] & ~patches[0]
        gray = [round(float(np.percentile(t.gray[i, y:ymax, x:xmax][gained], 90)), 2)
                if gained.any() else None for t in (a, b)]
        rows.append(dict(anatomia=a.d["anatomy"], estacion=position, grados=f["tilt"],
                         cuadro=f["id"], fase=f["phase"], pixeles_recuperados=int(gained.sum()),
                         gris_p90=gray))
        if position != 1:
            continue
        assert gained.sum() > 700, rows[-1]
        assert gray[0] - gray[1] > 20, rows[-1]
        for col, (t, label) in enumerate(zip((a, b), ("Antes", "Después"), strict=True)):
            rgb = np.repeat(t.gray[i, :, :, None], 3, axis=2)
            bx = col * width
            draw.text((bx + 8, 5), f"{label} · {a.d['anatomy']} · +4° · cuadro {f['id']}", font=font)
            summary.paste(Image.fromarray(rgb).crop(box).resize((width, height), Image.Resampling.BICUBIC),
                          (bx, 28))
            for k, color in colors.items():
                mask = t.labels[i] == k
                rgb[mask] = .52 * np.array(color) + .48 * rgb[mask]
            summary.paste(Image.fromarray(rgb).crop(box).resize((width, height), Image.Resampling.NEAREST),
                          (bx, height + 34))
    draw.text((9, 2 * height + 42),
              "Líquido en azul · Pericardio en rosa · Tejidos mediastínicos y aorta en ocre", font=small)
    summary.save(out / f"mismo-cuadro-{a.d['anatomy']}.jpg", quality=95)
    return rows


def verify(paths, out):
    out.mkdir(parents=True, exist_ok=True)
    catalogue, cines, data, target = {}, [], [], []
    frames = steady = same = 0
    for view, (before, after) in zip(VIEWS, paths, strict=True):
        for f in sorted(after.glob(f"*/*/{view}/captura.json")):
            key = f.parent.relative_to(after)
            case, anatomy, _ = key.parts
            a, b = Track(before / key), Track(f.parent)
            for key_name in ("frames", "settings", "ctrl", "device", "sector", "polar", "quality", "backend"):
                assert a.d[key_name] == b.d[key_name], (key, key_name)
            assert "Metal" in a.d["device"]
            assert [r["degrees"] for r in b.d["viewStages"]] == [0, 4, -4, 0]
            assert a.d["frames"][0]["beam"] == b.d["frames"][-1]["beam"]
            if case != CASE:
                assert np.array_equal(a.gray, b.gray) and np.array_equal(a.polar, b.polar), key
                same += 1
            elif view == "a4c":
                target.extend(diagnostic(a, b, out))
            frames += len(a.gray)
            for stop, (old, new) in enumerate(zip(a.d["viewStages"], b.d["viewStages"], strict=True)):
                assert all(old[k] == new[k] for k in ("first", "last", "degrees"))
                steady += len(beat_indices(a.d, old))
                ma, mb = [measurements(r["result"]) for r in (old, new)]
                for name in sorted(ma.keys() | mb.keys()):
                    x, ix, sa = ma.get(name, (None, None, "ausente"))
                    y, iy, sb = mb.get(name, (None, None, "ausente"))
                    data.append(dict(caso=case, anatomia=anatomy, vista=view, estacion=stop, grados=old["degrees"],
                                     medicion=name, antes=x, despues=y, cuadro_antes=ix, cuadro_despues=iy,
                                     estado_antes=sa, estado_despues=sb,
                                     diferencia=y - x if x is not None and y is not None else None))
            link = Path("cines") / case / anatomy / f"{view}.mp4"
            catalogue.setdefault(a.d["title"], {})[anatomy, view] = link.as_posix()
            cines.append((before / key, f.parent, out / link))
    assert len(cines) == 40 and len(catalogue) == 10 and same == 36 and len(target) == 8
    with (out / "mediciones.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    count = dict(cines=len(cines), cuadros=frames, cuadros_en_latidos_estables=steady, cines_identicos=same,
                 pericardio_por_posicion=target)
    (out / "verificacion.json").write_text(json.dumps(count, indent=2) + "\n")
    print(json.dumps(count, indent=2), flush=True)
    for old, new, path in cines:
        a, b = Track(old), Track(new)
        render(a, b, path, CROP)
    rows = []
    for title, links in catalogue.items():
        cells = "".join(f'<td><a href="{links[anatomy, view]}">Ver cine</a></td>'
                        for anatomy in ("rodero", "analytic") for view in VIEWS)
        rows.append(f'<tr><th scope="row">{html.escape(title)}</th>{cells}</tr>')
    (out / "index.html").write_text("""<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Borde posterior del derrame pericárdico</title>
<style>body{font:17px system-ui;margin:2rem auto;max-width:1024px;padding:0 16px;color:#193140}a{color:#075983}video{width:100%}table{border-collapse:collapse}td,th{padding:.5rem;text-align:left;border-bottom:1px solid #cbd5da}</style>
<h1>Borde posterior del derrame pericárdico</h1>
<p>Antes y después con las guías apagadas, la misma fase y la misma sonda. El barrido recorre 0°, +4°, −4° y el regreso a 0°.</p>
<video controls playsinline loop preload="metadata" src="cines/pericardial-effusion-tamponade/rodero/a4c.mp4#t=2"></video>
<p><a href="mismo-cuadro-rodero.jpg">Mismo cuadro con Rodero</a> · <a href="mismo-cuadro-analytic.jpg">Mismo cuadro con anatomía analítica</a> · <a href="mediciones.csv">Mediciones</a></p>
<table><thead><tr><th scope="col" rowspan="2">Caso</th><th scope="colgroup" colspan="2">Rodero</th><th scope="colgroup" colspan="2">Analítica</th></tr>
<tr><th scope="col">A4C</th><th scope="col">A2C</th><th scope="col">A4C</th><th scope="col">A2C</th></tr></thead><tbody>"""
        + "".join(rows) + "</tbody></table></html>")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("a4c_antes", "a4c_despues", "a2c_antes", "a2c_despues", "salida"):
        p.add_argument(name, type=Path)
    d = p.parse_args()
    verify(((d.a4c_antes, d.a4c_despues), (d.a2c_antes, d.a2c_despues)), d.salida)
