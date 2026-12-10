"""Follow the mediastinal line and the aortic structures in matched clean WebGL2 cines."""
import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from atrialCapture import Track
from auditRvFreeWall import beat_indices
from auditRvOutflow import render
from renderRvFreeWall import font, small

VIEWS = ("suprasternal-arch", "psax-apex")
AORTA = (23, 47, 48, 49, 50, 51)
CASE = "normal-excellent-window"
CROP = (177, 151, 401, 342)
MATCH = ("frames", "ctrl", "settings", "sector", "polar", "quality", "backend", "device")


def diagnosis(a, b, folder):
    # Select the original reflector from its two measured tissue labels.
    i = next(i for i, frame in enumerate(a.d["frames"]) if frame["id"] == 15)
    old = a.labels[i]
    x0, y0, x1, y1 = (274, 274, 361, 315)
    strip = (old[y0 - 2:y1 - 2, x0:x1] == 55) & (old[y0 + 2:y1 + 2, x0:x1] == 28)
    x = np.flatnonzero(strip.any(axis=0))
    y = np.argmax(np.where(strip, a.gray[i, y0:y1, x0:x1].astype(np.int16), -1), axis=0)[x] + y0
    x += x0
    assert len(x) > 45
    width, height = 490, 400
    board = Image.new("RGB", (2 * width, 2 * height + 72), "#15222c")
    text = ImageDraw.Draw(board)
    palette = {23: (69, 212, 118), 47: (239, 156, 55), 48: (245, 187, 62), 28: (82, 117, 225),
               55: (82, 185, 224), 56: (237, 135, 218)}
    result = {"cuadro": 15, "columnas_reflector": len(x), "fase": a.d["frames"][i]["phase"],
              "ancho_reflector_proyectado_cm": round(len(x) / a.s["pxPerCm"], 3)}
    for j, (t, caption, key) in enumerate(((a, "Antes", "antes"), (b, "Después", "despues"))):
        gray = t.gray[i].astype(float)
        result["contraste_" + key] = float(np.median(gray[y, x] - 0.5 * (gray[y - 6, x] + gray[y + 6, x])))
        result["gris_" + key] = float(np.median(gray[y, x]))
        rgb = np.repeat(t.gray[i, :, :, None], 3, axis=2)
        board.paste(Image.fromarray(rgb).crop(CROP).resize((width, height), Image.Resampling.BICUBIC),
                    (j * width, 30))
        for code, color in palette.items():
            mask = t.labels[i] == code
            rgb[mask] = .46 * np.asarray(color) + .54 * rgb[mask]
        board.paste(Image.fromarray(rgb).crop(CROP).resize((width, height), Image.Resampling.NEAREST),
                    (j * width, height + 39))
        text.text((j * width + 10, 5), f"{caption} · sano Rodero · cuadro 15 · 0°", font=font)
    text.text((10, 2 * height + 51), "Arco en ocre · Aorta descendente en verde · Mediastino en celeste y rosa · Pulmón en azul",
              font=small)
    board.save(folder / "mismo-cuadro.jpg", quality=95)
    assert result["contraste_despues"] < result["contraste_antes"] - 20, result
    return result


def audit(before, after, out, videos):
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p.parent.relative_to(before) for p in before.glob("*/*/*/captura.json"))
    assert len(paths) == 40 and set(paths) == {
        p.parent.relative_to(after) for p in after.glob("*/*/*/captura.json")
    }
    rows, cines, table = [], [], {}
    stats = {view: {"cuadros": 0, "cines_identicos": 0, "muestras_aorticas_ganadas": 0,
                    "muestras_aorticas_perdidas": 0} for view in VIEWS}
    for path in paths:
        case, model, view = path.parts
        a, b = Track(before / path), Track(after / path)
        for key in MATCH:
            assert a.d[key] == b.d[key], (path, key)
        assert "Metal" in a.d["device"], path
        assert np.array_equal(a.polar, b.polar), (path, "mapa de tejidos")
        assert a.d["frames"][0]["beam"] == b.d["frames"][-1]["beam"], path
        assert [s["degrees"] for s in a.d["viewStages"]] == [0, 4, -4, 0]
        n = stats[view]
        n["cuadros"] += len(a.gray)
        n["cines_identicos"] += int(np.array_equal(a.gray, b.gray) and np.array_equal(a.polar, b.polar))
        ma, mb = (np.isin(t.polar, AORTA) for t in (a, b))
        n["muestras_aorticas_ganadas"] += int(np.count_nonzero(mb & ~ma))
        n["muestras_aorticas_perdidas"] += int(np.count_nonzero(ma & ~mb))
        for j, (entry, other) in enumerate(zip(a.d["viewStages"], b.d["viewStages"], strict=True)):
            assert all(entry[k] == other[k] for k in ("first", "last", "degrees")), (path, j)
            beat = beat_indices(a.d, entry)
            rows.append(dict(caso=case, anatomia=model, vista=view, posicion=j, grados=entry["degrees"],
                             cuadros=len(beat), muestras_antes=int(ma[beat].sum()), muestras_despues=int(mb[beat].sum()),
                             ganadas=int(np.count_nonzero(mb[beat] & ~ma[beat])),
                             perdidas=int(np.count_nonzero(ma[beat] & ~mb[beat]))))
        if case == CASE and model == "rodero" and view == VIEWS[0]:
            case_stats = diagnosis(a, b, out)
        link = Path("cines") / case / model / (view + ".mp4")
        table.setdefault(a.d["title"], {})[model, view] = link.as_posix()
        cines.append((path, out / link))

    with (out / "bordes-por-posicion.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    s = json.dumps(dict(cines=len(paths), vistas=stats, ejemplo=case_stats), indent=2, ensure_ascii=False)
    (out / "verificacion.json").write_text(s + "\n", encoding="utf-8")
    print(s, flush=True)
    if not videos:
        return
    for path, target in cines:
        render(Track(before / path), Track(after / path), target,
               CROP if path.parts[2] == VIEWS[0] else (150, 42, 370, 274))
    items = []
    for title, links in table.items():
        cells = "".join(f'<td><a href="{links[m, v]}">Ver cine</a></td>' for m in ("analytic", "rodero") for v in VIEWS)
        items.append(f'<tr><th scope="row">{html.escape(title)}</th>{cells}</tr>')
    (out / "index.html").write_text("""<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Arco aórtico supraesternal</title>
<style>body{font:17px system-ui;margin:2rem auto;max-width:960px;padding:0 16px;color:#193140}a{color:#075983}video{width:100%}td,th{padding:.5rem;text-align:left;border-bottom:1px solid #cbd5da}</style>
<h1>El falso borde junto al arco aórtico</h1>
<p>Misma fase, sonda y ajustes, con las guías apagadas. 0°, +4°, −4° y regreso al centro.</p>
<video controls playsinline loop preload="metadata" src="cines/normal-excellent-window/rodero/suprasternal-arch.mp4"></video>
<p><a href="mismo-cuadro.jpg">Mismo cuadro con mapa de tejidos</a> · <a href="bordes-por-posicion.csv">Comparación por posición</a></p>
<table><thead><tr><th rowspan="2">Caso</th><th colspan="2">Analítica</th><th colspan="2">Rodero</th></tr>
<tr><th>Arco</th><th>PSAX apical</th><th>Arco</th><th>PSAX apical</th></tr></thead><tbody>"""
        + "".join(items) + "</tbody></table></html>", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("antes", "despues", "salida"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--solo-auditar", action="store_true")
    args = parser.parse_args()
    audit(args.antes, args.despues, args.salida, not args.solo_auditar)
