"""Export the matched, unmarked sectors and a fixed magnification of the RV lateral wall."""

import argparse
import html
import subprocess
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from atrialCapture import Track
from auditRvFreeWall import beat_indices

font_path = font_manager.findfont("DejaVu Sans")
font = ImageFont.truetype(font_path, 17)
small = ImageFont.truetype(font_path, 14)
background = "#15222c"


def crop_box(track, ed):
    y, x = np.nonzero(np.isin(track.labels[ed], (7, 8, 34)))
    p = track.s["pxPerCm"]
    # Include the lateral hinge, the free-wall apex and a fixed margin in both versions.
    x0, x1 = np.quantile(x, [0.004, 0.995])
    y0, y1 = np.quantile(y, [0.004, 0.995])
    return (
        int(max(0, x0 - 0.65 * p)),
        int(max(0, y0 - 0.45 * p)),
        int(min(track.s["width"], x1 + 0.6 * p)),
        int(min(track.s["height"], y1 + 0.65 * p)),
    )


def paired_panels(a, b, i, crop):
    s = a.s
    bottom = min(
        s["height"], int(np.ceil(s["apexY"] + (s["depthCm"] + 0.12) * s["pxPerCm"]))
    )
    size = (2 * s["width"], ((bottom + 278 + 1) // 2) * 2)
    board = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(board)
    for col, (track, title, color) in enumerate(
        [(a, "Antes", "#ffd078"), (b, "Después", "#7de5db")]
    ):
        image = Image.fromarray(track.gray[i])
        x = col * s["width"]
        draw.text((x + 10, 4), title, fill=color, font=font)
        board.paste(image.crop((0, 0, s["width"], bottom)), (x, 27))
        roi = image.crop(crop)
        ratio = min((s["width"] - 10) / roi.width, 196 / roi.height)
        roi = roi.resize(
            (round(roi.width * ratio), round(roi.height * ratio)),
            Image.Resampling.BILINEAR,
        )
        board.paste(roi, (x + (s["width"] - roi.width) // 2, bottom + 35))
    f = a.d["frames"][i]
    view = {
        "a4c": "Apical 4 cámaras",
        "a2c": "Apical 2 cámaras",
        "plax": "Paraesternal de eje largo",
        "psax-apex": "Paraesternal de eje corto apical",
        "suprasternal-arch": "Supraesternal del arco aórtico",
        "rv-focused": "Apical enfocada del VD",
    }[a.d["view"]]
    draw.text(
        (10, bottom + 232),
        f"{view}  ·  {a.d['anatomy']}  ·  {f['tilt']:+g}°  ·  Cuadro {f['id']}  ·  Ciclo {f['phase'] * 100:.0f} %",
        fill="white",
        font=small,
    )
    draw.text((10, bottom + 253), a.d["title"], fill="#c7d3db", font=small)
    return board


def apical_crop_box(track, ed):
    y, x = np.nonzero(np.isin(track.labels[ed], (2, 3, 4, 5, 6, 8)))
    if not len(x):
        return crop_box(track, ed)
    p = track.s["pxPerCm"]
    top = int(y.min())
    near = x[y <= top + 2.8 * p]
    return (
        int(max(0, near.min() - p)),
        int(max(0, top - 1.2 * p)),
        int(min(track.s["width"], near.max() + p)),
        int(min(track.s["height"], top + 3.3 * p)),
    )


def render(a, b, out, apex=False):
    d = a.d
    for key in ("frames", "settings", "ctrl", "device", "sector", "polar"):
        assert d[key] == b.d[key], key
    ids = beat_indices(d, d["viewStages"][0])
    ed = ids[0]
    es = min(
        ids,
        key=lambda i: abs(
            d["frames"][i]["phase"] - d["frames"][i]["phaseMarks"]["endSystole"]
        ),
    )
    crop = apical_crop_box(a, ed) if apex else crop_box(a, ed)
    if apex and d["id"] == "pulmonary-hypertension-rv" and d["anatomy"] == "rodero":
        frames = beat_indices(d, d["viewStages"][-1])
        best = min(frames, key=lambda i: abs(d["frames"][i]["phase"] - d["frames"][i]["phaseMarks"]["endSystole"]))
        if d["view"] == "a4c":
            best = next(i for i, f in enumerate(d["frames"]) if f["id"] == 122)
        paired_panels(a, b, best, crop).save(out / (d["view"] + "-hipertension-ts.jpg"), quality=95)
    first = paired_panels(a, b, 0, crop)
    target = out / "cines" / d["id"] / d["anatomy"] / (d["view"] + ".mp4")
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{first.width}x{first.height}",
        "-framerate",
        "15",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(len(d["frames"])):
            panel = first if i == 0 else paired_panels(a, b, i, crop)
            proc.stdin.write(panel.tobytes())
            if (
                d["id"] == "normal-excellent-window"
                and d["anatomy"] == "rodero"
                and d["view"] == "a4c"
                and i in [ed, es]
            ):
                panel.save(
                    out / ("sano-" + ("diastole" if i == ed else "sistole") + ".jpg"),
                    quality=94,
                )
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(str(target))
    return target.relative_to(out).as_posix()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["before", "after", "out"]:
        parser.add_argument(k, type=Path)
    parser.add_argument("--apex", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gallery = {}
    for f in sorted(args.after.glob("*/*/*/captura.json")):
        a, b = Track(args.before / f.parent.relative_to(args.after)), Track(f.parent)
        href = render(a, b, args.out, args.apex)
        gallery.setdefault(a.d["title"], {})[a.d["anatomy"], a.d["view"]] = href
    case_rows = []
    for title, links in gallery.items():
        cells = "".join(
            '<td><a href="' + links[anatomy, view] + '">Ver cine</a></td>'
            if (anatomy, view) in links
            else "<td>—</td>"
            for anatomy in ("rodero", "analytic")
            for view in ("a4c", "rv-focused")
        )
        case_rows.append(
            '<tr><th scope="row">' + html.escape(title) + "</th>" + cells + "</tr>"
        )
    if args.apex:
        title = "Unión apical del VD y el VI"
        description = "El recorte conserva la escala. El barrido recorre 0°, +4°, −4° y el regreso a 0°."
        lead = (
            '<h2>Hipertensión pulmonar con Rodero</h2>'
            '<video controls loop playsinline preload="metadata" style="width:100%"'
            ' poster="a4c-hipertension-ts.jpg" src="cines/pulmonary-hypertension-rv/rodero/a4c.mp4"></video>'
            '<p><a href="mismo-cuadro.jpg">El cuadro marcado y su mapa de tejidos</a> · '
            '<a href="rv-focused-hipertension-ts.jpg">VD enfocado al volver</a> · '
            '<a href="fac.csv">FAC y áreas</a></p>'
        )
    else:
        title = "Contracción de la pared libre del VD"
        description = "La ampliación inferior permite seguir la pared hasta el anillo tricuspídeo."
        lead = (
            '<p><a href="cines/normal-excellent-window/rodero/a4c.mp4">Abrir el cine sano que motivó la revisión</a> · '
            '<a href="sano-sistole.jpg">Ver la misma sístole</a> · '
            '<a href="movimiento.csv">Mediciones de las cuatro posiciones</a></p>'
        )
    report = (
        f"""<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title}</title><style>body{{font:17px system-ui;margin:3rem auto;max-width:1000px;padding:0 16px;color:#192c38}}a{{color:#075983}}table{{border-collapse:collapse}}td,th{{text-align:left;border-bottom:1px solid #cbd5da;padding:.5rem}}thead th{{vertical-align:bottom}}</style>
<h1>{title}</h1><p>Los dos lados reproducen el mismo latido y la misma inclinación. {description}</p>
{lead}
<table><thead><tr><th rowspan="2">Caso</th><th colspan="2">Rodero</th><th colspan="2">Analítica</th></tr><tr><th>A4C</th><th>VD enfocado</th><th>A4C</th><th>VD enfocado</th></tr></thead><tbody>"""
        + "".join(case_rows)
        + "</tbody></table></html>"
    )
    (args.out / "index.html").write_text(report)
