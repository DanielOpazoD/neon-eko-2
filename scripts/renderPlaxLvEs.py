"""Matched PLAX movies. Plot calipers only on the frame on which each line was measured."""
import argparse
import csv
import gzip
import html
import json
import subprocess
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser()
parser.add_argument("acquisition", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
out = args.out
font_file = font_manager.findfont("DejaVu Sans")
font = ImageFont.truetype(font_file, 18)
small = ImageFont.truetype(font_file, 15)
old_color, new_color = "#ffd277", "#63e1e8"
cards, walls = [], []


def line(draw, cal, color, origin=(0, 0), magnification=1):
    xy = [((cal[k]["x"] - origin[0]) * magnification, (cal[k]["y"] - origin[1]) * magnification) for k in ("a", "b")]
    draw.line(xy, fill=color, width=2)
    for x, y in xy:
        draw.line((x - 4, y, x + 4, y), fill=color, width=2)
        draw.line((x, y - 4, x, y + 4), fill=color, width=2)


def number(cal):
    return f"{cal['cm']:.3f} cm".replace(".", ",")


def material(row, s, p, cal):
    """Independent dense samples along the chosen line, continuing 3 mm past each endpoint."""
    a, b = (np.array([cal[k]["x"], cal[k]["y"]]) for k in ("a", "b"))
    unit = (b - a) / np.linalg.norm(b - a)
    offsets = np.arange(-0.30, cal["cm"] + 0.301, 0.01)
    xy = (a + offsets[:, None] * unit * s["pxPerCm"] - [s["apexX"], s["apexY"]]) / s["pxPerCm"]
    x, y = xy.T
    if s["invertLR"]:
        x = -x
    l, n = p["lines"], p["samples"]
    li = np.floor((np.arctan2(x, y) / p["sectorRad"] + 0.5) * l).astype(int)
    si = np.floor(np.hypot(x, y) / p["depthCm"] * n).astype(int)
    valid = (li >= 0) & (li < l) & (si >= 0) & (si < n)
    ids = np.where(valid, row[li.clip(0, l - 1), si.clip(0, n - 1)], 0)
    tip = (offsets >= cal["cm"]) & (offsets <= cal["cm"] + 0.23)
    front = (offsets < 0) & (offsets >= -0.23)
    return (np.isin(ids[front], (2, 4)).mean(), np.isin(ids[tip], (3, 5)).mean(),
            np.isin(ids[tip], (13, 14, 33, 52)).mean())


def illustration(frame, stage, dest):
    # Preserve the same detector scale in a full sector and a magnified cut around the two endpoints.
    image = Image.fromarray(frame).convert("RGB")
    axes = [stage["old"], stage["onOldFrame"]]
    points = [cal[k] for cal in axes for k in ("a", "b")]
    cx = round(sum(p["x"] for p in points) / 4)
    cy = round(sum(p["y"] for p in points) / 4)
    roi = (cx - 80, cy - 61, cx + 80, cy + 61)
    canvas = Image.new("RGB", (1024, 710), "#15202a")
    pen = ImageDraw.Draw(canvas)
    for j, (c, color, label) in enumerate(zip(axes, (old_color, new_color), ("Antes", "Después"))):
        x = j * 512
        pen.text((x + 12, 8), label + "   ·   " + number(c), font=font, fill=color)
        full = image.crop((0, 0, 512, 396))
        line(ImageDraw.Draw(full), c, color)
        canvas.paste(full, (x, 37))
        crop = image.crop(roi).resize((320, 244), Image.Resampling.BILINEAR)
        line(ImageDraw.Draw(crop), c, color, roi[:2], 2)
        canvas.paste(crop, (x + 96, 442))
    pen.text((12, 688), "Insuficiencia aórtica severa · Rodero · −4° · cuadro 106 · ampliación ×2", font=small, fill="white")
    canvas.save(dest)


for track in json.loads((out / "rectas.json").read_text()):
    case, anatomy = track["id"], track["anatomy"]
    folder = args.acquisition / case / anatomy / "plax"
    j = json.loads((folder / "captura.json").read_text())
    sec, polar = j["sector"], j["polar"]
    w, h = sec["width"], sec["height"]
    l, n = polar["lines"], polar["samples"]
    raw = np.frombuffer(gzip.decompress((folder / "sectores.gz").read_bytes()), np.uint8).reshape(-1, w * h + l * n)
    gray = raw[:, :w*h].reshape(-1, h, w)
    labels = raw[:, w*h:].reshape(-1, l, n)
    position = {f["id"]: f["i"] for f in j["frames"]}
    marks = {}
    for stage in track["stages"]:
        a, b = stage["old"], stage["onOldFrame"]
        note = "Cuadro original tras apertura mitral" if stage["afterOpening"] else "Telesístole"
        marks[a["frame"]] = (a, b, note)
        current = stage["current"]
        if current["frame"] != a["frame"]:
            marks[current["frame"]] = (None, current, "Telesístole seleccionada antes de la apertura mitral")
        for kind in ("old", "onOldFrame", "current"):
            cal = stage[kind]
            fractions = material(labels[position[cal["frame"]]], sec, polar, cal)
            walls.append([case, anatomy, stage["first"], stage["tilt"], kind, cal["frame"], *[round(v, 4) for v in fractions]])
        if case == "aortic-regurgitation-severe" and anatomy == "rodero" and stage["tilt"] == -4:
            illustration(gray[position[a["frame"]]], stage, out / "cuadro-106.png")

    href = Path("cines", case, anatomy + ".mp4")
    target = out / href
    target.parent.mkdir(parents=True, exist_ok=True)
    height = min(h, 2 * int(np.ceil((sec["apexY"] + sec["depthCm"] * sec["pxPerCm"] + 2) / 2)))
    size = (2 * w, height + 82)
    with subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{size[0]}x{size[1]}", "-framerate", "15", "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", target], stdin=subprocess.PIPE) as proc:
        for f in j["frames"]:
            image = Image.fromarray(gray[f["i"]]).crop((0, 0, w, height)).convert("RGB")
            board = Image.new("RGB", size, "#15202a")
            d = ImageDraw.Draw(board)
            ca, cb, note = marks.get(f["id"], (None, None, ""))
            for k, (name, cal, color) in enumerate(zip(("Antes", "Después"), (ca, cb), (old_color, new_color))):
                col = image.copy()
                if cal:
                    line(ImageDraw.Draw(col), cal, color)
                    name += "   ·   " + number(cal)
                board.paste(col, (k*w, 35))
                d.text((k*w + 12, 6), name, font=font, fill=color if cal else "white")
            d.text((12, height+37), f"{f['tilt']:+g}°    ·    Cuadro {f['id']}    ·    Ciclo {100*f['phase']:.0f} %    {note}", font=small, fill="white")
            d.text((12, height+58), track["title"] + "   ·   " + anatomy, font=small, fill="#bdccd5")
            # A short inspection pause at the measured frame; moving anatomy never carries a frozen caliper.
            data = board.tobytes()
            for repeat in range(14 if note else 1):
                proc.stdin.write(data)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(str(target))
    cards.append((track["title"], anatomy, href.as_posix()))
with (out / "tejido-en-extremos.csv").open("w") as fh:
    writer = csv.writer(fh, lineterminator="\n")
    writer.writerow(["caso","anatomia","primerIndice","grados","lectura","cuadro","fraccionSepto","fraccionParedPosterior","fraccionMitralPosterior"])
    writer.writerows(walls)
rows = []
for title in dict.fromkeys(t[0] for t in cards):
    links = {a: h for t, a, h in cards if t == title}
    rows.append('<tr><th scope="row">'+html.escape(title)+'</th>'+
                ''.join(f'<td><a href="{links[a]}">{label}</a></td>' for a, label in (("analytic","Analítica"),("rodero","Rodero")))+'</tr>')
(out / "index.html").write_text("""<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Diámetro telesistólico del VI en PLAX</title><style>body{font:17px system-ui;max-width:960px;margin:4% auto;padding:0 1rem;color:#1b2933}
th,td{text-align:left;padding:.6rem;border-bottom:1px solid #d5dcdf}a{color:#075886}</style>
<h1>Diámetro telesistólico del VI en PLAX</h1><p>Los dos lados muestran los mismos cuadros. El cine se detiene brevemente en cada medición durante el barrido de 0°, +4°, −4° y regreso al centro.</p>
<p><a href="cuadro-106.png">Ver el cuadro 106 ampliado</a> · <a href="comparacion.csv">Medidas y extremos en las 80 posiciones</a> · <a href="regreso.csv">Comparar el regreso al centro</a></p>
<table><thead><tr><th>Caso</th><th colspan="2">Cines antes y después</th></tr></thead><tbody>"""+''.join(rows)+'</tbody></table></html>')
