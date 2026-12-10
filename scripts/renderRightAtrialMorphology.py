"""Compare RA morphology on captured WebGL2 cine, sections and the 3D navigator.
Usage: python scripts/renderRightAtrialMorphology.py BEFORE AFTER OUTPUT
"""

import csv
import gzip
import html
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from matplotlib import font_manager
from matplotlib.path import Path as Polygon
from atrialCapture import Track, cyan, gold, largest

before, after, output = map(Path, sys.argv[1:4])
output.mkdir(parents=True, exist_ok=True)
font = font_manager.findfont("DejaVu Sans")
models = ("analytic", "rodero")
views = ("ra-focused", "a4c", "subcostal-4c")
names = (
    "Apical enfocada en AD",
    "Apical de cuatro cámaras",
    "Subcostal de cuatro cámaras",
)
rows, articles = [], []
cases = sorted(p.name for p in after.iterdir() if (p / "3d").is_dir())
assert len(cases) == 10


def read(p):
    return json.loads(p.read_text())


def text(im, xy, value, size=15, fill="white"):
    ImageDraw.Draw(im).text(xy, value, font=ImageFont.truetype(font, size), fill=fill)


def save_video(path, images, fps=9):
    first = next(images)
    w, h = first.size
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        proc.stdin.write(first.tobytes())
        for img in images:
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(path)


def metric_row(id, model, track):
    data = track.d
    old = read(before / id / "3d" / (model + "-es.json"))
    new = read(after / id / "3d" / (model + "-es.json"))
    calc = data["automatic"]
    assert calc["ok"], (id, model, calc)
    frame = next(f for f in data["frames"] if f["id"] == calc["frame"])
    assert 0 <= frame["es"] - calc["phase"] <= 0.1
    metrics = track.clinical_metrics()
    i = next(i for i, f in enumerate(data["frames"]) if f["id"] == calc["frame"])
    poly = np.array([[v["x"], v["y"]] for v in calc["contour"]])
    base = poly[-1] - poly[0]
    n = np.array([-base[1], base[0]]) / np.linalg.norm(base)
    n *= np.sign(n[1])
    atrial_side = ((track.points - poly[0]) @ n >= 0) & (track.polar[i].ravel() == 11)
    inside = Polygon(poly).contains_points(track.points, radius=1e-7)
    coverage = track.area[atrial_side & inside].sum() / track.area[atrial_side].sum()
    assert not data["controles"]["profundidad"]["ok"], (id, model, "profundidad")
    return dict(
        caso=id,
        modelo=model,
        objetivo_mL=new["target"],
        volumen_antes_mL=round(old["ml"], 1),
        volumen_ahora_mL=round(new["ml"], 1),
        area_apical_cm2=round(calc["area"], 2),
        cobertura=metrics["cobertura"],
        cobertura_lado_auricular=round(coverage, 4),
        pureza=metrics["precision"],
        accesorios_cm2=metrics["accesorios_cm2"],
        profundidad=data["controles"]["profundidad"].get("reason", "visible"),
        sector=data["controles"]["sector"].get("reason", "visible"),
        zoom=data["controles"]["zoom"].get("reason", "visible"),
        fase=round(calc["phase"], 3),
        apertura_tricuspide=round(frame["es"], 3),
    )


def collection(id, tracks):
    for i in range(26):
        im = Image.new("RGB", (1140, 696), (15, 23, 35))
        for m, model in enumerate(models):
            for v, (view, name) in enumerate(zip(views, names)):
                t = tracks[model, view]
                img = t.image(i, clinical=(v == 0))
                if v != 0:  # anatomical landmark in both acquired views
                    bare = np.repeat(t.gray[i, :, :, None], 3, axis=2)
                    mask = largest(t.labels[i] == 11)
                    bare[
                        nd.binary_dilation(mask ^ nd.binary_erosion(mask), iterations=1)
                    ] = gold
                    img = Image.fromarray(bare)
                x, y = v * 380, m * 348
                text(
                    im,
                    (x + 8, y + 3),
                    ("Analítico" if m == 0 else "Rodero") + " · " + name,
                    15,
                )
                im.paste(img.resize((380, 315), Image.Resampling.LANCZOS), (x, y + 27))
                f = t.d["frames"][i]
                text(
                    im,
                    (x + 8, y + 316),
                    f"RR {f['phase']:.2f}   ·   inclinación {f['tilt']:+g}°",
                    13,
                )
        yield im


def compare(id):
    im = Image.new("RGB", (920, 432), (15, 23, 35))
    old = Track(before / id / "rodero" / "rv-focused", "ra")
    new = Track(after / id / "rodero" / "rv-focused", "ra")
    phase = new.d["frames"][0]["es"] - 0.018
    # Select the nearest common phase in the stationary part of the two cines.
    pairs = [
        (abs(x["phase"] - y["phase"]) * 2 + abs(y["phase"] - phase), i, j)
        for i, x in enumerate(old.d["frames"][:19])
        for j, y in enumerate(new.d["frames"][:19])
    ]
    _, ia, ib = min(pairs)
    for col, (t, i, title) in enumerate(((old, ia, "Antes"), (new, ib, "Después"))):
        g = np.repeat(t.gray[i, :, :, None], 3, axis=2)
        mask = largest(t.labels[i] == 11)
        g[nd.binary_dilation(mask ^ nd.binary_erosion(mask), iterations=1)] = gold
        text(
            im,
            (col * 460 + 10, 5),
            f"{title} · Rodero · fase {t.d['frames'][i]['phase']:.2f} RR",
            18,
        )
        im.paste(
            Image.fromarray(g).resize((460, 381), Image.Resampling.LANCZOS),
            (460 * col, 38),
        )
    im.save(output / (id + "-antes-despues.png"))


def navigator(id):
    im = Image.new("RGB", (840, 572), (15, 23, 35))
    for j, model in enumerate(models):
        for i, mark in enumerate(("ed", "es")):
            panel = Image.open(
                after / id / "navegador" / f"{model}-{mark}-corte.png"
            ).convert("RGB")
            k = j * 2 + i
            x = (k % 2) * 420
            y = (k // 2) * 286
            text(
                im,
                (x + 8, y + 3),
                ("Analítico" if j == 0 else "Rodero")
                + " · "
                + ("telediástole" if i == 0 else "telesístole"),
                15,
            )
            im.paste(
                panel.resize((298, 254), Image.Resampling.LANCZOS), (x + 61, y + 24)
            )
    im.save(output / (id + "-3d.png"))


for id in cases:
    tracks = {(m, v): Track(after / id / m / v, "ra") for m in models for v in views}
    title = tracks["analytic", views[0]].d["title"]
    local = []
    for m in models:
        assert not tracks[m, "subcostal-4c"].d["automatic"]["ok"]
        local.append(metric_row(id, m, tracks[m, views[0]]))
    rows.extend(local)
    clip = id + ".mp4"
    es = tracks["analytic", views[0]].mark("es")
    seq = collection(id, tracks)
    for _ in range(es):
        next(seq)
    next(seq).save(output / (id + ".jpg"), quality=90)
    save_video(output / clip, collection(id, tracks))
    compare(id)
    navigator(id)
    articles.append(
        f'<article><h2>{html.escape(title)}</h2><video controls playsinline loop preload="none" poster="{id}.jpg" src="{quote(clip)}"></video><p>Área apical en telesístole · Analítico {local[0]["area_apical_cm2"]:.1f} cm² · Rodero {local[1]["area_apical_cm2"]:.1f} cm².</p><a href="{id}-antes-despues.png">Mismo corte antes y después</a> · <a href="{id}-3d.png">Corte del navegador en dos fases</a></article>'
    )
    print(id, flush=True)

with (output / "mediciones.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
(output / "mediciones.json").write_text(json.dumps(rows, indent=2) + "\n")
(output / "index.html").write_text(
    """<!doctype html><html lang=es><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Aurícula derecha · EKO-OPENAI</title><style>body{max-width:72rem;margin:32px auto;padding:0 24px;background:#faf9f6;color:#152939;font:16px/1.5 system-ui}h1{font-size:2.3rem}a{color:#09587a}article{margin:3rem 0}video{width:100%;background:#142030}p{max-width:62rem}</style><h1>Aurícula derecha en diez escenarios</h1><p>Cine adquirido en WebGL2. Cada vídeo recorre un latido con la sonda quieta y después una inclinación de −4° a +4°. La fase junto a cada vista corresponde a su propia adquisición.</p><p>El turquesa muestra el trazado apical de anillo a anillo. El dorado identifica la sección principal del cuerpo auricular en las vistas de comparación y sirve de referencia anatómica si el anillo sale del plano. La consola mide en el último cuadro adecuado previo a la apertura tricuspídea.</p><p><a href="mediciones.csv">Descargar mediciones</a> · <a href="taponamiento-pared.mp4">Ver el movimiento de la pared en el taponamiento</a></p>"""
    + "".join(articles)
    + "</html>"
)


def inversion_video():
    id = "pericardial-effusion-tamponade"
    tracks = {}
    for model in models:
        for view in ("ra-focused", "subcostal-4c"):
            base = after / id / model / view
            t = Track(base, "ra")
            masks = np.frombuffer(
                gzip.decompress((base / "pared-neutra.gz").read_bytes()), "u1"
            ).reshape(19, t.l, t.n)
            s = t.s
            yy, xx = np.indices((s["height"], s["width"]))
            x = (xx - s["apexX"]) / s["pxPerCm"] * (-1 if s["invertLR"] else 1)
            y = (yy - s["apexY"]) / s["pxPerCm"]
            li = ((np.arctan2(x, y) / t.d["polar"]["sectorRad"] + 0.5) * t.l).astype(
                int
            )
            si = (np.hypot(x, y) * t.n / t.d["polar"]["depthCm"]).astype(int)
            valid = (li >= 0) & (li < t.l) & (si >= 0) & (si < t.n)
            neutral = np.where(
                valid, masks[:, li.clip(0, t.l - 1), si.clip(0, t.n - 1)], 0
            )
            tracks[model, view] = (t, neutral, read(base / "movimiento.json"))
    for i in range(19):
        im = Image.new("RGB", (1000, 776), (15, 23, 35))
        for j, model in enumerate(models):
            for k, view in enumerate(("ra-focused", "subcostal-4c")):
                t, neutral, rows = tracks[model, view]
                g = np.repeat(t.gray[i, :, :, None], 3, axis=2)
                ref = neutral[i].astype(bool)
                now = t.labels[i] == 11
                g[nd.binary_dilation(ref ^ nd.binary_erosion(ref))] = gold
                g[now ^ nd.binary_erosion(now)] = cyan
                x = k * 500
                y = j * 388
                text(
                    im,
                    (x + 12, y + 2),
                    ("Analítico" if j == 0 else "Rodero")
                    + " · "
                    + ("Apical" if k == 0 else "Subcostal"),
                    16,
                )
                im.paste(
                    Image.fromarray(g).resize((444, 368), Image.Resampling.LANCZOS),
                    (x + 28, y + 17),
                )
                text(
                    im,
                    (x + 12, y + 360),
                    f"RR {rows[i]['phase']:.2f}   Pared en turquesa    Control sin inversión en dorado",
                    13,
                )
        yield im


save_video(output / "taponamiento-pared.mp4", inversion_video(), fps=7)
