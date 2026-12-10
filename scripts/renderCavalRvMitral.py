"""Export the acquired pixels as labelled stills and offline H.264 cines, with independent links for each case."""

import html
import json
import subprocess
import sys
import gzip
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

from analyzeCavalRvMitral import Cine, eccentricity

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
records = json.loads((OUT.parent / "resultados.json").read_text())
lookup = {(r["id"], r["anatomy"], r["group"], r["view"]): r for r in records}


def font(size):
    for path in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


SMALL = font(14)
TITLE = font(18)
LARGE = font(21)
BLUE = (75, 198, 233)
GOLD = (246, 184, 81)
NAMES = {
    "rv-focused": "Apical centrada en VD",
    "subcostal-4c": "Subcostal 4C",
    "psax-pm": "PSAX papilar",
    "plax": "PLAX",
    "a4c": "A4C",
    "a3c": "A3C",
}


def pt(k):
    return (k["x"], k["y"])


def diamond(draw, p, color, size=4):
    x, y = p
    draw.polygon(
        [(x - size, y), (x, y - size), (x + size, y), (x, y + size)],
        outline=color,
        width=1,
    )


def pane(img, label, note=""):
    item = Image.new("RGB", (400, 388), (11, 20, 32))
    item.paste(img, (0, 32))
    dr = ImageDraw.Draw(item)
    dr.text((9, 5), label, font=TITLE, fill="white")
    dr.text((9, 368), note, font=SMALL, fill=(184, 202, 218))
    return item


def sheet(panes, columns=2):
    out = Image.new(
        "RGB",
        (columns * 400, 388 * ((len(panes) + columns - 1) // columns)),
        (11, 20, 32),
    )
    for i, p in enumerate(panes):
        out.paste(p, ((i % columns) * 400, (i // columns) * 388))
    return out


def save_series(frames, base, fps, poster):
    poster.save(base.with_suffix(".jpg"), quality=90)
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{poster.width}x{poster.height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(base.with_suffix(".mp4")),
        ],
        stdin=subprocess.PIPE,
    )
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(str(base))


def nearest(c, ph, choices):
    return min(choices, key=lambda i: abs((c.frames[i]["phase"] - ph + 0.5) % 1 - 0.5))


def ivc_pane(c, i, selected=None):
    img = (
        Image.open(c.path / selected["selectedImage"]).convert("RGB")
        if selected
        else c.image(i)
    )
    f = {**selected, "caliper": selected} if selected else c.frames[i]
    dr = ImageDraw.Draw(img)
    r = f["caliper"]
    if r:
        a, b = pt(r["a"]), pt(r["b"])
        dr.line([a, b], fill=BLUE, width=2)
        for x, y in [a, b]:
            dr.line([(x - 4, y), (x + 4, y)], fill=BLUE, width=2)
    name = {
        "inspiration": "Olfateo",
        "expiration": "Fin de espiración",
        "free-breathing": "Respiración espontánea",
    }[f["resp"]]
    if f["tilt"]:
        name += f" · {f['tilt']}°"
    return pane(img, name, f"{r['cm']:.2f} cm".replace(".", ",") if r else "Sin diámetro aceptado")


def ventricle_panel(c, i, masks=None):
    img = c.image(i)
    label = c.cart(c.raw[i])
    cavity = label == 7
    boundary = cavity ^ nd.binary_erosion(cavity)
    pic = np.asarray(img).copy()
    pic[boundary] = BLUE
    img = Image.fromarray(pic)
    note = "Contorno del VD adquirido en azul"
    if masks is not None:
        neutral = c.cart(masks[i] & 2) > 0
        difference = neutral & ~(label == 7)
        edge = (neutral ^ nd.binary_erosion(neutral)) & nd.binary_dilation(
            difference, iterations=2
        )
        pix = np.asarray(img).copy()
        pix[edge] = GOLD
        img = Image.fromarray(pix)
        note = "Azul, VD visible · Ámbar, referencia sin colapso"
    return pane(img, NAMES[c.data["view"]], note)


def psax_panel(c, i):
    img = c.image(i)
    E = eccentricity(c, i)
    dr = ImageDraw.Draw(img)
    if E:
        for key, col in [("normal", BLUE), ("parallel", GOLD)]:
            dr.line([tuple(p) for p in E[key]], fill=col, width=2)
    return pane(
        img,
        f"PSAX papilar · {c.frames[i]['tilt']:+d}°",
        f"Índice de excentricidad {E['ei']:.2f}".replace(".", ",")
        if E
        else "Cavidad insuficientemente visible",
    )


def mr_panel(c, i, col):
    n = len(c.frames) // 2
    img = c.image(i + n if col else i)
    g = c.geometry[i]
    dr = ImageDraw.Draw(img)
    k = g["neck"]
    r = np.sqrt(max(0.0, g["areaCm2"]) / np.pi)
    ppc = c.ppc
    label = "Sin flujo de IM en este cuadro"
    if g["flowMlps"] > 1:
        if abs(k["offCm"]) <= r + 1 / ppc:
            # Indicate the projected landmark from outside the sample disk so the neck pixels remain readable.
            if col:
                x, y = pt(k)
                dr.line(
                    [(x + 5, y - 5), (x + 15, y - 15), (x + 23, y - 15)],
                    fill=GOLD,
                    width=1,
                )
                label = "Ámbar, proyección del cuello"
            else:
                for t in g["tips"]:
                    diamond(dr, pt(t), BLUE, 3)
                label = "Azul, proyección de los bordes libres"
        else:
            label = "Cuello fuera del plano"
    return pane(img, NAMES[c.data["view"]] + (" · Color" if col else " · 2D"), label)


cards = []
samples = {}
for case in sorted({r["id"] for r in records}):
    for anatomy in ["analytic", "rodero"]:
        loc = ROOT / case / anatomy
        dest = OUT / case / anatomy
        dest.mkdir(parents=True, exist_ok=True)
        c = Cine(loc / "cava" / "subcostal-ivc")
        title = c.data["title"]
        choices = [
            [i for i, f in enumerate(c.frames) if (f["resp"], f["tilt"]) == x]
            for x in [
                ("expiration", 0),
                ("inspiration", 0),
                ("free-breathing", 0),
                ("expiration", 14),
            ]
        ]

        def caval(j):
            return sheet([ivc_pane(c, ids[j % len(ids)]) for ids in choices])

        frames = [caval(j) for j in range(len(choices[2]))]
        saved = {r["resp"]: r for r in c.data["measures"] if r.get("selectedImage")}
        poster = sheet(
            [
                ivc_pane(
                    c, ids[0], saved.get(c.frames[ids[0]]["resp"]) if k < 2 else None
                )
                for k, ids in enumerate(choices)
            ]
        )
        save_series(frames, dest / "cava", 6, poster)
        rv = [Cine(loc / "vd" / v) for v in ["rv-focused", "subcostal-4c"]]
        sx = Cine(loc / "vd" / "psax-pm")
        masks = [
            np.frombuffer(
                gzip.decompress((r.path / "pared-vd.gz").read_bytes()), np.uint8
            ).reshape(r.raw.shape)
            if (r.path / "pared-vd.gz").exists()
            else None
            for r in rv
        ]

        def vent(ph):
            return sheet(
                [ventricle_panel(r, r.near(ph), m) for r, m in zip(rv, masks)]
                + [psax_panel(sx, sx.near(ph, t)) for t in [0, 10]]
            )

        peak = lookup[(case, anatomy, "vd", "rv-focused")].get(
            "faseMax", sx.frames[0]["ann"]["ejectionEnd"]
        )
        save_series((vent(i / 30) for i in range(30)), dest / "vd", 15, vent(peak))
        mv = [Cine(loc / "mitral" / v) for v in ["plax", "a4c", "a3c"]]

        def paired(indices):
            return sheet(
                [
                    mr_panel(v, i, col)
                    for v, i in zip(mv, indices)
                    for col in [False, True]
                ]
            )

        peaks = [
            lookup[(case, anatomy, "mitral", v.data["view"])].get(
                "fotograma", v.near(0.29)
            )
            % 24
            for v in mv
        ]
        save_series(
            (paired([i] * 3) for i in range(24)), dest / "mitral", 8, paired(peaks)
        )
        ab = "Analítica" if anatomy == "analytic" else "Rodero"
        cards.append(
            f"<tr><td>{html.escape(title)}</td><td>{ab}</td>"
            + "".join(
                f'<td><a href="{case}/{anatomy}/{g}.mp4">Cine</a> · <a href="{case}/{anatomy}/{g}.jpg">Foto</a></td>'
                for g in ["cava", "vd", "mitral"]
            )
            + "</tr>"
        )
        if anatomy == "rodero" and case in [
            "normal-excellent-window",
            "pulmonary-hypertension-rv",
            "pericardial-effusion-tamponade",
            "mvp-primary-mr",
        ]:
            if case.startswith("normal"):
                samples["Sano · VCI"] = ivc_pane(
                    c, choices[0][0], saved.get("expiration")
                )
            if case.startswith("pulmonary"):
                samples["Hipertensión pulmonar · PSAX"] = psax_panel(sx, sx.near(peak))
            if case.startswith("pericardial"):
                samples["Taponamiento · VD"] = ventricle_panel(
                    rv[0], rv[0].near(peak), masks[0]
                )
            if case.startswith("mvp"):
                samples["Prolapso posterior · IM"] = mr_panel(mv[0], peaks[0], True)
if samples:
    panels = []
    for title, p in samples.items():
        ImageDraw.Draw(p).rectangle((0, 0, 399, 31), fill=(11, 20, 32))
        ImageDraw.Draw(p).text((9, 5), title, font=LARGE, fill="white")
        panels.append(p)
    sheet(panels).save(OUT / "ejemplos.jpg", quality=93)
(OUT / "index.html").write_text(
    """<!doctype html><html lang="es"><meta charset="utf-8"><title>Cines de cava, ventrículo derecho e insuficiencia mitral</title><style>body{font:17px system-ui;max-width:1050px;margin:3em auto;padding:0 1em;color:#15283c}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.6em;border-bottom:1px solid #cad5df}a{color:#125a80}img{max-width:100%;width:580px}</style><h1>Cava, ventrículo derecho e insuficiencia mitral</h1><p>Cines WebGL2 de los diez casos. En cada vista mitral, el cuadro 2D y el de color proceden de la misma adquisición. Los cortes del VD se presentan por fase cardíaca. Las fotos de VCI muestran los cuadros que guardó la automedición. En el cine se ve el diámetro de cada cuadro. La caja de color mitral está centrada en el cuello y puede recortar la porción distal del chorro. La velocidad de reproducción facilita la inspección.</p><p><a href="../resultados.csv">Descargar mediciones por vista</a></p><a href="ejemplos.jpg"><img src="ejemplos.jpg" alt="Cuatro ejemplos de las adquisiciones Rodero"></a><table><thead><tr><th>Caso</th><th>Anatomía</th><th>VCI</th><th>VD y septo</th><th>Mitral</th></tr></thead><tbody>"""
    + "".join(cards)
    + "</tbody></table></html>"
)
