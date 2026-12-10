"""Render the recorded clinical contours and anatomical sections, plus a reproducible CSV audit.
Usage: python scripts/renderAtrialMorphology.py BEFORE AFTER OUTPUT [--camus DIR]
Requires NumPy, SciPy, Pillow, Matplotlib and ffmpeg. The optional CAMUS analysis also uses nibabel.
"""

import argparse
import csv
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from atrialCapture import Track, largest, roof_width
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

parser = argparse.ArgumentParser(description=__doc__)
for name in ("before", "after", "out"):
    parser.add_argument(name, type=Path)
parser.add_argument("--camus", type=Path)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
views = ("a4c", "a2c", "a3c", "plax")
models = ("analytic", "rodero")
names = {
    "normal-excellent-window": "Sano",
    "hfref-severe-mr": "IC con FEVI reducida e IM funcional",
    "inferior-rwma": "Infarto inferior antiguo",
    "aortic-stenosis-severe": "Estenosis aórtica severa",
    "hocm-sam": "Miocardiopatía hipertrófica obstructiva",
    "mvp-primary-mr": "Prolapso mitral con IM primaria",
    "pulmonary-hypertension-rv": "Hipertensión pulmonar y disfunción del VD",
    "pericardial-effusion-tamponade": "Derrame pericárdico con taponamiento",
    "aortic-regurgitation-severe": "Insuficiencia aórtica severa",
    "mitral-stenosis-severe": "Estenosis mitral severa",
}
cyan, gold, ink = (88, 244, 212), (255, 203, 102), (13, 23, 36)
font_file = font_manager.findfont("DejaVu Sans")


def label(draw, xy, txt, size=18, fill="white"):
    draw.text(xy, txt, fill=fill, font=ImageFont.truetype(font_file, size))


def write_csv(name, rows):
    with (args.out / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rounded(v):
    return round(float(v), 4)



def crop(img, x, y, scale, side=6.8):
    h = side * scale / 2
    return img.crop(tuple(round(a) for a in (x - h, y - h, x + h, y + h)))


def model_stats(root, case, model, phase):
    v = root / case / "3d" / (model + "-" + phase)
    d = json.loads(v.with_suffix(".json").read_text())
    a = np.frombuffer(gzip.decompress(v.with_suffix(".gz").read_bytes()), "u1").reshape(
        d["dims"][::-1]
    )
    mask = a == d["labels"]["la"]
    top = np.where(mask.any(axis=0), np.argmax(mask, axis=0), a.shape[0])
    roof = top[top != a.shape[0]]
    flat = (roof <= roof.min() + 1).sum() / roof.size
    return d, rounded(largest(mask).sum() / mask.sum()), rounded(flat)


areas = []
volumes = []
before_after = []
comparison = []
performance = []
for case, title in names.items():
    if not (args.after / case).exists():
        continue
    series = {}
    for m in models:
        for v in views:
            ref = Track(args.before / case / m / v)
            t = Track(args.after / case / m / v)
            series[m, v] = t
            for mk, obj in [("antes", ref), ("despues", t)]:
                sup = np.any(obj.polar[:19, [0, -1], :] == 9, axis=(1, 2)) | np.any(
                    obj.polar[:19, :, -1] == 9, axis=1
                )
                tilt = np.any(obj.polar[19:, [0, -1], :] == 9, axis=(1, 2)) | np.any(
                    obj.polar[19:, :, -1] == 9, axis=1
                )
                i = obj.mark("es")
                l = obj.labels[i]
                areas.append(
                    dict(
                        caso=case,
                        modelo=m,
                        vista=v,
                        version=mk,
                        recortes_canonicos=int(sup.sum()),
                        recortes_barrido=int(tilt.sum()),
                        ancho_relativo_techo=rounded(roof_width(l == 9, l == 1)),
                        **(
                            obj.clinical_metrics()
                            if obj.apical
                            else dict(
                                autorizada="",
                                cobertura="",
                                precision="",
                                accesorios_cm2="",
                            )
                        ),
                    )
                )
                performance.append(
                    dict(
                        caso=case,
                        modelo=m,
                        vista=v,
                        version=mk,
                        ms_p50=rounded(obj.d["frameP50Ms"]),
                        ms_p95=rounded(obj.d["frameP95Ms"]),
                    )
                )
            if case in ("normal-excellent-window", "mitral-stenosis-severe") and v in (
                "a2c",
                "plax",
            ):
                i = t.mark("es")
                yy, xx = np.nonzero(t.labels[i] == 9)
                for track in (ref, t):
                    ix = track.mark("es")
                    ry, rx = np.nonzero(track.labels[ix] == 9)
                    before_after.append(
                        (
                            case,
                            m,
                            v,
                            track is t,
                            crop(
                                track.image(ix, False),
                                rx.mean(),
                                ry.mean(),
                                track.s["pxPerCm"],
                                7.8,
                            ),
                        )
                    )
        for phase in ("ed", "es"):
            b, _, bflat = model_stats(args.before, case, m, phase)
            f, fc, fflat = model_stats(args.after, case, m, phase)
            volumes.append(
                dict(
                    caso=case,
                    modelo=m,
                    fase=phase,
                    objetivo_max_ml=f["target"],
                    superficie_m2=rounded(f["bsa"]),
                    volumen_antes_ml=rounded(b["ml"]),
                    volumen_despues_ml=rounded(f["ml"]),
                    indice_despues_ml_m2=rounded(f["ml"] / f["bsa"]),
                    fraccion_conectada=fc,
                    techo_plano_antes=bflat,
                    techo_plano_despues=fflat,
                )
            )
    folder = args.out / case
    folder.mkdir(exist_ok=True)
    tile_w, tile_h = 352, 246

    def grid(index, title_line):
        board = Image.new("RGB", (tile_w * 4, 2 * (tile_h + 34) + 85), ink)
        dr = ImageDraw.Draw(board)
        label(dr, (16, 8), title, 23)
        label(dr, (16, 42), title_line, 16, "#c5d2df")
        for j, m in enumerate(models):
            for k, v in enumerate(views):
                tr = series[m, v]
                ix = index(tr)
                im = tr.image(ix)
                im.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
                x = k * tile_w
                y = 78 + j * (tile_h + 34)
                board.paste(im, (x + (tile_w - im.width) // 2, y))
                label(
                    dr,
                    (x + 10, y + tile_h + 1),
                    ("Analítico" if j == 0 else "Rodero")
                    + " · "
                    + v.upper()
                    + " · "
                    + str(tr.d["depth"])
                    + " cm",
                    15,
                )
        return board

    still = grid(
        lambda t: (
            next(
                i
                for i, f in enumerate(t.d["frames"])
                if f["id"] == t.d["automatic"]["frame"]
            )
            if t.apical and t.d["automatic"]["ok"]
            else t.mark("es")
        ),
        "Fin de sístole ventricular   ·   Verde agua indica el trazo apical   ·   Ámbar indica el límite anatómico",
    )
    still.save(folder / "contornos.jpg", quality=92)
    width, height = still.size
    # The case's actual cycle and gentle sweep, played twice at half speed for examination.
    movie = folder / "cine.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            "10",
            "-i",
            "-",
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        stdin=subprocess.PIPE,
    )
    for repeat in range(2):
        for i in range(26):
            phase = i / 18
            ix = (lambda t: t.nearest(phase)) if i < 19 else (lambda t: i)
            caption = (
                f"Ciclo cardíaco · fase {phase:.2f} RR"
                if i < 19
                else f"Barrido fuera del plano · inclinación {series[models[0], views[0]].d['frames'][i]['tilt']:+g}°"
            )
            fr = grid(
                ix,
                caption
                + "    |    Verde agua indica el trazo apical    ·    Ámbar indica anatomía",
            )
            proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(str(movie))
    print(case, flush=True)
write_csv("adquisiciones.csv", areas)
write_csv("volumenes-3d.csv", volumes)
write_csv("tiempos.csv", performance)
if before_after:
    board = Image.new("RGB", (1240, 661), ink)
    dr = ImageDraw.Draw(board)
    label(dr, (14, 8), "Aurícula izquierda · misma escala física por recuadro", 25)
    label(
        dr,
        (14, 44),
        "Fin de sístole ventricular. En ambos momentos se dibuja el límite de la etiqueta anatómica.",
        17,
        "#c5d2df",
    )
    for row, (case, m) in enumerate(
        [
            ("normal-excellent-window", "analytic"),
            ("normal-excellent-window", "rodero"),
            ("mitral-stenosis-severe", "analytic"),
            ("mitral-stenosis-severe", "rodero"),
        ]
    ):
        y = 80 + row * 143
        label(
            dr,
            (18, y + 36),
            "Sano" if case.startswith("normal") else "Estenosis mitral",
            18,
        )
        label(
            dr,
            (18, y + 60),
            "Analítico" if m == "analytic" else "Rodero",
            16,
            "#b5c7d8",
        )
        for c, (v, after) in enumerate(
            [("a2c", False), ("a2c", True), ("plax", False), ("plax", True)]
        ):
            im = next(x[4] for x in before_after if x[:4] == (case, m, v, after))
            x = 196 + c * 255
            board.paste(im.resize((134, 134), Image.Resampling.LANCZOS), (x, y))
            label(dr, (x + 141, y + 45), v.upper(), 15)
            label(
                dr,
                (x + 141, y + 68),
                "Después" if after else "Antes",
                14,
                cyan if after else "#afbecd",
            )
    board.save(args.out / "antes-despues.jpg", quality=94)
if args.camus:
    import nibabel as nib

    for path in sorted(args.camus.glob("*_gt.nii.gz")):
        patient, view, phase, *_ = path.name.split("_")
        arr = np.asarray(nib.load(str(path)).dataobj).squeeze().T
        comparison.append(
            dict(
                estudio=patient,
                vista=view,
                fase=phase,
                ancho_relativo_techo=rounded(roof_width(arr == 3, arr == 1)),
                alcanza_borde=bool(
                    np.any(arr[[0, -1], :] == 3) or np.any(arr[:, [0, -1]] == 3)
                ),
            )
        )
    write_csv("referencia-camus.csv", comparison)


# Offline review from the same B-mode acquisitions and the native navigator's rendered surfaces.
from html import escape

cards, menu, table = [], [], []
preview = Image.new("RGB", (1040, 794), ink)
pv = ImageDraw.Draw(preview)
label(pv, (22, 16), "Aurícula izquierda en el navegador 3D", 28)
label(
    pv,
    (22, 57),
    "Fin de sístole ventricular · misma escala en todas las vistas",
    18,
    "#bed0dc",
)
for col, txt in enumerate(
    ["Analítico · exterior", "Analítico · corte", "Rodero · exterior", "Rodero · corte"]
):
    label(pv, (152 + col * 222, 97), txt, 15, cyan if col < 2 else gold)
for case, title in names.items():
    folder = args.out / case
    if not (folder / "cine.mp4").is_file():
        continue
    nav = folder / "navegador"
    if not (nav / "mallas.json").is_file():
        raise RuntimeError("Falta la captura 3D de " + case)
    for f in json.loads((nav / "mallas.json").read_text()):
        if f["cut"]:
            section = f["section"]
            assert 0.97 < section["painted"] / section["expectedPixels"] < 1.03, (
                case,
                f,
            )
    menu.append(f'<option value="{case}">{escape(title)}</option>')
    es = [r for r in volumes if r["caso"] == case and r["fase"] == "es"]
    goal = int(es[0]["objetivo_max_ml"])
    by = {r["modelo"]: r for r in es}

    def fmt(v):
        return f"{float(v):.1f}".replace(".", ",")

    q = [r for r in areas if r["caso"] == case and r["version"] == "despues"]
    assert len(q) == 8 and all(
        r["recortes_canonicos"] == 0 and r["recortes_barrido"] == 0 for r in q
    )
    apical = [r for r in q if r["vista"] in views[:2]]
    assert all(r["autorizada"] and r["accesorios_cm2"] == 0 for r in apical)
    table.append(
        f'<tr><th><a href="#{case}">{escape(title)}</a></th><td>{goal}</td><td>{fmt(by["analytic"]["volumen_despues_ml"])}</td><td>{fmt(by["rodero"]["volumen_despues_ml"])}</td></tr>'
    )
    samples = []
    for m, model in zip(models, ["Analítico", "Rodero"]):
        for mark, phase in [("ed", "Fin de diástole"), ("es", "Fin de sístole")]:
            for view, caption in [("exterior", "exterior"), ("corte", "corte")]:
                path = f"{case}/navegador/{m}-{mark}-{view}.png"
                samples.append(
                    f'<figure><img loading="lazy" src="{path}" alt="{model}, {phase.lower()}, {caption} de la aurícula izquierda"><figcaption>{model} · {phase.lower()} · {caption}</figcaption></figure>'
                )
    cards.append(f'''<article id="{case}"><h2>{escape(title)}</h2>
    <p>Volumen máximo previsto de {goal} mL. Antes de la apertura mitral se midieron <b>{fmt(by["analytic"]["volumen_despues_ml"])} mL</b> en el modelo analítico y <b>{fmt(by["rodero"]["volumen_despues_ml"])} mL</b> en Rodero.</p>
    <video controls playsinline preload="none" poster="{case}/contornos.jpg" aria-label="Cine de las cuatro vistas en los dos modelos"><source src="{case}/cine.mp4" type="video/mp4"></video>
    <p class="key"><b>Verde agua</b> identifica el trazo apical cuando se reconocen las inserciones mitrales. <strong>Ámbar</strong> identifica el límite anatómico del corte.</p>
    <h3>Modelo 3D</h3><div class="gallery">{"".join(samples)}</div></article>''')
    examples = [
        "normal-excellent-window",
        "pulmonary-hypertension-rv",
        "hfref-severe-mr",
        "mitral-stenosis-severe",
    ]
    if case in examples:
        row = examples.index(case)
        y = 127 + row * 163
        caption = ["Sano", "HT pulmonar", "IC e IM", "Estenosis mitral"][row]
        label(pv, (16, y + 52), caption, 16)
        label(pv, (16, y + 78), f"{goal} mL*", 15, "#c8d4dc")
        for k, (m, v) in enumerate(
            [
                ("analytic", "exterior"),
                ("analytic", "corte"),
                ("rodero", "exterior"),
                ("rodero", "corte"),
            ]
        ):
            im = Image.open(nav / f"{m}-es-{v}.png").convert("RGB")
            im.thumbnail((217, 154), Image.Resampling.LANCZOS)
            preview.paste(im, (153 + 222 * k + (217 - im.width) // 2, y))
label(pv, (20, 773), "* Volumen máximo previsto para el caso simulado.", 13, "#b9c7d1")
preview.save(args.out / "modelo-3d.jpg", quality=94)
html = (
    """<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aurícula izquierda · EKO-OPENAI</title><style>
:root{color-scheme:light;font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#182e40;background:#f4f7f8}
*{box-sizing:border-box}body{max-width:1200px;margin:auto;padding:clamp(16px,4vw,55px)}h1{font-size:clamp(32px,5vw,54px);letter-spacing:-.04em;margin:8px 0 14px}
h2{font-size:26px;margin:16px 0 8px}h3{font-size:20px;margin:24px 0 12px}p{line-height:1.5}a{color:#00665e}select{max-width:100%;padding:10px;font:inherit}
article{background:white;border:1px solid #cedbde;border-radius:12px;padding:clamp(12px,3vw,28px);margin:15px 0 28px}video,img{width:100%;display:block;border-radius:4px}
video{background:#0d1724;aspect-ratio:1408/646}figure{margin:0}figcaption{font-size:13px;padding:7px 0 12px}.gallery{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:8px 6px;text-align:right;border-bottom:1px solid #c9d5da}
th:first-child{text-align:left}summary{font-weight:650;cursor:pointer;padding:12px 0}.key b{color:#007a67}.key strong{color:#895b00}label{display:block;margin:20px 0 6px;font-weight:650}
@media(max-width:650px){.gallery{grid-template-columns:1fr 1fr}td,th{font-size:13px}.tablewrap{overflow-x:auto}}
</style><main><h1>Aurícula izquierda</h1><p>Cines en cuatro planos y cortes 3D de los diez escenarios de EKO-OPENAI.</p>
<details><summary>Volúmenes de los diez casos</summary><div class="tablewrap"><table><thead><tr><th>Escenario</th><th>Objetivo (mL)</th><th>Analítico (mL)</th><th>Rodero (mL)</th></tr></thead>
<tbody>"""
    + "".join(table)
    + """</tbody></table></div></details>
<label for="case">Escenario</label><select id="case">"""
    + "".join(menu)
    + """</select>"""
    + "".join(cards)
    + """
<p><a href="antes-despues.jpg">Comparación antes y después</a> · <a href="modelo-3d.jpg">Cuatro ejemplos 3D</a> · <a href="volumenes-3d.csv">Volúmenes 3D</a> · <a href="adquisiciones.csv">Resultados por plano</a></p></main>
<script>const choice=document.querySelector('select');const cases=[...document.querySelectorAll('article')];
function show(id){if(!cases.some(el=>el.id===id))id=cases[0].id;for(const el of cases){el.hidden=el.id!==id;if(el.hidden)el.querySelector('video').pause();}choice.value=id;}
choice.addEventListener('change',()=>{history.replaceState(null,'','#'+choice.value);show(choice.value);});
window.addEventListener('hashchange',()=>show(location.hash.slice(1)));show(location.hash.slice(1));</script></html>"""
)
(args.out / "index.html").write_text(html, encoding="utf-8")
