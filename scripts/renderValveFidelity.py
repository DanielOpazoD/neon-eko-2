"""Export anonymised synthetic time sequences and an identified movie from the same acquisitions."""

import json
import secrets
import subprocess
import sys
from pathlib import Path

import numpy as np
from analyzeCavalRvMitral import Cine
from atrialCapture import Track
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

root = Path(sys.argv[1])
dest = root / "fable" / "ciego"
blind = dest / "visual"
blind.mkdir(parents=True, exist_ok=True)
public = root / "resultados"
public.mkdir(exist_ok=True)
# description, case, model, view, target, duplicated negative control
specs = [
    ("valva anterior mitral", "normal-excellent-window", "analytic", "plax", 13, False),
    ("cúspide aórtica", "hfref-severe-mr", "analytic", "plax", 15, False),
    ("valva anterior mitral", "hocm-sam", "rodero", "a3c", 13, False),
    ("cúspide aórtica", "aortic-stenosis-severe", "analytic", "plax", 15, False),
    (
        "techo de la aurícula izquierda",
        "normal-excellent-window",
        "analytic",
        "a4c",
        9,
        False,
    ),
    (
        "techo de la aurícula izquierda",
        "mitral-stenosis-severe",
        "analytic",
        "a2c",
        9,
        False,
    ),
    ("cuello del chorro mitral", "mvp-primary-mr", "rodero", "a4c", 0, False),
    ("cuello del chorro mitral", "hocm-sam", "analytic", "a3c", 0, False),
    ("valva anterior mitral", "inferior-rwma", "rodero", "plax", 13, True),
    ("cuello del chorro mitral", "hfref-severe-mr", "analytic", "a4c", 0, True),
]
rng = secrets.SystemRandom()
font = ImageFont.truetype(font_manager.findfont("Arial"), 17)


def title(im, xy, t):
    ImageDraw.Draw(im).text(xy, t, font=font, fill="white")


def crop_point(x, y, side, w, h):
    left = int(np.clip(x - side / 2, 0, max(0, w - side)))
    top = int(np.clip(y - side / 2, 0, max(0, h - side)))
    return (left, top, left + side, top + side)


def acquire(spec):
    _desc, case, model, view, sid, _dup = spec
    acquired = []
    masks = []
    if sid:
        srcs = [Track(root / v / case / model / view) for v in ["antes", "despues"]]
        ranges = [
            range(t.d["viewStages"][0]["first"], t.d["viewStages"][0]["last"] + 1)
            for t in srcs
        ]
        frames = srcs[0].d["frames"]
        # The middle image is annotated. Keep it inside a single acquired beat and
        # keep the surrounding frames in their recorded order on both consoles.
        candidates = [
            i
            for i in ranges[0]
            if i - 2 in ranges[0]
            and i + 2 in ranges[0]
            and frames[i - 2]["beat"] == frames[i + 2]["beat"]
        ]

        def distance(i):
            desired = frames[i]["phaseMarks"]["endSystole"] if sid == 9 else 0.31
            return abs(frames[i]["phase"] - desired)

        centre = min(candidates, key=distance)
        ids = list(range(centre - 2, centre + 3))
        assert all(srcs[0].d["frames"][i] == srcs[1].d["frames"][i] for i in ids)
        mat = srcs[1].labels[ids[2]]
        ys, xs = np.nonzero(np.isin(mat, [9, 13, 14] if sid == 9 else [13, 14, 15, 18]))
        win = crop_point(
            xs.mean(),
            ys.mean(),
            int((8.8 if sid == 9 else 6.8) * srcs[1].s["pxPerCm"]),
            srcs[1].s["width"],
            srcs[1].s["height"],
        )
        for t in srcs:
            acquired.append(
                [
                    Image.fromarray(t.gray[i])
                    .crop(win)
                    .resize((200, 200))
                    .convert("RGB")
                    for i in ids
                ]
            )
            label = t.labels[ids[2]]
            m = label == sid
            if sid == 9:
                y, x = np.nonzero(m)
                vy, vx = np.nonzero(label == 1)
                axis = np.array([x.mean() - vx.mean(), y.mean() - vy.mean()])
                z = x * axis[0] + y * axis[1]
                edge = m & ~ndimage.binary_erosion(m)
                yy, xx = np.indices(m.shape)
                m = edge & ((xx * axis[0] + yy * axis[1]) >= np.quantile(z, 0.79))
            y, x = np.nonzero(m)
            masks.append(np.column_stack((x, y)))
    else:
        srcs = [
            Cine(root / (v + "-flujo") / case / model / "mitral" / view)
            for v in ["antes", "despues"]
        ]
        frames = srcs[0].frames
        half = len(frames) // 2
        peak = max(range(2, half - 2), key=lambda i: srcs[0].geometry[i]["flowMlps"])
        ids = list(range(peak - 2, peak + 3))
        clocks = [[t.frames[half + i]["time"] for i in ids] for t in srcs]
        assert np.allclose(*clocks) and np.all(np.diff(clocks[0]) > 0)
        geo = srcs[1].geometry[ids[2]]["neck"]
        W, H = srcs[1].image(0).size
        win = crop_point(geo["x"], geo["y"], int(7.4 * srcs[1].ppc), W, H)
        for t in srcs:
            acquired.append(
                [t.image(half + i).crop(win).resize((200, 200)) for i in ids]
            )
            g = t.geometry[ids[2]]["neck"]
            masks.append(np.array([[g["x"], g["y"]]]))
    pts = [
        np.round((x - np.array(win[:2])) / (win[2] - win[0]) * 100, 1).tolist()
        for x in masks
    ]
    return acquired, pts, win, ids


keyfile = dest / "clave.json"
key = json.loads(keyfile.read_text()) if keyfile.exists() else []
if not key:
    for i, spec in enumerate(specs):
        order = [1, 1] if spec[-1] else rng.sample([0, 1], 2)
        key.append({"codigo": secrets.token_hex(3), "spec": i, "orden": order})
    rng.shuffle(key)
private = []
for row in key:
    desc, case, model, view, sid, dup = specs[row["spec"]]
    ac, truth, win, ids = acquire(specs[row["spec"]])
    sheet = Image.new("RGB", (1030, 452), (10, 13, 18))
    title(
        sheet,
        (5, 1),
        row["codigo"]
        + "   "
        + desc
        + "   |   1                    2                    3                    4                    5",
    )
    for i, k in enumerate(row["orden"]):
        y = 27 + 210 * i
        title(sheet, (4, y + 86), "AB"[i])
        for j, im in enumerate(ac[k]):
            sheet.paste(im, (27 + 200 * j, y))
    sheet.save(blind / (row["codigo"] + ".jpg"), quality=92)
    private.append(
        dict(
            **row,
            caso=case,
            anatomia=model,
            vista=view,
            estructura=desc,
            control=dup,
            encuadre=win,
            cuadros=ids,
            objetivos=[truth[k] for k in row["orden"]],
        )
    )
keyfile.write_text(json.dumps(key, indent=2))
(dest / "registro-privado.json").write_text(json.dumps(private))
# Index and cine never travel in the blind reading.
for_plot = [
    ("Sano · PLAX", "normal-excellent-window", "analytic", "plax"),
    ("IC con IM funcional · PLAX", "hfref-severe-mr", "analytic", "plax"),
]
clips = [
    [Track(root / v / c / m / vw) for v in ["antes", "despues"]]
    for _, c, m, vw in for_plot
]
sheet = Image.new("RGB", (1024, 908), "black")


def scene(i):
    pic = sheet.copy()
    for j, (a, b) in enumerate(clips):
        for k, t in enumerate([a, b]):
            f = t.d["frames"][i]
            x, y = k * 512, j * 454
            title(
                pic,
                (x + 8, y + 3),
                for_plot[j][0]
                + " · "
                + ["antes", "después"][k]
                + " · "
                + str(f["tilt"])
                + "°",
            )
            pic.paste(Image.fromarray(t.gray[i]).convert("RGB"), (x, y + 26))
    return pic


scene(7).resize((870, 770)).save(public / "valvas-plax.jpg", quality=90)


def movie(path, size, fps, pictures):
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        size,
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for pic in pictures:
            proc.stdin.write(pic.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg")


frame_count = min(len(t.d["frames"]) for pair in clips for t in pair)
movie(
    public / "plax-latido.mp4", "1024x908", 15, (scene(i) for i in range(frame_count))
)

# Use each patient's actual acquisition times. The before/after images have the same
# clock; different patients can have different heart rates and console frame cadences.
colour_cases = [
    ("IM funcional", "hfref-severe-mr", "analytic", "a4c"),
    ("Prolapso mitral", "mvp-primary-mr", "rodero", "a4c"),
    ("MCHO con SAM", "hocm-sam", "analytic", "a3c"),
]
pairs = [
    [
        Cine(root / (v + "-flujo") / c / model / "mitral" / view)
        for v in ["antes", "despues"]
    ]
    for _, c, model, view in colour_cases
]
clocks = []
for a, b in pairs:
    n = len(b.frames) // 2
    times = np.array([f["time"] for f in b.frames[n:]])
    assert np.allclose(times, [f["time"] for f in a.frames[n:]]) and np.all(
        np.diff(times) > 0
    )
    clocks.append(times - times[0])


def colour_frame(seconds=None):
    image = Image.new("RGB", (1120, 720), (13, 18, 24))
    for j, ((name, _, _, _), (a, b), times) in enumerate(
        zip(colour_cases, pairs, clocks)
    ):
        i = (
            max(range(len(times)), key=lambda k: b.geometry[k]["flowMlps"])
            if seconds is None
            else int(np.argmin(abs(times - seconds)))
        )
        phase = b.frames[i]["phase"]
        systolic = phase <= b.frames[i]["ann"]["endSystole"]
        moment = "Sístole" if systolic else "Diástole"
        for k, (take, mode, caption) in enumerate(
            [
                (a, True, "Color anterior"),
                (b, False, "2D actual"),
                (b, True, "Color actual"),
            ]
        ):
            half = len(take.frames) // 2
            offset = half if mode else 0
            plane = take.image(i + offset)
            centre = take.geometry[i]["neck"]
            x, y, w, h = centre["x"], centre["y"], 8.2 * take.ppc, 5.6 * take.ppc
            box = (
                round(x - w / 2),
                round(y - h / 2),
                round(x + w / 2),
                round(y + h / 2),
            )
            image.paste(
                plane.crop(box).resize((330, 215)), (j * 373 + 18, k * 240 + 25)
            )
            title(
                image,
                (j * 373 + 15, k * 240 + 3),
                name + " · " + caption + " · " + moment,
            )
    return image


colour_frame().save(public / "flujo-mitral.jpg", quality=92)
duration = min(times[-1] for times in clocks)
movie(
    public / "flujo-mitral.mp4",
    "1120x720",
    24,
    (colour_frame(t) for t in np.arange(0, duration + 1e-6, 1 / 24)),
)

atrial = Image.new("RGB", (900, 540), (14, 21, 32))
for j, (name, case) in enumerate(
    [
        ("Sano", "normal-excellent-window"),
        ("IC con IM", "hfref-severe-mr"),
        ("Estenosis mitral", "mitral-stenosis-severe"),
    ]
):
    for k, anatomy in enumerate(("analytic", "rodero")):
        view = Image.open(
            root / "despues-ai" / case / "navegador" / (anatomy + "-es-corte.png")
        ).convert("RGB")
        view.thumbnail((290, 230))
        atrial.paste(view, (j * 300 + (300 - view.width) // 2, k * 270 + 30))
        title(
            atrial,
            (j * 300 + 10, k * 270 + 5),
            name + " · " + ("analítica" if k == 0 else "Rodero"),
        )
atrial.save(public / "auricula-3d.jpg", quality=92)
(dest / "visual.listo").write_text(str(len(private)) + " secuencias A/B")
