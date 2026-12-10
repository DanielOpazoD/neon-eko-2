"""Blind paired RV cine readings. Keep the coordinator key outside the reader's folder."""

import argparse
import csv
import gzip
import itertools
import json
import secrets
import subprocess
from pathlib import Path

import numpy as np
from analyzeRvFac import font, sectors
from PIL import Image, ImageDraw


def trace_file(folder):
    return json.loads(gzip.decompress((folder / "trazados.json.gz").read_bytes()))


def full_beat(data, stage):
    first, last = stage["first"], stage["last"]
    runs = [
        list(g)
        for _, g in itertools.groupby(
            range(first, last + 1), lambda i: data["frames"][i]["beat"]
        )
    ]
    assert len(runs) >= 3
    return runs[1:-1][-1]


def valid_polygon(raw):
    return np.asarray(raw, dtype=float) if raw is not None and len(raw) >= 3 else None


def intersections_at(points, y):
    a, b = points, np.roll(points, -1, axis=0)
    cross = (np.minimum(a[:, 1], b[:, 1]) <= y) & (np.maximum(a[:, 1], b[:, 1]) > y)
    a, b = a[cross], b[cross]
    return a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])


def septal_height(points):
    a, b = sorted((points[0], points[-1]), key=lambda p: p[0])
    u = (b - a) / np.linalg.norm(b - a)
    v = np.array([u[1], -u[0]])
    local = (points - (a + b) / 2) @ np.stack([u, v]).T
    h = local[:, 1].max() * 0.55
    return float(((a + b) / 2 + u * max(intersections_at(local, h)) + v * h)[1])


def make_packet(root, view="rv-focused"):
    rng = secrets.SystemRandom()
    reader, coordinator = root / "ciego" / "lector", root / "ciego" / "coordinacion"
    reader.mkdir(parents=True, exist_ok=True)
    coordinator.mkdir(parents=True, exist_ok=True)
    key_path = coordinator / "clave.json"
    if key_path.exists():
        raise SystemExit(
            "Esta edición ya tiene una clave. Usa otra carpeta para generar una edición nueva."
        )
    cases = sorted(
        p.relative_to(root / "final").parts[:2]
        for p in (root / "final").glob(f"*/*/{view}/captura.json")
    )
    assert len(cases) == len(set(cases)) == 20
    rng.shuffle(cases)
    key = {}
    for case, anatomy in cases:
        code = secrets.token_hex(3).upper()
        old, new = [
            root / s / case / anatomy / view for s in ("antes", "final")
        ]
        data, gray1, _ = sectors(old)
        cand, gray2, _ = sectors(new)
        assert [(f["phase"], f["t"]) for f in data["frames"]] == [
            (f["phase"], f["t"]) for f in cand["frames"]
        ]
        tracks = [trace_file(old), trace_file(new)]
        grays = [gray1, gray2]
        sides = [0, 0, 1, 1]
        rng.shuffle(sides)
        clip = (96, 35, 346, 270)
        ppc = data["sector"]["pxPerCm"]
        records = []
        frames_es = Image.new("RGB", (830, 4 * 293 + 34), "#152531")
        edraw = ImageDraw.Draw(frames_es)
        edraw.text(
            (12, 7),
            code + "   |   Mismo instante de sístole. Lee x en las flechas laterales.",
            font=font(17),
            fill="white",
        )
        for j, stage in enumerate(data["facStages"]):
            beat = full_beat(data, stage)
            marks = cand["frames"][beat[0]].get("phaseMarks")
            if not marks:
                marks = next(s["result"]["es"]["acquisition"]["phaseMarks"]
                             for s in data["facStages"] if s["result"]["ok"])
            idx = min(beat, key=lambda i: abs(data["frames"][i]["phase"] - marks["endSystole"]))
            polygons = [valid_polygon(tr[idx]) for tr in tracks]
            ys = [septal_height(p) for p in polygons if p is not None]
            y = round(np.mean(ys)) if ys else round((clip[1] + clip[3]) / 2)
            targets = []
            for p in polygons:
                xs = intersections_at(p, y) if p is not None else []
                targets.append(float(max(xs)) if len(xs) >= 2 else None)
            assert clip[1] <= y < clip[3]
            records.append(
                {
                    "position": j + 1,
                    "tilt": stage["degrees"],
                    "first": beat[0],
                    "last": beat[-1],
                    "esFrame": idx,
                    "y": y,
                    "oldSeptumX": targets[0],
                    "newSeptumX": targets[1],
                    "aIs": "final" if sides[j] else "antes",
                    "pxPerCm": ppc,
                }
            )
            if j % 2 == 0:
                motion = Image.new("RGB", (1840, 4 * 177 + 35), "#152531")
                md = ImageDraw.Draw(motion)
                md.text(
                    (10, 8),
                    code
                    + "   |   Un latido completo por posición. Tiempo de izquierda a derecha.",
                    font=font(17),
                    fill="white",
                )
            for side in range(2):
                letter = "AB"[side]
                source = sides[j] ^ side
                y0 = 35 + ((j % 2) * 2 + side) * 177
                md.text(
                    (3, y0 + 70), f"P{j + 1}\n{letter}", font=font(15), fill="white"
                )
                cell = min(174, (1837 - 30) // len(beat))
                for k, i in enumerate(beat):
                    crop = Image.fromarray(grays[source][i]).crop(clip)
                    crop.thumbnail((cell - 1, 150), Image.Resampling.LANCZOS)
                    xx = 32 + k * cell
                    motion.paste(crop, (xx, y0))
                    md.text(
                        (xx + 2, y0 + 150), str(k + 1), font=font(13), fill="#c3ced5"
                    )
                ox, oy = 38 + 411 * side, 75 + j * 293
                # Printed coordinates refer to the original sector pixels. Only the
                # query height is indicated outside the image, never an x landmark.
                xlo, ylo, xhi, _ = clip
                crop = Image.fromarray(grays[source][idx]).crop(clip)
                frames_es.paste(crop, (ox, oy))
                edraw.text(
                    (ox, oy - 37),
                    f"P{j + 1}  {letter}   y={y}",
                    font=font(15),
                    fill="white",
                )
                for x in range(100, xhi, 10):
                    xp = ox + (x - xlo)
                    edraw.line((xp, oy - 4, xp, oy - 1), fill="white")
                    if x % 20 == 0:
                        edraw.text(
                            (xp - 8, oy - 18), str(x), font=font(10), fill="white"
                        )
                yp = oy + (y - ylo)
                edraw.polygon(
                    [(ox - 2, yp), (ox - 10, yp - 4), (ox - 10, yp + 4)], fill="#ffc769"
                )
                edraw.polygon(
                    [
                        (ox + crop.width + 2, yp),
                        (ox + crop.width + 10, yp - 4),
                        (ox + crop.width + 10, yp + 4),
                    ],
                    fill="#ffc769",
                )
            if j % 2:
                motion.save(reader / f"{code}-c{j // 2 + 1}.jpg", quality=94)
        frames_es.save(reader / f"{code}-s.png")
        key[code] = {"case": case, "anatomy": anatomy, "view": view, "stages": records}
    key_path.write_text(json.dumps(key, indent=2) + "\n")
    print(
        f"{len(key)} estudios, {4 * len(key)} pares y {len(list(reader.iterdir()))} láminas.",
        flush=True,
    )


def render_blind_cines(root):
    keys = json.loads((root / "ciego/coordinacion/clave.json").read_text())
    dest = root / "ciego/cines"
    dest.mkdir(exist_ok=True)
    answers = []
    for code, item in keys.items():
        case, anatomy = item["case"], item["anatomy"]
        sources = {
            v: sectors(root / v / case / anatomy / item.get("view", "rv-focused"))[1]
            for v in ("antes", "final")
        }
        path = dest / (code + ".mp4")
        with subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1024x466",
                "-framerate",
                "15",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        ) as encoder:
            for s in item["stages"]:
                a = s["aIs"]
                b = "final" if a == "antes" else "antes"
                answers.append([code, s["position"], "", "", ""])
                for i in range(s["first"], s["last"] + 1):
                    sheet = Image.new("RGB", (1024, 466), "#111a24")
                    draw = ImageDraw.Draw(sheet)
                    for x, arm, v in [(0, "A", a), (512, "B", b)]:
                        draw.text(
                            (x + 8, 10),
                            f"{code}   P{s['position']}   {arm}   ·   cuadro {i - s['first'] + 1}",
                            font=font(17),
                            fill="white",
                        )
                        sheet.paste(Image.fromarray(sources[v][i]), (x, 42))
                    encoder.stdin.write(sheet.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Falló la codificación de " + code)
    with (dest / "hoja.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Estudio",
                "Posición",
                "Preferencia A, B, igual o no valorable",
                "Primer cuadro donde se pierde el septo",
                "Cómo se recupera",
            ]
        )
        w.writerows(answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--view", choices=("rv-focused", "a4c"), default="rv-focused")
    parser.add_argument(
        "--cines",
        action="store_true",
        help="Replay the already sealed A/B assignment as MP4",
    )
    args = parser.parse_args()
    if args.cines:
        render_blind_cines(args.root)
    else:
        make_packet(args.root, args.view)
