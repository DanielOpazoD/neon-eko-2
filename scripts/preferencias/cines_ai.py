"""Generate synchronized, neutral comparison cines from three WebGL2 sector captures."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atrialCapture import Track

FPS = 15
LETTERS = "ABC"
ANGLES = [0, 4, -4, 0]


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def beat(data, stage):
    groups = [
        list(group)
        for _, group in itertools.groupby(
            range(stage["first"], stage["last"] + 1),
            key=lambda i: data["frames"][i]["beat"],
        )
    ]
    if len(groups) < 3:
        raise ValueError("Falta un latido completo dentro de la posición")
    return groups[1:-1][-1]


def atrial_crop(track):
    mask = np.any(track.labels == 9, axis=0)
    y, x = np.where(mask)
    if len(x) < 40:
        raise ValueError("AI fuera del sector")
    w, h = track.s["width"], track.s["height"]
    cx, cy = (x.min() + x.max()) // 2, (y.min() + y.max()) // 2
    half = (max(x.max() - x.min(), y.max() - y.min()) + 1) // 2 + 19
    return (max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half))


def sheet(grays, i, crop, *, detail):
    frames = [Image.fromarray(s[i]) for s in grays]
    if detail:
        frames = [
            im.crop(crop).resize((320, 320), Image.Resampling.BILINEAR) for im in frames
        ]
    w, h = frames[0].size
    out = Image.new("RGB", (w * 3, h + 28), "#111a1e")
    pen = ImageDraw.Draw(out)
    font = (
        ImageFont.truetype("Arial.ttf", 19)
        if sys.platform == "darwin"
        else ImageFont.load_default()
    )
    for col, im in enumerate(frames):
        pen.text((w * col + 12, 2), LETTERS[col], fill="white", font=font)
        out.paste(im, (col * w, 28))
    return out


def encode(path, images):
    first = next(images)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{first.width}x{first.height}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "14",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-map_metadata",
        "-1",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for im in itertools.chain([first], images):
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"No se pudo codificar {path.name}")


from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as nd


def lateral_edge(t, i):
    labels, count = nd.label(t.labels[i] == 9)
    if not count:
        return np.array([], dtype=int), np.full(t.s["height"], -1)
    mask = labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1
    return np.where(mask.any(axis=1))[0], np.where(
        mask, np.arange(mask.shape[1]), -1
    ).max(axis=1)


def indentation(ys, edge, px):
    if len(ys) < 12:
        return None
    first, last = np.quantile(ys, [0.17, 0.81]).astype(int)
    rows = np.arange(first, last + 1)
    best = (0, 0)
    for left in (0.45, 0.60, 0.75):
        for right in (0.45, 0.60, 0.75):
            l, r = round(left * px), round(right * px)
            near = rows[(rows >= l) & (rows + r < len(edge))]
            near = near[
                (edge[near - l] >= 0) & (edge[near + r] >= 0) & (edge[near] >= 0)
            ]
            if not len(near):
                continue
            # Perpendicular distance to the chord. Horizontal offsets inflate the
            # apparent indentation on an oblique roof when a probe tilts away.
            slope = (edge[near + r] - edge[near - l]) / (l + r)
            shift = (
                ((r * edge[near - l] + l * edge[near + r]) / (l + r) - edge[near])
                * 10
                / (px * np.hypot(1, slope))
            )
            j = np.argmax(shift)
            best = max(best, (float(shift[j]), int(near[j])))
    return best


def drawing(track, i, crop):
    x0, y0, x1, y1 = crop
    ids = track.labels[i, y0:y1, x0:x1]
    lut = np.full((256, 3), (30, 42, 47), dtype=np.uint8)
    for label, color in {
        1: (47, 78, 94),
        9: (45, 119, 128),
        10: (222, 187, 127),
        31: (130, 153, 171),
        33: (252, 236, 178),
        13: (222, 216, 190),
        14: (222, 216, 190),
        37: (162, 119, 154),
        38: (123, 153, 113),
        11: (59, 76, 87),
    }.items():
        lut[label] = color
    return Image.fromarray(lut[ids]).resize((320, 320), Image.Resampling.NEAREST)


def drawings(tracks, i, crop):
    out = Image.new("RGB", (960, 348), "#111a1e")
    font = (
        ImageFont.truetype("Arial.ttf", 19)
        if sys.platform == "darwin"
        else ImageFont.load_default()
    )
    pen = ImageDraw.Draw(out)
    for j, t in enumerate(tracks):
        out.paste(drawing(t, i, crop), (320 * j, 28))
        pen.text((320 * j + 12, 2), LETTERS[j], fill="white", font=font)
    return out


def original_gray(t, i, crop):
    out = Image.new("RGB", (320, 348), "#111a1e")
    out.paste(
        Image.fromarray(t.gray[i])
        .crop(crop)
        .resize((320, 320), Image.Resampling.BILINEAR),
        (0, 28),
    )
    ImageDraw.Draw(out).text(
        (12, 3),
        "Original",
        fill="white",
        font=ImageFont.truetype("Arial.ttf", 18)
        if sys.platform == "darwin"
        else ImageFont.load_default(),
    )
    return out


def values(stage):
    result = stage["result"]
    return {
        k: {
            "ok": v["ok"],
            "nota": v.get("reason") or v.get("message") if not v["ok"] else None,
            **{key: v[key] for key in fields if key in v},
        }
        for k, fields in {
            "ai": ["areaCm2", "volumeMl", "frameId", "longAxisCm"],
            "vi": ["efPct", "edAreaCm2", "esAreaCm2"],
            "ad": ["areaCm2", "frameId"],
            "vd": ["facPct", "edAreaCm2", "esAreaCm2"],
        }.items()
        for v in [result[k]]
    }


def build_track(folder, args, key):
    case, model, view = folder.relative_to(args.base).parts
    base = Track(folder)
    copies = [Track(args.variants / key[k] / case / model / view) for k in LETTERS]
    for cur in copies:
        for name in (
            "frames",
            "ctrl",
            "settings",
            "sector",
            "polar",
            "device",
            "quality",
        ):
            if cur.d[name] != base.d[name]:
                raise ValueError(f"Adquisición distinta en {case}/{model}/{name}")
        if "Metal" not in cur.d["device"] and (
            "SwiftShader" in cur.d["device"] or "llvmpipe" in cur.d["device"]
        ):
            raise ValueError("La adquisición requiere WebGL2 de hardware")
    crop = atrial_crop(base)
    grays = [t.gray for t in copies]
    stages = []
    frames = []
    checks = []
    for j, stage in enumerate(base.d["viewStages"]):
        indices = beat(base.d, stage)
        if stage["degrees"] != ANGLES[j]:
            raise ValueError("Orden de inclinaciones inesperado")
        stages.append(
            {
                "start": len(frames) / FPS,
                "frames": len(indices),
                "ids": [base.d["frames"][i]["id"] for i in indices],
            }
        )
        frames.extend(indices)
        variants = [base, *copies]
        clinical = dict(
            zip(
                ["original", *LETTERS], [values(t.d["viewStages"][j]) for t in variants]
            )
        )
        wall = []
        for i in indices:
            ys, ref = lateral_edge(base, i)
            _, edges = zip(*(lateral_edge(t, i) for t in variants))
            if not len(ys):
                continue
            px = base.s["pxPerCm"]
            chunk = np.arange(*np.quantile(ys, [0.20, 0.77]).astype(int))
            gaps = {}
            for a, b in itertools.combinations(range(1, 4), 2):
                use = chunk[(edges[a][chunk] >= 0) & (edges[b][chunk] >= 0)]
                if len(use):
                    gaps[LETTERS[a - 1] + LETTERS[b - 1]] = round(
                        float(
                            np.quantile(
                                np.abs(edges[a][use] - edges[b][use]) * (10 / px), 0.90
                            )
                        ),
                        3,
                    )
            wall.append(
                dict(
                    id=base.d["frames"][i]["id"],
                    fase=base.d["frames"][i]["phase"],
                    entrante_mm=[round(indentation(ys, e, px)[0], 3) for e in edges],
                    separacion_p90_mm=gaps,
                )
            )
        checks.append(
            dict(
                caso=case,
                modelo=model,
                etapa=j,
                grados=ANGLES[j],
                mediciones=clinical,
                perfiles=wall,
            )
        )
    stem = case + "-" + model
    track = dict(caso=case, nombre=base.d["title"], modelo=model, etapas=stages)
    for mode, maker in (
        ("detalle", lambda i: sheet(grays, i, crop, detail=True)),
        ("sector", lambda i: sheet(grays, i, crop, detail=False)),
        ("forma", lambda i: drawings(copies, i, crop)),
        ("original", lambda i: original_gray(base, i, crop)),
    ):
        name = stem + "-" + mode + ".mp4"
        encode(args.media / name, (maker(i) for i in frames))
        track[mode] = name
    print(stem, flush=True)
    return track, checks, len(base.d["frames"])


def build(args):
    key = json.loads(args.key.read_text())
    if set(key) != set(LETTERS) or len(set(key.values())) != 3:
        raise ValueError("El orden debe corresponder a tres superficies distintas")
    args.media.mkdir(parents=True, exist_ok=True)
    folders = sorted(args.base.glob("*/*/a4c"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda path: build_track(path, args, key), folders))
    tracks = [t for t, c, n in results]
    checks = [v for t, c, n in results for v in c]
    if len(tracks) != 20 or len(checks) != 80:
        raise ValueError(
            "La ronda requiere diez casos, dos anatomías y cuatro posiciones"
        )
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(args.media.glob("*.mp4"))
    }
    dump(
        args.meta,
        {
            "tracks": tracks,
            "sha256": hashes,
            "controles": checks,
            "cuadros_por_version": sum(n for t, c, n in results),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "variants", "key", "media", "meta"):
        parser.add_argument("--" + name, required=True, type=Path)
    build(parser.parse_args())
