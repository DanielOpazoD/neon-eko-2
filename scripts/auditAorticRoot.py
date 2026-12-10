"""Compare matched, native PSAX-AV B-mode cine and its co-acquired tissue map."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from atrialCapture import Track, largest
from auditRvFreeWall import beat_indices


def silhouette(labels, scale):
    mask = (labels == 17) | (labels == 15)  # Outer root, including the aortic cusps.
    # A narrow acoustic shadow can split the same root into two islands. Connect it
    # for component selection only; unsupported pixels are excluded from the area.
    region = largest(ndimage.binary_closing(mask, iterations=2)) & mask
    y, x = np.nonzero(region)
    if len(y) < 40:
        return None
    return dict(area=round(len(y) / scale**2, 3), height=round(np.ptp(y) / scale, 3),
                width=round(np.ptp(x) / scale, 3))


def strip(left, right, caption):
    h, w = left.shape
    image = Image.new("RGB", (2 * w, h + 36), "#111e28")
    image.paste(Image.fromarray(left), (0, 36))
    image.paste(Image.fromarray(right), (w, 36))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=17)
    for label, x in (("Antes", 12), ("Después", w + 12)):
        draw.text((x, 8), label + "   ·   " + caption, fill="white", font=font)
    return image


def encode(path, images):
    w, h = images[0].size
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{w}x{h}", "-r", "15", "-i", "-", "-an", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags",
                    "+faststart", str(path)], input=b"".join(im.tobytes() for im in images), check=True)


def compare(before, after, output):
    rows = []
    for meta in sorted(before.glob("*/*/psax-av/captura.json")):
        rel = meta.parent.relative_to(before)
        a, b = Track(before / rel), Track(after / rel)
        for key in ("id", "anatomy", "view", "frames", "ctrl", "settings", "sector", "polar",
                    "backend", "device", "viewStages", "quality"):
            if a.d[key] != b.d[key]:
                raise ValueError(f"Adquisiciones diferentes en {rel} ({key})")
        if "Metal" not in a.d["device"] or a.d["depth"] != 16:
            raise ValueError(f"Se esperaba la adquisición de referencia en {rel}")
        folder = output / rel
        folder.mkdir(parents=True, exist_ok=True)
        running = []
        for stage_num, stage in enumerate(a.d["viewStages"]):
            ids = beat_indices(a.d, stage)
            series = []
            images = []
            for i in ids:
                f = a.d["frames"][i]
                caption = f"{stage['degrees']:+}°  ·  {f['phase']*100:.0f}% del ciclo  ·  cuadro {f['id']}"
                images.append(strip(a.gray[i], b.gray[i], caption))
                base = silhouette(a.labels[i], a.s["pxPerCm"])
                final = silhouette(b.labels[i], b.s["pxPerCm"])
                series.append(dict(frame=f["id"], phase=f["phase"], before=base, after=final))
            running.extend(images)
            ed = min(series, key=lambda f: min(f["phase"], 1 - f["phase"]))
            late = min(series, key=lambda f: abs(f["phase"] - a.d["frames"][ids[0]]["phaseMarks"]["endSystole"]))
            rows.append(dict(case=a.d["id"], anatomy=a.d["anatomy"], stage=stage_num,
                             degrees=stage["degrees"], frames=series, ed=ed["frame"], es=late["frame"],
                             samePixels=all(np.array_equal(a.gray[i], b.gray[i]) for i in ids),
                             sameLabels=all(np.array_equal(a.polar[i], b.polar[i]) for i in ids)))
            if stage_num == 0:
                encode(folder / "centro.mp4", images)
                images[series.index(late)].save(folder / "telesistole.jpg", quality=95)
        encode(folder / "inclinaciones.mp4", running)
    if len(rows) != 80:
        raise ValueError(f"Se esperaban 10 casos × 2 anatomías × 4 posiciones, se obtuvieron {len(rows)}")
    (output / "medidas.json").write_text(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        arg.add_argument(name, type=Path)
    args = arg.parse_args()
    compare(args.before, args.after, args.output)
