"""Pair a complete beat from two real PW recordings by cardiac phase (Pillow, ffmpeg)."""
import argparse
import json
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def recorded_beat(directory):
    data = json.loads((directory / "medicion.json").read_text())
    rows = data["rows"]
    periods = defaultdict(list)
    for u, v in zip(rows, rows[1:]):
        if u["beat"] == v["beat"] and v["phase"] > u["phase"]:
            periods[u["beat"]].append((v["time"] - u["time"]) / (v["phase"] - u["phase"]))
    rr = statistics.median(x for group in periods.values() for x in group)
    times = data.get("images")
    if times is None:  # Older captures used the same RR/18 export cadence without a timestamp manifest.
        times = []
        for row in rows:
            period = statistics.median(periods.get(row["beat"], [rr]))
            if not times or row["time"] - times[-1] > period / 18:
                times.append(row["time"])
    files = sorted(directory.glob("cine-*.jpg"))
    if len(files) != len(times):
        raise ValueError(f"Los fotogramas y los tiempos difieren en {directory}")
    by_time = {row["time"]: row for row in rows}
    full_beats = {row["beat"] for row in rows if rows[0]["beat"] < row["beat"] < rows[-1]["beat"]}
    frames = defaultdict(list)
    for file, time in zip(files, times):
        row = by_time[time]
        if row["beat"] in full_beats:
            frames[row["beat"]].append((row["phase"], file))
    beat = max(frames, key=lambda b: frames[b][-1][0] - frames[b][0][0])
    return data, frames[beat], statistics.median(periods[beat])


def image_at(frames, phase):
    _, path = min(frames, key=lambda f: abs(f[0] - phase))
    with Image.open(path) as source:
        return source.convert("RGB")


def pair(first, second, font):
    panel = Image.new("RGB", (1680, 456), (11, 17, 23))
    draw = ImageDraw.Draw(panel)
    for x, title, frame in [(0, "Antes", first), (840, "Después", second)]:
        draw.text((x + 14, 7), title, font=font, fill="white")
        panel.paste(frame, (x, 35))
    return panel


def export(before, after, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for face in ["Arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]:
        try:
            font = ImageFont.truetype(face, 19)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default(size=19)
    examples = ["normal-excellent-window", "hfref-severe-mr", "hocm-sam"]
    gallery = {}
    for record in sorted(after.glob("*/*/medicion.json")):
        acquisition = record.parent.relative_to(after)
        _, left, _ = recorded_beat(before / acquisition)
        info, right, rr = recorded_beat(record.parent)
        name = "-".join(acquisition.parts)
        command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "1680x456", "-r", str(24 / rr), "-i", "pipe:0", "-c:v", "libx264",
                   "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination / (name + ".mp4"))]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for i in range(24):
                phase = (i + 0.5) / 24
                encoder.stdin.write(pair(image_at(left, phase), image_at(right, phase), font).tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"ffmpeg falló en {name}")
        if info["anatomy"] == "rodero" and info["id"] in examples:
            marks = info["acquisition"]["phaseMarks"]
            phase = (marks["ejectionStart"] + marks["ejectionEnd"]) / 2
            gallery[info["id"]] = pair(image_at(left, phase), image_at(right, phase), font)
    if all(case in gallery for case in examples):
        panel = Image.new("RGB", (1344, 365 * len(examples)), (11, 17, 23))
        for i, case in enumerate(examples):
            panel.paste(gallery[case].resize((1344, 365), Image.Resampling.LANCZOS), (0, 365 * i))
        panel.save(destination / "rodero-eyeccion.jpg", quality=88)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ["before", "after", "destination"]:
        parser.add_argument(path, type=Path)
    args = parser.parse_args()
    export(args.before, args.after, args.destination)
