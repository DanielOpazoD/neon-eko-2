"""Compare the distal regurgitant colour mosaic in paired, native Doppler acquisitions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion


def raw_rgb(folder, name):
    with Image.open(folder / name) as frame:
        return np.asarray(frame.convert("RGB"), dtype=np.int16)


def check_pair(a, b, fields):
    for key in fields:
        if a[key] != b[key]:
            raise ValueError(f"Acquisiciones diferentes en {key}")


def blue_region(rgb, off):
    return ((rgb[:, :, 2] - rgb[:, :, 0] > 45) &
            (rgb[:, :, 2] >= rgb[:, :, 1]) &
            (np.max(np.abs(rgb-off), axis=2) >= 22))


def mosaic_pixels(rgb, roi, threshold):
    """Count cyan, green or warm pixels within detectable colour in the distal band."""
    colored = roi & (np.ptp(rgb, axis=2) >= threshold)
    red, green, blue = rgb.transpose(2, 0, 1)
    mosaic = colored & ((red > blue) | (green >= 0.55 * blue))
    return int(mosaic.sum()), int(colored.sum())


def spatial_contrast(images, mask, step):
    """Endpoints and the entire 4-mm segment must stay inside the common blue region."""
    samples = [[], []]
    for axis in (0, 1):
        path = np.lib.stride_tricks.sliding_window_view(mask, step+1, axis=axis).all(axis=-1)
        start, end = [slice(None)] * 2, [slice(None)] * 2
        start[axis], end[axis] = slice(None, -step), slice(step, None)
        for sample, image in zip(samples, images):
            delta = np.abs(image[tuple(start)] - image[tuple(end)]).max(axis=2)
            sample.append(delta[path])
    samples = [np.concatenate(s) for s in samples]
    return len(samples[0]), [float(s.mean()) if len(s) >= 40 else None for s in samples]


def temporal_contrast(images, mask, previous):
    intersect = mask & previous[0]
    n = int(intersect.sum())
    return n, [float(np.abs(a-b).max(axis=2)[intersect].mean()) if n >= 40 else None
               for a, b in zip(images, previous[1])]


def distal_roi(row, shape):
    g = row["geometry"]
    y, x = np.indices(shape)
    dx, dy = (x-g["x"])/g["px"], (y-g["y"])/g["px"]
    s = dx*g["ux"] + dy*g["uy"] - g["off"]*g["un"]
    return (s >= 2.5) & (s <= 5.2) & (dx**2 + dy**2 + g["off"]**2 - s*s < 1.65**2)


def compare(base, candidate, name):
    stations, frames = [], []
    series = {p.relative_to(base) for p in base.glob("*/*/*/serie.json")}
    if series != {p.relative_to(candidate) for p in candidate.glob("*/*/*/serie.json")}:
        raise ValueError("Faltan series emparejadas por caso, anatomía o vista")
    for sub in sorted(series):
        left, right = base/sub, candidate/sub
        a, b = [json.loads(path.read_text()) for path in (left, right)]
        check_pair(a, b, ("id", "anatomy", "view", "probes", "settings", "color", "originalColor", "dt", "device"))
        if len(a["frames"]) != len(b["frames"]):
            raise ValueError("Número de adquisiciones diferente")
        for station in range(4):
            rows = [(x, y) for x, y in zip(a["frames"], b["frames"]) if x["station"] == station]
            if not rows:
                raise ValueError("Falta una posición de sonda")
            common = dict(vista=name, caso=a["id"], anatomia=a["anatomy"], posicion=station, grados=rows[0][0]["angle"])
            changed = 0
            previous = None
            for x, y in rows:
                check_pair(x, y, ("time", "phase", "frame", "beat", "station", "angle", "rr", "geometry", "q", "localSpeed", "localTissue"))
                for k in ("lo", "hi", "rate"):
                    check_pair(x["framing"], y["framing"], (k,))
                if x["rasterHashes"][1] != y["rasterHashes"][1]:
                    raise ValueError(f"El control con la fuente silenciada cambió en {common}")
                if x["rasterHashes"][0] != y["rasterHashes"][0]:
                    changed += 1
                if a["id"] != "aortic-regurgitation-severe" or x["q"] <= 1:
                    previous = None
                    continue
                images = [raw_rgb(f.parent, z["file"]) for f, z in zip((left, right), (x, y))]
                off = raw_rgb(left.parent, x["controlFile"])
                roi = distal_roi(x, off.shape[:2])
                masks = [roi & blue_region(i, off) for i in images]
                mask = binary_erosion(masks[0] & masks[1], iterations=2)
                counts = {}
                for side, rgb in zip(("antes", "despues"), images):
                    source = roi & (np.max(np.abs(rgb-off), axis=2) >= 22)
                    for threshold in (65, 80, 95):
                        patch, color = mosaic_pixels(rgb, source, threshold)
                        counts[f"mosaico_{side}_{threshold}"] = patch
                        counts[f"color_{side}_{threshold}"] = color
                pairs, spatial = spatial_contrast(images, mask, max(1, round(.4*x["geometry"]["px"])))
                nt, temporal = temporal_contrast(images, mask, previous) if previous else (0, [None, None])
                frames.append(dict(**common, cuadro=x["frame"], latido=x["beat"], tiempo_s=x["time"],
                                   fase_ms=round(x["phase"]*x["rr"]*1000), azul_antes=int(masks[0].sum()),
                                   azul_despues=int(masks[1].sum()), pares_4mm=pairs, contraste_antes=spatial[0],
                                   contraste_despues=spatial[1], pixeles_temporales=nt, temporal_antes=temporal[0],
                                   temporal_despues=temporal[1], velocidad_cuello_m_s=x["localSpeed"], **counts))
                previous = (mask, images)
            if changed and a["id"] != "aortic-regurgitation-severe":
                raise ValueError(f"Se modificó un caso sin chorro aórtico en {common}")
            stations.append(dict(**common, adquisiciones=len(rows), cambios=changed, controles_identicos=len(rows)))
    if not stations:
        raise ValueError("Faltan las series de entrada")
    return stations, frames


def save(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("antes", "despues", "salida"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--vista", required=True)
    args = cli.parse_args()
    stations, frames = compare(args.antes, args.despues, args.vista)
    args.salida.mkdir(parents=True, exist_ok=True)
    save(args.salida / (args.vista + "-casos.csv"), stations)
    if frames:
        save(args.salida / (args.vista + "-textura.csv"), frames)
