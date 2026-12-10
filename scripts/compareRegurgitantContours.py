"""Track both visible colour edges across a regurgitant jet against a selected reference cine."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from compareDistalColorTexture import check_pair, distal_roi, mosaic_pixels, raw_rgb

DISTANCES_CM = np.arange(0.5, 4.51, 0.5)
HALF_WINDOW_CM = 2.5
SIDES = ("ref", "antes", "actual")


def sampling_bands(geometry, shape):
    """In-plane distances in cm from the projected orifice, along and normal to the jet."""
    y, x = np.indices(shape)
    dx = (x - geometry["x"]) / geometry["px"]
    dy = (y - geometry["y"]) / geometry["px"]
    ux, uy = geometry["ux"], geometry["uy"]
    length = np.hypot(ux, uy)
    if length < 1e-8:
        return np.zeros_like(dx), [np.zeros_like(dx, dtype=bool)] * len(DISTANCES_CM)
    along = (dx*ux + dy*uy) / length
    across = (-dx*uy + dy*ux) / length
    return across, [(np.abs(along - distance) < 0.13) & (np.abs(across) < HALF_WINDOW_CM)
                    for distance in DISTANCES_CM]


def visible_edges(image, control, across, bands, threshold, pixel_cm):
    source = (np.abs(image-control).max(axis=2) >= 22) & (np.ptp(image, axis=2) >= threshold)
    for band in bands:
        positions = across[source & band]
        if positions.size < 9:
            yield positions.size, None, None
        else:
            low, high = np.percentile(positions, (2, 98))
            if max(abs(low), abs(high)) >= HALF_WINDOW_CM - pixel_cm:
                yield positions.size, None, None
            else:
                yield positions.size, float(low), float(high)


def paired_edges(roots, threshold):
    series_sets = [{f.relative_to(root) for f in root.glob("aortic-regurgitation-severe/*/plax/serie.json")}
                   for root in roots]
    if not series_sets[0] or not all(group == series_sets[0] for group in series_sets):
        raise ValueError("Faltan las tres adquisiciones emparejadas del mismo caso y anatomía")
    for name in sorted(series_sets[0]):
        files = [root/name for root in roots]
        records = [json.loads(f.read_text()) for f in files]
        reference = records[0]
        for record in records[1:]:
            check_pair(reference, record, ("id", "view", "anatomy", "probes", "settings", "color", "device", "dt"))
        for frames in zip(*(s["frames"] for s in records), strict=True):
            ref = frames[0]
            for frame in frames[1:]:
                check_pair(ref, frame, ("station", "time", "frame", "beat", "phase", "angle", "rr", "geometry", "q", "localSpeed"))
                check_pair(ref["framing"], frame["framing"], ("lo", "hi", "rate"))
                if frame["rasterHashes"][1] != ref["rasterHashes"][1]:
                    raise ValueError("El cuadro con la fuente silenciada cambió")
            if ref["q"] <= 1:
                continue
            control = raw_rgb(files[0].parent, ref["controlFile"])
            across, bands = sampling_bands(ref["geometry"], control.shape[:2])
            profiles = [visible_edges(raw_rgb(f.parent, row["file"]), control, across, bands, threshold, 1 / ref["geometry"]["px"])
                        for f, row in zip(files, frames)]
            for distance, *edges in zip(DISTANCES_CM, *profiles):
                row = dict(anatomia=reference["anatomy"], posicion=ref["station"], grados=ref["angle"],
                           cuadro=ref["frame"], latido=ref["beat"], fase_ms=round(1000*ref["phase"]*ref["rr"]),
                           distancia_cm=distance, umbral=threshold)
                _, ref_low, ref_high = edges[0]
                for side, (count, low, high) in zip(SIDES, edges):
                    row[f"pixeles_{side}"] = count
                    row[f"borde_1_{side}_cm"] = low
                    row[f"borde_2_{side}_cm"] = high
                    row[f"ancho_{side}_cm"] = high - low if low is not None else None
                    if side != "ref":
                        row[f"error_{side}_mm"] = (5 * (abs(low-ref_low) + abs(high-ref_high))
                                                   if low is not None and ref_low is not None else None)
                yield row


def opening(rows, side, start, stop):
    """Angle between both edge fits in the image plane. A clipped band invalidates the fit."""
    segment = [r for r in rows if start <= r["distancia_cm"] <= stop]
    if any(r[f"ancho_{side}_cm"] is None for r in segment):
        return None
    x = np.array([r["distancia_cm"] for r in segment])
    slopes = [np.polyfit(x, [r[f"borde_{i}_{side}_cm"] for r in segment], 1)[0] for i in (1, 2)]
    return float(np.degrees(np.arctan(slopes[1]) - np.arctan(slopes[0])))


def bend_by_frame(rows):
    by_frame = defaultdict(list)
    for row in rows:
        by_frame[row["anatomia"], row["posicion"], row["cuadro"]].append(row)
    for bands in by_frame.values():
        result = {k: bands[0][k] for k in ("anatomia", "posicion", "grados", "cuadro", "latido", "fase_ms", "umbral")}
        for side in SIDES:
            near = opening(bands, side, 0.5, 2)
            far = opening(bands, side, 2, 4)
            result[f"proximal_{side}"] = near
            result[f"distal_{side}"] = far
            result[f"cambio_{side}"] = far - near if near is not None and far is not None else None
        for side in ("antes", "actual"):
            ref, value = result["cambio_ref"], result[f"cambio_{side}"]
            result[f"error_{side}_grados"] = abs(ref - value) if ref is not None and value is not None else None
        yield result


def verify_rodero_center(angles):
    # This is a regression for the selected wide PLAX, not a diagnostic cutoff for AR.
    for station in (0, 3):
        central = [r for r in angles if r["anatomia"] == "rodero" and r["posicion"] == station]
        reference = [r for r in central if r["cambio_ref"] is not None]
        valid = [r for r in reference if r["error_actual_grados"] is not None]
        if len(reference) < 8 or len(valid) < 0.9 * len(reference):
            raise ValueError(f"Cobertura insuficiente de los bordes en la posición {station}")
        if np.median([r["error_actual_grados"] for r in valid]) > 12:
            raise ValueError(f"Persiste el quiebre del contorno durante el cine en la posición {station}")
        if station == 0:
            target = next((r for r in central if r["fase_ms"] == 707), None)
            if target is None or target["error_actual_grados"] is None or target["error_actual_grados"] > 10:
                raise ValueError("Persiste el quiebre del contorno a 707 ms o falta la imagen")
            for region in ("proximal", "distal"):
                if abs(target[region+"_ref"] - target[region+"_actual"]) > 12:
                    raise ValueError(f"Apertura {region} fuera de la referencia a 707 ms")


def verify_distal_mosaic(roots, threshold):
    fractions = []
    for root in roots:
        folder = root / "aortic-regurgitation-severe/rodero/plax"
        frames = json.loads((folder / "serie.json").read_text())["frames"]
        row = next(r for r in frames if r["station"] == 0 and round(1000 * r["phase"] * r["rr"]) == 707)
        image, control = (raw_rgb(folder, row[key]) for key in ("file", "controlFile"))
        mask = distal_roi(row, image.shape[:2]) & (np.abs(image - control).max(axis=2) >= 22)
        mosaic, visible = mosaic_pixels(image, mask, threshold)
        if not visible:
            raise ValueError("Falta color distal a 707 ms")
        fractions.append(mosaic / visible)
    reference, before, current = fractions
    if abs(reference - current) > abs(reference - before) + 0.025:
        raise ValueError("El mosaico distal se aleja de la referencia elegida a 707 ms")


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("referencia", "antes", "actual", "salida"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--umbral", type=int, default=65, choices=range(1, 256), metavar="1–255")
    parser.add_argument("--verificar", action="store_true", help="Comprobar el contorno de referencia de Rodero en el centro y al volver")
    args = parser.parse_args()
    roots = [args.referencia, args.antes, args.actual]
    rows = list(paired_edges(roots, args.umbral))
    if not rows:
        raise ValueError("Faltan cuadros con regurgitación")
    angles = list(bend_by_frame(rows))
    save(args.salida, rows)
    save(args.salida.with_name(args.salida.stem + "-angulos.csv"), angles)
    if args.verificar:
        verify_rodero_center(angles)
        verify_distal_mosaic(roots, args.umbral)


if __name__ == "__main__":
    main()
