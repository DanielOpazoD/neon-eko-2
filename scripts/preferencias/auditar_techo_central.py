"""Measure the visible septal–roof muscle on matched B-mode frames, preserving the venous opening."""

import argparse
import itertools
import json
from pathlib import Path

import contourpy
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from cines_ai import Track, atrial_crop, beat, dump
from atrialCapture import largest


def muscle_arc(gray, tissue, spacing):
    """Follow the inferoseptal arc in screen coordinates for a non-inverted A4C."""
    mask = largest(tissue == 9)
    if mask.sum() < 30:
        return None, np.empty((0, 2))
    level = ndi.gaussian_filter(mask.astype(float), 0.9)
    contours = contourpy.contour_generator(z=level).lines(0.5)
    if not contours:
        return None, np.empty((0, 2))
    line = max(contours, key=len)
    cx, cy = np.mean(np.where(mask)[::-1], axis=1)
    angle = np.rad2deg(np.arctan2(line[:, 1] - cy, line[:, 0] - cx)) % 360
    # Start outside the arc so a closed path is not split at the native seam.
    outside = np.flatnonzero(angle < 85)
    if not len(outside):
        return None, np.empty((0, 2))
    line, angle = np.roll(line, -outside[0], axis=0), np.roll(angle, -outside[0])
    runs = [
        line[list(g)]
        for use, g in itertools.groupby(
            range(len(line)), lambda i: 85 <= angle[i] <= 193
        )
        if use
    ]
    if not runs or len(max(runs, key=len)) < 4:
        return None, np.empty((0, 2))
    seg = max(runs, key=len)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))] * spacing
    step = 0.5
    axis = np.arange(0, length[-1], step)
    points = np.stack([np.interp(axis, length, seg[:, k]) for k in (1, 0)])
    distance = ndi.distance_transform_edt(~mask) - ndi.distance_transform_edt(mask)
    gy, gx = np.gradient(ndi.gaussian_filter(distance, 1.25))

    def interp(field, coords, order=1):
        return ndi.map_coordinates(
            field, coords, order=order, mode="nearest", prefilter=False
        )

    normal = np.stack([interp(g, points) for g in (gy, gx)])
    normal /= np.maximum(np.linalg.norm(normal, axis=0), 1.0e-4)
    off = np.arange(-3.5, 2.76, 0.25)
    coords = points[:, None, :] + normal[:, None, :] * (off[None, :, None] / spacing)
    ids = interp(tissue, coords, 0)
    bmode = interp(gray.astype(float), coords)
    wall = (off[:, None] >= -0.35) & np.isin(ids, (10, 31))
    blood = (off[:, None] <= -1.75) & (ids == 9)
    ostium = np.any((np.abs(off[:, None]) <= 1.75) & (ids == 38), axis=0)
    valid = wall.any(axis=0) & blood.any(axis=0) & ~ostium
    contrast = np.zeros(len(axis))
    if not valid.any():
        return None, points.T * spacing
    contrast[valid] = np.nanpercentile(
        np.where(wall[:, valid], bmode[:, valid], np.nan), 70, axis=0
    ) - np.nanmedian(np.where(blood[:, valid], bmode[:, valid], np.nan), axis=0)
    weight = ndi.gaussian_filter1d(valid.astype(float), 1.5)
    filtered = ndi.gaussian_filter1d(contrast, 1.5) / np.maximum(weight, 0.00001)
    weak = (filtered < 12) & valid
    longest = (
        max(
            (len(list(group)) for flag, group in itertools.groupby(weak) if flag),
            default=0,
        )
        * step
    )
    return dict(
        arco_mm=round(len(axis) * step, 2),
        musculo_evaluable_mm=round(valid.sum() * step, 2),
        ostio_excluido_mm=round(ostium.sum() * step, 2),
        contraste_pared_sangre=round(float(np.median(filtered[valid])), 2),
        tramo_tenue_max_mm=round(longest, 2),
    ), points.T * spacing


def compare(base, variants, order, repeated, single=None):
    rows = []
    for folder in sorted(base.glob("*/*/a4c")):
        rel = folder.relative_to(base)
        if single and rel.parts[:2] != tuple(single):
            continue
        template = Track(folder)
        previous = Track(repeated / rel)
        if not np.array_equal(previous.gray, template.gray) or not np.array_equal(
            previous.polar, template.polar
        ):
            raise ValueError(f"La referencia elegida difiere en {rel}")
        source = {
            "original": template,
            **{k: Track(variants / n / rel) for k, n in order.items()},
        }
        for t in source.values():
            if any(
                t.d[key] != template.d[key]
                for key in (
                    "device",
                    "ctrl",
                    "frames",
                    "polar",
                    "sector",
                    "quality",
                    "settings",
                )
            ):
                raise ValueError(f"Adquisición no emparejada en {rel}")
            if "Metal" not in t.d["device"] or t.s["invertLR"]:
                raise ValueError(f"GPU o convención de pantalla inesperada en {rel}")
            if rel.parts[1] == "analytic" and (
                not np.array_equal(t.gray, template.gray)
                or not np.array_equal(t.polar, template.polar)
            ):
                raise ValueError(f"Cambió el control analítico en {rel}")
        x, y, X, Y = atrial_crop(template)
        crop = np.s_[y:Y, x:X]
        stages = []
        for stage in template.d["viewStages"]:
            frames = []
            for i in beat(template.d, stage):
                measures, edges = {}, {}
                for name, t in source.items():
                    measures[name], edges[name] = muscle_arc(
                        t.gray[i][crop], t.labels[i][crop], 10 / t.s["pxPerCm"]
                    )
                gaps = {}
                for a, b in itertools.combinations(order, 2):
                    u, v = edges[a], edges[b]
                    if len(u) and len(v):
                        gaps[a + b] = round(
                            float(
                                np.percentile(
                                    np.r_[
                                        cKDTree(u).query(v)[0], cKDTree(v).query(u)[0]
                                    ],
                                    90,
                                )
                            ),
                            2,
                        )
                frame = template.d["frames"][i]
                frames.append(
                    dict(
                        id=frame["id"],
                        fase=frame["phase"],
                        medidas=measures,
                        separaciones_p90_mm=gaps,
                    )
                )
            stages.append(dict(grados=stage["degrees"], cuadros=frames))
        rows.append(
            dict(
                caso=rel.parts[0],
                modelo=rel.parts[1],
                dispositivo=template.d["device"],
                adquiridos=len(template.gray),
                etapas=stages,
            )
        )
    if not single and (
        len(rows) != 20
        or any([e["grados"] for e in row["etapas"]] != [0, 4, -4, 0] for row in rows)
    ):
        raise ValueError("Matriz de verificación incompleta")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("referencia", "variantes", "orden", "repeticion", "salida"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--serie", nargs=2)
    args = cli.parse_args()
    dump(
        args.salida,
        compare(
            args.referencia,
            args.variantes,
            json.loads(args.orden.read_text()),
            args.repeticion,
            args.serie,
        ),
    )
