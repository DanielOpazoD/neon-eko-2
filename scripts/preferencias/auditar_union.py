"""Check the septal side of the real B-mode cine and its co-acquired tissue section."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from cines_ai import Track, atrial_crop, beat, dump
from atrialCapture import largest


def septal_edge(gray, mask, spacing):
    mask = largest(mask)
    yy, xx = np.nonzero(mask)
    if yy.size < 30:
        return np.empty((0, 2)), None
    lo, hi = np.quantile(yy, [.015, .985])
    y = np.arange(int(lo) + 1, int(hi))
    y = y[mask[y].any(axis=1)]
    if len(y) < 6:
        return np.empty((0, 2)), None
    x = ndi.gaussian_filter1d(mask[y].argmax(axis=1).astype(float), 1.3)
    slope = np.gradient(x, y)
    use = (y > lo + .24 * (hi - lo)) & (y < lo + .85 * (hi - lo))
    x, y, slope = x[use], y[use], slope[use]
    # In unflipped A4C the chamber lies to the right. Compare local wall and
    # neighbouring blood on opposite sides of its endocardium along the normal.
    nx = 1 / np.hypot(1, slope)
    ny = -slope * nx
    def sample(offset):
        return ndi.map_coordinates(gray, [y + offset / spacing * ny, x + offset / spacing * nx],
                                   order=1, mode="nearest", output=np.float32)
    wall = np.mean([sample(d) for d in (-1.65, -1.0, -.45)], axis=0)
    blood = np.mean([sample(d) for d in (2.4, 3.2, 4.0)], axis=0)
    edge = mask & ~ndi.binary_erosion(mask)
    ey, ex = np.nonzero(edge)
    keep = (ey > lo + .23 * (hi - lo)) & (ex < np.median(xx) + 4)
    points = np.column_stack((ey[keep], ex[keep])) * spacing
    return points, round(float(np.median(wall - blood)), 2) if len(wall) else None


def audit(baseline, variants, control, order):
    result = []
    for folder in sorted(baseline.glob("*/*/a4c")):
        rel = folder.relative_to(baseline)
        base = Track(folder)
        check = Track(control / rel)
        if not np.array_equal(base.gray, check.gray) or not np.array_equal(base.polar, check.polar):
            raise ValueError(f"La repetición de la referencia difiere en {rel}")
        source = {"original": base, **{k: Track(variants / name / rel) for k, name in order.items()}}
        if base.s["invertLR"] or not base.d["device"] or any(
            base.d[key] != t.d[key] for t in [check, *source.values()]
            for key in ("sector", "settings", "frames", "ctrl", "quality", "device", "polar")
        ):
            raise ValueError(f"Plano, adquisición o fase incongruente en {rel}")
        model = rel.parts[1]
        if model == "analytic" and any(not np.array_equal(t.polar, base.polar) or
                                       not np.array_equal(t.gray, base.gray) for t in source.values()):
            raise ValueError(f"Cambió el control de la anatomía analítica en {rel}")
        x0, y0, x1, y1 = atrial_crop(base)
        region = (slice(y0, y1), slice(x0, x1))
        spacing = 10 / base.s["pxPerCm"]
        stages = []
        for stage in base.d["viewStages"]:
            frames = []
            for i in beat(base.d, stage):
                edges, contrast = {}, {}
                for k, t in source.items():
                    edges[k], contrast[k] = septal_edge(t.gray[i][region], t.labels[i][region] == 9, spacing)
                separations = {}
                for k, j in itertools.combinations(order, 2):
                    p, q = edges[k], edges[j]
                    if len(p) and len(q):
                        distance = np.r_[cKDTree(p).query(q)[0], cKDTree(q).query(p)[0]]
                        separations[k + j] = round(float(np.quantile(distance, .90)), 2)
                    else:
                        separations[k + j] = None
                f = base.d["frames"][i]
                frames.append(dict(cuadro=f["id"], fase=f["phase"], pared_menos_sangre=contrast,
                                   separacion_p90_mm=separations))
            stages.append(dict(grados=stage["degrees"], cuadros=frames))
        result.append(dict(caso=rel.parts[0], modelo=model, dispositivo=base.d["device"],
                           cuadros_adquiridos=len(base.gray), etapas=stages))
    if len(result) != 20 or any([s["grados"] for s in r["etapas"]] != [0, 4, -4, 0] for r in result):
        raise ValueError("La auditoría requiere ambas anatomías, diez casos y regreso al centro")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("referencia", "variantes", "control", "orden", "salida"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    dump(args.salida, audit(args.referencia, args.variantes, args.control, json.loads(args.orden.read_text())))
