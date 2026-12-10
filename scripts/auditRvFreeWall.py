"""Compare the moving RV free wall against the co-acquired B-mode tissue map on identical beats."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from atrialCapture import Track, largest


def xy(mask):
    y, x = np.nonzero(mask)
    return np.column_stack((x, y))


def landmarks(labels):
    cavity = largest(
        np.isin(labels, (7, 36, 41))
    )  # Compact border includes moderator band and RV papillary.
    blood = xy(cavity)
    lv = xy(labels == 1)
    if len(blood) < 30 or len(lv) < 20:
        return None
    hinge = xy(labels == 34)
    resolved = len(hinge) >= 3 and np.ptp(hinge[:, 0]) >= 6
    valve = hinge if resolved else xy(labels == 16)
    if len(valve) < 3:
        valve = blood[blood[:, 1] >= np.quantile(blood[:, 1], 0.95)]
    apex = blood[blood[:, 1] <= np.quantile(blood[:, 1], 0.018)].mean(axis=0)
    base = (np.quantile(valve, 0.08, axis=0) + np.quantile(valve, 0.92, axis=0)) / 2
    if np.linalg.norm(base - apex) < 15:
        return None
    return blood, hinge if resolved else None, apex, base, lv.mean(axis=0)


def reference_axes(labels):
    marks = landmarks(labels)
    if marks is None:
        return None
    rv, _, apex, base, lv = marks
    long = (base - apex) / np.linalg.norm(base - apex)
    across = np.array([long[1], -long[0]])
    if (lv - rv.mean(axis=0)) @ across < 0:
        across = -across
    return long, across


def wall_gap(components, component_ids, wall_pixels, body_id, hinge):
    """Widest interruption on the most continuous path from compact myocardium to the hinge, in pixels."""
    # A tiny interruption halfway along a long basal segment can put the main
    # component far from the hinge even if myocardium still touches the valve.
    # Traverse neighbouring RV wall fragments in order of their separation.
    groups = {n: wall_pixels[component_ids == n] for n in range(1, components + 1)}
    anchor = np.asarray([hinge])
    reached = groups.pop(body_id)
    gap = 0.0
    remaining = {k: np.inf for k, points in groups.items() if len(points)}
    to_hinge = np.inf
    while True:
        tree = cKDTree(reached)
        to_hinge = min(to_hinge, float(tree.query(anchor)[0][0]))
        for k in remaining:
            remaining[k] = min(remaining[k], float(tree.query(groups[k])[0].min()))
        closest = min(remaining, key=remaining.get) if remaining else None
        if closest is None or to_hinge <= remaining[closest]:
            return max(gap, to_hinge)
        gap = max(gap, remaining.pop(closest))
        reached = groups[closest]


def read_wall(labels, axes, scale):
    marks = landmarks(labels)
    if marks is None or axes is None:
        return {}
    body, hinge, apex, base, _ = marks
    long, across = axes
    stations = body @ long
    lateral = body @ across
    z0, z1 = apex @ long, base @ long
    result = {}
    for name, fraction in [
        ("apical", 0.30),
        ("media", 0.50),
        ("basal", 0.72),
        ("subanular", 0.84),
    ]:
        z = z0 + fraction * (z1 - z0)
        chords = []
        for offset in (-2, -1, 0, 1, 2):
            section = lateral[np.abs(stations - z - offset) <= 0.65]
            if len(section) >= 2:
                chords.append((section.min(), section.max()))
        if chords:
            free, septum = np.median(chords, axis=0) / scale
            result[name] = float(free)
            result["septo_" + name] = float(septum)
    if hinge is None:
        return result
    t = hinge @ across
    leaflet = xy(labels == 16) @ across
    if len(leaflet) >= 4:
        near, far = np.quantile(leaflet, (0.1, 0.9))
        if np.quantile(t, 0.1) > near + 0.18 * (far - near) or np.ptp(t) < 0.55 * (
            far - near
        ):
            return (
                result  # The acquisition samples only the septal part of the annulus.
            )
    lateral_pixels = hinge[t <= np.quantile(t, 0.12)]
    median = np.median(lateral_pixels, axis=0)
    lateral_hinge = lateral_pixels[
        np.argmin(np.linalg.norm(lateral_pixels - median, axis=1))
    ]
    result["anillo"] = float(lateral_hinge @ long / scale)
    # Choose the free-wall component continuing through the ventricular body rather than a
    # disconnected fragment at the valve. Allow a single display pixel of raster discontinuity.
    active = labels == 8
    box = nd.find_objects(active.astype(np.uint8))
    if box:
        rows, cols = box[0]
        wall = active[rows, cols]
        components, count = nd.label(
            nd.binary_closing(np.pad(wall, 2), iterations=1)[2:-2, 2:-2],
            structure=np.ones((3, 3), dtype=bool),
        )
        local = xy(wall)
        coords = local + [cols.start, rows.start]
        position = coords @ long
        central = (position > z0 + 0.2 * (z1 - z0)) & (position < z0 + 0.8 * (z1 - z0))
        ids = components[local[:, 1], local[:, 0]]
        if count and np.any(central & (ids > 0)):
            votes = np.bincount(ids[central & (ids > 0)], minlength=count + 1)
            body_id = np.argmax(votes)
            attached = coords[ids == body_id]
            result["distancia_anillo"] = float(
                np.min(np.linalg.norm(attached - lateral_hinge, axis=1)) / scale
            )
            result["salto_pared_anillo"] = (
                wall_gap(count, ids, coords, body_id, lateral_hinge) / scale
            )
    return result


def beat_indices(meta, stage):
    f = meta["frames"]
    spans = []
    for i in range(stage["first"], stage["last"] + 1):
        if i == stage["first"] or f[i]["beat"] != f[i - 1]["beat"]:
            spans.append([])
        spans[-1].append(i)
    assert len(spans) >= 3
    return spans[1]


def compare(before, after):
    a, b = before.d, after.d
    for key in (
        "device",
        "settings",
        "sector",
        "polar",
        "ctrl",
        "frames",
        "view",
        "anatomy",
        "id",
        "quality",
        "backend",
    ):
        assert a[key] == b[key], (a["id"], key)
    for acquisition in (a, b):
        stages = acquisition["viewStages"]
        assert [s["degrees"] for s in stages] == [0, 4, -4, 0]
        frames = acquisition["frames"]
        assert (
            frames[stages[0]["first"]]["probe"] == frames[stages[-1]["last"]]["probe"]
        )
    scale = a["sector"]["pxPerCm"]
    rows, phases = [], []
    for k, (s, t) in enumerate(zip(a["viewStages"], b["viewStages"])):
        assert all(s[q] == t[q] for q in ("first", "last", "degrees"))
        ids = beat_indices(a, s)
        assert all(
            a["frames"][i]["probe"] == a["frames"][s["first"]]["probe"] for i in ids
        )
        ed = ids[0]
        es = min(
            ids,
            key=lambda i: abs(
                a["frames"][i]["phase"] - a["frames"][i]["phaseMarks"]["endSystole"]
            ),
        )
        axes = reference_axes(before.labels[ed])
        row = dict(
            caso=a["id"],
            anatomia=a["anatomy"],
            vista=a["view"],
            estacion=k,
            tilt=s["degrees"],
            cuadroTD=a["frames"][ed]["id"],
            cuadroTS=a["frames"][es]["id"],
            cuadros=len(ids),
        )
        for suffix, track, stage in [("antes", before, s), ("despues", after, t)]:
            measures = {i: read_wall(track.labels[i], axes, scale) for i in ids}
            base, end = measures[ed], measures[es]
            for key in (
                "basal",
                "media",
                "apical",
                "subanular",
                "septo_media",
                "septo_basal",
                "anillo",
            ):
                if key in base and key in end:
                    row[key + "_" + suffix + "_mm"] = round(
                        10 * (end[key] - base[key]), 3
                    )
            for label, n in [("TD", ed), ("TS", es)]:
                for key in ("distancia_anillo", "salto_pared_anillo"):
                    if key in measures[n]:
                        row[key + "_" + label + "_" + suffix + "_mm"] = round(
                            10 * measures[n][key], 3
                        )
            result = stage["result"]["vd"]
            row["FAC_" + suffix] = (
                round(result["facPct"], 3) if result["ok"] else result["reason"]
            )
            for label in ("ed", "es"):
                row[label + "Area_" + suffix] = (
                    round(result[label + "AreaCm2"], 3) if result["ok"] else ""
                )
                row[label + "CuadroFAC_" + suffix] = (
                    result[label]["frameId"] if result["ok"] else ""
                )
            for i, sample in measures.items():
                phases.append(
                    dict(
                        caso=a["id"],
                        anatomia=a["anatomy"],
                        vista=a["view"],
                        estacion=k,
                        tilt=s["degrees"],
                        version=suffix,
                        cuadro=a["frames"][i]["id"],
                        fase=round(a["frames"][i]["phase"], 5),
                        **{key: round(v, 5) for key, v in sample.items()},
                    )
                )
        rows.append(row)
    if a["anatomy"] == "analytic":
        assert np.array_equal(before.gray, after.gray) and np.array_equal(
            before.polar, after.polar
        )
    return rows, phases


def save_csv(path, rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    rows, frames = [], []
    count = 0
    captures = {
        f.parent.relative_to(args.after) for f in args.after.glob("*/*/*/captura.json")
    }
    baseline = {
        f.parent.relative_to(args.before)
        for f in args.before.glob("*/*/*/captura.json")
    }
    if captures != baseline:
        parser.error(
            f"Adquisiciones sin pareja: {sorted(str(p) for p in captures ^ baseline)}"
        )
    for rel in sorted(captures):
        a, b = Track(args.before / rel), Track(args.after / rel)
        r, h = compare(a, b)
        rows.extend(r)
        frames.extend(h)
        count += len(a.d["frames"])
    if not rows:
        parser.error("No se encontraron adquisiciones emparejadas")
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "movimiento.csv", rows)
    save_csv(args.output / "latidos.csv", frames)
    print(f"{len(rows)} posiciones y {count} cuadros emparejados.")
