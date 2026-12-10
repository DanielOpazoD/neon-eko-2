"""Measure the displayed cines in physical units and export reproducible examples for the ten cases."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd


class Cine:
    def __init__(self, path):
        self.path = path
        self.data = json.loads((path / "cine.json").read_text())
        self.frames = self.data["frames"]
        p, s = self.data["spec"], self.data["sector"]
        self.ppc = s["pxPerCm"]
        l, n = p["lines"], p["samples"]
        self.raw = np.frombuffer(
            gzip.decompress((path / "etiquetas.gz").read_bytes()), dtype=np.uint8
        ).reshape(-1, l, n)
        self.geometry = (
            json.loads((path / "geometria.json").read_text())
            if (path / "geometria.json").exists()
            else []
        )
        yy, xx = np.indices((s["height"], s["width"]))
        x = (xx - s["apexX"]) / self.ppc * (-1 if s["invertLR"] else 1)
        y = (yy - s["apexY"]) / self.ppc
        li = np.floor((np.arctan2(x, y) / p["sectorRad"] + 0.5) * l).astype(int)
        ri = np.floor(np.hypot(x, y) / p["depthCm"] * n).astype(int)
        self.valid = (li >= 0) & (li < l) & (ri >= 0) & (ri < n)
        self.li, self.ri = li.clip(0, l - 1), ri.clip(0, n - 1)

    def cart(self, polar):
        return np.where(self.valid, polar[self.li, self.ri], 0)

    def image(self, index):
        return Image.open(self.path / f"{index}.jpg").convert("RGB")

    def near(self, phase, tilt=0):
        return min(
            (i for i, f in enumerate(self.frames) if f["tilt"] == tilt),
            key=lambda i: abs((self.frames[i]["phase"] - phase + 0.5) % 1 - 0.5),
        )


def largest(mask):
    components, n = nd.label(mask)
    return (
        components == (1 + np.bincount(components.ravel())[1:].argmax()) if n else mask
    )


def eccentricity(cine, i):
    lab = cine.cart(cine.raw[i])
    cavity = nd.binary_fill_holes(largest((lab == 1) | (lab == 20)))
    rv = largest(lab == 7)
    if cavity.sum() < 75 or rv.sum() < 12:
        return None
    cy, cx = nd.center_of_mass(cavity)
    if cine.geometry:
        g = cine.geometry[i]
        # Standard short axis has its septal-normal diameter in the plane containing the LV long axis
        # and the septal radial direction. This axis is independent of the RV's variable outline.
        axis = np.array(
            [
                g["septalDirection"]["x"] - g["origin"]["x"],
                g["septalDirection"]["y"] - g["origin"]["y"],
            ]
        )
    else:
        ry, rx = nd.center_of_mass(rv)
        axis = np.array([rx - cx, ry - cy])
    axis /= np.linalg.norm(axis)
    cross = np.array([-axis[1], axis[0]])

    def chord(direction):
        ts = np.arange(-7 * cine.ppc, 7 * cine.ppc, 0.15)

        def limits(offset):
            xy = (
                np.array([cx, cy])[:, None]
                + direction[:, None] * ts
                + np.array([-direction[1], direction[0]])[:, None] * offset
            )
            vals = (
                nd.map_coordinates(
                    cavity.astype(float), xy[::-1], order=1, mode="constant"
                )
                >= 0.5
            )
            mid = len(ts) // 2
            if not vals[mid]:
                return None
            left, right = np.flatnonzero(~vals[:mid]), np.flatnonzero(~vals[mid:])
            return (
                (ts[left[-1] + 1], ts[mid + right[0] - 1])
                if len(left) and len(right)
                else None
            )

        pairs = [res for k in [-1, 0, 1] if (res := limits(k)) is not None]
        if not pairs:
            return None
        lo, hi = np.median(pairs, axis=0)
        return float(hi - lo), [
            (np.array([cx, cy]) + direction * t).tolist() for t in (lo, hi)
        ]

    normal, parallel = chord(axis), chord(cross)
    if normal is None or parallel is None:
        return None
    return {
        "ei": round(parallel[0] / normal[0], 3),
        "normal": normal[1],
        "parallel": parallel[1],
    }


def verify(c):
    d = c.data
    if d["group"] == "cava":
        measures = d["measures"]
        holds = [r.get("cm") for r in measures[:4]]
        free = [
            f["caliper"]["cm"]
            for f in c.frames
            if f["resp"] == "free-breathing" and f["caliper"]
        ]
        placements = [
            g["midpoint"]
            for g, f in zip(c.geometry, c.frames)
            if f["tilt"] == 0 and f["resp"] != "free-breathing" and g["midpoint"]
        ]
        station = []
        angle = []
        for m in measures[:2]:
            if not m.get("cm"):
                continue
            g = next(
                g
                for f, g in zip(c.frames, c.geometry)
                if f["resp"] == m["resp"] and f["tilt"] == 0
            )

            def point(p):
                return np.array([p["x"] / c.ppc, p["y"] / c.ppc, p.get("offCm", 0.0)])

            mouth = point(g["mouth"])
            axis = (point(g["target"]) - mouth) / 1.7
            a, b = point(m["a"]), point(m["b"])
            station.append(round(float(((a + b) * 0.5 - mouth) @ axis), 2))
            angle.append(
                round(
                    float(
                        np.degrees(
                            np.arcsin(
                                np.clip(
                                    abs((b - a) @ axis) / np.linalg.norm(b - a), 0, 1
                                )
                            )
                        )
                    ),
                    2,
                )
            )
        return {
            "sitioCalipersGuardadosCm": station,
            "errorCalipersGuardadosDeg": angle,
            "expirationCm": holds[0],
            "inspirationCm": holds[1],
            "rechazos14": holds[2:].count(None),
            "colapsoPct": round(100 * (1 - holds[1] / holds[0]), 1)
            if all(holds[:2])
            else None,
            "duranteRespiracionCm": [round(min(free), 2), round(max(free), 2)]
            if free
            else None,
            "sitioCm": list(
                np.round(
                    np.percentile(
                        [g["distanceFromOstiumCm"] for g in placements], [0, 100]
                    ),
                    2,
                )
            )
            if placements
            else None,
            "errorPerpendicularP95Deg": round(
                np.percentile([g["perpendicularErrorDeg"] for g in placements], 95), 2
            )
            if placements
            else None,
        }
    if d["view"] == "psax-pm":
        result = {}
        for tilt in [0, 10, -10]:
            for phase, target in [("TD", 0), ("TS", c.frames[0]["ann"]["endSystole"])]:
                i = c.near(target, tilt)
                res = eccentricity(c, i)
                result[f"{phase}_{tilt}"] = res["ei"] if res else None
        return result
    if d["group"] == "vd":
        areas = [np.sum(c.cart(r) == 7) / c.ppc**2 for r in c.raw]
        res = {
            "areaVisibleVDcm2": [round(min(areas), 1), round(max(areas), 1)],
            "movimientoLocalModelo": round(
                max((g["collapse"] for g in c.geometry), default=0), 3
            ),
        }
        if (c.path / "pared-vd.gz").exists():
            masks = np.frombuffer(
                gzip.decompress((c.path / "pared-vd.gz").read_bytes()), np.uint8
            ).reshape(c.raw.shape)
            motion = []
            overlaps = []
            for i, m in enumerate(masks):
                now, neutral = c.cart(m & 1) > 0, c.cart(m & 2) > 0
                shown = c.cart(c.raw[i]) == 7
                overlaps.append(
                    float((now & shown).sum() / max(1, (now | shown).sum()))
                )
                dist = nd.distance_transform_edt(~now)[neutral & ~now]
                motion.append(
                    float(np.percentile(dist, 98) * 10 / c.ppc) if len(dist) else 0
                )
            i = int(np.argmax(motion))
            ann = c.frames[i]["ann"]
            # Use the first frame attaining the maximum local inward excursion to avoid ties during the plateau.
            candidates = [
                j
                for j, v in enumerate(motion)
                if v >= max(motion) - 0.05
                and c.frames[j]["phase"] >= ann["ejectionEnd"] - 0.015
            ]
            if candidates:
                i = min(candidates, key=lambda j: c.frames[j]["phase"])
            res.update(
                {
                    "inversionMm": round(max(motion), 1),
                    "faseMax": round(c.frames[i]["phase"], 3),
                    "cierreAortico": round(ann["ejectionEnd"], 3),
                    "aperturaTricuspide": round(ann["tricuspidOpen"], 3),
                    "concordanciaCPU_GPU": round(float(np.median(overlaps)), 3),
                    "fotograma": i,
                }
            )
        return res
    paired = len(c.frames) // 2
    assert all(
        c.frames[i]["id"] == c.frames[i + paired]["id"]
        and abs(c.frames[i]["phase"] - c.frames[i + paired]["phase"]) < 1e-6
        for i in range(paired)
    )
    placement = [f["vc"] for f in c.frames[paired:] if "vc" in f]
    result = {"pares": paired}
    if placement:
        assert len(placement) == paired
        result.update(
            {
                "cuadrosColorRevisados": len(placement),
                "colocacionesCorrectasAceptadas": sum(
                    v["correcto"] == "ok" for v in placement
                ),
                "colocacionesErroneasRechazadas": sum(
                    v[k] == "invalid"
                    for v in placement
                    for k in ["auricula", "convergencia", "longitudinal"]
                ),
            }
        )
    if not c.geometry:
        return result
    active = [i for i in range(paired) if c.geometry[i]["flowMlps"] > 1]
    if not active:
        return {**result, "flujoIM": False}
    peak = max(c.geometry[i]["flowMlps"] for i in active)
    active = [i for i in active if c.geometry[i]["flowMlps"] > 0.25 * peak]
    rows = []
    for i in active:
        g = c.geometry[i]
        k = g["neck"]
        yi, xi = np.ogrid[: c.data["display"]["height"], : c.data["display"]["width"]]
        rgb = np.asarray(c.image(i + paired)).astype(float)
        chroma = rgb.max(axis=2) - rgb.min(axis=2)
        radius = max(0.17, np.sqrt(g["areaCm2"] / np.pi))
        disk = (xi - k["x"]) ** 2 + (yi - k["y"]) ** 2 <= (c.ppc * (radius + 0.10)) ** 2
        fraction = (chroma[disk] > 33).mean() if disk.any() else 0.0
        # Finite orifice plus a one-pixel positioning allowance; only consider colour in this band.
        coplanar = abs(k["offCm"]) <= radius + 1 / c.ppc
        overlap = fraction >= 0.12 and coplanar
        rows.append((i, overlap, fraction, abs(k["offCm"])))
    i, ok, color, off = max(rows, key=lambda r: (r[1], r[2] if r[1] else -r[3]))
    return {
        **result,
        "flujoIM": True,
        "direccionDeg": round(c.geometry[i]["directionDeg"]),
        "fotograma": i,
        "cuelloConColor": bool(ok),
        "cuadrosConCuello": sum(bool(r[1]) for r in rows),
        "distanciaPlanoCm": round(off, 2),
        "fraccionColorLocal": round(float(color), 2),
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else root.parent
    records = []
    for p in sorted(root.glob("*/*/*/*/cine.json")):
        cine = Cine(p.parent)
        records.append(
            {k: cine.data[k] for k in ["id", "anatomy", "group", "view"]} | verify(cine)
        )
    target.mkdir(parents=True, exist_ok=True)
    (target / "resultados.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    )
    with (target / "resultados.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)
    if len(sys.argv) > 3 and sys.argv[3] == "--verificar":
        assert len(records) == 140 and len({r["id"] for r in records}) == 10
        vci = [r for r in records if r["group"] == "cava"]
        assert len(vci) == 20 and all(
            r["expirationCm"] > r["inspirationCm"] > 0
            and r["rechazos14"] == 2
            and r["duranteRespiracionCm"]
            for r in vci
        )
        assert all(
            0.5 <= r["sitioCm"][0]
            and r["sitioCm"][1] <= 3
            and r["errorPerpendicularP95Deg"] < 12
            for r in vci
        )
        assert all(
            len(r["sitioCalipersGuardadosCm"]) == 2
            and min(r["sitioCalipersGuardadosCm"]) >= 0.5
            and max(r["sitioCalipersGuardadosCm"]) <= 3
            and max(r["errorCalipersGuardadosDeg"]) <= 5
            for r in vci
        )
        for an in ["analytic", "rodero"]:
            sx = {
                r["id"]: r
                for r in records
                if r["anatomy"] == an and r["view"] == "psax-pm"
            }
            normal = sx["normal-excellent-window"]
            ph = sx["pulmonary-hypertension-rv"]
            assert (
                ph["TS_0"] > max(normal[k] for k in ["TS_0", "TS_10", "TS_-10"]) + 0.15
            )
            assert (
                ph["TS_0"] - ph["TD_0"] > 0.1
                and abs(normal["TS_0"] - normal["TD_0"]) < 0.1
            )
        for r in records:
            if r["view"] in ["rv-focused", "subcostal-4c"]:
                assert r["areaVisibleVDcm2"][0] > 0
                if r["id"] == "pericardial-effusion-tamponade":
                    assert r["inversionMm"] >= 1.0 and r["concordanciaCPU_GPU"] > 0.95
                    assert (
                        r["cierreAortico"] - 0.015
                        <= r["faseMax"]
                        <= r["aperturaTricuspide"] + 0.05
                    )
                else:
                    assert r["movimientoLocalModelo"] == 0
            if r["group"] == "mitral":
                assert r["pares"] == 24 and r["colocacionesErroneasRechazadas"] == 72
                if r["flujoIM"]:
                    assert (
                        r["cuelloConColor"] and r["colocacionesCorrectasAceptadas"] >= 1
                    ), r
                else:
                    assert r["colocacionesCorrectasAceptadas"] == 0
        print("140 adquisiciones verificadas en diez casos y dos anatomías.")
