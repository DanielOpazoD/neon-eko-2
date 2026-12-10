"""Summarize paired anatomy and single-control maneuvers from uncompressed Step 3 acquisitions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


FAMILIES = {"valvas": [13, 14, 15, 16, 32], "cuerdas": [35], "anillos": [33, 34]}
STRUCTURES = {**FAMILIES, "mitralAnterior": [13], "mitralPosterior": [14], "aortica": [15],
              "tricuspide": [16], "anilloMitral": [33], "anilloTricuspide": [34]}
VISIBILITY_THRESHOLD = 4


def manifest(path):
    return json.loads(path.read_text())


def masks(path, meta):
    raw = gzip.decompress(path.with_suffix(".labels.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == meta["sha256RawPolar"], path
    return np.frombuffer(raw, np.uint8).reshape(meta["frames"], meta["polar"]["lines"], meta["polar"]["samples"])


def image_series(path, meta):
    img = np.memmap(path, np.uint8, mode="r", shape=(meta["frames"], meta["display"]["height"], meta["display"]["width"]))
    assert hashlib.sha256(img).hexdigest() == meta["sha256RawGray"], path
    return img


def scan_lookup(meta):
    polar, sector = meta["polar"], meta["sector"]
    y, x = np.indices((sector["height"], sector["width"]), dtype=float)
    dy, dx = y-sector["apexY"], (x-sector["apexX"])*(-1 if sector["invertLR"] else 1)
    radius = np.hypot(dx, dy)/sector["pxPerCm"]
    angle = np.arctan2(dx, dy)
    arc = polar["sectorRad"]
    inside = (dy >= 0) & (np.abs(angle) <= arc/2) & (radius <= polar["depthCm"])
    line = np.clip(np.floor((angle[inside]/arc+.5)*polar["lines"]).astype(int), 0, polar["lines"]-1)
    sample = np.clip(np.floor(radius[inside]/polar["depthCm"]*polar["samples"]).astype(int), 0, polar["samples"]-1)
    return inside, line, sample


def anatomy_pair(a, b, ra, rb):
    x, y = manifest(a), manifest(b)
    for k in ("fps", "frames", "display", "polar", "sector", "caseId", "seed", "start", "input", "task"):
        assert x[k] == y[k], (a, k)
    for first, second in zip(x["rows"], y["rows"], strict=True):
        for key in ("i", "phase", "beat", "timeS", "probe"):
            assert first[key] == second[key], (a, key, first["i"])
        for axis in ("origin", "forward", "lateral", "normal"):
            assert np.max(np.abs(np.array(first["beam"][axis])-second["beam"][axis])) <= 1e-10, (a,axis)
    base, final = masks(a, x), masks(b, y)
    before, after = image_series(ra, x), image_series(rb, y)
    inside, li, si = scan_lookup(x)
    results = {name: {"framesWithStructure": 0, "framesWithChangedMask": 0, "framesWithVisibleSignalChange": 0,
                      "unionPixels": 0, "changedPixelsAtLeast4": 0, "sumAbsoluteGrayChange": 0,
                      "frameMostChanged": None, "maxChangedPixelsInFrame": 0}
               for name in STRUCTURES}
    for i in range(x["frames"]):
        p, q = base[i, li, si], final[i, li, si]
        diff = np.abs(before[i][inside].astype(np.int16)-after[i][inside].astype(np.int16))
        for name, ids in STRUCTURES.items():
            old, new = np.isin(p, ids), np.isin(q, ids)
            union = old | new
            n = int(union.sum())
            if not n:
                continue
            vals = diff[union]
            changed = int((vals >= VISIBILITY_THRESHOLD).sum())
            stat = results[name]
            stat["framesWithStructure"] += 1
            stat["framesWithChangedMask"] += int(np.any((p != q) & union))
            stat["framesWithVisibleSignalChange"] += int(changed >= 3)
            stat["unionPixels"] += n
            stat["changedPixelsAtLeast4"] += changed
            stat["sumAbsoluteGrayChange"] += int(vals.sum())
            if changed > stat["maxChangedPixelsInFrame"]:
                stat["maxChangedPixelsInFrame"] = changed
                stat["frameMostChanged"] = i
    for stat in results.values():
        n = stat["unionPixels"]
        stat["meanAbsoluteGrayChange"] = round(stat["sumAbsoluteGrayChange"]/n, 3) if n else None
        stat["fractionChangedAtLeast4"] = round(stat["changedPixelsAtLeast4"]/n, 4) if n else None
    return {"frames": x["frames"], "structures": results}


def geometric_aspect(mask, meta):
    polar = meta["polar"]
    theta = ((np.arange(polar["lines"])+.5)/polar["lines"]-.5)*polar["sectorRad"]
    radius = (np.arange(polar["samples"])+.5)*polar["depthCm"]/polar["samples"]
    xx, yy = np.sin(theta)[:, None]*radius, np.cos(theta)[:, None]*radius
    radii = np.broadcast_to(radius, mask.shape)
    # The polar cells have area proportional to radius. Estimate the cavity minor/major axis ratio.
    sample = mask == 1
    if sample.sum() < 30:
        return None
    pts, wt = np.stack((xx[sample], yy[sample])), radii[sample]
    pts -= np.average(pts, weights=wt, axis=1)[:, None]
    eigen = np.linalg.eigvalsh((pts*wt)@pts.T/wt.sum())
    return float(np.sqrt(eigen[0]/eigen[1])) if eigen[1] else None


def maneuver(path):
    m = manifest(path)
    mask = masks(path, m)
    axis = m["task"]["axis"]
    for r in m["rows"]:
        for key in ("u","v","pressure","rotationDeg","tiltDeg","rockDeg"):
            val = m["start"][key]
            if key != axis:
                assert abs(r["probe"][key]-val)<1e-8, (path,key)
        diff=r["probe"][axis]-m["start"][axis]-r["delta"]
        assert abs((diff+180)%360-180)<1e-8, (path, r["i"], diff)
    group = {}
    def orient(a, b):
        dot = np.dot(a,b) / np.linalg.norm(a) / np.linalg.norm(b)
        return float(np.rad2deg(np.arccos(np.clip(dot,-1,1))))
    first_beam = m["rows"][0]["beam"]
    invariant = "forward" if axis == "rotationDeg" else "lateral"
    drift = max(orient(first_beam[invariant],r["beam"][invariant]) for r in m["rows"])
    contact = max(np.linalg.norm(np.array(first_beam["origin"])-r["beam"]["origin"]) for r in m["rows"])
    finish = m["rows"][-1]["beam"]
    target = m["targetBeam"]
    target_errors = {k: orient(finish[k], target[k]) for k in ("forward","lateral","normal")}
    target_errors["originCm"] = float(np.linalg.norm(np.array(finish["origin"])-target["origin"]))
    stages = ("inicio","entrada","destino") if m["task"].get("entryTilt") else ("inicio","destino")
    for name in stages:
        rows = [r for r in m["rows"] if r["stage"] == name]
        median = {k: float(np.median([r["counts"][k] for r in rows])) for k in rows[0]["counts"]}
        ratios = [geometric_aspect(mask[r["i"]], m) for r in rows]
        best = [r["bestView"] for r in rows if r["bestView"]]
        group[name] = {"frames": len(rows), "medianPolarSamples": median,
                       "medianLvMinorMajorRatio": round(float(np.median([n for n in ratios if n is not None])),3)
                       if any(n is not None for n in ratios) else None,
                       "peakPhase": max(r["phase"] for r in rows), "lowPhase": min(r["phase"] for r in rows),
                       "recognizedFrames": {k: best.count(k) for k in sorted(set(best))}}
    p, q = (group[k]["medianPolarSamples"] for k in ["inicio","destino"])
    task = m["task"]["id"]
    if task == "a4c-a5c":
        e = group["entrada"]["medianPolarSamples"]
        checks = {"entrada_cuatro_cavidades": min(e[k] for k in ("lv","rv","la","ra")) >= 100,
                  "entrada_tsvi_emerge": e["lvot"] >= max(30, p["lvot"]+20),
                  "entrada_aorta_o_valva": e["root"]+e["av"] >= 30,
                  "destino_tracto_aortico": q["lvot"] >= 30 and q["root"]+q["av"] >= 30}
    elif task == "a4c-a2c":
        checks = {"vi_y_ai": q["lv"] >= 100 and q["la"] >= 100,
                  "salida_de_cavidades_derechas": q["rv"]+q["ra"] < .15*(p["rv"]+p["ra"]),
                  "pared_anterior_e_inferior": min(q["anterior"], q["inferior"]) >= 30}
    else:
        checks = {"vi": q["lv"] >= 100, "papilares": q["papillary"] >= 20,
                  "seccion_corta": (group["destino"]["medianLvMinorMajorRatio"] or 0) >= .6,
                  "reduccion_ai": q["la"] < .5*max(1,p["la"])}
    final = m["rows"][-1]["probe"]
    differences = {k: round(((final[k]-v+180)%360-180) if k=="rotationDeg" else final[k]-v,6)
                   for k,v in m["targetPreset"].items() if k != "grip"}
    return {"axis":axis,"degrees":m["delta"],"endpointMinusPreset":differences,
            "endpointVsPresetBeam":target_errors, "invariantAxis":invariant,
            "maxInvariantAxisDriftDeg":drift,"maxContactDriftCm":float(contact), "checks":checks,**group}


def run(root, raw, out, subset):
    result = {}
    failures = []
    if subset in ("anatomia","all"):
        fixed = {}
        for p in sorted((root/"anatomia-final").glob("*/*.json")):
            rel = p.relative_to(root/"anatomia-final")
            a = root/"anatomia-basal"/rel
            gray = rel.with_suffix(".gray")
            stats = anatomy_pair(a,p,raw/"anatomia-basal"/gray,raw/"anatomia-final"/gray)
            fixed.setdefault(p.parent.name,{})[p.stem] = stats
        if len(fixed) != 10 or sum(len(views) for views in fixed.values()) != 33:
            raise ValueError("Expected 10 cases and 33 anatomy views")
        result["anatomia"] = fixed
        for case, views in fixed.items():
            for group in FAMILIES:
                counts = [v["structures"][group]["framesWithVisibleSignalChange"] for v in views.values()]
                geometry = sum(v["structures"][group]["framesWithChangedMask"] for v in views.values())
                if sum(counts) == 0 or geometry == 0:
                    failures.append(f"{case}/{group}: insufficient evidence of geometric and visible change")
    if subset in ("maniobras","all"):
        for version in ("antes","despues"):
            series = {}
            for p in sorted((root/version).glob("*/*.json")):
                series.setdefault(p.parent.name,{})[p.stem] = maneuver(p)
            if len(series)!=10 or any(len(m)!=3 for m in series.values()):
                raise ValueError("Expected 10 cases and three maneuvers")
            result[version]=series
        for case, routes in result["despues"].items():
            for task, stats in routes.items():
                rel = Path(case)/(task+".json")
                old,new = (manifest(root/revision/rel) for revision in ("antes","despues"))
                assert old["seed"] == new["seed"] and old["frames"] == new["frames"]
                for a,b in zip(old["rows"],new["rows"],strict=True):
                    assert all(a[k] == b[k] for k in ("i","phase","timeS","beat","stage","delta")), (rel,a["i"])
                for key, passed in stats["checks"].items():
                    if not passed: failures.append(f"{case}/{task}/{key}")
                if (max(abs(x) for x in stats["endpointMinusPreset"].values()) > 1e-6 or
                    max(stats["endpointVsPresetBeam"].values()) > 1e-4 or
                    stats["maxInvariantAxisDriftDeg"] > 1e-4 or stats["maxContactDriftCm"] > 1e-8):
                    failures.append(f"{case}/{task}: target or pure rotation/tilt mismatch")
    result["failures"] = failures
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--subset",choices=["anatomia","maniobras","all"],default="all")
    args=ap.parse_args()
    run(args.root,args.raw,args.out,args.subset)
