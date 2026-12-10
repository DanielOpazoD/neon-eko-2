"""Compare two captures from verifyBModeMeasurements.ts. Uses only the Python standard library."""
import argparse
import collections
import gzip
import json
import math
from pathlib import Path
from statistics import median


def capture(directory, stem):
    with gzip.open(directory / (stem + ".json.gz"), "rt") as f:
        return json.load(f)


def percentile(data, q):
    ordered = sorted(data)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def central_range(levels):
    central = levels[6:-6]
    return max(central) - min(central)


def correlate(a, b):
    # ZNCC allows a local amplitude and pedestal change. Centre ties at zero.
    aa = a[6:-6]
    mean = sum(aa) / len(aa)
    ac = [x - mean for x in aa]
    norm_a = sum(x * x for x in ac)
    scores = []
    for shift in range(-6, 7):
        bb = b[6 + shift: len(b) - 6 + shift]
        m = sum(bb) / len(bb)
        bc = [x - m for x in bb]
        den = math.sqrt(norm_a * sum(x * x for x in bc))
        r = sum(x * y for x, y in zip(ac, bc)) / den if den else -1
        scores.append((round(r, 12), -abs(shift), shift))
    r, _, shift = max(scores)
    return shift * 0.5, r


def displacement_control():
    # Two known translations of a synthetic bright interface, with independent gain and pedestal.
    def profile(x):
        return 15 + 65 * math.exp(-((x - 0.7) / 1.5) ** 2) + 10 * math.exp(-((x + 2.5) / 2) ** 2)
    base = [profile((i - 16) * 0.5) for i in range(33)]
    deltas = {}
    for translation in (-2, 0, 2):
        moved = [0.8 * profile((i - 16) * 0.5 - translation) + 7 for i in range(33)]
        measured, _ = correlate(base, moved)
        assert measured == translation, "displacement control failed"
        deltas[translation] = measured
    return deltas


def summarize(rows):
    shifts = [x[0] for x in rows]
    absolute = [abs(x) for x in shifts]
    return {
        "n": len(rows), "medianSignedPx": median(shifts), "p95AbsolutePx": percentile(absolute, 0.95),
        "maxAbsolutePx": max(absolute), "overTwoPx": sum(x > 2 for x in absolute),
        "absoluteShiftCountsPx": dict(sorted(collections.Counter(absolute).items())),
        "contrastRatioP05": percentile([x[1] for x in rows], 0.05),
        "contrastRatioMedian": median(x[1] for x in rows), "corrP05": percentile([x[2] for x in rows], 0.05),
    }


def compare(before, after):
    baseline, candidate = capture(before, "acquisition"), capture(after, "acquisition")
    assert baseline["cases"].keys() == candidate["cases"].keys(), "different case, view or image-formation groups"
    result = {"syntheticDisplacementControlPx": displacement_control(), "scenarios": {}, "biplane": baseline["biplane"], "valveAreaCm2": baseline["valve"]["minimumAreaCm2"],
              "mismatches": [], "edgeFailures": []}
    if baseline["biplane"] != candidate["biplane"]:
        result["mismatches"].append("Simpson biplano")
    if baseline["valve"] != candidate["valve"]:
        result["mismatches"].append("planimetría aórtica")
    for key, old in baseline["cases"].items():
        new = candidate["cases"][key]
        if any(old[p] != new[p] for p in ("probe", "id", "view", "formation", "result")):
            result["mismatches"].append(key + " adquisición o mediciones")
        assert len(old["frames"]) == len(new["frames"]), key
        frames = len(old["frames"])
        masks = segments = same_rgba = geometry = 0
        for x, y in zip(old["frames"], new["frames"]):
            masks += x["geometry"] == y["geometry"]
            segments += x["segments"] == y["segments"]
            same_rgba += x["rgba"] == y["rgba"]
            geometry += all(x[k] == y[k] for k in ("frame", "phase", "timeS", "beat", "sector", "polar"))
        if min(segments, masks, geometry) != frames:
            result["mismatches"].append(key + " máscaras, segmento o geometría")
        a, b = capture(before, key), capture(after, key)
        assert len(a) == len(b), (key, "different number of profiles")
        all_rows, families = [], collections.defaultdict(list)
        for p, q in zip(a, b):
            assert (p["id"], p["tissue"]) == (q["id"], q["tissue"]), key
            contrast = central_range(p["levels"])
            if contrast < 12:
                continue
            delta, corr = correlate(p["levels"], q["levels"])
            row = (delta, central_range(q["levels"]) / contrast, corr)
            all_rows.append(row)
            families[p["tissue"]].append(row)
        stats = summarize(all_rows)
        if stats["p95AbsolutePx"] > 1 or abs(stats["medianSignedPx"]) > 0.25:
            result["edgeFailures"].append(key)
        summary = None
        changed_calipers = []
        if isinstance(old["result"], list) and isinstance(new["result"], list):
            index = lambda calipers: {c["measurementId"]: c for c in calipers}
            a_calipers, b_calipers = index(old["result"]), index(new["result"])
            for label in sorted(a_calipers.keys() | b_calipers.keys()):
                a_cal, b_cal = a_calipers.get(label), b_calipers.get(label)
                if a_cal != b_cal:
                    changed_calipers.append({"measurementId": label, "baseline": a_cal, "candidate": b_cal})
        if isinstance(old["result"], list):
            summary = {c["measurementId"]: c["valueCm"] for c in old["result"]}
        elif old["result"] and "rejected" in old["result"]:
            summary = old["result"]
        elif old["result"]:
            summary = {p: old["result"][p] for p in ("edvMl", "esvMl", "efPct")}
            summary["areaEDpolygonCm2"], summary["areaESpolygonCm2"] = [c["polygonCm2"] for c in old["result"]["contours"]]
        result["scenarios"][key] = {"frames": frames, "identicalMasks": masks, "identicalSegments": segments,
                                    "identicalGeometryAndTimes": geometry, "identicalRgba": same_rgba,
                                    "availableProfiles": len(a), "edges": stats, "measurements": summary, "changedCalipers": changed_calipers,
                                    "families": {k: summarize(v) for k, v in sorted(families.items())}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["baseline", "candidate", "report"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f'{len(report["scenarios"])} paired scenarios; {len(report["mismatches"])} exact mismatches; '
          f'{len(report["edgeFailures"])} visible edge failures')
    raise SystemExit(bool(report["mismatches"] or report["edgeFailures"]))
