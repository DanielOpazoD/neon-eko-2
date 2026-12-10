"""Read sustained peaks independently from the grayscale strip exported by verifyAnnularWaves.ts."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter
from scipy.signal import find_peaks

parser = argparse.ArgumentParser()
parser.add_argument("measurements", type=Path)
parser.add_argument("strips", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
checks = []
mmode_checks = []
for row in json.loads(args.measurements.read_text()):
    measured, target = row["measured"], row["target"]
    if not measured["ok"]:
        continue
    info, marks = row["strip"], row["phaseMarks"]
    n, bins = row["cols"], row["samples"]
    prefix = args.strips / (row["id"] + "-" + target)
    if target == "tapse":
        # Check each drawn cross against a separate, positive blood-to-tissue edge
        # detector at that exact time in the exported M-mode image.
        cm_per_sample = info["bottomValue"] / bins
        pixels = np.fromfile(str(prefix) + ".bin", dtype=np.uint8).reshape(bins, n).astype(float)
        gradient = gaussian_filter(pixels, sigma=(0.075 / cm_per_sample, 1.2), order=(1, 0), mode="nearest") / cm_per_sample
        for name in ["ed", "es"]:
            point = measured[name]
            col = int(point["xPx"] * n / info["width"])
            peaks, _ = find_peaks(gradient[:, col], prominence=5)
            peaks = [k for k in peaks if gradient[k, col] > 15]
            assert peaks, (row["id"], name)
            depths = (np.array(peaks) + 0.5) * cm_per_sample
            nearest = float(min(depths, key=lambda z: abs(z - point["depthCm"])))
            error = 10 * abs(nearest - point["depthCm"])
            assert error <= 2.0, (row["id"], name, error)
            mmode_checks.append(dict(id=row["id"], landmark=name, column=col, markedDepthCm=point["depthCm"],
                                     edgeDepthCm=nearest, errorMm=error))
        continue
    image = np.fromfile(str(prefix) + ".bin", dtype=np.uint8).reshape(n, bins) / 255
    signal = np.fromfile(str(prefix) + "-spectrum.bin", dtype=np.uint8).reshape(n, bins) / 255
    smooth = uniform_filter(image, size=(3, 3))
    phase, beat = np.array(row["samplePhases"]), np.array(row["beats"])
    dv = (info["topValue"] - info["bottomValue"]) / bins
    velocities = info["topValue"] - (np.arange(bins) + 0.5) * dv
    names = ["e", "a"] if target == "mitral-inflow" else ["sPrime"] if target == "rv-s-prime" else ["ePrime"]
    for name in names:
        if not measured.get(name):
            continue
        caliper = measured[name]
        sign = np.sign(caliper["velocityMps"])
        band = sign * velocities > info["wallFilterMps"] + dv
        # A visible three-column band with independent frequency support. Reject isolated
        # speckle and broadband clicks. Retain locally bright low-amplitude tissue waves.
        tissue = target != "mitral-inflow"
        threshold = np.maximum(0.29, (0.80 if tissue else 0.65) * smooth[:, band].max(axis=1))[:, None]
        power_floor = np.maximum(0.18, (0.60 if tissue else 0) * signal[:, band].max(axis=1))[:, None]
        above = (smooth >= threshold) & band & (signal >= power_floor)
        above &= np.roll(above, 1, axis=1) | np.roll(above, -1, axis=1)
        edge = np.where(above, velocities * sign, 0).max(axis=1)
        edge = median_filter(edge, size=3)
        if name == "sPrime":
            lo, hi = marks["ejectionStart"], marks["ejectionEnd"]
        elif name == "a":
            lo, hi = marks["aStart"], 0.986
        elif name == "ePrime":
            lo, hi = marks["mitralOpen"], min(marks["eEnd"], marks["aStart"])
        else:
            lo, hi = marks["mitralOpen"] + 0.015, min(marks["eEnd"], marks["aStart"] - 0.012)
        valid = (beat == measured["beatIndex"]) & (phase >= lo) & (phase <= hi)
        curve = np.where(beat == measured["beatIndex"], edge, 0.0)
        peaks, _ = find_peaks(curve, prominence=0.02 if name in ["e", "a"] else 0.003)
        # A decaying E shoulder at atrial onset is not a separate A peak.
        peaks = [i for i in peaks if i > 0 and i < n - 1 and valid[i]]
        if not peaks:
            raise ValueError((row["id"], name, "no separable grayscale maximum"))
        best = max(peaks, key=lambda i: curve[i])
        col = int(caliper["xPx"] * n / info["width"])
        checks.append(dict(id=row["id"], wave=target + "/" + name, measuredMps=abs(caliper["velocityMps"]),
                           grayscalePeakMps=float(edge[best]), grayscaleAtMarkerMps=float(edge[col]),
                           phase=float(phase[col]), referencePhase=float(phase[best]), binsizeMps=dv,
                           errorCmS=100 * abs(abs(caliper["velocityMps"]) - edge[best])))
args.output.write_text(json.dumps(checks, indent=2) + "\n")
for group in ["mitral-inflow", "tdi-septal", "tdi-lateral", "rv-s-prime"]:
    rows = [r for r in checks if r["wave"].startswith(group)]
    print(group, len(rows), "p95 / max cm/s", np.round(np.percentile([r["errorCmS"] for r in rows], [95, 100]), 2))

    assert len(rows) > 0
    limit = 3.0 if group == "mitral-inflow" else 0.8
    assert max(r["errorCmS"] for r in rows) <= limit, (group, rows)

assert len(mmode_checks) == 20
args.output.with_name("calibradores-tapse.json").write_text(json.dumps(mmode_checks, indent=2) + "\n")
print("TAPSE", len(mmode_checks), "calibradores, máxima distancia a un borde visible (mm)",
      round(max(r["errorMm"] for r in mmode_checks), 2))
