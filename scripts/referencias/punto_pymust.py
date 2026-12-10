"""Perfil de un reflector puntual con SIMUS + RF2IQ + DASMTX (PyMUST). Un disparo enfocado por línea."""
import csv
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pymust
from pymust.utils import Param

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/paso-1/referencias/PyMUST"


def fwhm(x, y):
    peak = int(np.argmax(y))
    half = y[peak] / 2
    def crossing(step):
        k = peak
        while 0 <= k + step < len(y):
            j = k + step
            if y[j] < half:
                return x[k] + (x[j] - x[k]) * (half - y[k]) / (y[j] - y[k])
            k = j
        raise ValueError("El perfil no contiene ambos cruces a media amplitud")
    return float(crossing(1) - crossing(-1))


def main():
    phantom = json.loads((ROOT / "docs/paso-1/fantoma/resultados.json").read_text())
    array = phantom["referenceArray"]
    depth_mm = phantom["geometryMm"]["pointDepth"]
    p = Param()
    p.Nelements = array["elements"]
    p.pitch = array["apertureMm"] * 1e-3 / p.Nelements
    p.width = p.pitch
    p.fc = phantom["frequencyMHz"] * 1e6
    p.fnumber = array["rxFNumber"]
    p.TXnow = 2
    p.bandwidth = 75
    p.c = 1540.
    p.fs = p.fc * 8

    lateral_mm = np.linspace(-8.0, 8.0, 161)
    axial_mm = np.linspace(-2.0, 2.0, 161)
    radius = ((depth_mm + axial_mm) * 1e-3).reshape(-1, 1)
    focus = array["txFocusMm"] / 1000
    point_z = np.array([depth_mm / 1000])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lateral = np.empty(len(lateral_mm))
    for i, offset in enumerate(lateral_mm):
        theta = offset / depth_mm
        sin, cos = np.sin(theta), np.cos(theta)
        delays = pymust.txdelayFocused(p, focus * sin, focus * cos)
        rf, _ = pymust.simus(np.zeros(1), point_z, np.ones(1), delays, p)
        iq = pymust.rf2iq(rf, p.fs, p.fc)
        matrix = pymust.dasmtx(1j * np.array(iq.shape), radius*sin, radius*cos, delays, p)
        env = np.abs(matrix @ iq.flatten(order="F"))
        lateral[i] = env.max()
        if offset == 0:
            axial = env
            np.savez_compressed(OUTPUT / "rf-central.npz", rf=rf.astype("float32"),
                                tx_delays_s=delays, sampling_hz=p.fs)
    widths = {"axialMm": fwhm(axial_mm, axial), "lateralMm": fwhm(lateral_mm, lateral)}
    if not all(np.isfinite(v) and v > 0 for v in widths.values()):
        raise ValueError("FWHM inválida")
    with (OUTPUT / "perfiles.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["eje", "desplazamiento_mm", "envolvente_relativa"])
        for axis, x, y in [("axial", axial_mm, axial), ("lateral", lateral_mm, lateral)]:
            w.writerows((axis, f"{a:.4f}", f"{b:.8f}") for a,b in zip(x,y/y.max()))
    result = {
        "software": {k: version(k) for k in ["pymust", "numpy", "scipy"]},
        "procedure": "2-D focused SIMUS RF for each steering angle; RF2IQ, linear DASMTX, linear envelope; lateral maximum over depth per beam.",
        "pointDepthMm": depth_mm, "array": array, "cMps": p.c, "sampleRateHz": p.fs,
        "elementWidthMm": p.width*1e3, "pitchMm": p.pitch*1e3, "txCycles": p.TXnow,
        "pulseEchoBandwidthPct": p.bandwidth, "axialStepMm": 0.025, "lateralStepMm": 0.1,
        "fwhmMm": widths, "eko": [],
        "interpretation": "One on-axis target, fundamental only. PyMUST has finite elements and a 75% bandwidth model. EKO uses a distinct two-cycle impulse response, point-element DAS reference and a coarser polar grid. Differences are descriptive.",
    }
    for mode in phantom["results"]:
        result["eko"].append({"mode": mode["mode"], "fwhmMm": mode["widths"],
                              "differencePercent": {k: 100*(mode["widths"][k]/v-1) for k,v in widths.items()}})
    (OUTPUT / "comparacion.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
