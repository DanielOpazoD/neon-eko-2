"""Compare the exported point-target envelopes on their native and matched grids."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/paso-1/referencias/PyMUST"
PHANTOM = ROOT / "docs/paso-1/fantoma"


def profiles(path, value_name, mode=None):
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if mode is None or r["formador"] == mode]
    result = {}
    for axis in ("axial", "lateral"):
        result[axis] = np.array([(float(r["desplazamiento_mm"]), float(r[value_name]))
                                 for r in rows if r["eje"] == axis], dtype=float).T
    return result


def width(x, y):
    """Two crossings of half the observed peak. Interpolate in linear amplitude."""
    peak = int(np.argmax(y))
    half = y[peak] / 2
    crossings = []
    for direction in (-1, 1):
        i = peak
        while 0 <= i + direction < len(y):
            j = i + direction
            if y[j] < half:
                crossings.append(x[i] + (x[j] - x[i]) * (half - y[i]) / (y[j] - y[i]))
                break
            i = j
        else:
            raise ValueError("Falta un cruce de media amplitud")
    return float(crossings[1] - crossings[0])


def lobe(x, y):
    """Same +lateral sampled-peak criterion as scripts/calibratePhantom.ts."""
    peak = int(np.argmax(y))
    y, x = y[peak:], x[peak:] - x[peak]
    first_candidate = None
    left = 0
    for i in range(1, len(y) - 1):
        if y[i] <= y[i - 1] and y[i] < y[i + 1]:
            left = i
        if not left or y[i] <= y[i - 1] or y[i] < y[i + 1]:
            continue
        right = i + 1
        while right + 1 < len(y) and y[right + 1] <= y[right]:
            right += 1
        level = float(20 * np.log10(y[i] / y[0]))
        limiting_valley = max(y[left], y[right])
        contrast = float(20 * np.log10(y[i] / limiting_valley)) if limiting_valley > 0 else None
        candidate = {"offsetMm": float(x[i]), "levelDb": level, "contrastToHigherValleyDb": contrast}
        if level >= -70 and (contrast is None or contrast >= 3):
            return {"status": "resolved", "levelDb": level, "peak": candidate}
        if first_candidate is None:
            first_candidate = candidate
    return {"status": "unresolved", "levelDb": None, "firstCandidate": first_candidate}


def main():
    reference = profiles(OUTPUT / "perfiles.csv", "envolvente_relativa")
    modes = {m: profiles(PHANTOM / "perfiles-puntuales.csv", "envolvente_lineal_normalizada", m)
             for m in ("lattice", "cole")}
    report = {
        "target": {"focusMm": 60, "depthMm": 60, "transmitMHz": 2.5, "harmonics": False},
        "method": "Sample the saved normalized PyMUST envelope by linear interpolation at actual EKO polar centres inside the common support. Axial offset 0 and lateral angle 0 align with the target. Half-peak width uses linear amplitude. This tests profile sampling only; no new RF propagation or DAS reconstruction.",
        "lobeCriterion": "First sampled maximum on the positive lateral side at least 3 dB above both adjacent valleys and at least -70 dB relative to the main peak. Common PyMUST support: +0 to +8 mm.",
        "axes": {},
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    for ax, (axis, values) in zip(axes, reference.items()):
        x, y = values
        grid = modes["lattice"][axis][0]
        if not np.array_equal(grid, modes["cole"][axis][0]):
            raise ValueError("Los modos EKO usan mallas distintas")
        grid = grid[(grid >= x[0]) & (grid <= x[-1])]
        sampled = np.interp(grid, x, y)
        fine_width = width(x, y)
        grid_width = width(grid, sampled)
        result = {
            "pyMustStepMm": float(np.median(np.diff(x))),
            "ekoStepMm": float(np.median(np.diff(grid))),
            "pyMustFineFwhmMm": fine_width, "pyMustOnEkoGridFwhmMm": grid_width,
            "samplingChangePct": 100 * (grid_width / fine_width - 1), "modes": {},
        }
        report["axes"][axis] = result
        if axis == "lateral":
            report["firstLateralSidelobe"] = {"pyMustFine": lobe(x, y), "pyMustOnEkoGrid": lobe(grid, sampled)}
        for name, color, label in (("lattice", "#16617f", "EKO red"), ("cole", "#bd581f", "EKO COLE")):
            xm, ym = modes[name][axis]
            in_support = (xm >= x[0]) & (xm <= x[-1])
            w = width(xm, ym)
            result["modes"][name] = {"fwhmMm": w, "differenceVsFinePct": 100 * (w / fine_width - 1),
                                     "differenceVsMatchedGridPct": 100 * (w / grid_width - 1)}
            ax.plot(xm[in_support], 20 * np.log10(np.maximum(ym[in_support], 1e-6)), label=label,
                    color=color, marker=".", lw=1.6, markersize=5)
        ax.plot(x, 20 * np.log10(np.maximum(y, 1e-6)), color="#212529", label="PyMUST", lw=1.5)
        ax.plot(grid, 20 * np.log10(np.maximum(sampled, 1e-6)), color="#212529", linestyle="none",
                fillstyle="none", marker="o", markersize=4, label="PyMUST en malla EKO")
        ax.axhline(20 * np.log10(0.5), color="#64748b", linestyle="--", lw=0.8)
        ax.set(xlim=(x[0], x[-1]), ylim=(-55, 2), xlabel=f"Desplazamiento {axis} (mm)",
               ylabel="Amplitud relativa (dB)", title=f"Perfil {axis}")
        ax.grid(alpha=0.18)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Un reflector puntual a 60 mm · foco 60 mm · 2,5 MHz")
    fig.savefig(OUTPUT / "contraste.png", dpi=160)
    plt.close(fig)
    (OUTPUT / "contraste.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
