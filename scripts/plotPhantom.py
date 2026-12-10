"""Draw the exported polar envelopes and PSF profiles. Requires numpy and matplotlib."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory produced by calibratePhantom.ts --out")
    folder = parser.parse_args().directory
    report = json.loads((folder / "resultados.json").read_text())
    spec = report["spec"]
    geometry = report["geometryMm"]
    lines, samples = spec["lines"], spec["samples"]
    theta = np.linspace(-spec["sectorRad"] / 2, spec["sectorRad"] / 2, lines + 1)
    radii = np.linspace(0, 10 * spec["depthCm"], samples + 1)
    x, z = np.outer(np.sin(theta), radii), np.outer(np.cos(theta), radii)
    with (folder / "perfiles-puntuales.csv").open() as stream:
        profiles = list(csv.DictReader(stream))

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.7), layout="constrained")
    modes = ["lattice", "cole"]
    colors = ["#16617f", "#bd581f"]
    labels = ["Red (lattice)", "COLE"]
    for j, mode in enumerate(modes):
        ax = axes[0, j]
        amp = np.fromfile(folder / f"envolvente-{mode}.f32le", dtype="<f4").reshape(lines, samples)
        # Same display for both modes. The quantitative results use the original linear values.
        mesh = ax.pcolormesh(x, z, 20 * np.log10(np.maximum(amp, 1e-6)),
                             vmin=-55, vmax=9, cmap="gray", shading="flat", rasterized=True)
        for centre in geometry["backgroundCentresXZ"]:
            ax.add_patch(Circle(centre, geometry["roiRadius"], fill=False, color="#e8ae47", lw=1.1))
        ax.add_patch(Circle(geometry["cystCentreXZ"], geometry["roiRadius"], fill=False,
                            color="#68d4ec", lw=1.1))
        ax.set(xlim=(-23, 23), ylim=(75, 45), aspect="equal", title=labels[j],
               xlabel="Lateral (mm)", ylabel="Profundidad (mm)")
    fig.colorbar(mesh, ax=axes[0, :], shrink=0.75, label="Envolvente (dB re 1 u. a.)")

    for ax, axis, span, title in zip(axes[1], ["axial", "lateral"], [3, 13],
                                     ["Respuesta puntual axial", "Respuesta puntual lateral"]):
        for j, mode in enumerate(modes):
            rows = [row for row in profiles if row["formador"] == mode and row["eje"] == axis]
            offsets = np.array([float(row["desplazamiento_mm"]) for row in rows])
            amps = np.array([float(row["envolvente_lineal_normalizada"]) for row in rows])
            ax.plot(offsets, 20 * np.log10(np.maximum(amps, 1e-6)), color=colors[j],
                    label=labels[j], linewidth=1.7, marker=".", markersize=2.4)
        ax.axhline(20 * np.log10(0.5), color="#666666", lw=0.85, linestyle="--")
        ax.set(xlim=(-span, span), ylim=(-60, 2), title=title,
               ylabel="Amplitud relativa (dB)", xlabel="Desplazamiento (mm)")
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, loc="lower center", ncol=2)
    fig.suptitle("Fantoma de quiste y reflector puntual · 2,5 MHz · foco 60 mm", fontsize=15)
    fig.savefig(folder / "fantoma.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
