"""Compare the normal analytic PLAX display and its anatomical masks with step 1 (767eb13)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, convolve, label


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "docs/paso-1/referencias/PLAX-EKO"
# Captured by running captureBModeAppearance.mjs in the unmodified 767eb13 checkout.
MASK_HASHES = {
    "tissue": "fee8868218611a9a7b74a2d0f2629c4cdb4f6a3f9b499ab73cc7a527935e573b",
    "structure": "cb49cd979f2f75b18660c969b36e84bc560520b2ad01766e57175aa7eecc2bd8",
}
SMOOTH = np.outer([1, 2, 1], [1, 2, 1]) / 16


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def characterize(gray, residual, region, threshold):
    values = gray[region]
    bright = region & (gray >= threshold)
    zones, _ = label(bright, structure=np.ones((3, 3)))
    sizes = np.bincount(zones.ravel())[1:]
    return {
        "media": round(float(values.mean()), 3),
        "desviacion": round(float(values.std()), 3),
        "P90_menos_P10": round(float(np.ptp(np.percentile(values, [10, 90]))), 3),
        "porcentaje_brillante": round(100 * float(bright.sum() / values.size), 3),
        "mayor_zona_brillante_px": int(sizes.max(initial=0)),
        "RMS_textura_fina": round(float(np.sqrt(np.mean(residual[region] ** 2))), 3),
    }


def run(project, output):
    metadata = json.loads((BASELINE / "adquisicion.json").read_text())
    with Image.open(BASELINE / metadata["file"]) as image:
        baseline = np.asarray(image.convert("RGBA"))
    if digest(baseline) != metadata["sha256RawRgba"]:
        raise ValueError("The PLAX baseline differs from step 1")
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        subprocess.run(["node", "--import", "tsx", str(ROOT / "scripts/captureBModeAppearance.mjs"),
                        str(scratch)], cwd=project, check=True)
        settings = json.loads((scratch / "settings.json").read_text())
        if any(value != metadata[key] for key, value in settings.items()):
            raise ValueError("Case, preset, phase or display differs from step 1")
        current = np.fromfile(scratch / "frame.rgba", np.uint8).reshape(baseline.shape)
        shape = current.shape[:2]
        tissue = np.fromfile(scratch / "tissue.u8", np.uint8).reshape(shape)
        structure = np.fromfile(scratch / "structure.u8", np.uint8).reshape(shape)
    masks = {"tissue": digest(tissue), "structure": digest(structure)}
    if masks != MASK_HASHES:
        raise ValueError(f"An anatomical mask differs from 767eb13: {masks}")
    # Tissue and Structure enum numbers are pinned to this baseline and checked by the hashes.
    blood = tissue == 1
    adjacent = binary_dilation(blood)
    regions = {
        "interfaces_conectivas_con_sangre": np.isin(tissue, [3, 11, 16]) & adjacent,
        "pared_raiz_aortica": (tissue == 11) & (structure == 17),
        "valvas": tissue == 3,
        "fibroso": tissue == 16,
        "endocardio": (tissue == 2) & adjacent,
        "miocardio": tissue == 2,
        "sangre_interior": binary_erosion(blood, iterations=5),
    }
    before, after = (rgba[:, :, 0].astype(float) for rgba in (baseline, current))
    residuals = [image - convolve(image, SMOOTH) for image in (before, after)]
    results = {}
    for name, region in regions.items():
        threshold = float(np.percentile(before[region], 75))
        results[name] = {
            "pixeles": int(region.sum()), "P75_basal": threshold,
            "antes": characterize(before, residuals[0], region, threshold),
            "despues": characterize(after, residuals[1], region, threshold),
            "cambio_absoluto_medio": round(float(np.mean(abs(after[region] - before[region]))), 3),
        }
    gates = {}
    for name in ("interfaces_conectivas_con_sangre", "valvas"):
        old, new = results[name]["antes"], results[name]["despues"]
        gates[f"menos_pixeles_brillantes_{name}"] = new["porcentaje_brillante"] < old["porcentaje_brillante"]
        gates[f"textura_fina_dentro_del_5pct_{name}"] = (
            abs(new["RMS_textura_fina"] / old["RMS_textura_fina"] - 1) < 0.05
        )
    valve = results["valvas"]
    gates["menor_zona_brillante_valvar"] = (
        valve["despues"]["mayor_zona_brillante_px"] < valve["antes"]["mayor_zona_brillante_px"]
    )
    # The PLAX caliper thresholds this wall. The image gate checks the protection independently
    # of the seven calipers checked in verifyBModeMeasurements.ts.
    for name in ("pared_raiz_aortica", "endocardio", "miocardio", "sangre_interior"):
        gates[f"cambio_absoluto_medio_menor_a_un_gris_{name}"] = results[name]["cambio_absoluto_medio"] < 1
    report = {
        "referencia": "767eb13 · PLAX normal analítica, red, CPU · 480×400",
        "rgba_antes_sha256": digest(baseline), "rgba_despues_sha256": digest(current),
        "mascaras_sha256_iguales_a_basal": masks,
        "metodo": "Clasificación en el centro de cada píxel. Contacto con sangre por vecindad de 4. "
                  "Interior de sangre tras 5 erosiones en cruz. Umbral de brillo por región fijado al P75 basal, "
                  "con brillo >= umbral. Zona brillante máxima en píxeles 8-conexos. "
                  "Textura fina medida por RMS de la resta de un filtro binomial 3×3. Escala de grises 0–255.",
        "regiones": results, "controles": gates,
    }
    output.mkdir(exist_ok=True, parents=True)
    Image.fromarray(current).save(output / "plax-despues.png")
    (output / "PLAX.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if not all(gates.values()):
        raise SystemExit(f"Fallaron controles de aspecto PLAX: {[k for k,v in gates.items() if not v]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT, help="Checkout of the renderer to measure")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/paso-2/aspecto")
    args = parser.parse_args()
    run(args.project.resolve(), args.out.resolve())
