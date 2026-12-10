"""Measure the atrial vault in synchronized sectors and check native 3D attachments."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from cines_ai import LETTERS, Track, beat, dump
from scipy import ndimage as ndi
from superficies_ai import PROTECTED_JUNCTIONS, main_lumen
from techo_posterior import apply_delta


def roof_to_base(mask):
    """Average distal-to-basal width, in the depth direction of the same sector."""
    rows = np.nonzero(mask)[0]
    if rows.size < 30:
        return None
    low, high = np.quantile(rows, [0.015, 0.985])
    widths = []
    for start, end in ((0.12, 0.30), (0.72, 0.86)):
        lines = np.arange(
            int(low + start * (high - low)), int(low + end * (high - low)) + 1
        )
        spans = [np.ptp(np.flatnonzero(mask[y])) + 1 for y in lines if mask[y].any()]
        if not spans:
            return None
        widths.append(np.mean(spans))
    return round(float(widths[1] / widths[0]), 3)


def check_cines(baseline, variants, order):
    audit = []
    for folder in sorted(baseline.glob("*/*/a4c")):
        relative = folder.relative_to(baseline)
        source = Track(folder)
        tracks = [source, *(Track(variants / order[key] / relative) for key in LETTERS)]
        labels = ["original", *LETTERS]
        case, model, _ = relative.parts
        # Compare decoded sectors, including the two partial beats around every
        # complete beat. Independent acquisition is expected to match in the control.
        equal = {
            key: int(np.count_nonzero(np.all(source.gray == t.gray, axis=(1, 2))))
            for key, t in zip(labels[1:], tracks[1:])
        }
        tissue_equal = {
            key: bool(np.array_equal(source.polar, t.polar))
            for key, t in zip(labels[1:], tracks[1:])
        }
        stages = []
        for stage in source.d["viewStages"]:
            indices = beat(source.d, stage)
            stages.append(
                {
                    "grados": stage["degrees"],
                    "cuadros": [
                        {
                            "id": source.d["frames"][i]["id"],
                            "fase": source.d["frames"][i]["phase"],
                            "techo_base": {
                                key: roof_to_base(t.labels[i] == 9)
                                for key, t in zip(labels, tracks)
                            },
                        }
                        for i in indices
                    ],
                }
            )
        audit.append(
            {
                "caso": case,
                "modelo": model,
                "dispositivo": source.d["device"],
                "cuadros": len(source.gray),
                "iguales_modo_b": equal,
                "iguales_tejidos": tissue_equal,
                "posiciones": stages,
            }
        )
    if len(audit) != 20:
        raise ValueError("La revisión requiere los diez casos en ambas anatomías")
    return audit


def check_native(volumes, previous, current, order):
    selected_table = json.loads(previous.read_text())
    variants = {
        key: json.loads((current / (order[key] + ".json")).read_text())
        for key in LETTERS
    }
    rows = []
    for file in sorted(volumes.glob("*.json")):
        meta = json.loads(file.read_text())
        raw = (
            np.frombuffer(
                gzip.decompress(file.with_suffix(".gz").read_bytes()), np.uint8
            )
            .reshape(meta["dims"][::-1])
            .copy()
        )
        raw[raw == 254] = 0
        key = f"{meta['count']}-{meta['sum']}"
        baseline = apply_delta(raw, selected_table[key])
        pool = main_lumen(baseline == 33)
        blood = baseline == 33
        grazing = blood & ndi.binary_dilation(baseline == 0)
        fixed = ~np.isin(baseline, (0, 3, 33))
        septum = ((baseline == 3) & ndi.binary_dilation(baseline == 4)) | (
            (baseline == 4) & ndi.binary_dilation(baseline == 3)
        )
        # Measure actual displacement from the nearest septal face, on the whole CT.
        # The fifth millimetre falls on a different voxel in each anatomical model.
        margin_mm = ndi.distance_transform_edt(~septum) * meta["voxelMm"]
        old_components = ndi.label(blood)[1]
        for letter, table in variants.items():
            after = apply_delta(raw, table[key])
            new_blood = after == 33
            new_pool = main_lumen(new_blood)
            moved = baseline != after
            contacts = {}
            for code in PROTECTED_JUNCTIONS:
                port = baseline == code
                near = ndi.binary_dilation(port)
                old_faces = pool & near
                new_faces = new_pool & near
                same = np.array_equal(old_faces, new_faces) and np.array_equal(
                    ndi.binary_dilation(pool)[port], ndi.binary_dilation(new_pool)[port]
                )
                if not same or not np.any(old_faces):
                    raise ValueError(
                        f"{file.stem}/{letter} cambia una conexión con {code}"
                    )
                contacts[code] = int(old_faces.sum())
            exposed = new_blood & ndi.binary_dilation(after == 0) & ~grazing
            if (
                np.any(exposed)
                or np.any(moved & fixed)
                or np.any(moved & (margin_mm <= 5))
                or ndi.label(new_blood)[1] != old_components
            ):
                raise ValueError(f"{file.stem}/{letter} altera la vecindad")
            rows.append(
                {
                    "caso": file.stem,
                    "opcion": letter,
                    "caras_en_la_luz": contacts,
                    "distancia_al_tabique_mm": round(float(margin_mm[moved].min()), 3),
                    "volumen_delta_pct": round(
                        float(100 * (new_blood.sum() / blood.sum() - 1)), 4
                    ),
                    "nueva_sangre_expuesta": int(exposed.sum()),
                    "tejidos_vecinos_modificados": int((moved & fixed).sum()),
                }
            )
    if len(rows) != 30:
        raise ValueError("Se esperan treinta volúmenes reconstruidos")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "base",
        "variantes",
        "orden",
        "volumenes",
        "seleccion",
        "tablas",
        "salida",
    ):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    order = json.loads(args.orden.read_text())
    dump(
        args.salida / "forma-en-cine.json",
        check_cines(args.base, args.variantes, order),
    )
    dump(
        args.salida / "vecindad-3d.json",
        check_native(args.volumenes, args.seleccion, args.tablas, order),
    )
