"""Compare three three-dimensional turns from the LA septum into its roof.

The input surface is the fitted CT as used by the clinical console. Coordinates
are material coordinates at end diastole. The existing cardiac motion deforms
each candidate for the entire cycle and for every probe position.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
from superficies_ai import PROTECTED_JUNCTIONS, main_lumen, ramp, verify_junctions
from techo_posterior import apply_delta, delta
from empaquetar_hombro_ct import surface_key

FORMS = ("codo", "arco", "rampa")


def corner_field(form, side, level, across, width, depth):
    if form == "codo":
        # A short circular return tangent to a leaning septum and a broad roof.
        radius = 2.3
        wall = ((-.153 - .084 * level) - side) * width + radius
        roof = .637 - .083 * (side + .18) - .11 * across - 1.45 * across**2
        cap = (level - roof) * depth + radius
        return np.hypot(np.maximum(wall, 0), np.maximum(cap, 0)) + np.minimum(np.maximum(wall, cap), 0) - radius
    if form == "arco":
        # A single swept oval: the septal and roof tangents emerge from its
        # curvature. The width falls away on either side of the posterior slice.
        wide = .405 * (1 - np.minimum(2.8 * across**2, .28))
        half_height = .354 + .18 * across - 1.2 * across**2
        radial = np.hypot((side - .061 - .48 * across) / wide,
                          (level - .337) / np.maximum(.18, half_height))
        return (radial - 1) * min(.405 * width, .354 * depth)
    if form == "rampa":
        # Loft a broad proximal shoulder into an oblique distal insertion.
        # The position and inclination vary through neighbouring material slices.
        heights = (.0, .17, .37, .49, .57, .64, .73, .82)
        lateral = (-.16, -.23, -.338, -.307, -.274, -.245, -.176, -.12)
        along = level + .68 * across
        septum = PchipInterpolator(heights, lateral)(np.clip(along, heights[0], heights[-1]))
        wall = (septum - side) * width
        roof = .616 + .097 * (1 - np.tanh((side + .137) / .09)) / 2 - .46 * across - 1.6 * across**2
        cap = (level - roof) * depth
        # Smooth intersection avoids a ridge where the loft meets the roof.
        return np.maximum(wall, cap) + np.maximum(2.6 - np.abs(wall - cap), 0) ** 2 / (4 * 2.6)
    raise ValueError(f"Forma desconocida: {form}")


def rebuild(meta, raw, original):
    spacing = meta["voxelMm"]
    voxels = np.argwhere(original == 33)
    start = np.maximum(voxels.min(axis=0) - 12, 0)
    stop = np.minimum(voxels.max(axis=0) + 13, original.shape)
    region = tuple(slice(a, b) for a, b in zip(start, stop))
    labels = original[region]
    blood = labels == 33
    own = np.isin(labels, (0, 3, 33))
    mesh = meta["mesh"]
    grid = np.indices(labels.shape, dtype=np.float32) + start[:, None, None, None]
    xyz = (np.moveaxis(grid[::-1], 0, -1) + .5) * spacing + meta["gridOrigin"] - mesh["o"]
    axes = np.array([mesh["ex"], mesh["ey"], mesh["ez"]])
    local = xyz @ axes.T
    lower, center, upper = np.quantile(local[raw[region] == 33], [.02, .5, .98], axis=0)
    width, length = (upper - lower)[:2]
    depth = -lower[2]
    x, y, z = np.moveaxis(local, -1, 0)
    side, level = (x - center[0]) / width, -z / depth
    across = (y - center[1]) / length + .393 - .28 * side

    distance = (ndi.distance_transform_edt(~blood) - ndi.distance_transform_edt(blood)) * spacing
    inlets = ndi.distance_transform_edt(~np.isin(labels, PROTECTED_JUNCTIONS)) * spacing
    neighbours = ndi.distance_transform_edt(own) * spacing
    support = ramp((level - .055) / .165) * (1 - ramp((side + .025) / .245))
    support *= 1 - ramp((np.abs(across) - .035) / .12)
    support *= ramp((inlets - 2.0) / 3.0) * ramp((neighbours - 1.48) / 2.55)
    # Do not connect or remove separate blood islands already present in the CT.
    isolated = blood & ~main_lumen(blood)
    output = {}
    for name in FORMS:
        field = corner_field(name, side, level, across, width, depth)
        displacement = support * (field - distance)
        # Limit the displacement in individual fitted hearts whose native
        # roof lies further from the candidate. Keep the other walls in place.
        gain = 1.0
        for _ in range(16):
            candidate = (distance + gain * displacement < 0) & own
            if abs(candidate.sum() / blood.sum() - 1) <= .018:
                break
            gain *= .90
        pool = main_lumen(candidate & ~ndi.binary_dilation(isolated)) | isolated
        changed = pool != blood
        if not changed.any():
            raise ValueError(f"{name} no cambió la unión")
        gap = ndi.distance_transform_edt(~pool) * spacing
        near = (ndi.distance_transform_edt(~changed) * spacing <= 3.6) & own & (neighbours > 1.55)
        part = labels.copy()
        part[near & ~pool] = 0
        part[(near & ~pool & (gap <= 2.15)) | (blood & ~pool & ~near)] = 3
        part[pool] = 33
        old_exposed = blood & ndi.binary_dilation(labels == 0)
        exposed = pool & ndi.binary_dilation(part == 0) & ~old_exposed
        part[(part == 0) & ndi.binary_dilation(exposed)] = 3
        verify_junctions(labels, part)
        if np.any((part != labels) & ~own) or np.any(pool & ndi.binary_dilation(part == 34)):
            raise ValueError(f"{name} afecta una estructura vecina")
        if ndi.label(pool)[1] != ndi.label(blood)[1] or abs(pool.sum() / blood.sum() - 1) > .022:
            raise ValueError(f"{name} altera la conectividad o el volumen auricular: {pool.sum()/blood.sum()-1:.2%}")
        result = original.copy()
        result[region] = part
        output[name] = result
    return output


def generate(volumes, clinical_table, output, cases=()):
    clinical = json.loads(clinical_table.read_text())
    tables = {name: dict(clinical) for name in FORMS}
    report = {}
    for file in sorted(volumes.glob("*.json")):
        if cases and file.stem not in cases:
            continue
        meta = json.loads(file.read_text())
        fitted = gzip.decompress(file.with_suffix(".gz").read_bytes()).replace(b"\xfe", b"\x00")
        key = surface_key(fitted, meta)
        raw = np.frombuffer(fitted, np.uint8).reshape(meta["dims"][::-1])
        original = apply_delta(raw, clinical[key])
        native_volume = int(np.count_nonzero(original == 33))
        report[file.stem] = {}
        for name, model in rebuild(meta, raw, original).items():
            tables[name][key] = delta(raw, model)
            report[file.stem][name] = {
                "delta_volumen_pct": round(100 * (np.count_nonzero(model == 33) / native_volume - 1), 3),
                "voxeles_modificados": int(np.count_nonzero(model != original)),
            }
    if not report or (cases and set(cases) != set(report)) or (not cases and len(report) != len(clinical)):
        raise ValueError("Faltan volúmenes ajustados de la consola")
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        (output / (name + ".json")).write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    (output / "volumenes.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("volumenes", "clinica", "salida"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--casos", nargs="+", default=())
    args = cli.parse_args()
    generate(args.volumenes, args.clinica, args.salida, args.casos)
