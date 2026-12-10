"""Transport the atrial roof and its pulmonary venous sleeves together in native CT millimetres."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from empaquetar_hombro_ct import surface_key
from superficies_ai import main_lumen, ramp
from techo_posterior import apply_delta, delta

FORMS = ("meseta", "ovoide", "transporte")
VEINS = (12, 13, 14, 15)
MOVABLE = (0, 3, 33, *VEINS, 19, 20, 21, 22)


def velocity(form, side, level, width, depth):
    """Return lateral, anterior and longitudinal axes of the material velocity."""
    anterior = 0.0
    if form == "meseta":
        # A short septal turn and a long shallow roof. Rotate the oblique fundus
        # about its midline, with a rounded rather than clamped end to the turn.
        axial = depth * 0.202 * np.tanh((-0.13 - 0.81 * side) / 0.228)
        lateral = width * 0.054 * np.exp(-(((side + 0.35) / 0.18) ** 2))
    elif form == "ovoide":
        # A barrel vault: lift the medial pole, deepen the mid-roof and gently
        # displace the septal face outwards. The adjoining inlet moves with it.
        axial = depth * (
            0.265 * np.exp(-(((side + 0.46) / 0.19) ** 2))
            - 0.174 * np.exp(-(((side + 0.105) / 0.225) ** 2))
        )
        lateral = (
            -width
            * 0.103
            * np.exp(-(((side + 0.34) / 0.18) ** 2))
            * np.exp(-(((level - 0.65) / 0.26) ** 2))
        )
    elif form == "transporte":
        # Sweep the distal septal pole laterally and cranially. The shorter
        # slanted roof inherits the shape of the native continuous tissue sheet.
        axial = depth * 0.078 * np.exp(-(((side + 0.34) / 0.22) ** 2))
        lateral = width * 0.070 * np.exp(-(((side + 0.36) / 0.26) ** 2))
        anterior = width * 0.115 * np.exp(-(((side + 0.23) / 0.34) ** 2))
    else:
        raise ValueError(f"Forma desconocida {form}")
    return lateral, anterior, axial


def sample(field, grid):
    return ndi.map_coordinates(field, grid, order=1, mode="nearest", prefilter=False)


def verify_material(before, after):
    protected = ~np.isin(before, MOVABLE)
    if not np.array_equal(before[protected], after[protected]) or np.any(
        ~np.isin(after[~protected], MOVABLE)
    ):
        raise ValueError("Desplazamiento fuera de la AI y sus venas")
    body = main_lumen(before == 33)
    new_body = main_lumen(after == 33)
    shared = ndi.binary_dilation(before == 4)
    if not np.array_equal((before == 3)[shared], (after == 3)[shared]):
        raise ValueError("Cambió el contacto muscular con la AD")
    if np.any(new_body & ndi.binary_dilation(after == 34)):
        raise ValueError("Cortocircuito auricular")
    # The ostial face may move in space. Check which connected lumen it
    # joins and which native outlets it supplies rather than pinning its voxels.
    ports = {}
    for code in VEINS:
        old_vein, new_vein = before == code, after == code
        mouths = [
            int((b & ndi.binary_dilation(v)).sum())
            for b, v in ((body, old_vein), (new_body, new_vein))
        ]
        old_faces = np.argwhere(body & ndi.binary_dilation(old_vein))
        new_faces = np.argwhere(new_body & ndi.binary_dilation(new_vein))
        if min(mouths) == 0 or mouths[0] != mouths[1]:
            raise ValueError(
                f"Desconexión o estrechamiento de la vena {code}: {mouths}"
            )
        shift = np.rint(new_faces.mean(axis=0) - old_faces.mean(axis=0)).astype(int)
        if not np.array_equal(old_faces + shift, new_faces):
            raise ValueError(f"Cambió la forma del ostio {code}")
        seeds = old_vein & new_vein & (ndi.distance_transform_edt(~body) > 6)
        old_path = ndi.binary_propagation(body, mask=body | old_vein)
        new_path = ndi.binary_propagation(new_body, mask=new_body | new_vein)
        if np.any(seeds & old_path & ~new_path):
            raise ValueError(f"Se perdió una conexión distal de la vena {code}")
        ports[str(code)] = mouths
    for code in (7, 11, 37):
        near = ndi.binary_dilation(before == code)
        if not np.array_equal(body[near], new_body[near]):
            raise ValueError(f"Cambió la inserción auricular {code}")
    return ports


def carry_ostia(labels, velocity, clearance):
    body = main_lumen(labels == 33)
    for code in VEINS:
        vein = labels == code
        mouth = (body & ndi.binary_dilation(vein)) | (vein & ndi.binary_dilation(body))
        local = velocity[:, mouth]
        if not local.size or np.max(np.abs(local)) < 0.05:
            continue
        shift = np.rint(np.median(local, axis=1)).astype(int)
        # Use a rigid two-voxel cuff throughout its path. Integral CT offsets
        # keep the thin venous blood column and its native ostial faces together.
        while np.any(shift):
            dest = ndi.shift(mouth, shift, order=0, mode="constant", prefilter=False)
            if clearance[dest].min() > 1.7 and np.linalg.norm(shift) <= 5.25:
                break
            axis = np.argmax(np.abs(shift))
            shift[axis] -= np.sign(shift[axis])
        corridor = mouth.copy()
        for fraction in np.linspace(0, 1, 8)[1:]:
            corridor |= ndi.shift(
                mouth,
                np.rint(shift * fraction).astype(int),
                order=0,
                mode="constant",
                prefilter=False,
            )
        distance = ndi.distance_transform_edt(~corridor)
        rigid = (1 - ramp((distance - 2.4) / 6.3)) * ramp((clearance - 0.70) / 1.0)
        for axis in range(3):
            velocity[axis] += rigid * (shift[axis] - velocity[axis])
    return velocity


def rebuild(meta, raw, before):
    spacing = meta["voxelMm"]
    pos = np.argwhere(before == 33)
    lo = np.maximum(0, pos.min(axis=0) - 16)
    hi = np.minimum(before.shape, pos.max(axis=0) + 17)
    roi = tuple(slice(l, h) for l, h in zip(lo, hi))
    labels = before[roi]
    native_grid = np.indices(labels.shape, dtype=np.float32)
    mesh = meta["mesh"]
    axes = np.array([mesh["ex"], mesh["ey"], mesh["ez"]], dtype=np.float32)
    xyz = (
        np.moveaxis((native_grid + lo[:, None, None, None])[::-1], 0, -1) + 0.5
    ) * spacing
    xyz += np.array(meta["gridOrigin"]) - mesh["o"]
    local = xyz @ axes.T
    lower, centre, upper = np.quantile(local[raw[roi] == 33], [0.02, 0.5, 0.98], axis=0)
    width, length = (upper - lower)[:2]
    depth = -lower[2]
    x, y, z = np.moveaxis(local, -1, 0)
    side, level = (x - centre[0]) / width, -z / depth
    across = (y - centre[1]) / length + 0.393 - 0.28 * side
    movable = np.isin(labels, MOVABLE)
    clearance = ndi.distance_transform_edt(movable) * spacing
    support = ramp((level - 0.23) / 0.43) * (1 - ramp((level - 1.15) / 0.39))
    support *= ramp((across - 0.081) / 0.112) * (1 - ramp((across - 0.31) / 0.19))
    support *= ramp((side + 0.70) / 0.24) * (1 - ramp((side - 0.13) / 0.29))
    support *= ramp((clearance - 2.2) / 4.6)
    # A collar of identity on every boundary makes the integrated velocity
    # continuous with the rest of the CT, even for a small fitted atrium.
    for axis in range(3):
        extent = np.minimum(
            native_grid[axis], labels.shape[axis] - 1 - native_grid[axis]
        )
        support *= ramp((extent - 1) / 6)
    slices = np.nonzero(support > 0)
    box = tuple(
        slice(max(0, val.min() - 12), min(labels.shape[k], val.max() + 13))
        for k, val in enumerate(slices)
    )
    g = native_grid[(slice(None), *box)].copy()
    outputs = {}
    for form in FORMS:
        lateral, anterior, axial = velocity(form, side, level, width, depth)
        vel = np.array(
            [
                (
                    lateral * axes[0, 2 - k]
                    + anterior * axes[1, 2 - k]
                    + axial * axes[2, 2 - k]
                )
                * support
                / spacing
                for k in range(3)
            ],
            dtype=np.float32,
        )
        vel = carry_ostia(labels, vel, clearance)
        # Integrate the inverse deformation. No hard cut or reconstruction is
        # made at a wall–blood interface. Tissue normals are rebuilt downstream.
        back = g.copy()
        for _ in range(14):
            back -= np.stack([sample(v, back) for v in vel]) / 14
        jac = np.stack(
            [np.stack(np.gradient(field), axis=-1) for field in back], axis=-2
        )
        min_det = float(np.linalg.det(jac).min())
        if min_det < 0.16:
            raise ValueError(f"Pliegue del campo material {form}: {min_det}")
        # Vote with trilinear occupancy of the native labels. Include the two
        # labels on either side of a vein: interpolation of label numbers is invalid.
        moved = np.any(np.abs(back - g) > 0.025, axis=0)
        where = back[:, moved]
        old = labels[box][moved]
        interpolated = np.stack(
            [sample((labels == code).astype(np.float32), where) for code in MOVABLE]
        )
        winner = np.array(MOVABLE, np.uint8)[interpolated.argmax(axis=0)]
        part = labels.copy()
        part[box][moved] = np.where(np.isin(old, MOVABLE), winner, old)
        ports = verify_material(labels, part)
        volume = 100 * (
            np.count_nonzero(part == 33) / np.count_nonzero(labels == 33) - 1
        )
        if abs(volume) > 4:
            raise ValueError(f"Cambio de volumen {form} {volume:.2f}%")
        result = before.copy()
        result[roi] = part
        outputs[form] = (
            result,
            dict(
                delta_volumen_pct=round(volume, 3),
                jacobiano_minimo=round(min_det, 4),
                contactos_venas=ports,
                voxeles_modificados=int(np.count_nonzero(part != labels)),
            ),
        )
    return outputs


def generate(volumes, selected, output, cases=()):
    clinical = json.loads(selected.read_text())
    tables = {name: dict(clinical) for name in FORMS}
    report = {}
    for file in sorted(volumes.glob("*.json")):
        if cases and file.stem not in cases:
            continue
        meta = json.loads(file.read_text())
        fitted = gzip.decompress(file.with_suffix(".gz").read_bytes()).replace(
            b"\xfe", b"\x00"
        )
        key = surface_key(fitted, meta)
        raw = np.frombuffer(fitted, np.uint8).reshape(meta["dims"][::-1])
        before = apply_delta(raw, clinical[key])
        report[file.stem] = {}
        for form, (result, metrics) in rebuild(meta, raw, before).items():
            tables[form][key] = delta(raw, result)
            report[file.stem][form] = metrics
    if (
        not report
        or (cases and set(cases) != set(report))
        or (not cases and len(report) != len(clinical))
    ):
        raise ValueError("Faltan corazones ajustados")
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        (output / (name + ".json")).write_text(
            json.dumps(table, indent=2, sort_keys=True) + "\n"
        )
    (output / "volumenes.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("volumenes", "original", "salida"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--casos", nargs="+", default=())
    args = parser.parse_args()
    generate(args.volumenes, args.original, args.salida, args.casos)
