"""Three constrained atrial vaults in Rodero's native millimetric material frame."""

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from superficies_ai import main_lumen, ramp, verify_junctions

SHAPES = ("hombro", "cupula", "sesgado")


ATRIAL_LABELS = (0, 3, 33)


def apply_delta(labels, payload, allowed=ATRIAL_LABELS):
    """Apply the previous round's monotonically indexed material edits."""
    out = labels.copy()
    flat = out.reshape(-1)
    data = iter(base64.b64decode(payload, validate=True))
    index = -1
    for first in data:
        step, shift, byte = 0, 0, first
        while byte >= 128:
            step += (byte & 127) << shift
            shift += 7
            byte = next(data, None)
            if byte is None:
                raise ValueError("Índice de superficie incompleto")
        step += byte << shift
        index += step
        value = next(data, None)
        if (
            step <= 0
            or index >= flat.size
            or value not in allowed
            or flat[index] not in allowed
        ):
            raise ValueError(
                "El cambio de superficie no corresponde al volumen auricular"
            )
        flat[index] = value
    return out


def delta(before, after):
    changed = np.flatnonzero(before.ravel() != after.ravel())
    data = bytearray()
    for step, value in zip(np.diff(np.r_[-1, changed]), after.ravel()[changed]):
        step = int(step)
        while step >= 128:
            data.append((step & 127) | 128)
            step >>= 7
        data.extend((step, int(value)))
    return base64.b64encode(data).decode()


def fit_volume(signed, change, counter, free, original_count):
    """Limit compensatory displacement to 3.5 mm and cap blood-volume growth."""

    def lumen(gain, compression):
        return (signed + gain * change + compression * counter < 0) & free

    gain = 1.0
    max_compression_mm = 3.5
    if lumen(gain, max_compression_mm).sum() > original_count * 1.02:
        low, high = 0.0, 1.0
        for _ in range(13):
            mid = (low + high) / 2
            if lumen(mid, max_compression_mm).sum() > original_count * 1.02:
                high = mid
            else:
                low = mid
        gain = low
    low, high = 0.0, max_compression_mm
    for _ in range(13):
        mid = (low + high) / 2
        if lumen(gain, mid).sum() > original_count:
            low = mid
        else:
            high = mid
    return lumen(gain, high)


def rebuild(meta, selected):
    native = np.argwhere(selected == 33)
    start = np.maximum(native.min(axis=0) - 20, 0)
    end = np.minimum(native.max(axis=0) + 21, selected.shape)
    sl = tuple(slice(a, b) for a, b in zip(start, end))
    lab = selected[sl]
    own = lab == 33
    grid = np.indices(lab.shape, dtype=np.float32)
    mesh = meta["mesh"]
    basis = np.array([mesh["ex"], mesh["ey"], mesh["ez"]])
    spacing = meta["voxelMm"]
    mm = (
        (np.moveaxis((grid + start[:, None, None, None])[::-1], 0, -1) + 0.5) * spacing
        + meta["gridOrigin"]
        - np.array(mesh["o"])
    )
    x, y, z = np.moveaxis(mm @ basis.T, -1, 0)
    posterior, anterior = np.quantile(y[own], [0.02, 0.98])
    septal, lateral = np.quantile(x[own], [0.02, 0.98])
    deep = -np.quantile(z[own], 0.008)
    width, ap = lateral - septal, anterior - posterior
    depth = -z / deep
    side = (x - septal) / width
    cy = np.median(y[own])
    free = np.isin(lab, ATRIAL_LABELS)
    clearance = ndi.distance_transform_edt(free) * spacing
    septum = ((lab == 3) & ndi.binary_dilation(lab == 4)) | (
        (lab == 4) & ndi.binary_dilation(lab == 3)
    )
    if not septum.any():
        raise ValueError("No se identifica el tabique nativo en el volumen")
    septal_distance = ndi.distance_transform_edt(~septum) * spacing
    gate = (1 - ramp((y - (cy - 0.22 * ap)) / (0.17 * ap))) * ramp(
        (depth - 0.09) / 0.23
    )
    gate *= (
        (1 - ramp((depth - 1.0) / 0.18))
        * ramp((side - 0.12) / 0.25)
        * (1 - ramp((side - 1) / 0.20))
    )
    gate *= ramp((clearance - 1.6) / 3.7) * ramp((septal_distance - 5) / 6.0)
    signed = (
        ndi.distance_transform_edt(~own) - ndi.distance_transform_edt(own)
    ) * spacing

    def displaced(dx, dy, dz):
        # The source material point, expressed along the anatomical axes of the CT.
        coordinates = grid.copy()
        for i in range(3):
            coordinates[2 - i] += (
                basis[0, i] * dx + basis[1, i] * dy + basis[2, i] * dz
            ) / spacing
        return ndi.map_coordinates(signed, coordinates, order=1, mode="nearest")

    # A wide shoulder, transmitted from the adjacent, wider atrial cross-sections.
    bow = np.exp(-(((depth - 0.52) / 0.32) ** 2) - ((side - 0.69) / 0.40) ** 2)
    shoulder = ndi.gaussian_filter(displaced(0, 0.33 * ap * bow, 0), 1.25 / spacing)

    # An elliptical dome fitted between the annular plane and the native roof.
    # Its long axis leans towards the distal atrial centroid.
    midline = septal + (0.55 - 0.06 * depth) * width
    e = ((x - midline) / (0.43 * width)) ** 2 + ((depth - 0.55) / 0.54) ** 2
    dome = (
        (np.sqrt(e + ((y - (cy - 0.045 * ap)) / (0.52 * ap)) ** 2) - 1) * 0.46 * width
    )
    dome = np.minimum(signed, dome)
    # Soften the native free-wall shoulder only where the two surfaces meet.
    short_cap = np.minimum(
        signed,
        (
            np.sqrt(
                ((x - (lateral - 0.38 * width - 0.19 * width * depth)) / (0.49 * width))
                ** 2
                + ((depth - 0.47) / 0.48) ** 2
                + ((y - (cy + 0.01 * ap)) / (0.53 * ap)) ** 2
            )
            - 1
        )
        * 0.46
        * width,
    )
    shoulder = 0.78 * shoulder + 0.22 * short_cap

    # Transport the native oblique roof towards the lateral side and deeper in
    # the long axis. The septal end and both mitral hinges remain anchored.
    skew = np.exp(-(((side - 0.49) / 0.41) ** 2) - ((depth - 0.66) / 0.39) ** 2)
    oblique = np.minimum(
        signed,
        ndi.gaussian_filter(
            displaced(-0.06 * width * skew, 0.12 * ap * skew, 0.20 * deep * skew),
            1.45 / spacing,
        ),
    )
    # Accommodate the same amount of blood by redistributing the deep
    # posterior body. The positive tilt and the selected anterolateral surface
    # lie on the other side of this transition. Protect the septum and all
    # junctions before solving for the end-diastolic volume.
    rear = (1 - ramp((y - (posterior + 0.01 * ap)) / (0.31 * ap))) * ramp(
        (side - 0.15) / 0.30
    )
    far_front = ramp((y - (anterior - 0.19 * ap)) / (0.20 * ap)) * (
        1 - ramp((side - 0.49) / 0.34)
    )
    counter = (
        np.maximum(rear, far_front)
        * ramp((depth - 0.08) / 0.22)
        * ramp((septal_distance - 8.0) / 8.0)
    )
    counter *= ramp((clearance - 1.6) / 4.2) * (1 - ramp((depth - 1.01) / 0.18))
    count = int(own.sum())
    native_body = main_lumen(own)
    separate = own & ~native_body
    margin = ndi.binary_dilation(separate)
    result = {}
    for name, target in zip(SHAPES, (shoulder, dome, oblique)):
        change_field = gate * (target - signed)
        field = fit_volume(signed, change_field, counter, free, count)
        # When resampling a tangential chamber cap, an isolated edge voxel may
        # round to blood. Only build the shell around the connected reservoir.
        # Preserve any separate islands already present in the source CT.
        blood = main_lumen(field & free & ~margin) | separate
        change = (blood != own) & free
        gap = ndi.distance_transform_edt(~blood) * spacing
        nearby = (ndi.distance_transform_edt(~change) * spacing <= 3.5) & free
        # Protect the septal partition and ostial walls from the external shell.
        nearby &= (clearance > 1.6) & (septal_distance > 5.0)
        part = lab.copy()
        part[nearby & ~blood] = 0
        part[nearby & ~blood & (gap <= 2.1)] = 3
        part[blood & free] = 33
        if np.any((part != lab) & ~free):
            raise ValueError("Cambió una estructura vecina")
        verify_junctions(lab, part)
        if ndi.label(part == 33)[1] != ndi.label(own)[1]:
            raise ValueError(f"{name} aísla una parte de la cavidad")
        if abs(int((part == 33).sum()) / count - 1) > 0.0205:
            raise ValueError(
                f"{name} excede el margen de volumen tras reconstruir los ostios"
            )
        if np.any((part != lab) & (septal_distance <= 5)):
            raise ValueError(f"{name} invade la inserción septal")
        full = selected.copy()
        full[sl] = part
        result[name] = full
    return result


def generate(folder, selected_table, output, cases):
    output.mkdir(parents=True, exist_ok=True)
    chosen = json.loads(selected_table.read_text())
    tables = {name: {} for name in SHAPES}
    report = {}
    for path in sorted(folder.glob("*.json")):
        if cases and path.stem not in cases:
            continue
        meta = json.loads(path.read_text())
        native = (
            np.frombuffer(
                gzip.decompress(path.with_suffix(".gz").read_bytes()), dtype=np.uint8
            )
            .reshape(meta["dims"][::-1])
            .copy()
        )
        native[native == 254] = 0
        key = f"{meta['count']}-{meta['sum']}"
        selected = apply_delta(native, chosen[key])
        result = rebuild(meta, selected)
        report[path.stem] = {}
        for name, volume in result.items():
            tables[name][key] = delta(native, volume)
            report[path.stem][name] = {
                "nativos": int((selected == 33).sum()),
                "propuesta": int((volume == 33).sum()),
                "voxeles": int((volume != selected).sum()),
            }
    for name, table in tables.items():
        if not table or (cases and len(table) != len(set(cases))):
            raise ValueError("Faltan volúmenes nativos de los casos solicitados")
        (output / (name + ".json")).write_text(
            json.dumps(table, separators=(",", ":")) + "\n"
        )
    (output / "volumenes.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("volumenes", "seleccion", "salida"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--casos", nargs="*")
    args = parser.parse_args()
    generate(args.volumenes, args.seleccion, args.salida, args.casos)
