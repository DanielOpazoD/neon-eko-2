"""Regularize the posterolateral left atrial endocardium in the native fitted CT."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator

from superficies_ai import PROTECTED_JUNCTIONS, main_lumen, ramp, verify_junctions
from techo_posterior import apply_delta, delta, fit_volume
from union_septal import MATERIALS

# Lateral position and roof depth, as fractions of this atrium's fitted width
# and depth. The broad roof turns into the lateral wall short of the mitral hinge.
SIDE = (-.43, -.27, -.16, -.03, .16, .31, .36, .405, .45, .49, .53, .59, .66)
ROOF = (.25, .465, .607, .604, .587, .586, .575, .536, .456, .352, .247, .165, .10)


def rebuild(meta, reference, prior):
    spacing = meta['voxelMm']
    chamber = np.argwhere(prior == 33)
    lower = np.maximum(chamber.min(axis=0) - 18, 0)
    upper = np.minimum(chamber.max(axis=0) + 19, prior.shape)
    region = tuple(slice(a, b) for a, b in zip(lower, upper))
    labels = prior[region]
    blood = labels == 33
    free = np.isin(labels, (0, 3, 33))
    clearance = ndi.distance_transform_edt(free) * spacing

    grid = np.indices(labels.shape, dtype=np.float32) + lower[:, None, None, None]
    mesh = meta['mesh']
    basis = np.asarray([mesh['ex'], mesh['ey'], mesh['ez']])
    xyz = (np.moveaxis(grid[::-1], 0, -1) + .5) * spacing + meta['gridOrigin'] - mesh['o']
    local = xyz @ basis.T
    low, center, high = np.quantile(local[reference[region] == 33], [.02, .5, .98], axis=0)
    width, length = (high - low)[:2]
    depth = -low[2]
    x, y, z = np.moveaxis(local, -1, 0)
    side = (x - center[0]) / width
    front = (y - center[1]) / length
    level = -z / depth
    across = front + .393 - .28 * side
    profile = PchipInterpolator(SIDE, ROOF)(np.clip(side, SIDE[0], SIDE[-1]))
    # Round the surface across the elevation aperture as well as in the long axis.
    cap = profile + .018 * ramp((side - .31) / .11) + .08 * across - 2.9 * across**2
    outside_distance = ndi.distance_transform_edt(~blood)
    signed = (outside_distance - ndi.distance_transform_edt(blood)) * spacing
    support = ramp((side + .28) / .17) * (1 - ramp((side - .55) / .15))
    support *= ramp((across + .235) / .15) * (1 - ramp((across - .055) / .16))
    support *= ramp((level - .017) / .085) * ramp((clearance - 1.65) / 3.1)
    expansion = np.minimum((level - cap) * depth - signed, 0) * support
    # Redistribute the small amount of blood displaced through the opposite body.
    counter = ramp((across - .24) / .24) * ramp((level - .09) / .18) * (1 - ramp((level - .92) / .22))
    counter *= ramp((clearance - 2.3) / 4.5)
    # The anterolateral shoulder close to the annulus was fitted separately.
    # Compensate in the chamber body without retracting this accepted surface.
    counter *= 1 - ramp((side - .24) / .18) * ramp((.68 - level) / .19)
    # A thin tangential tongue at the lateral atrioventricular groove can extend
    # beyond the chamber. Limit its reach with a rounded cap while retaining
    # the full native attachments of the annulus, appendage and veins.
    inlet_clearance = ndi.distance_transform_edt(~np.isin(labels, PROTECTED_JUNCTIONS)) * spacing
    reach = .600 + .010 * np.exp(-((level - .17) / .075) ** 2) - .075 * (level - .18)
    lateral = ramp((side - .54) / .06) * (1 - ramp((np.abs(across) - .065) / .16))
    lateral *= ramp((level + .025) / .11) * (1 - ramp((level - .32) / .16))
    lateral *= ramp((inlet_clearance - 1.65) / 2.8)
    retraction = np.maximum((side - reach) * width - signed, 0) * lateral
    candidate = fit_volume(signed, expansion + retraction, counter, free, int(blood.sum()))

    # Round one-voxel re-entrants on the atrial side of the hinge, only where
    # adjacent blood supports the change and there is space for a tissue shell.
    near_hinge = (level > .035) & (level < .18) & (np.abs(across) < .075) & (side > -.20) & (side < .59)
    blood_fraction = ndi.gaussian_filter(blood.astype(float), 1.0 / spacing)
    candidate |= (labels == 3) & near_hinge & (clearance > 1.55) & (blood_fraction > .285) & (outside_distance * spacing <= 1.42)
    native_body = main_lumen(blood)
    candidate = main_lumen(candidate) | (blood & ~native_body)
    changed = candidate != blood
    if not np.any(changed):
        return prior.copy()

    distance_to_lumen = ndi.distance_transform_edt(~candidate) * spacing
    around = (ndi.distance_transform_edt(~changed) * spacing <= 4) & (clearance > 1.65)
    part = labels.copy()
    part[around & ~candidate] = 0
    part[around & ~candidate & (distance_to_lumen <= 2.15)] = 3
    part[blood & ~candidate & (clearance <= 1.65)] = 3
    part[candidate & free] = 33
    prior_exposure = blood & ndi.binary_dilation(labels == 0)
    exposed = (part == 33) & ndi.binary_dilation(part == 0) & ~prior_exposure
    part[(part == 0) & ndi.binary_dilation(exposed) & free] = 3
    verify_junctions(labels, part)
    if np.any(part[~free] != labels[~free]) or np.any((part == 33) & ndi.binary_dilation(part == 34)):
        raise ValueError('El techo invadió una estructura vecina')
    if np.any((part == 33) & ~main_lumen(part == 33) & ~(blood & ~native_body)):
        raise ValueError('El techo dejó sangre separada de la cavidad')
    change = int((part == 33).sum()) / int(blood.sum()) - 1
    if abs(change) > .021:
        raise ValueError(f'El volumen auricular cambió {change:.2%}')
    result = prior.copy()
    result[region] = part
    return result


def generate(volumes, previous_table, output, cases):
    previous = json.loads(previous_table.read_text())
    table = {}
    rows = []
    for file in sorted(volumes.glob('*.json')):
        if cases and file.stem not in cases:
            continue
        meta = json.loads(file.read_text())
        material = gzip.decompress(file.with_suffix('.gz').read_bytes())
        reference = np.frombuffer(material, np.uint8).copy().reshape(meta['dims'][::-1])
        reference[reference == 254] = 0
        key = f"{meta['count']}-{meta['sum']}"
        prior = apply_delta(reference, previous[key], MATERIALS)
        updated = rebuild(meta, reference, prior)
        table[key] = delta(reference, updated)
        percent = 100 * (np.sum(updated == 33) / np.sum(prior == 33) - 1)
        rows.append((file.stem, int(np.count_nonzero(prior != updated)), round(float(percent), 3)))
    if not rows or (cases and set(cases) != {row[0] for row in rows}):
        raise ValueError('Faltan los volúmenes solicitados')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(table, separators=(',', ':')) + '\n')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('volumenes', 'previa', 'salida'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--casos', nargs='+')
    args = parser.parse_args()
    print(generate(args.volumenes, args.previa, args.salida, args.casos))
