"""Three posterior septal junctions transported in the fitted end-diastolic CT."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from superficies_ai import main_lumen, ramp, verify_junctions
from techo_posterior import apply_delta, delta


SHAPES = ("giro", "boveda", "arco")
MATERIALS = (0, 3, 4, 33, 34)


def pullback(grid, velocity):
    """Integrate the inverse material flow in voxel coordinates by scaling and squaring."""
    shift = -velocity / 16
    for _ in range(4):
        samples = grid + shift
        shift = shift + np.stack([
            ndi.map_coordinates(component, samples, order=1, mode="nearest")
            for component in shift
        ])
    return grid + shift


def return_flow(vector, gate, across_plane, across_septum, basis, spacing):
    """Curl of a compact potential: the displaced blood returns in neighbouring planes."""
    vx, vy, vz = vector
    potential = np.stack((-vz * across_plane, np.zeros_like(vx),
                          vx * across_plane - vy * across_septum)) * gate[None, ...]
    ax, ay, az = np.einsum("ij,i...->j...", basis, potential, optimize=True)
    def derivative(field, mesh_axis):
        return np.gradient(field, spacing, axis=2 - mesh_axis)
    curl = (derivative(az, 1) - derivative(ay, 2),
            derivative(ax, 2) - derivative(az, 0),
            derivative(ay, 0) - derivative(ax, 1))
    return np.stack(curl[::-1]).astype(np.float32) / spacing


def rebuild(meta, previous):
    blood_positions = np.argwhere(previous == 33)
    lower = np.maximum(blood_positions.min(axis=0) - 16, 0)
    upper = np.minimum(blood_positions.max(axis=0) + 17, previous.shape)
    region = tuple(slice(a, b) for a, b in zip(lower, upper))
    labels = previous[region]
    grid = np.indices(labels.shape, dtype=np.float32)
    mesh = meta["mesh"]
    spacing = meta["voxelMm"]
    basis = np.asarray([mesh["ex"], mesh["ey"], mesh["ez"]], dtype=np.float32)
    xyz = np.moveaxis((grid + lower[:, None, None, None])[::-1], 0, -1)
    xyz = ((xyz + .5) * spacing + meta["gridOrigin"] - np.asarray(mesh["o"])) @ basis.T
    own = labels == 33
    low, centre, high = np.quantile(xyz[own], [.02, .5, .98], axis=0)
    width, length = (high - low)[:2]
    depth = -low[2]
    x, y, z = np.moveaxis(xyz.astype(np.float32), -1, 0)
    side, front, level = (x - centre[0]) / width, (y - centre[1]) / length, -z / depth
    free = np.isin(labels, MATERIALS)
    clearance = ndi.distance_transform_edt(free) * spacing
    gate = ramp((clearance - 2.1) / 6.0)
    gate *= np.exp(-.5 * ((front + .38) / .245) ** 2) * ramp((level - .065) / .24)
    gate *= (1 - ramp((level - 1.0) / .26)) * (1 - ramp((side - .17) / .23))
    # The cropped computational domain also has an identity collar.
    for coord, size in zip(grid, labels.shape):
        gate *= ramp((np.minimum(coord, size - 1 - coord) - 1) / 5)

    core = np.exp(-.5 * ((side + .25) / .245) ** 2)
    deep = ramp((level - .28) / .48)
    shelf = np.exp(-.5 * ((side + .02) / .16) ** 2)
    distal = np.exp(-.5 * ((level - .73) / .22) ** 2)
    zero = np.zeros_like(side)
    # Displacements are in atlas millimetres. Both faces of the partition and
    # both blood pools use the same continuous mapping before scan conversion.
    profiles = {
        "giro": (
            width * .225 * core * ramp((level - .095) / .65), zero,
            depth * (.24 * core - .12 * shelf) * deep,
        ),
        "boveda": (
            width * .095 * core * distal, zero,
            depth * .23 * core * deep,
        ),
        # The midseptum bows toward the RA and the distal segment returns
        # toward the LA. The posterior roof does not form a separate deep pocket.
        "arco": (
            width * core * (.21 * deep - .17 * np.exp(-((level - .45) / .21) ** 2)),
            length * .065 * core * deep,
            depth * (.215 * core - .035 * shelf) * deep,
        ),
    }
    # Signed material distances retain thin wall layers better than interpolating label IDs.
    scores = {}
    for code in MATERIALS:
        member = labels == code
        scores[code] = (ndi.distance_transform_edt(member) - ndi.distance_transform_edt(~member)).astype(np.float32)
    baseline_ra_contacts = (labels == 34) & ndi.binary_dilation(own)
    results = {}
    for name, vector in profiles.items():
        across_plane = .20 * length * np.tanh((front + .38) / .20)
        across_septum = .18 * width * np.tanh((side + .25) / .18)
        velocity = return_flow(vector, gate, across_plane, across_septum, basis, spacing)
        source = pullback(grid, velocity)
        moved = (np.max(np.abs(source - grid), axis=0) > .08) & free
        coordinates = source[:, moved]
        ranks = [ndi.map_coordinates(score, coordinates, order=1, mode="nearest") for score in scores.values()]
        candidate = labels.copy()
        candidate[moved] = np.asarray(MATERIALS, dtype=np.uint8)[np.argmax(ranks, axis=0)]
        # A sub-voxel outer wall can round away. Keep a tissue face across any
        # newly exposed native reservoir and across both sides of the septum.
        for blood, wall in ((33, 3), (34, 4)):
            exposed_before = (labels == blood) & ndi.binary_dilation(labels == 0)
            exposed = (candidate == blood) & ndi.binary_dilation(candidate == 0) & ~exposed_before
            candidate[exposed] = wall
        contact = (candidate == 34) & ndi.binary_dilation(candidate == 33)
        candidate[contact & ~baseline_ra_contacts] = 4
        verify_junctions(labels, candidate)
        for code in (33, 34):
            prior_pool = main_lumen(labels == code)
            current_pool = main_lumen(candidate == code)
            near_other = ndi.binary_dilation(~free)
            if np.any(prior_pool[near_other] != current_pool[near_other]):
                raise ValueError(f"{name} cambia una unión del reservorio {code}")
            islands = (candidate == code) & ~current_pool
            new_islands = islands & ~((labels == code) & ~prior_pool)
            candidate[new_islands] = 3 if code == 33 else 4
        verify_junctions(labels, candidate)
        if np.any(candidate[~free] != labels[~free]):
            raise ValueError(f"{name} mueve un tejido ajeno a la partición")
        if np.any((candidate == 34) & ndi.binary_dilation(candidate == 33) & ~baseline_ra_contacts):
            raise ValueError(f"{name} comunica las dos aurículas")
        full = previous.copy()
        full[region] = candidate
        results[name] = full
    return results, [float(v) for v in (centre[0], centre[1], width, length, depth)]


def generate(volumes, baseline, output, cases):
    output.mkdir(parents=True, exist_ok=True)
    selected = json.loads(baseline.read_text())
    tables = {name: {} for name in SHAPES}
    report = {}
    frames = {}
    for file in sorted(volumes.glob("*.json")):
        if cases and file.stem not in cases:
            continue
        meta = json.loads(file.read_text())
        original = np.frombuffer(gzip.decompress(file.with_suffix(".gz").read_bytes()), dtype=np.uint8).reshape(meta["dims"][::-1]).copy()
        original[original == 254] = 0
        key = f"{meta['count']}-{meta['sum']}"
        previous = apply_delta(original, selected[key])
        report[file.stem] = {}
        candidates, frames[key] = rebuild(meta, previous)
        for name, candidate in candidates.items():
            tables[name][key] = delta(original, candidate)
            report[file.stem][name] = {
                "voxeles_modificados": int(np.count_nonzero(candidate != previous)),
                "cambio_volumen_pct": {
                    chamber: round(100 * ((candidate == code).sum() / (previous == code).sum() - 1), 3)
                    for chamber, code in (("AI", 33), ("AD", 34))
                },
            }
    if not report or (cases and set(cases) != set(report)):
        raise ValueError("Faltan volúmenes para la selección indicada")
    for name, table in tables.items():
        (output / (name + ".json")).write_text(json.dumps(table, separators=(",", ":")) + "\n")
    (output / "comprobacion-3d.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "septalFrames.json").write_text(json.dumps(frames) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("volumenes", "hombro", "salida"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--casos", nargs="+")
    args = parser.parse_args()
    generate(args.volumenes, args.hombro, args.salida, args.casos)
