"""Pack the chosen native left atrial wall with a fingerprint of each fitted CT."""

import argparse
import gzip
import json
from pathlib import Path


def surface_key(fitted, meta):
    fingerprint = 2166136261
    for label in fitted:
        fingerprint = (fingerprint ^ label) * 16777619 & 0xFFFFFFFF
    return f"{len(fitted)}-{meta['count']}-{fingerprint:08x}"


def pack(source, table, output):
    profiles = json.loads(table.read_text())
    surfaces = {}
    for file in sorted(source.glob("*.json")):
        meta = json.loads(file.read_text())
        fitted = gzip.decompress(file.with_suffix(".gz").read_bytes()).replace(
            b"\xfe", b"\x00"
        )
        # Exported GPU labels include groove fat. At the point the wall is fitted
        # those voxels still contain background. All other labels are identical.
        key = surface_key(fitted, meta)
        if key in surfaces:
            raise ValueError("Hay dos entradas para una misma geometría")
        surfaces[key] = profiles[f"{meta['count']}-{meta['sum']}"]
    if len(surfaces) != len(profiles) or not surfaces:
        raise ValueError("Faltan geometrías nativas para el perfil seleccionado")
    output.write_text(json.dumps(surfaces, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("volumenes", "seleccion", "salida"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pack(args.volumenes, args.seleccion, args.salida)
