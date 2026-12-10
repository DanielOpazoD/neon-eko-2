"""Calcula el cociente VTI del TSVI / VTI aórtico entre adquisiciones del mismo examen."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from extraer_echoxflow import annotations, array, blocks


def compute(sources, cache, csv_path):
    aortic = defaultdict(list)
    with csv_path.open() as stream:
        for row in csv.DictReader(stream):
            if row['source'] == 'EchoXFlow' and row['mode'].lower() == 'cw' and row['eligible'] == 'True' and not row['duplicate_of']:
                aortic[row['exam']].append(float(row['vti_cm']))
    output = []
    for exam, vti_aortic in aortic.items():
        pw, seen = [], set()
        for record in sources.get(exam, []):
            rid = record['recording_id']
            data = (cache / f'{exam}-{rid}.tar').read_bytes()
            if hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError(f'Huella incorrecta del PW en {rid}')
            prefix = f'exams/{exam}/{rid}.zarr/'
            members = {k[len(prefix):]: v for k, v in blocks(data).items() if k.startswith(prefix)}
            metadata = json.loads(members['.zmetadata'])['metadata']
            if '1d_pulsed_wave_doppler' not in metadata['.zattrs']['content_types']:
                raise ValueError(f'Falta modalidad PW en {rid}')
            for a in annotations(metadata['.zattrs']['recording_manifest']):
                links = a.get('links', {})
                if (links.get('measure_id') != 'Cardiac/SD/Aortic/LVOT Trace/Manual'
                        or links.get('geometry_kind') != 'polyline' or links.get('coordinate_type') != 'spectral'):
                    continue
                key = a['value']['zarr_path']
                points = array(key, metadata, members).astype(float)
                if not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) < 0):
                    raise ValueError(f'Coordenadas no válidas en {rid}/{key}')
                signature = points.tobytes()
                if signature in seen:
                    continue
                seen.add(signature)
                v = points[:, 1] * (1 if np.median(points[:, 1]) >= 0 else -1)
                vti = float(100 * np.trapezoid(np.maximum(0, v), points[:, 0]))
                pw.append(dict(recording_id=rid, source_path=key, vti_cm=vti))
        aortic_median = median(vti_aortic)
        output.append(dict(exam_id=exam, lvot_traces=pw, median_av_vti_cm=aortic_median,
                           median_lvot_vti_cm=median([i['vti_cm'] for i in pw]) if pw else None,
                           dvi=median([i['vti_cm'] for i in pw])/aortic_median if pw else None))
    return sorted(output, key=lambda r: r['exam_id'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('csv', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    rows = compute(json.loads(args.manifest.read_text())['sources'], args.cache, args.csv)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
