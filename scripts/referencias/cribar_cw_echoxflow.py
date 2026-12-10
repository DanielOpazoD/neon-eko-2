"""Revisa los candidatos CW del catálogo fijado y verifica sus anotaciones aórticas."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request

import numpy as np

from extraer_echoxflow import annotations, array, blocks

LABEL = 'Cardiac/SD/Aortic/AV Trace/Manual'
CW = '1d_continuous_wave_doppler'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def catalog_rows(path, table):
    # Croissant stores two very large JSON tables. The pinned file is indented one row per block.
    with path.open('rb') as stream:
        for line in stream:
            if line.strip() == f'"@id": "{table}",'.encode():
                break
        else:
            raise ValueError(f'Falta la tabla {table}')
        for line in stream:
            if line.startswith(b'      "data": ['):
                break
        row = []
        for line in stream:
            if line.startswith(b'      ]'):
                return
            row.append(line)
            if line.startswith(b'        }'):
                yield json.loads(b''.join(row).rstrip().rstrip(b','))
                row.clear()
        raise ValueError(f'Tabla incompleta: {table}')


def candidates(path):
    cw = {r['recordings/recording_id']: r['recordings/exam_id'] for r in catalog_rows(path, 'recordings')
          if CW in r['recordings/content_types']}
    ids = set()
    for a in catalog_rows(path, 'arrays'):
        rid, key, shape = a['arrays/recording_id'], a['arrays/array_path'], a['arrays/shape']
        if (rid in cw and re.fullmatch(r'annotations/measurement_[a-z0-9_/]+points', key)
                and len(shape) == 2 and shape[1] == 2 and shape[0] >= 25):
            ids.add((cw[rid], rid))
    return ids


def inspect(data, exam, recording):
    scope = f'exams/{exam}/{recording}.zarr/'
    members = {k[len(scope):]: v for k, v in blocks(data).items() if k.startswith(scope)}
    metadata = json.loads(members['.zmetadata'])['metadata']
    root = metadata['.zattrs']
    if root['recording_id'] != recording or root['exam_id'] != exam or CW not in root['content_types']:
        raise ValueError(f'Identidad o modalidad incorrecta para {recording}')
    traces = []
    for entry in annotations(root['recording_manifest']):
        link = entry.get('links', {})
        if (entry['kind'] != 'measurement' or link.get('measure_id') != LABEL or
                link.get('coordinate_type') != 'spectral' or link.get('geometry_kind') != 'polyline'):
            continue
        key = entry['value']['zarr_path']
        points = array(key, metadata, members)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError(f'Traza ilegible en {recording}/{key}')
        # This scanner labels systolic aortic outflow below the baseline. Keep both extrema
        # in the ledger so that direction and crossing of the baseline can be audited.
        traces.append(dict(path=key, points=len(points), minimum_mps=float(min(points[:, 1])),
                           maximum_mps=float(max(points[:, 1]))))
    return traces


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('ledger', type=Path)
    ap.add_argument('cache', type=Path)
    ap.add_argument('--catalogo', type=Path, help='Verifica también el denominador contra croissant.json.')
    ap.add_argument('--descargar', action='store_true', help='Recupera de EchoXFlow los prefijos ausentes en caché.')
    args = ap.parse_args()
    ledger = json.loads(args.ledger.read_text())
    rows = ledger['candidates']
    if args.catalogo:
        with args.catalogo.open('rb') as raw:
            if hashlib.file_digest(raw, 'sha256').hexdigest() != ledger['catalogueSha256']:
                raise ValueError('SHA-256 del catálogo incorrecto')
        listed = {(r['exam_id'], r['recording_id']) for r in rows}
        if candidates(args.catalogo) != listed:
            raise ValueError('El denominador no coincide con el catálogo')
    args.cache.mkdir(exist_ok=True, parents=True)
    validated = 0
    for row in rows:
        if row.get('status') != 'leido':
            continue
        exam, rid = row['exam_id'], row['recording_id']
        path = args.cache / f'{exam}-{rid}.tar'
        if not path.exists() and args.descargar:
            start, end = row['byte_range']
            url = f"{ledger['baseUrl']}/resolve/{ledger['revision']}/exams/{exam}.tar?offset={start}"
            req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
            with urllib.request.urlopen(req, timeout=90) as response:
                if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/'):
                    raise ValueError(f'Rango no atendido para {rid}')
                data = response.read(end-start+2)
            if digest(data) != row['sha256']:
                raise ValueError(f'SHA-256 incorrecto en la descarga de {rid}')
            path.write_bytes(data)
        data = path.read_bytes()
        if digest(data) != row['sha256'] or inspect(data, exam, rid) != row['av_traces']:
            raise ValueError(f'La huella o las trazas no coinciden en {rid}')
        validated += 1
    print(f'{validated} registros CW verificados de {len(rows)} candidatos catalogados.')


if __name__ == '__main__':
    main()
