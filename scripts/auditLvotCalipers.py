"""Compare paired native WebGL2 PLAX cines and write one row per measured position."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.digest()


def stations(capture):
    if 'plaxStages' in capture:
        return [(s['degrees'], s['result'], s['elapsedMs']) for s in capture['plaxStages']]
    return [(0, capture['measurements']['plax'], None)]


def split_calipers(result):
    calipers = {c['measurementId']: c for c in result.get('calipers', [])}
    return calipers.pop('lvot-diameter', None), calipers


def main(data, table):
    names = ['low-80', 'low-100', 'high-80', 'high-100', 'inclinacion', 'ganancia--12', 'ganancia-12']
    rows, timings = [], {'antes': [], 'final': []}
    frames = studies = companion = 0
    for name in names:
        before, after = data / ('antes-' + name), data / ('final-' + name)
        controls = sorted(f.relative_to(before) for f in before.rglob('captura.json'))
        candidates = sorted(f.relative_to(after) for f in after.rglob('captura.json'))
        expected = 6 if name.startswith('ganancia') else 20
        if controls != candidates or len(controls) != expected:
            raise ValueError(f'Matriz incompleta en {name}: {len(controls)} / {len(candidates)}')
        for path in controls:
            left, right = before / path, after / path
            a, b = (json.loads(f.read_text()) for f in (left, right))
            fields = ('frames', 'id', 'view', 'anatomy', 'quality', 'display', 'sector', 'polar', 'settings', 'ctrl', 'backend')
            if (any(a[key] != b[key] for key in fields)
                    or digest(left.with_name('sectores.gz')) != digest(right.with_name('sectores.gz'))):
                raise ValueError(f'Cines no emparejados en {name}/{path}')
            frames += len(a['frames'])
            studies += 1
            left_stations, right_stations = stations(a), stations(b)
            expected_angles = [0, 4, -4, 0] if name == 'inclinacion' else [0]
            if [s[0] for s in left_stations] != expected_angles or [s[0] for s in right_stations] != expected_angles:
                raise ValueError(f'Faltan posiciones en {name}/{path}')
            for pos, ((angle, old, old_ms), (new_angle, new, new_ms)) in enumerate(zip(left_stations, right_stations)):
                old_cal, old_others = split_calipers(old)
                new_cal, new_others = split_calipers(new)
                if old_others != new_others or angle != new_angle:
                    raise ValueError(f'Otros calibres o plano cambiaron en {name}/{path}/{pos}')
                if old_cal and new_cal and (old_cal['frameId'], old_cal['beatIndex']) != (new_cal['frameId'], new_cal['beatIndex']):
                    raise ValueError(f'Cuadros de mesosístole diferentes en {name}/{path}/{pos}')
                companion += len(old_others)
                if old_ms is not None:
                    timings['antes'].append(old_ms)
                    timings['final'].append(new_ms)
                rows.append({'serie': name, 'caso': b['id'], 'anatomia': b['anatomy'], 'calidad': b['quality'],
                             'sector_grados': b['settings']['sectorDeg'], 'ganancia_db': b['settings']['gainDb'],
                             'posicion': pos + 1, 'tilt_grados': angle, 'cuadro_mesosistolico': (new_cal or old_cal or {}).get('frameId'),
                             'antes_cm': round(old_cal['valueCm'], 4) if old_cal else None,
                             'despues_cm': round(new_cal['valueCm'], 4) if new_cal else None,
                             'motivo_si_pendiente': '' if new_cal else new.get('lvotLimit') or new.get('reason') or 'sin calibre',
                             'otros_calibres_identicos': len(old_others)})
    # A different sector changes the polar sampling of the same central slice.
    # The previous reader moved by up to 4.8 mm here. A missing number cannot count as agreement.
    for quality in ('low', 'high'):
        pairs = {}
        for row in rows:
            if row['serie'] in (quality + '-80', quality + '-100') and row['anatomia'] == 'analytic':
                pairs.setdefault(row['caso'], {})[row['sector_grados']] = row['despues_cm']
        for patient, pair in pairs.items():
            if pair.get(80) is None or pair.get(100) is None or abs(pair[80] - pair[100]) > 0.05:
                raise ValueError(f'El diámetro central varía más de 0,5 mm o falta en {patient}/{quality}: {pair}')
        if len(pairs) != 10:
            raise ValueError(f'Faltan casos centrales en {quality}: {len(pairs)}')
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{studies} cines, {len(rows)} posiciones, {frames} cuadros idénticos y {companion} calibres acompañantes idénticos.')
    for version, samples in timings.items():
        ordered = sorted(samples)
        print(f'PLAX completo {version}, p50 {median(ordered):.2f} ms, p95 {ordered[int(0.95 * len(ordered))]:.2f} ms.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('table', type=Path)
    args = parser.parse_args()
    main(args.data, args.table)
