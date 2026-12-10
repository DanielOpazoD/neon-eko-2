"""Score anonymised offline RV tracings against their matched frames and other readers."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def contour(record, width, height):
    if record.get('ilegible'):
        return 'ilegible', None
    if not record.get('cerrado'):
        return 'pendiente', None
    p = np.asarray(record['puntos'], dtype=float)
    if (p.ndim != 2 or p.shape[1] != 2 or len(np.unique(p, axis=0)) < 3
            or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > [width, height])
            or area(p) < 1):
        raise ValueError('Puntos de un contorno cerrado fuera de los límites o sin área.')
    return 'trazado', p


def area(p):
    q = np.roll(p, -1, axis=0)
    return abs(np.sum(p[:, 0]*q[:, 1] - p[:, 1]*q[:, 0])) / 2


def distance_mm(p, q, px_cm):
    # Sample both closed perimeters at one image pixel or finer before comparing.
    def densely(a):
        b = np.roll(a, -1, axis=0)
        return np.concatenate([np.linspace(u, v, max(1, int(np.ceil(np.linalg.norm(v-u)))), endpoint=False)
                               for u, v in zip(a, b)])
    a, b = densely(p), densely(q)
    d = (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) / 2
    return d * 10 / px_cm


def write_table(path, rows, fields):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 4) if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})


def score(key, responses, dest):
    master = key['muestras']
    phases, pairs, agreement, changes, returns = [], [], [], [], []
    readers, polygons, measured, status = set(), {}, {}, {}
    for data in responses:
        reader = data['lector']
        if data['edicion'] != key['edicion'] or reader not in key['ordenes'] or reader in readers:
            raise ValueError('Edición incorrecta, lector desconocido o más de un archivo del mismo lector.')
        readers.add(reader)
        answers = data['respuestas']
        if not set(answers).issubset(key['ordenes'][reader]):
            raise ValueError('Hay cines que no pertenecen a esta asignación.')
        for code in key['ordenes'][reader]:
            item = master[code]
            ctx = {f: item[f] for f in ('caso', 'anatomia', 'vista', 'posicion', 'grados', 'version')}
            base = dict(lector=reader, cine=code, **ctx)
            scale = item['pxPorCm']
            sizes = {}
            for phase in ('ed', 'es'):
                answer = answers.get(code, {}).get(phase, {})
                state, p = contour(answer, item['ancho'], item['alto'])
                status[reader, code, phase] = state
                ref = item['fases'][phase]
                row = dict(**base, fase=phase, cuadro=ref['frameId'], estado=state, tramo=answer.get('ilegible', ''),
                           area_cm2=None, auto_cm2=ref['autoCm2'], diferencia_cm2=None, distancia_borde_mm=None)
                if p is not None:
                    polygons[reader, code, phase] = p
                    sizes[phase] = row['area_cm2'] = area(p) / scale**2
                    if ref['contorno'] is not None:
                        auto = np.array([(t['x'], t['y']) for t in ref['contorno']])
                        row['distancia_borde_mm'] = distance_mm(p, auto, scale)
                        row['diferencia_cm2'] = sizes[phase] - ref['autoCm2']
                phases.append(row)
            fac = 100 * (1 - sizes['es']/sizes['ed']) if len(sizes) == 2 else None
            measured[reader, code] = fac
            auto = item['fac']
            pairs.append(dict(**base, fac_manual=fac, fac_auto=auto,
                              diferencia_pp=fac-auto if fac is not None and auto is not None else None))

    for code, item in master.items():
        for first, second in itertools.combinations(sorted(readers), 2):
            row = dict(cine=code, lector_1=first, lector_2=second, distancia_ed_mm=None, distancia_es_mm=None,
                       diferencia_absoluta_fac_pp=None)
            for phase in ('ed', 'es'):
                p, q = (polygons.get((r, code, phase)) for r in (first, second))
                if p is not None and q is not None:
                    row['distancia_'+phase+'_mm'] = distance_mm(p, q, item['pxPorCm'])
            a, b = (measured[r, code] for r in (first, second))
            if a is not None and b is not None:
                row['diferencia_absoluta_fac_pp'] = abs(a-b)
            agreement.append(row)
    lookup = {(i['caso'], i['anatomia'], i['vista'], i['posicion'], i['version']): code for code, i in master.items()}
    for (case, anat, view, pos, version), code in lookup.items():
        for reader in sorted(readers):
            ctx = dict(lector=reader, caso=case, anatomia=anat, vista=view)
            if version == 'antes':
                after = lookup[case, anat, view, pos, 'despues']
                for phase in ('ed','es'):
                    changes.append(dict(**ctx, posicion=pos, fase=phase, antes=status[reader,code,phase],
                                        despues=status[reader,after,phase]))
            if pos == 3:
                start = lookup[case, anat, view, 0, version]
                a, b = measured[reader,start], measured[reader,code]
                returns.append(dict(**ctx, version=version, fac_centro=a, fac_al_volver=b,
                                    diferencia_pp=b-a if a is not None and b is not None else None))
    dest.mkdir(parents=True, exist_ok=True)
    common = ['lector','cine','caso','anatomia','vista','posicion','grados','version']
    write_table(dest/'fases.csv', phases, common+['fase','cuadro','estado','tramo','area_cm2','auto_cm2','diferencia_cm2','distancia_borde_mm'])
    write_table(dest/'fac.csv', pairs, common+['fac_manual','fac_auto','diferencia_pp'])
    write_table(dest/'entre-lectores.csv', agreement, ['cine','lector_1','lector_2','distancia_ed_mm','distancia_es_mm','diferencia_absoluta_fac_pp'])
    write_table(dest/'legibilidad-pareada.csv', changes, ['lector','caso','anatomia','vista','posicion','fase','antes','despues'])
    write_table(dest/'regreso-al-centro.csv', returns, ['lector','caso','anatomia','vista','version','fac_centro','fac_al_volver','diferencia_pp'])
    summary = {}
    for version in ('antes','despues'):
        subset = [r for r in phases if r['version']==version]
        summary[version] = {s: sum(r['estado']==s for r in subset) for s in ('trazado','ilegible','pendiente')}
    result = dict(edicion=key['edicion'], lectores=sorted(readers), fases=summary)
    (dest/'resumen.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clave', type=Path)
    parser.add_argument('respuestas', nargs='+', type=Path)
    parser.add_argument('-o', '--salida', type=Path, required=True)
    args = parser.parse_args()
    score(json.loads(args.clave.read_text()), [json.loads(f.read_text()) for f in args.respuestas], args.salida)
