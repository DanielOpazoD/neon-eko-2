"""Compare the same WebGL2 PLAX sweep before and after the eccentric-chord guard."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

from auditLvotCalipers import digest, split_calipers


def audit(name, before, after):
    studies = sorted(f.relative_to(before) for f in before.rglob('captura.json'))
    if len(studies) != 20 or studies != sorted(f.relative_to(after) for f in after.rglob('captura.json')):
        raise ValueError(f'{name}: faltan casos o anatomías')
    rows, timings = [], [[], []]
    frame_count = 0
    for path in studies:
        a, b = (json.loads((folder / path).read_text()) for folder in (before, after))
        for field in ('id', 'view', 'anatomy', 'display', 'quality', 'sector', 'polar', 'settings', 'frames'):
            if a[field] != b[field]:
                raise ValueError(f'{path}: cambió {field}')
        if digest((before / path).with_name('sectores.gz')) != digest((after / path).with_name('sectores.gz')):
            raise ValueError(f'{path}: cambió el gris o el mapa nativo')
        frame_count += len(a['frames'])
        if len(a['plaxStages']) != len(b['plaxStages']) or len(b['plaxStages']) != 4:
            raise ValueError(f'{path}: estaciones incompletas')
        for k, (s, t) in enumerate(zip(a['plaxStages'], b['plaxStages'])):
            if (s['degrees'], s['first'], s['last']) != (t['degrees'], t['first'], t['last']):
                raise ValueError(f'{path}: movimiento distinto')
            old, others = split_calipers(s['result'])
            new, companions = split_calipers(t['result'])
            if others != companions or (new is not None and old != new):
                raise ValueError(f'{path}: la medición no procede de los mismos extremos y cuadro')
            survey = t['result'].get('lvotSweep', {})
            reason = t['result'].get('lvotLimit', '')
            if reason == 'eccentric' and (new or not old or survey['cut']['beats'] < 2 or survey['wider']['beats'] < 2):
                raise ValueError(f'{path}: falta repetición para descartar la cuerda')
            if b['anatomy'] == 'rodero' and (old or new or reason != 'tract'):
                raise ValueError(f'{path}: calibre sin tracto identificado')
            tilt = t['degrees']
            if b['anatomy'] == 'analytic' and k == 3 and tilt == 0 and not new:
                raise ValueError(f'{path}: se perdió la lectura al regresar a 0°')
            if b['id'] == 'pericardial-effusion-tamponade' and b['anatomy'] == 'analytic':
                if tilt == 4 and k > 0 and reason != 'eccentric':
                    raise ValueError(f'{path}: aceptó una cuerda corta tras el barrido')
                if tilt == 0 and not new:
                    raise ValueError(f'{path}: no recuperó el diámetro al volver al centro')
                if tilt == 4 and k == 0 and survey.get('status') != 'single':
                    raise ValueError(f'{path}: certificó un único plano excéntrico')
            for values, stage in zip(timings, (s, t)):
                values.append(stage['elapsedMs'])
            rows.append({'serie': name, 'caso': b['id'], 'anatomia': b['anatomy'], 'posicion': k + 1, 'inclinacion_grados': tilt,
                         'distancia_al_eje_3d_mm': round(10*t['axisDistanceCm'], 2) if 'axisDistanceCm' in t else None,
                         'antes_cm': round(old['valueCm'], 3) if old else None, 'despues_cm': round(new['valueCm'], 3) if new else None,
                         'cuadro_diametro': (new or old or {}).get('frameId'), 'estado': reason or survey.get('status'),
                         'latidos_plano': survey.get('cut', {}).get('beats'), 'latidos_plano_mayor': survey.get('wider', {}).get('beats'),
                         'otros_calibres_identicos': len(others)})
    costs = [(round(median(ts), 2), round(sorted(ts)[int(0.95*len(ts))], 2)) for ts in timings]
    print(name, len(studies), 'pares de cines,', frame_count, 'pares de cuadros,', len(rows), 'posiciones. PLAX p50/p95 ms (antes, después)', costs)
    print(dict(Counter(r['estado'] for r in rows)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--serie', action='append', nargs=3, metavar=('NOMBRE', 'ANTES', 'DESPUES'), required=True)
    args = parser.parse_args()
    rows = [row for name, before, after in args.serie for row in audit(name, Path(before), Path(after))]
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
