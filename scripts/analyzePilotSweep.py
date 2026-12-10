"""Audit fixed-cursor PW/CW acquisitions and a disjoint, velocity-adjacent EchoXFlow sample."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from auditStep4Adjustment import SCALE_FIELDS
from compareStep4Doppler import Beat, direction, load_eko, measure
from referencias.extraer_echoxflow import annotations, array, blocks

ROOT = Path(__file__).resolve().parents[1]
STEP4 = ROOT / 'docs/paso-4'
ANGLES = (-6, -3, 0, 3, 6)
CASES = ('normal-excellent-window', 'aortic-stenosis-severe', 'hocm-sam', 'hfref-severe-mr', 'inferior-rwma')
EA, MCHO = CASES[1:3]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_acquisitions(folder):
    series = json.loads((folder/'series.json').read_bytes())
    expected = {(case, mode, angle) for case in CASES for mode in ('pw', 'cw') for angle in ANGLES}
    check(len(series) == len(expected) and {(r['caseId'], r['modality'], r['tilt']) for r in series} == expected,
          'Se requieren las 50 posiciones, incluidas las fallidas')
    rows, curves = [], {}
    for entry in series:
        case, mode, tilt = entry['caseId'], entry['modality'], entry['tilt']
        location = folder/case/mode
        path = location/(entry['view'] + '.json')
        data = json.loads(path.read_bytes())
        master = (location/'principal.json').read_bytes()
        center = json.loads(master)
        check((data['caseId'], data['modality'], data['deltaTiltDeg']) == (case, mode, tilt), str(path))
        row = dict(caso=case, modalidad=mode, tilt_grados=tilt, estado='sin_cursor', motivo='',
                   vmax_m_s=None, vti_cm=None, gradiente_medio_mmHg=None, pico_pct=None, sentido=None,
                   cuadros_ey_central=None, cuadros_centro_TSVI=None, fuente_al_pico=None,
                   estructura_rayo_mas_rapida=None, png_sha256=None)
        rows.append(row)
        if not data['target']['ok']:
            check(not center['target']['ok'], 'Se perdió el cursor de referencia')
            row['motivo'] = data['target'].get('reason') or data['target'].get('message') or 'sin cursor central'
            continue
        main, acquired = center['acquisition'], data['acquisition']
        if tilt:
            check(data['cursorReplay']['sourceSha256'] == sha(master), 'Toma central incorrecta')
        check(main.keys() == acquired.keys() and all(main[k] == acquired[k] for k in main if k != 'probe'),
              'Cambió un ajuste de adquisición')
        check(all(data['probe'][k] == v for k, v in center['probe'].items() if k != 'tiltDeg') and
              abs(data['probe']['tiltDeg'] - center['probe']['tiltDeg'] - tilt) < 1e-8, 'Maniobra no aislada')
        check(data['axes'] == center['axes'] and all(center['strip'].get(k) == data['strip'].get(k) for k in SCALE_FIELDS),
              'Cambió la calibración de tiempo o velocidad')
        check(data['pipeline']['backend'] == 'webgl2-procedural' and data['pixelCheck']['equal'] and
              data['pixelCheck']['compared'] > 0, 'Adquisición sin verificar')
        image = path.with_suffix('.png')
        check(sha(image.read_bytes()) == data['pngSha256'], 'PNG modificado')
        row['png_sha256'] = data['pngSha256']
        if mode == 'pw':
            mid = data['midEjection']
            row.update(cuadros_ey_central=mid['frames'], cuadros_centro_TSVI=mid['structureAtGate'].get('Lvot', 0),
                       fuente_al_pico=mid['peakFlowStructure'])
        ray = data['rayAudit']
        if ray:
            row['estructura_rayo_mas_rapida'] = max(ray, key=lambda k: abs(ray[k]['projectedMps']))
        trace = data['nativeTrace']
        if not trace['ok']:
            row.update(estado='sin_traza', motivo=trace.get('reason') or trace.get('message'))
            continue
        axis = np.asarray(data['axes']['columnTimeS'])
        beat = Beat(entry['view'], case, mode, 'EKO', np.asarray(Image.open(image).convert('L')),
                    axis, data['axes']['rowVelocityMps'], axis[trace['columnIndices']], trace['velocitiesMps'])
        metrics = measure(beat)
        check(abs(metrics['vmax_mps'] - trace['vmaxMps']) < 1e-6, 'Vmáx incoherente con el trazado')
        row.update(estado='trazada', vmax_m_s=trace['vmaxMps'], vti_cm=trace['vtiCm'],
                   gradiente_medio_mmHg=trace['meanGradientMmHg'] if mode == 'cw' else None,
                   pico_pct=100*metrics['time_to_peak_fraction'], sentido='negativo' if direction(beat) < 0 else 'positivo')
        curves[case, mode, tilt] = beat
    return rows, curves


def adjacent_reference(archive_path, prior_peak, adjusted_peak):
    inventory = json.loads((STEP4/'echoxflow/cribado-cw.json').read_bytes())
    original = json.loads((STEP4/'echoxflow/rangos.json').read_bytes())
    excluded = {r['exam_id'] for r in original['records']}
    counts = Counter()
    by_exam = defaultdict(list)
    for r in inventory['candidates']:
        check(r['status'] == 'leido', 'Cribado incompleto')
        if r['exam_id'] in excluded or not r['av_traces']:
            continue
        peak = max(max(abs(t['minimum_mps']), abs(t['maximum_mps'])) for t in r['av_traces'])
        by_exam[r['exam_id']].append((peak, r))
    results = []
    with ZipFile(archive_path) as z:
        check(json.loads(z.read('cribado-cw.json')) == inventory and json.loads(z.read('rangos.json')) == original,
              'El archivo de referencia pertenece a otra revisión')
        for exam, records in sorted(by_exam.items()):
            if not 3.5 <= max(peak for peak, _ in records) < 4.0:
                continue
            fractions, seen, recording_ids = [], set(), []
            for peak, r in records:
                if not 3.5 <= peak < 4.0:
                    continue
                rid = r['recording_id']
                raw = z.read(f'cribado/{exam}-{rid}.tar')
                check(sha(raw) == r['sha256'], 'Fragmento clínico distinto del cribado')
                prefix = f'exams/{exam}/{rid}.zarr/'
                members = {k[len(prefix):]: v for k, v in blocks(raw).items() if k.startswith(prefix)}
                meta = json.loads(members['.zmetadata'])['metadata']
                attrs = meta['.zattrs']
                check((attrs['exam_id'], attrs['recording_id']) == (exam, rid) and
                      '1d_continuous_wave_doppler' in attrs['content_types'], 'Identidad clínica no concordante')
                paths = [a['value']['zarr_path'] for a in annotations(attrs['recording_manifest'])
                         if a['kind'] == 'measurement' and a['links'].get('geometry_kind') == 'polyline' and
                         a['links'].get('coordinate_type') == 'spectral' and
                         a['links'].get('measure_id') == 'Cardiac/SD/Aortic/AV Trace/Manual']
                check(paths == [t['path'] for t in r['av_traces']], 'Cambió el conjunto de anotaciones')
                recording_ids.append(rid)
                for key, inv in zip(paths, r['av_traces']):
                    pts = array(key, meta, members).astype('<f8')
                    signature = sha(pts.tobytes())
                    counts['anotaciones'] += 1
                    if signature in seen:
                        counts['repetidas'] += 1
                        continue
                    seen.add(signature)
                    times, velocity = pts.T
                    check(np.isfinite(pts).all() and (np.diff(times) >= 0).all() and times[-1] > times[0],
                          'Geometría clínica ilegible')
                    check((float(min(velocity)), float(max(velocity))) == (inv['minimum_mps'], inv['maximum_mps']),
                          'Velocidad no coincide con el cribado')
                    oriented = velocity * (1 if np.median(velocity) >= 0 else -1)
                    fractions.append(100 * (times[np.argmax(oriented)] - times[0]) / (times[-1] - times[0]))
            median = float(np.median(fractions))
            results.append(dict(examen=exam, grabaciones=recording_ids, trazas_unicas=len(fractions), pico_mediano_pct=median,
                                error_antes_pp=abs(median-prior_peak), error_ajustado_pp=abs(median-adjusted_peak)))
    return dict(revision=inventory['revision'], licencia=original['license'], excluidos_calibracion=len(excluded),
                examenes=len(results), grabaciones=sum(len(r['grabaciones']) for r in results),
                trazas_unicas=sum(r['trazas_unicas'] for r in results), anotaciones=counts['anotaciones'],
                duplicados=counts['repetidas'], por_examen=results,
                pico_mediano_pct=float(np.median([r['pico_mediano_pct'] for r in results])) if results else None,
                mas_proximos_ajuste=sum(r['error_ajustado_pp'] < r['error_antes_pp'] for r in results),
                mas_proximos_anterior=sum(r['error_ajustado_pp'] > r['error_antes_pp'] for r in results),
                error_mediano_antes_pp=float(np.median([r['error_antes_pp'] for r in results])) if results else None,
                error_mediano_ajustado_pp=float(np.median([r['error_ajustado_pp'] for r in results])) if results else None)


def figure(curves, rows, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.1), layout='constrained')
    for case, label, color, marker in [(EA, 'EA severa', '#146765', 'o'), (MCHO, 'MCHO con SAM', '#953950', 's')]:
        beat = curves.get((case, 'cw', 0))
        if beat is not None:
            t = beat.trace_t
            a.plot(100*(t-t[0])/(t[-1]-t[0]), direction(beat)*beat.trace_v, color=color, lw=2, label=label)
        subset = sorted((r for r in rows if r['caso'] == case and r['modalidad'] == 'cw'), key=lambda r: r['tilt_grados'])
        b.plot([r['tilt_grados'] for r in subset], [r['pico_pct'] if r['pico_pct'] is not None else np.nan for r in subset],
               marker=marker, color=color, lw=2, label=label)
    a.set(xlabel='Eyección trazada (%)', ylabel='Magnitud de velocidad (m/s)', xlim=(0,100), ylim=(0,None),
          title='Envolventes CW en A5C central')
    b.set(xlabel='Inclinación respecto a A5C (°)', ylabel='Tiempo al pico (% de la eyección trazada)',
          xticks=ANGLES, ylim=(0,100), title='Efecto de inclinar con el cursor fijo')
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.22)
        ax.legend(frameon=False)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--capturas', type=Path, default=ROOT/'build/paso4-barrido-piloto')
    cli.add_argument('--referencia', type=Path, default=ROOT/'build/paso-4/EchoXFlow-validacion-offline.zip')
    cli.add_argument('--salida', type=Path, required=True)
    args = cli.parse_args()
    rows, curves = source_acquisitions(args.capturas)
    before = measure(load_eko(STEP4/'eko','cw'))
    after = measure(load_eko(STEP4/'ajustes/eko','cw'))
    reference = adjacent_reference(args.referencia, 100*before['time_to_peak_fraction'], 100*after['time_to_peak_fraction'])
    lookup = {(r['caso'],r['modalidad'],r['tilt_grados']): r for r in rows}
    comparison = []
    for tilt in ANGLES:
        ea, mcho = (lookup[(c,'cw',tilt)] for c in (EA,MCHO))
        gap = mcho['pico_pct'] - ea['pico_pct'] if ea['pico_pct'] is not None and mcho['pico_pct'] is not None else None
        comparison.append(dict(tilt_grados=tilt, pico_EA_pct=ea['pico_pct'], pico_MCHO_pct=mcho['pico_pct'],
                               diferencia_pp=gap, ambas_salida=ea['sentido']==mcho['sentido']=='negativo'))
    pw = [r for r in rows if r['modalidad']=='pw' and r['estado']=='trazada']
    def centered(r):
        return r['cuadros_ey_central'] > 0 and r['cuadros_centro_TSVI']*2 > r['cuadros_ey_central']
    pw_original = json.loads((STEP4/'ajustes/eko/pw/principal.json').read_bytes())
    cw_center = json.loads((args.capturas/EA/'cw/principal.json').read_bytes())
    guided = next(rec for rec in json.loads((STEP4/'ajustes/cw-cinco-latidos.json').read_bytes()) if rec['acquisition']=='despues')
    beat = next(b for b in guided['beats'] if b['beat_index']==cw_center['nativeTrace']['beatIndex'])
    centers = dict(pw_png_identico=lookup[(CASES[0],'pw',0)]['png_sha256']==pw_original['pngSha256'],
                   cw_cursor_guiado_identico=guided['beamAngleRad']==cw_center['acquisition']['cursorThetaRad'] and
                   guided['depthCm']==cw_center['acquisition']['gateDepthCm'],
                   cw_pico_y_vti_reproducidos=beat['peak_velocity_mps']==cw_center['nativeTrace']['vmaxMps'] and
                   beat['vti_cm']==cw_center['nativeTrace']['vtiCm'] and
                   abs(beat['time_to_peak_pct']-lookup[(EA,'cw',0)]['pico_pct'])<1e-6)
    check(all(centers.values()), 'No se reprodujeron los controles de la adquisición central')
    summary = dict(intentos=len(rows),trazados={mode:sum(r['estado']=='trazada' and r['modalidad']==mode for r in rows)
                   for mode in ('pw','cw')}, motivos=dict(Counter(r['motivo'] for r in rows if r['estado']!='trazada')),
                   controles_centrales=centers, pw_trazados_con_centro_en_TSVI=sum(centered(r) for r in pw),
                   comparacion_cw=comparison, separacion_interior=all(r['ambas_salida'] and r['diferencia_pp'] is not None and
                   r['diferencia_pp']>0 for r in comparison if abs(r['tilt_grados'])<=3), contraste_clinico_cw=reference)
    args.salida.mkdir(exist_ok=True, parents=True)
    with (args.salida / 'adquisiciones.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (args.salida / 'resultados.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8'
    )
    figure(curves, rows, args.salida / 'cw-inclinacion.png')
    print('Adquisiciones', len(rows), '· trazados', summary['trazados'], '· exámenes adicionales', reference['examenes'])


if __name__ == '__main__':
    main()
