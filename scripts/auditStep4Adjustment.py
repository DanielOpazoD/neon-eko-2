"""Compare the two production acquisitions against the same frozen EchoXFlow reference."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from compareStep4Doppler import direction, display_strip, load_eko, load_reference


STEP4 = Path(__file__).resolve().parents[1] / 'docs/paso-4'
MODES = ('pw', 'cw')
SCALE_FIELDS = ('width', 'height', 'kind', 'topValue', 'bottomValue', 'secondsPerColumn',
                'sweepSpeedMmPerS', 'wallFilterMps', 'frequencyMHz', 'prfHz', 'maxPrfHz',
                'nyquistMps', 'gateDepthCm', 'hprfActive', 'estimatorIntervalS')
ACQUISITION_FIELDS = ('caseId', 'modality', 'deltaTiltDeg', 'seed', 'probe', 'view', 'input2D',
                      'target', 'acquisition', 'axes', 'rrS', 'pipeline')
METRICS = ('vmax_mps', 'vti_cm', 'mean_gradient_mmhg', 'duration_ms', 'time_to_peak_fraction',
           'post_p95_over_reference_p95', 'central_p95_over_reference_p95')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit_acquisitions(before, after):
    report = []
    patterns = [f'{mode}/*.json' for mode in MODES]
    paths = [{p.relative_to(root) for pattern in patterns for p in root.glob(pattern)}
             for root in (before, after)]
    check(paths[0] and paths[0] == paths[1], 'Las colecciones de tomas son distintas')
    for path in sorted(paths[0]):
        old, new = [read(root/path) for root in (before, after)]
        for field in ACQUISITION_FIELDS:
            check(old[field] == new[field], f'{path}: cambió {field}')
        for field in SCALE_FIELDS:
            check(old['strip'].get(field) == new['strip'].get(field), f'{path}: cambió strip/{field}')
        for root, record in [(before, old), (after, new)]:
            check(record['pngSha256'] == sha((root/path).with_suffix('.png')), f'{root/path}: hash PNG')
            check(record['pixelCheck']['equal'] and record['pixelCheck']['compared'] > 0,
                  f'{root/path}: la matriz no coincide con la consola')
        replay = new.get('cursorReplay')
        guide_delta = None
        if replay:
            check(sha(before/path) == replay['sourceSha256'], f'{path}: cursor sin procedencia verificable')
            previous, suggested = old['target'], replay['suggestedTarget']
            if suggested.get('ok'):
                guide_delta = dict(cambio_profundidad_mm=10*(suggested['rCm']-previous['rCm']),
                                   cambio_angulo_grados=float(np.degrees(suggested['thetaRad']-previous['thetaRad'])))
        nt0, nt1 = old['nativeTrace'], new['nativeTrace']
        locus = 'Lvot' if path.parent.name == 'pw' else 'AorticRoot'
        ray_peaks = []
        for record in (old, new):
            sample = record['rayAudit'].get(locus)
            if sample is None:
                ray_peaks.append(None)
                continue
            marks = record['phaseMarks']
            ray_peaks.append(dict(v_axial_m_s=sample['projectedMps'], v_3d_m_s=sample['trueSpeedMps'],
                                  fraccion_eyeccion=(sample['phase']-marks['ejectionStart']) /
                                                    (marks['ejectionEnd']-marks['ejectionStart'])))
        report.append(dict(toma=path.with_suffix('').as_posix(), controles_y_ejes_identicos=True,
                           filas_velocidad=len(new['axes']['rowVelocityMps']),
                           columnas_tiempo=len(new['axes']['columnTimeS']),
                           escala_solicitada_m_s=new['acquisition']['spectral']['scaleMps'],
                           limites_pantalla_m_s=[new['strip']['bottomValue'], new['strip']['topValue']],
                           segundos_por_columna=new['strip']['secondsPerColumn'],
                           cambio_en_sugerencia_de_guia=guide_delta,
                           envolvente_nativa_identica=nt0 == nt1, estructura_rayo=locus,
                           pico_rayo_central_antes_despues=ray_peaks,
                           original_png=old['pngSha256'], ajuste_png=new['pngSha256'],
                           vmax_m_s=[nt0.get('vmaxMps'), nt1.get('vmaxMps')],
                           vti_cm=[nt0.get('vtiCm'), nt1.get('vtiCm')]))
    return report


def fast_cw_time(beat, baseline):
    """Image-domain centroid, using one time window and one velocity band for both EKO runs."""
    v = direction(baseline) * baseline.velocity
    vmax = np.max(direction(baseline) * baseline.trace_v)
    start, end = baseline.trace_t[[0, -1]]
    t = beat.time
    rows = (v >= .90*vmax) & (v <= 1.05*vmax)
    systole = (t >= start) & (t <= end)
    background = (t >= end + .040) & (t <= end + .100)
    check(np.any(rows) and np.any(background), 'Falta soporte para el control temporal de imagen')
    roi = beat.image[rows].astype(float)
    floor = np.percentile(roi[:, background], 95)
    weights = np.maximum(0, roi[:, systole] - floor).sum(axis=0)
    check(weights.sum() > 0, 'No se detectó señal en la banda rápida del CW')
    return float(np.average((t[systole]-start)/(end-start), weights=weights))


def audit_sources(before, after, index):
    summaries = [read(root/'comparacion/resultados.json') for root in (before, after)]
    ref_sha = sha(index)
    for root, result in zip((before, after), summaries):
        check(result['provenance']['referenceIndexSha256'] == ref_sha, 'Cambió el índice clínico')
        for mode in MODES:
            check(result['provenance']['ekoPrincipalSha256'][mode] == sha(root/f'eko/{mode}/principal.json'),
                  f'La comparación no corresponde a {root}/eko/{mode}')
    sources = [[r for r in s['beats'] if r['source'] == 'EchoXFlow'] for s in summaries]
    check(sources[0] == sources[1], 'Cambió la identidad, elegibilidad o medición de las trazas clínicas')
    reference = {b.key: b for b in load_reference(index)}
    check({r['key'] for r in sources[0]} == set(reference), 'Cambió la colección clínica del índice')
    audit = dict(indice_echoxflow_sha256=ref_sha, anotaciones_clinicas_identicas=len(reference),
                 pw={}, cw={})
    pairs = {}
    for mode in MODES:
        clinical = [r for r in sources[1] if r['mode']==mode and r['eligible']]
        m0, m1 = [s['comparisons'][mode] for s in summaries]
        check(m0['shape_percentiles'] == m1['shape_percentiles'] and m0['exam_medians'] == m1['exam_medians'],
              f'{mode}: cambiaron la forma o los parámetros clínicos')
        med = m1['metrics']['vmax_mps']['echo']['median']
        sample = min(clinical, key=lambda r: (abs(r['vmax_mps']-med), r['key']))
        beats = [load_eko(root/'eko', mode) for root in (before, after)] + [reference[sample['key']]]
        rows = [next(r for r in res['beats'] if r['source']=='EKO' and r['mode']==mode)
                for res in summaries] + [sample]
        metrics = {}
        for field in METRICS:
            old, new = m0['metrics'][field], m1['metrics'][field]
            check(old['echo'] == new['echo'], f'{field}: cambió la referencia')
            if old['eko'] is not None:
                values = np.array([exam['metrics'][field] for exam in m1['exam_medians']
                                   if exam['metrics'][field] is not None])
                error0, error1 = np.abs(values - old['eko']), np.abs(values - new['eko'])
                metrics[field] = dict(antes=old['eko'], despues=new['eko'], delta=new['eko']-old['eko'],
                                      mediana_clinica=new['echo']['median'],
                                      iqr_clinico=[new['echo']['q25'], new['echo']['q75']],
                                      examenes_con_medida=len(values),
                                      examenes_mas_proximos_despues=int(np.count_nonzero(error1 < error0)),
                                      mediana_error_absoluto_antes_despues=[float(np.median(error0)),
                                                                           float(np.median(error1))])
        audit[mode] = dict(examenes=m1['exams'], grabaciones=m1['recordings'], trazas=len(clinical),
                           traza_ilustrada=sample['key'], medidas=metrics)
        pairs[mode] = beats, rows
    cw = pairs['cw'][0]
    audit['cw']['centro_temporal_de_pixeles_rapidos_fraccion_eyeccion_basal'] = [
        fast_cw_time(beat, cw[0]) for beat in cw[:2]]
    return audit, pairs, summaries[-1]['comparisons']


def pw_texture(ax, metrics):
    vals = [('Interior', 'central_p95_over_reference_p95'), ('Fondo', 'post_p95_over_reference_p95')]
    for pos, (label, key) in enumerate(vals):
        m = metrics[key]
        names = ['EchoXFlow P25–P75', 'Antes', 'Después'] if pos == 0 else [None]*3
        ax.plot(m['iqr_clinico'], [pos]*2, color='#af8257', lw=7, alpha=.52, label=names[0],
                solid_capstyle='butt')
        ax.plot(m['mediana_clinica'], pos, marker='|', color='#764622', markersize=13)
        ax.plot(m['antes'], pos+.12, marker='o', markerfacecolor='white',
                markeredgecolor='#555e67', label=names[1], ls='none')
        ax.plot(m['despues'], pos-.12, marker='D', color='#007a70', markersize=5, label=names[2], ls='none')
    ax.set(yticks=[0,1], yticklabels=[v[0] for v in vals], ylim=(-.45,1.85),
           xlabel='Brillo P95 / P95 del borde')
    ax.set_xlim(left=0)
    ax.grid(axis='x', alpha=.18)
    ax.set_title('PW · Intensidad relativa', loc='left', fontsize=11, fontweight='bold')
    ax.legend(frameon=False, loc='upper right', fontsize=8)


def cw_shape(ax, data, result):
    x = np.linspace(0,100,101)
    shapes = result['shape_percentiles']
    ax.fill_between(x, shapes['q25'], shapes['q75'], color='#ceaa83', alpha=.42, label='EchoXFlow P25–P75')
    ax.plot(x, shapes['median'], color='#935821', label='Mediana clínica', lw=1.45)
    for row, style, col, label in zip(data[:2], ['--','-'], ['#505964','#007a70'], ['Antes','Después']):
        ax.plot(x, row['shape_101'], style, color=col, lw=1.8, label=label)
        ax.plot(100*row['time_to_peak_fraction'], 1, marker='o', mfc='white', mec=col, markersize=4)
    ax.set(xlim=(0,100), ylim=(0,1.50), xlabel='Duración de la eyección trazada (%)', ylabel='Velocidad / Vmáx')
    ax.set_title('CW · Forma y pico', loc='left', fontsize=11, fontweight='bold')
    ax.legend(frameon=False, loc='upper center', ncol=2, fontsize=7.5,
              handlelength=1.4, columnspacing=.8)
    ax.grid(axis='y', alpha=.18)


def figure(audit, pairs, summary, destination):
    fig, axes = plt.subplots(2, 4, figsize=(16.4,7.4), layout='constrained')
    fig.suptitle('Doppler del TSVI y de la válvula aórtica', fontsize=17, fontweight='bold')
    for i, mode in enumerate(MODES):
        beats, rows = pairs[mode]
        max_vel = max(r['vmax_mps'] for r in rows)
        dur = max(r['duration_ms']/1000 for r in rows)
        prefix = 'PW · TSVI' if mode=='pw' else 'CW · Aorta'
        for j, (b, r, title) in enumerate(zip(beats, rows, ('Antes', 'Después', 'EchoXFlow'))):
            display_strip(axes[i,j], b, max_vel, dur, r, f'{prefix}   /   {title}',
                          white_level=255 if j<2 else None)
    pw_texture(axes[0,3], audit['pw']['medidas'])
    cw_shape(axes[1,3], pairs['cw'][1], summary['cw'])
    for ax in axes[:,3]:
        ax.spines[['top','right']].set_visible(False)
    fig.supxlabel('EKO con blanco fijo (255) en ambas versiones. Blanco clínico ajustado por tira. '
                  'Recuadro, fondo poseyectivo. EchoXFlow · Stenhede et al. (2026), CC BY-NC-SA 4.0.',
                  fontsize=9)
    fig.savefig(destination, dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--antes', type=Path, default=STEP4)
    p.add_argument('--despues', type=Path, default=STEP4/'ajustes')
    p.add_argument('--echo-index', type=Path, required=True)
    p.add_argument('--out', type=Path, default=STEP4/'ajustes')
    args = p.parse_args()
    acquisitions = audit_acquisitions(args.antes/'eko', args.despues/'eko')
    audit, pairs, summary = audit_sources(args.antes, args.despues, args.echo_index)
    audit['campos_de_adquisicion_comparados'] = list(ACQUISITION_FIELDS)
    audit['campos_de_escala_comparados'] = list(SCALE_FIELDS)
    audit['tomas'] = acquisitions
    args.out.mkdir(parents=True, exist_ok=True)
    figure(audit, pairs, summary, args.out/'antes-despues-echoxflow.png')
    (args.out/'auditoria.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
