"""Compare calibrated EchoXFlow spectral traces with the EKO console on the same physical axes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


REGIONS = {
    'outside': 'visible_background',
    'reverse': 'reverse_band',
    'post': 'post_ejection_band',
    'central': 'central_band',
}
SCALARS = ('vmax_mps', 'vti_cm', 'mean_gradient_mmhg', 'duration_ms', 'time_to_peak_fraction')
METRICS = SCALARS + tuple(f'{region}_{suffix}' for region in REGIONS
                          for suffix in ('p95_over_reference_p95', 'fraction_above_15pct'))


@dataclass
class Beat:
    key: str
    exam: str
    mode: str
    source: str
    image: np.ndarray
    time: np.ndarray
    velocity: np.ndarray
    trace_t: np.ndarray
    trace_v: np.ndarray
    recording_id: str | None = None

    def __post_init__(self):
        self.time, self.velocity, self.trace_t, self.trace_v = (
            np.asarray(x, dtype=float) for x in (self.time, self.velocity, self.trace_t, self.trace_v)
        )
        if self.image.ndim != 2 or self.image.shape[1] != len(self.time):
            raise ValueError(f'Matrix/time mismatch in {self.key}')
        if self.velocity.ndim == 1 and len(self.velocity) != self.image.shape[0]:
            raise ValueError(f'Matrix/velocity mismatch in {self.key}')
        if self.velocity.ndim == 2 and self.velocity.shape != self.image.shape:
            raise ValueError(f'Per-column calibration shape mismatch in {self.key}')
        if self.velocity.ndim not in (1, 2):
            raise ValueError(f'Unsupported velocity coordinates in {self.key}')
        increments = np.diff(self.velocity, axis=0)
        if not (np.all(np.diff(self.time) > 0) and
                (np.all(increments < 0) or np.all(increments > 0))):
            raise ValueError(f'Nonmonotonic time/velocity axes in {self.key}')
        if len(self.trace_t) != len(self.trace_v) or len(self.trace_t) < 4:
            raise ValueError(f'Missing calibrated trace in {self.key}')
        if not np.all(np.isfinite(self.trace_t)) or not np.all(np.isfinite(self.trace_v)):
            raise ValueError(f'Nonfinite trace in {self.key}')
        if np.any(np.diff(self.trace_t) < 0) or self.trace_t[-1] <= self.trace_t[0]:
            raise ValueError(f'Nonmonotonic trace in {self.key}')
        if self.trace_t[0] < self.time[0] - 0.01 or self.trace_t[-1] > self.time[-1] + 0.01:
            raise ValueError(f'Trace does not belong to this spectral time interval in {self.key}')


def direction(beat):
    # A common direction for drawing flows recorded above or below the baseline.
    return 1 if np.median(beat.trace_v) >= 0 else -1


def interpolate_trace(t, v, query):
    # Preserve vertical segments for the native peak and time integral. Between two
    # distinct times, interpolate from the last value at the left to the first at the right.
    unique_t, start, counts = np.unique(t, return_index=True, return_counts=True)
    stop = start + counts - 1
    q = np.clip(query, unique_t[0], unique_t[-1])
    right = np.clip(np.searchsorted(unique_t, q, side='left'), 1, len(unique_t)-1)
    left = right - 1
    weight = (q-unique_t[left])/(unique_t[right]-unique_t[left])
    vals = (1-weight)*v[stop[left]] + weight*v[start[right]]
    vals[q == unique_t[0]] = v[0]
    vals[q == unique_t[-1]] = v[-1]
    return vals


def measure(beat):
    t = beat.trace_t
    y = np.maximum(direction(beat) * beat.trace_v, 0)
    peak = y.max()
    if peak <= 0:
        raise ValueError(f'Empty outflow trace in {beat.key}')
    duration = t[-1] - t[0]
    fraction = (t - t[0]) / duration
    at = fraction[int(np.argmax(y))]
    curve = interpolate_trace(fraction, y/peak, np.linspace(0, 1, 101))
    # Time-weighted trapezoids accommodate the nonuniform points of clinical tracings.
    integral_square = np.sum(np.diff(t)*(y[:-1]**2 + y[:-1]*y[1:] + y[1:]**2)/3)
    return dict(vmax_mps=float(peak), vti_cm=float(100*np.trapezoid(y, t)),
                mean_gradient_mmhg=float(4*integral_square/duration) if beat.mode=='cw' else None,
                duration_ms=float(1000*duration), time_to_peak_fraction=float(at),
                shape_101=curve.tolist(), visible_background=background(beat, 'outer'),
                reverse_band=background(beat, 'reverse'), central_band=background(beat, 'central'),
                post_ejection_band=after_ejection(beat))


def background(beat, region):
    sign = direction(beat)
    axes = sign * beat.velocity
    peak = max(sign * beat.trace_v)
    # Restrict analysis to central ejection to reduce opening/closure contamination.
    span = beat.trace_t[-1] - beat.trace_t[0]
    col = np.flatnonzero((beat.time >= beat.trace_t[0] + .2*span) &
                         (beat.time <= beat.trace_t[-1] - .2*span))
    env = sign * interpolate_trace(beat.trace_t, beat.trace_v, beat.time[col])
    signal = []
    outside = []
    accepted = 0
    for x, edge in zip(col, env):
        v = axes if axes.ndim == 1 else axes[:, x]
        if region == 'outer':
            lo, hi = edge + .25 * peak, edge + .45 * peak
        elif region == 'reverse':
            lo, hi = -.35 * peak, -.15 * peak
        else:
            lo, hi = .25 * edge, .55 * edge
        if edge <= 0 or lo < v.min() or hi > v.max():
            continue
        a = (v >= .80 * edge) & (v <= 1.05 * edge)
        b = (v >= lo) & (v <= hi)
        if a.sum() < 2 or b.sum() < 2:
            continue
        accepted += 1
        signal.extend(beat.image[a, x])
        outside.extend(beat.image[b, x])
    coverage = accepted / len(col) if len(col) else 0
    result = dict(coverage=coverage, eligible_columns=int(len(col)), measured_columns=accepted,
                  envelope_pixels=len(signal), outside_pixels=len(outside))
    if coverage < .5 or len(outside) < 12:
        return dict(result, status='insufficient_unclipped_velocity_range')
    return brightness_ratios(signal, outside, result)


def brightness_ratios(signal, outside, metadata):
    ref = float(np.percentile(signal, 95))
    if ref <= 0:
        return dict(metadata, status='no_visible_reference_signal')
    ratio = np.asarray(outside, dtype=float) / ref
    return dict(metadata, status='ok', reference_p95_native=ref,
                outside_p95_over_reference_p95=float(np.percentile(ratio, 95)),
                fraction_over_threshold={str(x): float(np.mean(ratio > x)) for x in (.1, .15, .2)})


def after_ejection(beat):
    # Compare the same relative velocity band after ejection when a shifted baseline
    # removes the opposite sign or headroom above the systolic envelope.
    sign = direction(beat)
    peak = max(sign*beat.trace_v)
    t0, t1 = beat.trace_t[[0,-1]]
    post = (beat.time >= t1+.040) & (beat.time <= t1+.100)
    systole = (beat.time >= t0+.2*(t1-t0)) & (beat.time <= t0+.8*(t1-t0))
    if not np.any(post) or not np.any(systole) or beat.time[-1]<t1+.099:
        return {'status':'insufficient_post_ejection_context'}
    v = sign*beat.velocity
    foreground=[]
    outside=[]
    edge = interpolate_trace(beat.trace_t, sign*beat.trace_v, beat.time)
    for i in np.flatnonzero(systole | post):
        axis = v if v.ndim==1 else v[:,i]
        if post[i]:
            if axis.max() < .85*peak or axis.min() > .65*peak:
                continue
            outside.extend(beat.image[(axis>=.65*peak)&(axis<=.85*peak),i])
        else:
            foreground.extend(beat.image[(axis>=.80*edge[i])&(axis<=1.05*edge[i]),i])
    if len(outside) < 12 or len(foreground) < 12:
        return {'status':'insufficient_unclipped_velocity_range'}
    return brightness_ratios(foreground, outside, dict(envelope_pixels=len(foreground),outside_pixels=len(outside)))


def load_eko(root, mode):
    path = root / mode / 'principal.json'
    meta = json.loads(path.read_text())
    image_path = path.with_suffix('.png')
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != meta['pngSha256']:
        raise ValueError(f'Unexpected console PNG: {image_path}')
    axes = meta['axes']
    trace = meta['nativeTrace']
    t = np.array(axes['columnTimeS'])
    trace_t = t[np.asarray(trace['columnIndices'], dtype=int)]
    return Beat(f'EKO-{mode}', mode, mode, 'EKO', np.asarray(Image.open(image_path).convert('L')),
                t, axes['rowVelocityMps'], trace_t, trace['velocitiesMps'])


def load_reference(index_path):
    entries = json.loads(index_path.read_text())['records']
    beats = []
    for r in entries:
        with np.load(index_path.parent / r['spectrum'], allow_pickle=False) as data:
            image, times, velocities = data['raster'], data['t_s'], data['v_mps']
        if hashlib.sha256(image.T.tobytes()).hexdigest() != r['decodedSpectrumSha256']:
            raise ValueError(f"Unexpected decoded spectral matrix in {r['recording_id']}")
        for label in r['traces']:
            with np.load(index_path.parent / label['path'], allow_pickle=False) as trace:
                key = r['recording_id'] + '/' + Path(label['path']).stem
                beats.append(Beat(key, r['exam_id'], r['mode'].lower(), 'EchoXFlow', image,
                                  times, velocities, trace['trace_t_s'], trace['trace_v_mps'], r['recording_id']))
    return beats


def per_exam(rows, field):
    by_exam = {}
    for r in rows:
        value = r[field]
        if value is not None:
            by_exam.setdefault(r['exam'], []).append(value)
    return np.array([np.median(values, axis=0) for values in by_exam.values()])


def describe(values):
    if len(values) == 0:
        return None
    points = np.percentile(values, [0,25,50,75,100], axis=0)
    return dict(zip(('min','q25','median','q75','max'), (p.tolist() for p in points)))


def by_mode(rows):
    comparison = {}
    for mode in ('pw', 'cw'):
        eko = next(r for r in rows if r['source'] == 'EKO' and r['mode'] == mode)
        candidates = [r for r in rows if r['source'] == 'EchoXFlow' and r['mode'] == mode]
        refs = [r for r in candidates if r['eligible']]

        summary = {'traces': len(refs), 'recordings': len({r['recording_id'] for r in refs}),
                   'exams': len({r['exam'] for r in refs}), 'metrics': {}}
        summary['exam_medians'] = []
        for exam in sorted({r['exam'] for r in refs}):
            traces = [r for r in refs if r['exam'] == exam]
            medians = {}
            for field in METRICS:
                available = [r[field] for r in traces if r[field] is not None]
                medians[field] = float(np.median(available)) if available else None
            summary['exam_medians'].append(dict(exam=exam, traces=len(traces), metrics=medians))
        for field in METRICS:
            values = per_exam(refs, field)
            group = describe(values)
            summary['metrics'][field] = dict(eko=eko[field], echo=group, echo_exams=len(values),
                echo_traces=sum(r[field] is not None for r in refs),
                difference_vs_median=None if group is None or eko[field] is None else eko[field]-group['median'])
        shapes = per_exam(refs, 'shape_101')
        summary['shape_percentiles'] = describe(shapes)
        summary['shape_rmse_by_exam'] = describe(np.sqrt(np.mean((shapes - eko['shape_101'])**2, axis=1))) if len(shapes) else None
        summary['excluded_recordings'] = len({r['recording_id'] for r in candidates} - {r['recording_id'] for r in refs})
        summary['duplicate_traces'] = sum(r['duplicate_of'] is not None for r in candidates)
        comparison[mode] = summary
    return comparison


def display_strip(ax, beat, vmax, duration, metric, label, *, white_level=None):
    """Plot the measured interval plus context in the ejection direction, on shared physical scales."""
    d = direction(beat)
    # Time and velocity coordinates denote bin centres.
    times = beat.time - beat.trace_t[0]
    cols = np.flatnonzero((times >= -.09) & (times <= duration + .115))
    vel = d * beat.velocity
    visible = (vel >= -.18*vmax) & (vel <= 1.18*vmax)
    rows = np.flatnonzero(visible if vel.ndim == 1 else np.any(visible[:, cols], axis=1))
    if len(rows) < 2 or len(cols) < 2:
        raise ValueError(f'Trace falls off the displayed raster in {beat.key}')
    raster = beat.image[np.ix_(rows, cols)]
    # The reference plot stretches each strip. Before/after EKO comparisons may share a fixed white level.
    white = np.percentile(raster, 99.8) if white_level is None else white_level
    if white <= 0:
        white = max(1, np.max(raster))
    ax.set_facecolor('#141a20')
    y_grid = vel[rows] if vel.ndim == 1 else vel[np.ix_(rows, cols)]
    x_grid = times[cols]*1000 if vel.ndim == 1 else np.broadcast_to(times[cols]*1000, y_grid.shape)
    ax.pcolormesh(x_grid, y_grid, raster, shading='nearest', cmap='gray', vmin=0,
                  vmax=white, rasterized=True)
    ax.plot((beat.trace_t - beat.trace_t[0])*1000, d*beat.trace_v, color='#45d2ba', lw=1.15)
    ax.axhline(0, color='#9faeb8', linewidth=.55, linestyle='--')
    if metric['post_ejection_band']['status'] == 'ok':
        rect = Rectangle((metric['duration_ms']+40, .65*metric['vmax_mps']), 60, .2*metric['vmax_mps'],
                         edgecolor='#f3b868', facecolor='none', lw=.9, linestyle='--')
        ax.add_patch(rect)
    ax.set(xlim=(-50, duration*1000+110), ylim=(-.11*vmax, 1.15*vmax),
           xlabel='Tiempo desde inicio de traza (ms)', ylabel='Velocidad de salida (m/s)')
    ax.set_title(label, loc='left', fontsize=10, fontweight='bold', pad=7)
    ax.text(.98,.05,f"{metric['vmax_mps']:.2f} m/s   ·   {metric['vti_cm']:.1f} cm".replace('.',','),
            color='white', fontsize=8, ha='right', va='bottom', transform=ax.transAxes,
            bbox=dict(facecolor='#27323a', edgecolor='none', alpha=.88, pad=3))


def figure(beats, rows, summary, path):
    fig, axes = plt.subplots(2,3, figsize=(14,7.6), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=.10, h_pad=.16, hspace=.12)
    fig.suptitle('Doppler del tracto de salida y de la válvula aórtica', fontsize=17, fontweight='bold')
    for idx, mode in enumerate(('pw','cw')):
        r = [v for v in rows if v['mode']==mode]
        refs = [v for v in r if v['source']=='EchoXFlow' and v['eligible']]
        e = next(v for v in r if v['source']=='EKO')
        title = 'PW · TSVI' if mode=='pw' else 'CW · Válvula aórtica'
        # Select a clinical example using the references only, never its proximity to EKO.
        median_peak = summary[mode]['metrics']['vmax_mps']['echo']
        representative = min(refs, key=lambda v:(abs(v['vmax_mps']-median_peak['median']),v['key'])) if refs else None
        chosen = [e] + ([representative] if representative else [])
        vmax = max(v['vmax_mps'] for v in chosen)
        duration = max(v['duration_ms']/1000 for v in chosen)
        for j, v in enumerate(chosen):
            beat = next(b for b in beats if (b.key,b.mode,b.source)==(v['key'],mode,v['source']))
            label = f'{title}   /   ' + ('EKO' if j == 0 else 'EchoXFlow')
            display_strip(axes[idx,j],beat,vmax,duration,v,label)
        if not representative:
            ax = axes[idx,1]
            ax.set_axis_off()
            ax.set_title(title + '   /   EchoXFlow', loc='left', fontweight='bold', fontsize=10)
            ax.text(.5,.5,'Sin registro aórtico elegible en el índice analizado',
                    ha='center',va='center',transform=ax.transAxes,wrap=True)
        ax=axes[idx,2]
        xx = np.linspace(0,100,101)
        ax.plot(xx,e['shape_101'],color='#007867',lw=2.1,label='EKO')
        shp=summary[mode]['shape_percentiles']
        if shp:
            if summary[mode]['exams'] >= 4:
                ax.fill_between(xx,shp['q25'],shp['q75'],color='#c08b55',alpha=.28,label='P25–P75')
            elif summary[mode]['exams'] > 1:
                for i, profile in enumerate(per_exam(refs, 'shape_101')):
                    ax.plot(xx, profile, color='#be8959', lw=1, linestyle='--',
                            label='Cada examen' if i == 0 else None)
            ax.plot(xx,shp['median'],color='#8b4b1b',lw=1.8,label='EchoXFlow')
        ax.set(xlim=(0,100),ylim=(0,1.12),xlabel='Duración de la traza (%)',ylabel='Velocidad / Vmáx')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.22)
        ax.legend(fontsize=8,frameon=False,loc='upper right')
        n_exams = summary[mode]['exams']
        caption = f'{n_exams} exámenes' if n_exams != 1 else '1 examen'
        ax.set_title(f'Envolvente normalizada   ·   {caption}',
                     loc='left',fontsize=10,fontweight='bold',pad=7)
    fig.supxlabel('Verde, traza de eyección.   Recuadro, fondo tras la eyección.   Blanco ajustado por tira.   '
                  'EchoXFlow · Stenhede et al. (2026), CC BY-NC-SA 4.0.', fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--eko', type=Path, required=True)
    ap.add_argument('--echo-index', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    beats = [load_eko(args.eko, mode) for mode in ('pw', 'cw')] + load_reference(args.echo_index)
    rows=[]
    seen = {}
    for b in beats:
        metric=measure(b)
        row = dict(key=b.key, exam=b.exam, recording_id=b.recording_id or b.key,
                   source=b.source, mode=b.mode, **metric)
        # The public exam archives can hard-link identical arrays across stored records.
        # An identical time/velocity polyline is one observation within that exam and modality.
        signature = (b.source, b.mode, b.exam, b.trace_t.tobytes(), b.trace_v.tobytes())
        row['duplicate_of'] = seen.get(signature)
        seen.setdefault(signature, b.key)
        for prefix, field in REGIONS.items():
            band = metric[field]
            row[f'{prefix}_p95_over_reference_p95'] = band.get('outside_p95_over_reference_p95')
            row[f'{prefix}_fraction_above_15pct'] = band.get('fraction_over_threshold', {}).get('0.15')
        rows.append(row)
    # Screening is independent of the EKO result. Preserve all traces in the same
    # CW acquisition, including lower-velocity beats that follow an eligible peak.
    high_velocity_recordings = {r['recording_id'] for r in rows if r['mode']=='cw' and
                                r['source']=='EchoXFlow' and r['vmax_mps'] >= 4.0}
    for row in rows:
        row['eligible'] = (row['duplicate_of'] is None and (row['source']=='EKO' or row['mode']=='pw' or
                           row['recording_id'] in high_velocity_recordings))
    summary=by_mode(rows)
    provenance = {
        'referenceIndexSha256': hashlib.sha256(args.echo_index.read_bytes()).hexdigest(),
        'ekoPrincipalSha256': {mode: hashlib.sha256((args.eko/mode/'principal.json').read_bytes()).hexdigest()
                               for mode in ('pw', 'cw')},
    }
    result = dict(provenance=provenance, comparisons=summary, beats=rows)
    (args.out/'resultados.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with (args.out/'mediciones.csv').open('w',newline='') as f:
        keys = ('mode', 'source', 'exam', 'recording_id', 'key', 'eligible', 'duplicate_of') + METRICS
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    figure(beats, rows, summary, args.out/'espectros-y-envolventes.png')


if __name__ == '__main__':
    main()
