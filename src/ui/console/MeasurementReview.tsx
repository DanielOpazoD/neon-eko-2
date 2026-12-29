import { useLayoutEffect, useRef, useState } from 'react';
import { useSimStore } from '@/app/store';
import { examClosed, showsCaseIdentity } from '@/app/modePolicy';
import { polarToPixel } from '@/simulator/renderer/scanConvert';
import { reprojectGeometry } from '@/simulator/measurements/geometry';
import type { Measurement } from '@/simulator/measurements/types';
import { viewLabel } from '@/simulator/windows/viewLabels';
import { MODALITIES, modalityLabel } from '@/simulator/renderer/modality';
import type { ImagingModality } from '@/simulator/renderer/types';
import { cancelGuidedAutoMeasure } from '../display/autoMeasureOrchestrator';
import { splitWrappedStripSegments } from '../display/measurementGeometry';
import { reprojectStripGeometry } from '../display/measurementPlacement';

const PAIRED_PHASE_ID: Record<string, string> = {
  'lv-edv-simpson': 'lv-esv-simpson',
  'lv-esv-simpson': 'lv-edv-simpson',
  'rv-edv': 'rv-esv',
  'rv-esv': 'rv-edv',
};

/**
 * Finds the matching opposite-phase measurement (TD ↔ TS) with saved visual evidence
 * for Simpson LV or RV 2D traces, preferring the same view and cardiac beat.
 */
export function findPairedPhaseMeasurement(
  current: Measurement,
  all: readonly Measurement[],
): Measurement | null {
  const targetId = current.measurementId ? PAIRED_PHASE_ID[current.measurementId] : undefined;
  if (!targetId) return null;
  let fallback: Measurement | null = null;
  for (let i = all.length - 1; i >= 0; i--) {
    const candidate = all[i]!;
    if (candidate.id === current.id) continue;
    if (candidate.measurementId !== targetId || !candidate.evidence) continue;
    if (
      current.sourceViewId &&
      candidate.sourceViewId &&
      candidate.sourceViewId !== current.sourceViewId
    ) {
      continue;
    }
    if (
      current.beatIndex !== undefined &&
      candidate.beatIndex !== undefined &&
      candidate.beatIndex === current.beatIndex
    ) {
      return candidate;
    }
    if (!fallback) fallback = candidate;
  }
  return fallback;
}

export function techniqueQuality(m: Measurement) {
  if (!m.technique) return null;
  const findings = m.technique.findings;
  const problem = findings.find(f => f.level === 'invalid') ?? findings.find(f => f.level === 'warn');
  const label = problem?.level === 'invalid' ? 'Técnica no válida' : problem ? 'Revisar técnica' : 'Técnica adecuada';
  return { level: problem?.level ?? 'ok', label, detail: findings.filter(f => f.level !== 'ok').map(f => f.message).join(' ') };
}

/** How long after «Volver a la muestra» the «Medir en esta muestra» button still takes the focus when it appears. */
const RESUME_FOCUS_MS = 2000;
let measureAtSampleFocusUntil = 0;

/**
 * Ask for the focus on «Medir en esta muestra» after the sample is restored. The button shows only once a frame of the
 * restored sample reaches the HUD (gate in the outflow or an A5C/A3C image), which can be after the next animation
 * frame: if it is not there yet, its ref takes the focus when it mounts, within `RESUME_FOCUS_MS`.
 */
export function requestMeasureAtSampleFocus(now: number, find: () => { focus(): void } | null): void {
  measureAtSampleFocusUntil = now + RESUME_FOCUS_MS;
  const el = find();
  if (el) {
    measureAtSampleFocusUntil = 0;
    el.focus();
  }
}

/** Ref of «Medir en esta muestra»: takes a focus `requestMeasureAtSampleFocus` asked for and did not find it to give. */
export function focusMeasureAtSampleOnMount(el: { focus(): void } | null, now = performance.now()): void {
  if (!el || now > measureAtSampleFocusUntil) return;
  measureAtSampleFocusUntil = 0;
  el.focus();
}

export function ResumeSample({ measurement, onResume }: { measurement: Measurement; onResume?: () => void }) {
  const allowed = useSimStore(s => s.mode !== 'exam' && !!measurement.acquisition &&
    s.caseId === measurement.acquisition.caseId && s.sessionEpoch === measurement.acquisition.sessionEpoch);
  if (!allowed || measurement.measurementId !== 'lvot-vti' || measurement.acquisition?.modality !== 'pw') return null;
  return <button type="button" className="ghost" onClick={() => {
    cancelGuidedAutoMeasure();
    if (useSimStore.getState().resumePwSample(measurement)) {
      onResume?.();
      requestAnimationFrame(() =>
        requestMeasureAtSampleFocus(performance.now(), () => document.getElementById('measure-at-sample')),
      );
    }
  }}>Volver a la muestra</button>;
}

const phases: Record<string, string> = {
  'lv-edv-simpson': 'Telediástole', 'lv-esv-simpson': 'Telesístole', 'rv-edv': 'Telediástole', 'rv-esv': 'Telesístole',
};
const names: Record<string, string> = {
  'lvot-vti': 'VTI del TSVI', 'lv-edv-simpson': 'Simpson del VI', 'lv-esv-simpson': 'Simpson del VI',
  'rv-edv': 'FAC del VD', 'rv-esv': 'FAC del VD',
};

/** A measurement's value with the decimals the study list shows (3.81 cm, 115 mL, 8.5 cm/s). */
export function measurementValueText(m: Pick<Measurement, 'kind' | 'value' | 'units'>): string {
  const decimals =
    m.kind === 'time' || m.kind === 'volume' ? 0 : m.kind === 'area' || m.kind === 'vti' || m.units === 'cm/s' ? 1 : 2;
  return `${m.value.toFixed(decimals)} ${m.units}`;
}

/**
 * What the review draws around a kept image, by modality: every protocol row keeps one, so a 2D caliper, a PW/TDI
 * point, a CW envelope and an M-mode interval share this dialog. Only PW/TDI have a sample volume to draw; only a
 * spectral strip has a velocity axis (an M-mode strip's top/bottom are depths in cm); only areas and volumes close.
 */
export function reviewLayout(m: Measurement, e: NonNullable<Measurement['evidence']>) {
  const a = m.acquisition;
  const mod = (a?.modality ?? m.modality) as ImagingModality;
  const desc = MODALITIES[mod] as (typeof MODALITIES)[ImagingModality] | undefined;
  const rv = m.measurementId === 'rv-edv' || m.measurementId === 'rv-esv';
  const value = rv && m.derived?.areaCm2 !== undefined ? m.derived.areaCm2.toFixed(1) + ' cm²' : measurementValueText(m);
  // what was kept, not the modality on screen: a caliper on the 2D reference above a strip keeps a 2D sector
  const onStrip = Boolean(e.strip);
  const gate = Boolean(onStrip && a && desc?.gate);
  const velocityAxis = e.strip?.kind === 'spectral'
    ? (mps: number) => desc?.velocityUnits === 'cm/s' ? (100 * mps).toFixed(0) + ' cm/s' : mps.toFixed(2) + ' m/s'
    : null;
  const gateDepth = e.trackedDepthCm ?? a?.gateDepthCm;
  const details = gate && a && gateDepth != null ? `Muestra ${modalityLabel(mod)} a ${gateDepth.toFixed(1)} cm · Volumen de muestra ${Number((10 * a.spectral.gateLengthCm).toFixed(1))} mm` :
    onStrip && mod === 'cw' ? 'CW' :
    `${onStrip && (mod === 'm-mode' || mod === 'cmm') ? desc?.name : mod === 'color' ? 'Color' : '2D'} · Profundidad ${e.sector.depthCm} cm`;
  return { name: names[m.measurementId ?? ''] ?? m.label, value, rv, gate, gateDepth, velocityAxis, details,
    closedTrace: m.kind === 'area' || m.kind === 'volume' };
}

export function MeasurementReview({
  measurement: initial,
  onClose,
  onSelect,
}: {
  measurement: Measurement;
  onClose: () => void;
  onSelect?: (id: string) => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [traceOn, setTraceOn] = useState(true);
  const [localId, setLocalId] = useState(initial.id);
  const measurements = useSimStore(s => s.measurements);
  const closed = useSimStore(examClosed);
  const removeMeasurement = useSimStore(s => s.removeMeasurement);
  const feedback = useSimStore((s) => showsCaseIdentity(s.mode, s.examFinished));
  useLayoutEffect(() => {
    const dialog = ref.current;
    const invoker = document.activeElement;
    dialog?.showModal();
    return () => {
      dialog?.close();
      if (invoker instanceof HTMLElement && invoker.isConnected) invoker.focus({ preventScroll: true });
    };
  }, []);
  const m = (onSelect ? initial : measurements.find(row => row.id === localId)) ?? initial;
  const e = m.evidence;
  if (!e) return null;
  const paired = findPairedPhaseMeasurement(m, measurements);
  const isEd = m.measurementId === 'lv-edv-simpson' || m.measurementId === 'rv-edv';
  const edRow = isEd ? m : paired;
  const esRow = isEd ? paired : m;
  const switchTo = (target: Measurement) => {
    if (onSelect) onSelect(target.id);
    else setLocalId(target.id);
  };
  const { sector, strip } = e;
  const height = strip ? strip.y + strip.height : sector.height;
  const pts = strip && m.captureStrip ? reprojectStripGeometry(m.geometry, m.captureStrip, strip) :
    reprojectGeometry(m.geometry, m.captureSector, sector);
  const segments = pts && strip && m.captureStrip
    ? splitWrappedStripSegments(pts, strip, m.kind === 'vti')
    : pts
      ? [pts]
      : null;
  const path = segments && segments.length === 1 ? segments[0]!.map(p => p.x + ',' + p.y).join(' ') : null;
  const wrappedPathD =
    segments && segments.length > 1
      ? segments
          .filter((seg) => seg.length >= 2)
          .map((seg) => seg.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x},${p.y}`).join(' '))
          .join(' ')
      : null;
  const a = m.acquisition;
  const { name, value, rv, closedTrace, velocityAxis, details, gate: showGate, gateDepth } = reviewLayout(m, e);
  const phase = phases[m.measurementId ?? ''];
  const heading = [name, feedback && m.sourceViewId && viewLabel(m.sourceViewId), phase].filter(Boolean).join(' · ');
  const quality = feedback && techniqueQuality(m);
  const gate = showGate && a && gateDepth != null && polarToPixel(sector, gateDepth, a.cursorThetaRad);
  const gateEnds = showGate && a && gateDepth != null ? [-0.5, 0.5].map(end =>
    polarToPixel(sector, gateDepth + end * a.spectral.gateLengthCm, a.cursorThetaRad)) : [];
  const baseline = strip && strip.y + strip.height * strip.topValue / (strip.topValue - strip.bottomValue);
  const phaseBtnLabel = (row: Measurement, tag: 'TD' | 'TS') =>
    rv && row.derived?.areaCm2 !== undefined
      ? `${tag} · ${row.derived.areaCm2.toFixed(1)} cm²`
      : `${tag} · ${row.value.toFixed(0)} ${row.units}`;
  return (
    <dialog ref={ref} className="measurement-review" aria-labelledby="review-measurement-title"
      data-measurement-id={m.id} data-frame-id={m.frameId} onCancel={event => { event.preventDefault(); onClose(); }}>
      <header>
        <div><h2 id="review-measurement-title">{heading}</h2>
          <span>{value} · Cuadro {m.frameId}{m.beatIndex !== undefined ? ' · Latido ' + (m.beatIndex + 1) : ''}</span>
        </div>
        <button type="button" className="ghost" onClick={onClose}>Cerrar</button>
      </header>
      <svg role="img" aria-label={'Imagen adquirida · ' + heading} viewBox={'0 0 ' + sector.width + ' ' + height}>
        <image href={e.png} width={sector.width} height={height} />
        {gate && <g stroke="#78ddff" fill="none">
          <path d={`M ${sector.apexX},${sector.apexY} L ${gate.x},${gate.y}`} strokeDasharray="4 4" />
          {gateEnds.map((pt,i) => <path key={i} d={`M ${pt.x-6},${pt.y} h 12`}
            transform={`rotate(${(sector.invertLR ? 1 : -1) * (a?.cursorThetaRad ?? 0) * 180 / Math.PI} ${pt.x} ${pt.y})`} strokeWidth="1.5" />)}
        </g>}
        {strip && velocityAxis && baseline != null && <g fontSize="12" fill="white" stroke="#101620" strokeWidth="2.5" paintOrder="stroke">
          <path d={`M 0,${baseline} h ${sector.width}`} stroke="#a5aeb8" strokeDasharray="4 6" strokeWidth="0.8" />
          <text x="6" y={strip.y+15}>{velocityAxis(strip.topValue)}</text>
          <text x="6" y={baseline-3}>0</text>
          <text x="6" y={height-5}>{velocityAxis(strip.bottomValue)}</text>
        </g>}
        {traceOn && (path || wrappedPathD) && (
          closedTrace && path
            ? <polygon data-trace="" points={path} />
            : wrappedPathD
              ? <path data-trace="" d={wrappedPathD} />
              : <polyline data-trace="" points={path!} />
        )}
        {/* a caliper's ends and a single velocity point show as dots; a traced envelope stays a plain line */}
        {traceOn && !closedTrace && pts && pts.length <= 4 && pts.map((p, i) => <circle key={i} data-trace-dot="" cx={p.x} cy={p.y} r="3" />)}
      </svg>
      <div className="review-details">
        <span>{details}</span>
        {quality && <span className={'measurement-quality ' + quality.level}>{quality.label}{quality.detail && ' · ' + quality.detail}</span>}
      </div>
      <footer>
        <div className="review-footer-left">
          {edRow && esRow && (
            <div className="review-phase-switch" role="group" aria-label="Alternar fase cardíaca">
              <button
                type="button"
                className={m.id === edRow.id ? 'btn-primary-soft' : 'ghost'}
                aria-pressed={m.id === edRow.id}
                onClick={() => switchTo(edRow)}
              >
                {phaseBtnLabel(edRow, 'TD')}
              </button>
              <button
                type="button"
                className={m.id === esRow.id ? 'btn-primary-soft' : 'ghost'}
                aria-pressed={m.id === esRow.id}
                onClick={() => switchTo(esRow)}
              >
                {phaseBtnLabel(esRow, 'TS')}
              </button>
            </div>
          )}
          <button type="button" className="ghost" aria-pressed={traceOn} onClick={() => setTraceOn(!traceOn)}>Mostrar trazado</button>
          <ResumeSample measurement={m} onResume={onClose} />
        </div>
        {!closed && (
          <button
            type="button"
            className="ghost danger-ghost"
            onClick={() => {
              removeMeasurement(m.id);
              if (paired) switchTo(paired);
              else onClose();
            }}
          >
            Eliminar
          </button>
        )}
      </footer>
    </dialog>
  );
}

