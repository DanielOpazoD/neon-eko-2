import { sameAcquisitionPose, sameAcquisitionStudy } from '@/simulator/measurements/acquisitionPose';
import { isTruncatedAutoVolume, type Measurement } from '@/simulator/measurements/types';
import { currentStudy, hasInvalidTechnique } from './multiBeat';

/** What lets the two phases be read as one beat of one acquisition. */
export type RvPairBasis = 'joint-capture' | 'same-beat' | 'legacy';
/** Recorded evidence that rules the pairing out. */
export type RvPairConflict = 'study' | 'beat' | 'noncontracting' | 'phase' | 'window' | 'capture' | 'view';

export interface RvPhasePair {
  ed: Measurement;
  es: Measurement;
  basis: RvPairBasis;
}

export interface RvVolumeStudy {
  /** Latest usable trace of each phase. Both stay available when they cannot be paired. */
  ed: Measurement | null;
  es: Measurement | null;
  /** The two traces above, only when they belong to the same beat of the same acquisition. */
  pair: RvPhasePair | null;
  conflict: RvPairConflict | null;
  started: boolean;
  /** Why FAC is pending; undefined once the phases are paired. */
  note: string | undefined;
}

const PENDING_NOTE =
  'Para calcular la FAC, completa la telediástole y la telesístole del VD en un mismo latido.';
const CONFLICT_NOTES: Record<RvPairConflict, string> = {
  study:
    'La telediástole y la telesístole del VD proceden de estudios distintos. Para calcular la FAC, traza ambas fases en el estudio actual.',
  beat:
    'La telediástole y la telesístole del VD son de latidos distintos. Para calcular la FAC, traza ambas fases en un mismo latido.',
  noncontracting:
    'El área telesistólica del VD debe ser menor que la telediastólica. Revisa las fases y los contornos para calcular la FAC.',
  phase:
    'Para calcular la FAC, traza el VD en telesístole antes de la apertura tricuspídea.',
  window:
    'La sonda o el sector cambiaron entre la telediástole y la telesístole del VD. Para calcular la FAC, traza ambas fases en la misma adquisición.',
  capture:
    'La telediástole y la telesístole del VD proceden de capturas distintas. Para calcular la FAC, repite la captura o traza la fase que falta en ese latido.',
  view:
    'La telediástole y la telesístole del VD se trazaron en vistas distintas. Para calcular la FAC, traza ambas fases en la misma vista.',
};

type Acquisition = NonNullable<Measurement['acquisition']>;

function beatOf(m: Measurement): number | null {
  return typeof m.beatIndex === 'number' && Number.isFinite(m.beatIndex) ? m.beatIndex : null;
}

/** Earlier saved acquisitions can lack the probe control or the sector settings. */
function controlOf(m: Measurement): Acquisition | null {
  const a = m.acquisition;
  return a && a.probe && a.settings ? a : null;
}

/** Study, session, probe control and beat are all recorded, so the pairing can be checked. */
function identified(m: Measurement): boolean {
  const a = controlOf(m);
  return a !== null && a.caseId !== undefined && a.sessionEpoch !== undefined && beatOf(m) !== null;
}

/**
 * Recorded evidence wins over missing evidence: a known difference in study, session, anatomy or beat
 * rules the pair out, and so does a different probe window between separately traced phases. The pair is
 * then accepted through the explicit link of a joint capture or through a fully identified beat. Earlier
 * histories lack those identifiers and keep their pairing unless a joint-capture link or the recognised
 * view contradicts it.
 */
function comparePhases(
  ed: Measurement,
  es: Measurement,
): { basis: RvPairBasis } | { conflict: RvPairConflict } {
  if (!sameAcquisitionStudy(ed.acquisition, es.acquisition)) return { conflict: 'study' };
  const edBeat = beatOf(ed);
  const esBeat = beatOf(es);
  if (edBeat !== null && esBeat !== null && edBeat !== esBeat) return { conflict: 'beat' };
  if (!Number.isFinite(ed.value) || !(es.value >= 0 && es.value < ed.value)) return { conflict: 'noncontracting' };
  const tricuspidOpen = es.acquisition?.phaseMarks?.tricuspidOpen;
  if (tricuspidOpen != null && !(es.phase < tricuspidOpen)) return { conflict: 'phase' };
  // The joint capture chose both frames inside one uninterrupted cine run around the displayed frame.
  // Its link is not judged again with the frame-to-frame probe tolerance used below.
  if (ed.jointCaptureId !== undefined && ed.jointCaptureId === es.jointCaptureId) {
    return { basis: 'joint-capture' };
  }
  const edControl = controlOf(ed);
  const esControl = controlOf(es);
  if (edControl && esControl && !sameAcquisitionPose(edControl, esControl)) return { conflict: 'window' };
  // The recognised view is refreshed every few frames and can change label within one stationary beat,
  // so it does not override a beat identified by its study, session, probe control and index.
  if (identified(ed) && identified(es)) return { basis: 'same-beat' };
  // A trace of a joint capture pairs with its own partner or with an identified beat, never by default.
  if (ed.jointCaptureId !== undefined || es.jointCaptureId !== undefined) return { conflict: 'capture' };
  if (ed.sourceViewId && es.sourceViewId && ed.sourceViewId !== es.sourceViewId) return { conflict: 'view' };
  return { basis: 'legacy' };
}

/**
 * Latest RV end-diastolic and end-systolic traces, as on the machine a repeated trace replaces the earlier
 * one of its phase. FAC is derived only from `pair`.
 */
export function rvVolumeStudy(measurements: readonly Measurement[], kind: 'volume' | 'area' = 'volume'): RvVolumeStudy {
  const edId = kind === 'area' ? 'rv-eda' : 'rv-edv';
  const esId = kind === 'area' ? 'rv-esa' : 'rv-esv';
  let ed: Measurement | null = null;
  let es: Measurement | null = null;
  for (const m of currentStudy(measurements)) {
    if (isTruncatedAutoVolume(m) || hasInvalidTechnique(m)) continue;
    if (m.measurementId === edId) ed = m;
    else if (m.measurementId === esId) es = m;
  }
  const started = ed !== null || es !== null;
  if (!ed || !es) {
    return { ed, es, pair: null, conflict: null, started, note: started ? PENDING_NOTE : undefined };
  }
  const evidence = comparePhases(ed, es);
  if ('conflict' in evidence) {
    return { ed, es, pair: null, conflict: evidence.conflict, started, note: CONFLICT_NOTES[evidence.conflict] };
  }
  return { ed, es, pair: { ed, es, basis: evidence.basis }, conflict: null, started, note: undefined };
}

/** Old Simpson-tool captures stored an area and a synthetic volume under rv-edv/rv-esv.
 * Only the measured area is clinical evidence. Never infer a missing area from the volume. */
export function rvAreaMeasurement(m: Measurement): Measurement | null {
  const id = m.measurementId;
  const native = id === 'rv-eda' || id === 'rv-esa';
  if (!native && id !== 'rv-edv' && id !== 'rv-esv') return null;
  const area = native ? m.value : m.derived?.areaCm2;
  if (area === undefined || !Number.isFinite(area) || area <= 0) return null;
  const ed = id === 'rv-eda' || id === 'rv-edv';
  return {
    ...m,
    measurementId: ed ? 'rv-eda' : 'rv-esa',
    label: ed ? 'Área telediastólica del VD' : 'Área telesistólica del VD',
    kind: 'area',
    units: 'cm²',
    value: area,
  };
}

/** Manual area tracings and legacy endocardial contours can describe the same beat. */
export function rvAreaStudy(measurements: readonly Measurement[]): RvVolumeStudy {
  const areas = currentStudy(measurements).flatMap(m => rvAreaMeasurement(m) ?? []);
  return rvVolumeStudy(areas, 'area');
}

/** Preserve source identity and trace links without reporting historical pseudo-volumes. */
export function clinicalMeasurements(ms: readonly Measurement[]): Measurement[] {
  return ms.flatMap(m => m.measurementId === 'rv-edv' || m.measurementId === 'rv-esv'
    ? rvAreaMeasurement(m) ?? [] : m);
}
