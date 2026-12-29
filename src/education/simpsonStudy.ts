import { simpsonBiplaneVolume } from '@/clinical/formulas';
import { sameAcquisitionStudy, sameCineProbePosition } from '@/simulator/measurements/acquisitionPose';
import { inPhaseWindow } from '@/simulator/measurements/phaseWindow';
import { discProfileFromContour, type DiscProfile } from '@/simulator/measurements/simpson';
import { isTruncatedAutoVolume, type Measurement } from '@/simulator/measurements/types';
import { currentStudy, hasInvalidTechnique } from './multiBeat';

type ApicalView = 'a4c' | 'a2c';
type PhaseTraces = Record<ApicalView, Measurement | null>;

export interface SimpsonPlane {
  view: ApicalView;
  ed: Measurement;
  es: Measurement;
  efPct: number;
}

export interface BiplaneVolume {
  volumeMl: number;
  a4cLongAxisCm: number;
  a2cLongAxisCm: number;
}

function scaledContour(m: Measurement | null): DiscProfile | null {
  const scale = m?.captureSector?.pxPerCm;
  if (!m || scale === undefined || !Number.isFinite(scale) || scale <= 0) return null;
  if (!m.geometry.every(p => Number.isFinite(p.x) && Number.isFinite(p.y))) return null;
  const profile = discProfileFromContour(m.geometry, scale, 20, m.measurementId === 'la-volume' ? 'annular-normal' : 'apex');
  return profile?.diametersCm.some(d => d > 0) ? profile : null;
}

function combineContours(traces: PhaseTraces): BiplaneVolume | null {
  if (!traces.a4c || !traces.a2c) return null;
  if (!sameAcquisitionStudy(traces.a4c.acquisition, traces.a2c.acquisition)) return null;
  const four = scaledContour(traces.a4c);
  const two = scaledContour(traces.a2c);
  if (!four || !two) return null;
  return {
    volumeMl: simpsonBiplaneVolume(
      four.diametersCm,
      two.diametersCm,
      Math.max(four.longAxisCm, two.longAxisCm),
    ),
    a4cLongAxisCm: four.longAxisCm,
    a2cLongAxisCm: two.longAxisCm,
  };
}

function probeMoved(ed: Measurement | null, es: Measurement | null): boolean {
  const a = ed?.acquisition?.probe;
  const b = es?.acquisition?.probe;
  return !!a && !!b && !sameCineProbePosition(a, b);
}

/** Automatic captures already store the systolic beat on both traces. A manual
 * post-A frame just before QRS is still indexed to the preceding beat. */
function sameSystole(ed: Measurement, es: Measurement): boolean {
  const marks = ed.acquisition?.phaseMarks;
  if (Number.isFinite(ed.beatIndex) && Number.isFinite(es.beatIndex)) {
    const preQrs = !ed.jointCaptureId && marks && ed.phase > 0.5 && inPhaseWindow('ed', ed.phase, marks);
    if (ed.beatIndex! + (preQrs ? 1 : 0) !== es.beatIndex) return false;
  }
  if (ed.jointCaptureId && es.jointCaptureId && ed.jointCaptureId !== es.jointCaptureId) return false;
  // A manually retraced phase can replace one half of an automatic capture
  // only when the beat is identified. Historical pairs without links still work.
  if (ed.jointCaptureId !== es.jointCaptureId &&
      (!Number.isFinite(ed.beatIndex) || !Number.isFinite(es.beatIndex))) return false;
  const opens = es.acquisition?.phaseMarks?.mitralOpen;
  return opens === undefined || es.phase < opens;
}

function validVolumes(ed: number, es: number): boolean {
  return Number.isFinite(ed) && es >= 0 && es < ed;
}

/** Each apical plane must contain one coherent beat. A4C and A2C themselves
 * are normally recorded on different beats, at different probe rotations. */
function pairInView(
  view: ApicalView,
  ed: Measurement | null,
  es: Measurement | null,
): SimpsonPlane | null {
  if (!ed || !es || !validVolumes(ed.value, es.value)) return null;
  if (!sameAcquisitionStudy(ed.acquisition, es.acquisition) || !sameSystole(ed, es) || probeMoved(ed, es)) return null;
  return { view, ed, es, efPct: 100 * ((ed.value - es.value) / ed.value) };
}

export function lvSimpsonStudy(measurements: readonly Measurement[]) {
  const ed: PhaseTraces = { a4c: null, a2c: null };
  const es: PhaseTraces = { a4c: null, a2c: null };
  let lastView: ApicalView | null = null;
  for (const m of currentStudy(measurements)) {
    if (isTruncatedAutoVolume(m) || hasInvalidTechnique(m)) continue;
    const view = m.sourceViewId;
    if (view !== 'a4c' && view !== 'a2c') continue;
    if (m.measurementId === 'lv-edv-simpson') ed[view] = m;
    else if (m.measurementId === 'lv-esv-simpson') es[view] = m;
    else continue;
    lastView = view;
  }
  const a4c = pairInView('a4c', ed.a4c, es.a4c);
  const a2c = pairInView('a2c', ed.a2c, es.a2c);
  const single = lastView === 'a2c' ? a2c ?? a4c : a4c ?? a2c;
  // Preserve isolated phase volumes in an incomplete study, but do not
  // present two incompatible phases as one biplane study.
  const conflict = (ed.a4c && es.a4c && !a4c) || (ed.a2c && es.a2c && !a2c);
  const edBiplane = conflict ? null : combineContours(ed);
  const esVolume = conflict ? null : combineContours(es);
  const esBiplane = edBiplane && esVolume && !validVolumes(edBiplane.volumeMl, esVolume.volumeMl) ? null : esVolume;
  const biplane = a4c && a2c && edBiplane && esBiplane
    ? {
        edvMl: edBiplane.volumeMl,
        esvMl: esBiplane.volumeMl,
        efPct: 100 * ((edBiplane.volumeMl - esBiplane.volumeMl) / edBiplane.volumeMl),
      }
    : null;
  const movedViews = (['a4c', 'a2c'] as const)
    .filter(view => probeMoved(ed[view], es[view])).map(view => view.toUpperCase()).join(' y ');
  const noncontracting = (ed.a4c && es.a4c && !validVolumes(ed.a4c.value, es.a4c.value)) ||
    (ed.a2c && es.a2c && !validVolumes(ed.a2c.value, es.a2c.value)) || (esVolume && !esBiplane);
  const poseNote = movedViews
    ? `La sonda cambió de posición entre telediástole y telesístole en ${movedViews}. Comprueba ambos contornos en el mismo corte.`
    : noncontracting ? 'El VTS debe ser menor que el VTD. Revisa las fases y los contornos de Simpson.'
    : conflict ? 'La pareja de Simpson requiere el mismo latido y una telesístole anterior a la apertura mitral.'
    : undefined;
  return { a4c, a2c, single, started: lastView !== null, edBiplane, esBiplane, biplane, poseNote };
}

export interface BiplaneOptions {
  /** Include technically invalid plane traces (used by scoring to penalize invalid biplane attempts). */
  includeInvalid?: boolean;
}

/** The latest A4C and A2C trace of one volume, the planes its biplane value combines. */
export function biplanePlanes(
  measurements: readonly Measurement[],
  id: string,
  { includeInvalid = false }: BiplaneOptions = {},
): PhaseTraces {
  const traces: PhaseTraces = { a4c: null, a2c: null };
  const lv = id === 'lv-edv-simpson' || id === 'lv-esv-simpson';
  for (const m of currentStudy(measurements)) {
    if (isTruncatedAutoVolume(m)) continue;
    if (!includeInvalid && hasInvalidTechnique(m)) continue;
    if (m.measurementId !== id || (m.sourceViewId !== 'a4c' && m.sourceViewId !== 'a2c')) continue;
    if (lv || (m.captureSector && m.geometry.length >= 5)) traces[m.sourceViewId] = m;
  }
  return traces;
}

/** Latest contours for one phase. The atrial workflow also supports earlier calibrated traces. */
export function biplaneVolume(
  measurements: readonly Measurement[],
  id: string,
  options?: BiplaneOptions,
): BiplaneVolume | null {
  return combineContours(biplanePlanes(measurements, id, options));
}

/** EKO's existing 10% teaching threshold, applied independently to each phase. */
export function lvAxisNote(
  volume: BiplaneVolume | null,
  phase: 'telediástole' | 'telesístole',
): string | undefined {
  if (!volume) return;
  const { a4cLongAxisCm: four, a2cLongAxisCm: two } = volume;
  if (Math.abs(four - two) <= 0.1 * Math.max(four, two)) return;
  const shorter = four < two ? 'A4C' : 'A2C';
  const cm = (v: number) => v.toFixed(1).replace('.', ',');
  return `En ${phase}, el eje del VI mide ${cm(four)} cm en A4C y ${cm(two)} cm en A2C. Revisa el ápex en ${shorter}.`;
}
