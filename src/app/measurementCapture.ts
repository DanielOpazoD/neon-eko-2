import { pisaTargetFor } from '@/clinical/pisa';
import { detectPlaxFrameAxes } from '@/simulator/measurements/autoPlax';
import { Structure } from '@/simulator/anatomy/tissue';
import { respiratoryDepth } from '@/simulator/cardiac-cycle/respiration';
import { atrialWaveSupport, evidenceColumn, signedVelocityMps, stripTimeAtX } from '@/simulator/measurements/stripPoint';
import { ivcProbeStepsCm, FREE_BREATHING_EXPIRATORY_DEPTH_MAX, FREE_BREATHING_INSPIRATORY_DEPTH_MIN } from '@/simulator/measurements/autoIvc';
import { pisaPlacement, venaContractaPlacement } from '@/simulator/measurements/mitralPlacementMath';
import type { PhaseMarks, SimOutput } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import type { MeasurementSpec } from '@/simulator/measurements/protocol';
import { extractChamberContour } from '@/simulator/measurements/autoVolume';
import { phaseFlowAngleDeg, sectorCmToPixel, specFor } from '@/simulator/measurements/contourMath';
import { matchesRvLongAxis } from '@/simulator/measurements/rvContour';
import { cutBySectorDepth } from '@/simulator/measurements/simpson';
import { evaluateTechnique, LEVEL_FACTOR, nyquistEdgeFinding, type MeasurementContext } from '@/education/technique';
import { pixelToPolar } from '@/simulator/renderer/scanConvert';

export { phaseFlowAngleDeg, specFor };

/**
 * Builds the technique context of a measurement from the frame it was taken on (structure map,
 * gate info, view analysis, phase) and evaluates it against the protocol spec. Pure: no store access.
 */
export function structureAtPixel(hud: SimOutput, x: number, y: number): number {
  const m = hud.sector;
  if (y >= m.height || hud.structure.length === 0) return 0;
  const { rCm, thetaRad } = pixelToPolar(m, x, y);
  const p = hud.polar;
  if (rCm < 0 || rCm > p.depthCm || Math.abs(thetaRad) > p.sectorRad / 2) return 0;
  const li = Math.min(
    p.lines - 1,
    Math.max(0, Math.floor(((thetaRad + p.sectorRad / 2) / p.sectorRad) * p.lines)),
  );
  const si = Math.min(p.samples - 1, Math.max(0, Math.floor((rCm / p.depthCm) * p.samples)));
  return hud.structure[li * p.samples + si] ?? 0;
}

/** Structures sampled along a display-space segment (n samples) and just beyond each end. */
export function segmentStructures(
  hud: SimOutput,
  a: { x: number; y: number },
  b: { x: number; y: number },
  n = 24,
  specId?: string,
): { along: number[]; ends: [number, number] } {
  const along: number[] = [];
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) / n;
    along.push(structureAtPixel(hud, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
  }
  const L = Math.hypot(b.x - a.x, b.y - a.y) || 1;
  const ux = (b.x - a.x) / L,
    uy = (b.y - a.y) / L;
  const pxPerCm = hud.sector.pxPerCm || 0;
  if (specId === 'ivc-diameter' || specId === 'ivc-diameter-inspiration') {
    const lenCm = pxPerCm > 0 ? L / pxPerCm : 0;
    const steps = ivcProbeStepsCm(lenCm);
    const probeIvc = (x: number, y: number, dirX: number, dirY: number): number => {
      let last = Structure.None;
      for (const cm of steps) {
        const px = pxPerCm > 0 ? Math.max(3, cm * pxPerCm) : 3;
        const s = structureAtPixel(hud, x + dirX * px, y + dirY * px);
        if (s !== Structure.Ivc && s !== Structure.None) return s;
        last = s;
      }
      return last;
    };
    return {
      along,
      ends: [probeIvc(a.x, a.y, -ux, -uy), probeIvc(b.x, b.y, ux, uy)],
    };
  }
  const beyond = Math.max(3, Math.round(0.08 * pxPerCm));
  return {
    along,
    ends: [
      structureAtPixel(hud, a.x - ux * beyond, a.y - uy * beyond),
      structureAtPixel(hud, b.x + ux * beyond, b.y + uy * beyond),
    ],
  };
}

/** Structures sampled inside a closed contour (grid samples within its bounding box, point-in-polygon). */
export function contourStructures(
  hud: SimOutput,
  pts: { x: number; y: number }[],
  grid = 14,
): number[] {
  if (pts.length < 3) return [];
  let minX = Infinity,
    minY = Infinity,
    maxX = -Infinity,
    maxY = -Infinity;
  for (const p of pts) {
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y);
    maxY = Math.max(maxY, p.y);
  }
  const out: number[] = [];
  for (let i = 0; i < grid; i++) {
    for (let j = 0; j < grid; j++) {
      const x = minX + ((i + 0.5) / grid) * (maxX - minX);
      const y = minY + ((j + 0.5) / grid) * (maxY - minY);
      if (pointInPolygon(x, y, pts)) out.push(structureAtPixel(hud, x, y));
    }
  }
  return out;
}

export function pointInPolygon(x: number, y: number, pts: { x: number; y: number }[]): boolean {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const a = pts[i]!,
      b = pts[j]!;
    if (a.y > y !== b.y > y && x < ((b.x - a.x) * (y - a.y)) / (b.y - a.y) + a.x) inside = !inside;
  }
  return inside;
}

type Point = { x: number; y: number };

/** Count the actual overlap with this frame's cavity. Polar cell area is proportional
 * to radius, so a deep atrium and its near edge must not each count as one pixel. */
function coveredFraction(hud: SimOutput, pts: Point[], structures: number[]): number {
  const { lines, samples, depthCm, sectorRad } = hud.polar;
  const { apexX, apexY, pxPerCm, invertLR } = hud.sector;
  const dr = pxPerCm * depthCm / samples;
  let total = 0, covered = 0;
  for (let l = 0; l < lines; l++) {
    const theta = ((l + 0.5) / lines - 0.5) * sectorRad;
    const dx = dr * Math.sin(theta) * (invertLR ? -1 : 1), dy = dr * Math.cos(theta);
    for (let s = 0; s < samples; s++) {
      if (!structures.includes(hud.structure[l * samples + s]!)) continue;
      const r = s + 0.5;
      total += r;
      if (pointInPolygon(apexX + dx * r, apexY + dy * r, pts)) covered += r;
    }
  }
  return total > 0 ? covered / total : 0;
}

/** Pixel and polar quantization can place a click just to either side of a thin leaflet. */
function nearStructure(hud: SimOutput, pt: Point, structures: number[], radiusCm: number): boolean {
  const step = 0.04;
  for (let dx = -radiusCm; dx <= radiusCm; dx += step) {
    for (let dy = -radiusCm; dy <= radiusCm; dy += step) {
      if (dx * dx + dy * dy > radiusCm * radiusCm) continue;
      if (structures.includes(structureAtPixel(hud, pt.x + dx * hud.sector.pxPerCm, pt.y + dy * hud.sector.pxPerCm))) return true;
    }
  }
  return false;
}

function valveRim(hud: SimOutput, pts: Point[], mitral: boolean): boolean {
  const valves = mitral ? [Structure.MitralAnterior, Structure.MitralPosterior] : [Structure.AorticValve];
  const edges = pts.filter(p => nearStructure(hud, p, valves, 0.2));
  return edges.length >= 0.5 * pts.length &&
    valves.every(v => edges.some(p => nearStructure(hud, p, [v], 0.2)));
}

/** Sample only the clicked column of the frozen sweep, never the live gate or the
 * frame above it. Radius is in cm for M-mode and in spectral bins for Doppler. */
function nearStripSample(hud: SimOutput, point: Point, targets: number[], radius: number): boolean {
  const { strip, stripEvidence: e } = hud;
  const c = evidenceColumn(hud, point.x);
  if (!e || c < 0) return false;
  const n = e.samples.length / e.phase.length;
  const i = Math.floor((point.y - strip.y) * n / strip.height);
  const pad = strip.kind === 'm-mode' ? Math.ceil(radius * n / (strip.bottomValue - strip.topValue)) : radius;
  for (let k = Math.max(0, i - pad); k < Math.min(n, i + pad + 1); k++)
    if (targets.includes(e.samples[c * n + k]!)) return true;
  return false;
}

function epssEndpoints(hud: SimOutput, a: Point, b: Point, strip: boolean): boolean {
  const near = (p: Point, target: number) => strip
    ? nearStripSample(hud, p, [target], 0.12)
    : nearStructure(hud, p, [target], 0.12);
  const [septum, leaflet] = a.y < b.y ? [a, b] : [b, a];
  return near(septum, Structure.LvWallSeptal) && near(leaflet, Structure.MitralAnterior);
}

function stripContext(ctx: MeasurementContext, spec: MeasurementSpec, hud: SimOutput, pts: Point[]): void {
  const [a, b] = pts;
  if (!a) return;
  const e = hud.stripEvidence;
  // Regurgitant traces often start on the baseline. Grade the acquired peak
  // and reject envelopes that mix the forward jet or another beat into the VTI.
  const regurgitant = spec.id === 'tr-vti' || spec.id === 'ar-vti';
  const speed = (p: Point) => Math.abs(signedVelocityMps(hud, p.y));
  const peak = regurgitant ? pts.reduce((best, p) => speed(p) > speed(best) ? p : best, a) : a;
  const col = evidenceColumn(hud, peak.x);
  if (e) {
    ctx.phase = e.phase[col] ?? NaN;
    ctx.phaseMarks = e.marksByBeat?.[e.beatIndex[col]!] ?? ctx.phaseMarks;
  }
  if (hud.strip.kind === 'spectral' && (spec.tool === 'velocity' || regurgitant) && spec.direction) {
    const signedMps = signedVelocityMps(hud, peak.y);
    const peakMarks = ctx.phaseMarks ?? hud.acquisition?.phaseMarks;
    const arDiastoleStart = peakMarks?.ejectionEnd ?? 0.5;
    const arDiastoleEnd = peakMarks?.ejectionStart ?? 0.12;
    const arSplit = arDiastoleStart - 0.02;
    const sameRegurgitantBeat = (p: Point) => {
      if (!e) return false;
      const c = evidenceColumn(hud, p.x);
      if (c < 0 || col < 0) return false;
      if (spec.id === 'ar-vti') {
        const ph = e.phase[c];
        const peakPh = e.phase[col];
        if (ph === undefined || peakPh === undefined || !Number.isFinite(ph) || !Number.isFinite(peakPh)) return false;
        if (!(ph >= arSplit || ph <= arDiastoleEnd + 0.02)) return false;
        const cycleOf = (idx: number, phase: number) => e.beatIndex[idx]! - (phase < arSplit ? 1 : 0);
        return cycleOf(c, ph) === cycleOf(col, peakPh);
      }
      return e.beatIndex[c] === e.beatIndex[col];
    };
    const supported = nearStripSample(hud, peak, [1], 2) && (!regurgitant || pts.every(p =>
      speed(p) < 0.2 * Math.abs(signedMps) || (signedVelocityMps(hud, p.y) * signedMps > 0 && sameRegurgitantBeat(p))));
    // A truly reversed S has the opposite expected polarity even on an inverted display.
    const reversedS = spec.id === 'pv-s' && e?.pulmonarySReversed === true;
    ctx.spectralPoint = { signedMps, supported, reversedS };
  }
  if (b && (spec.id === 'pv-ar-duration' || spec.id === 'mv-a-duration')) {
    const end = evidenceColumn(hud, b.x);
    // A and Ar can end just beyond the QRS. Unwrap the endpoint by beat
    // identity, not by screen position or by the phase of the frozen sector.
    ctx.atrialInterval = {
      endPhase: e && end >= 0 && col >= 0
        ? e.phase[end]! + (e.beatIndex[end]! - e.beatIndex[col]!)
        : NaN,
      support: atrialWaveSupport(hud, col, end, spec.id === 'pv-ar-duration' ? -1 : 1),
    };
  }
  if (!b || hud.strip.kind !== 'm-mode') return;
  if (spec.id === 'epss') ctx.epssEndpoints = epssEndpoints(hud, a, b, true);
  if (spec.id === 'tapse' || spec.id === 'mapse') {
    const targets = spec.id === 'tapse' ? [Structure.TricuspidAnnulus, Structure.RvWall]
      : [Structure.MitralAnnulus, Structure.LvWallLateral];
    const end = evidenceColumn(hud, b.x);
    ctx.excursion = {
      onTarget: pts.every(p => nearStripSample(hud, p, targets, 0.18)),
      sameBeat: !!e && col >= 0 && end >= 0 && col !== end && b.y < a.y &&
        e.beatIndex[col]! + (ctx.phase > 0.5 ? 1 : 0) === e.beatIndex[end],
      endPhase: e?.phase[end] ?? NaN,
    };
  }
}

export interface CaptureExtras {
  verifiedTrEnvelope?: boolean;
  verifiedMitralEnvelope?: boolean;
  verifiedLvotEnvelope?: boolean;
  lvotView?: 'a5c' | 'a3c';
  segment?: [{ x: number; y: number }, { x: number; y: number }];
  contour?: { x: number; y: number }[];
  longAxisCm?: number;
  trueLongAxisCm?: number | null;
  userAssisted?: boolean;
  /** Phase the measurement stands for, when not the frozen frame's: the column of an M-mode caliper. */
  phase?: number;
  /** Points the learner placed on a spectral strip (velocity click, manual VTI trace), judged against its Nyquist edge. */
  stripPoints?: { x: number; y: number }[];
}

/** Share of the velocity span (2 of 256 bins) counted as the scale edge: every wrapped peak in the case sweep sits there. */
const NYQUIST_EDGE_FRACTION = 0.008;

/**
 * Whether a point placed on a pulsed (PW/TDI) strip sits at its top or bottom scale edge, where the spectrum wraps: the
 * peak there may be cut by aliasing. Points near zero velocity (a baseline moved to the edge) do not count.
 */
export function atNyquistEdge(strip: SimOutput['strip'], pts: readonly { x: number; y: number }[]): boolean {
  if (strip.kind !== 'spectral' || !strip.aliasing || !(strip.height > 0)) return false;
  const span = strip.topValue - strip.bottomValue;
  if (!(span > 0)) return false;
  const tol = NYQUIST_EDGE_FRACTION * span;
  return pts.some((p) => {
    const v = strip.topValue - ((p.y - strip.y) / strip.height) * span;
    return Math.abs(v) > 0.1 * span && (strip.topValue - v <= tol || v - strip.bottomValue <= tol);
  });
}

/**
 * Refresh just the scale-edge finding on a previously graded trace. Interactive
 * edits use evaluateCapture to recheck timing, placement and signal as well.
 */
export function regradeNyquistEdge(
  technique: Measurement['technique'],
  spec: MeasurementSpec | undefined,
  hud: SimOutput,
  modality: string,
  pts: readonly { x: number; y: number }[],
): Measurement['technique'] {
  if (!technique || !spec) return technique;
  const was = technique.findings.find((f) => f.code === 'aliasing');
  const now = atNyquistEdge(hud.strip, pts) ? nyquistEdgeFinding(spec, modality) : null;
  if (!was && !now) return technique;
  const findings = was
    ? technique.findings.flatMap((f) => (f === was ? (now ? [now] : []) : [f]))
    : [...technique.findings, now!];
  const score = (technique.score / (was ? LEVEL_FACTOR[was.level] : 1)) * (now ? LEVEL_FACTOR[now.level] : 1);
  return { score, findings };
}

/** Technique evaluation for a measurement taken on `hud`; null when the measurement has no protocol id. */
export function evaluateCapture(
  spec: MeasurementSpec | undefined,
  hud: SimOutput,
  modality: string,
  phaseMarks: PhaseMarks | null,
  extras: CaptureExtras,
): Measurement['technique'] {
  if (!spec) return null;
  const ejection =
    (spec.id === 'lvot-vti' || spec.id === 'lvot-peak-velocity') && modality === 'pw' ? hud.gate?.pwEjection : null;
  // CW and TDI are judged against the jet (or wall motion) of the measurement's own half of the beat, not the
  // fastest one of the whole beat; the CW mitral VTI traces the diastolic inflow
  const halfAngle = phaseFlowAngleDeg(spec, modality, hud.gate);
  const gate = hud.gate && halfAngle !== null ? { ...hud.gate, flowPresent: true, flowAngleDeg: halfAngle } : hud.gate;
  const ctx: MeasurementContext = {
    lvotPwSamSite: ejection?.samSite,
    modality,
    viewId: extras.lvotView ?? hud.view?.bestViewId ?? null,
    viewScore: hud.view?.score ?? null,
    phase: extras.phase ?? hud.phase,
    phaseMarks,
    gate:
      gate && ejection
        ? {
            ...gate,
            structure: ejection.structure,
            peakFlowStructure: ejection.structure,
            flowAngleDeg: ejection.flowAngleDeg,
            flowPresent: ejection.flowAngleDeg !== null,
          }
        : gate,
    verifiedTrEnvelope: extras.verifiedTrEnvelope,
    verifiedMitralEnvelope: extras.verifiedMitralEnvelope,
    verifiedLvotEnvelope: extras.verifiedLvotEnvelope,
    userAssisted: extras.userAssisted,
  };
  if (spec.id === 'ivc-diameter' || spec.id === 'ivc-diameter-inspiration') {
    const state = hud.acquisition?.patient?.respiration;
    if (state === 'free-breathing') {
      const x = extras.stripPoints?.[0]?.x;
      const depth = respiratoryDepth(x === undefined ? hud.timeS : stripTimeAtX(hud.strip, x) ?? hud.timeS);
      ctx.respiratoryPhase = depth <= FREE_BREATHING_EXPIRATORY_DEPTH_MAX ? 'expiration'
        : depth >= FREE_BREATHING_INSPIRATORY_DEPTH_MIN ? 'inspiration' : 'intermediate';
    } else if (state) ctx.respiratoryPhase = state === 'inspiration' ? 'inspiration' : 'expiration';
  }
  if (extras.segment) {
    if (spec.id === 'epss') ctx.epssEndpoints = epssEndpoints(hud, ...extras.segment, false);
    if (spec.id === 'la-ap') {
      const axes = detectPlaxFrameAxes(hud.structure, hud.polar);
      if (axes?.hasAorticAxis) {
        const [a, b] = extras.segment;
        const dx = (b.x - a.x) * (hud.sector.invertLR ? -1 : 1), dy = b.y - a.y;
        const along = Math.abs(dx * axes.pAo.px + dy * axes.pAo.py);
        ctx.laApOblique = along < Math.hypot(dx, dy) * Math.cos(15 * Math.PI / 180);
      }
    }
    if (spec.id === 'rv-long') {
      const trace = extractChamberContour(hud.structure, hud.polar, 'rv');
      if (trace) ctx.rvLongEndpoints = matchesRvLongAxis(
        trace.contourCm.map(p => sectorCmToPixel(hud.sector, p)), ...extras.segment, hud.sector.pxPerCm,
      );
    }
    const s = segmentStructures(hud, extras.segment[0], extras.segment[1], 24, spec.id);
    ctx.segmentStructures = s.along;
    ctx.segmentEndsOutside = s.ends;
    if (spec.id === 'mr-vena-contracta')
      ctx.mitralNeckPlacement = venaContractaPlacement(
        hud.mitralNeck,
        extras.segment[0],
        extras.segment[1],
        hud.sector.pxPerCm,
      );
    const target = pisaTargetFor(spec.id);
    if (target)
      ctx.pisaPlacement = pisaPlacement(
        target === 'mr' ? hud.mitralNeck : target === 'tr' ? hud.tricuspidNeck : hud.aorticNeck,
        extras.segment[0],
        extras.segment[1],
        hud.sector.pxPerCm,
        {
          ends: [
            structureAtPixel(hud, extras.segment[0].x, extras.segment[0].y),
            structureAtPixel(hud, extras.segment[1].x, extras.segment[1].y),
          ],
          along: s.along,
          plaxApex: ctx.viewId === 'plax' ? { x: hud.sector.apexX, y: hud.sector.apexY } : undefined,
        },
        target,
      );
    if (spec.id === 'ar-vena-contracta')
      ctx.aorticNeckPlacement = venaContractaPlacement(
        hud.aorticNeck,
        extras.segment[0],
        extras.segment[1],
        hud.sector.pxPerCm,
      );
  }
  const valve = spec.id === 'mva-planimetry' || spec.id === 'ava-planimetry';
  if (extras.contour) {
    ctx.segmentStructures = contourStructures(hud, extras.contour);
    if (valve) ctx.valveRim = valveRim(hud, extras.contour, spec.id === 'mva-planimetry');
    else if (spec.placement) ctx.cavityCoverage = coveredFraction(hud, extras.contour, spec.placement.structures);
  }
  if (extras.stripPoints) {
    ctx.atNyquistEdge = atNyquistEdge(hud.strip, extras.stripPoints);
    stripContext(ctx, spec, hud, extras.stripPoints);
  }
  if ((spec.tool === 'simpson' || (spec.tool === 'area' && !valve)) && spec.placement)
    ctx.cutByDepth = cutBySectorDepth(hud, spec.placement.structures);
  if (extras.longAxisCm !== undefined) ctx.longAxisCm = extras.longAxisCm;
  if (extras.trueLongAxisCm) ctx.trueLongAxisCm = extras.trueLongAxisCm;
  return evaluateTechnique(spec, ctx);
}
