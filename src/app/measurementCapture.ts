import { Structure } from '@/simulator/anatomy/tissue';
import { ivcProbeStepsCm } from '@/simulator/measurements/autoIvc';
import { pisaPlacement, venaContractaPlacement } from '@/simulator/measurements/mitralVenaContracta';
import type { GateInfo, PhaseMarks, SimOutput } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { getMeasurementSpec, type MeasurementSpec } from '@/simulator/measurements/protocol';
import { cutBySectorDepth } from '@/simulator/measurements/simpson';
import { evaluateTechnique, LEVEL_FACTOR, nyquistEdgeFinding, type MeasurementContext } from '@/education/technique';
import { pixelToPolar } from '@/simulator/renderer/scanConvert';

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
 * The technique of a strip velocity/VTI whose points were dragged: only the Nyquist-edge finding depends on where the
 * points sit, so it alone is re-judged; the rest keeps what the capture saw (a one-click envelope, its view).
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

/**
 * Beam–flow (CW) or wall-motion (TDI) angle in degrees for `spec`'s own half of the cardiac beat,
 * or null when the modality/spec has no phase-specific angle (caller falls back to `gate.flowAngleDeg`).
 * Shared between technique evaluation (`evaluateCapture`) and the live HUD angle badge (`overlayDraw`).
 */
export function phaseFlowAngleDeg(
  spec: Pick<MeasurementSpec, 'id' | 'phase' | 'modalities'> | undefined,
  modality: string,
  gate: Pick<GateInfo, 'phaseAngleDeg'> | null | undefined,
): number | null {
  if (!spec || !gate?.phaseAngleDeg) return null;
  if (modality !== 'cw' && modality !== 'tdi') return null;
  if (!spec.modalities.includes(modality)) return null;
  const mitralVti = spec.id === 'mitral-vti';
  if (spec.phase === 'any' && !mitralVti) return null;
  const angle = /diastole/.test(spec.phase) || mitralVti ? gate.phaseAngleDeg.diastole : gate.phaseAngleDeg.systole;
  return angle != null && Number.isFinite(angle) ? angle : null;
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
  if (extras.segment) {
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
    if (spec.id === 'mr-pisa-radius')
      ctx.mitralPisaPlacement = pisaPlacement(
        hud.mitralNeck,
        extras.segment[0],
        extras.segment[1],
        hud.sector.pxPerCm,
        {
          ends: [
            structureAtPixel(hud, extras.segment[0].x, extras.segment[0].y),
            structureAtPixel(hud, extras.segment[1].x, extras.segment[1].y),
          ],
          along: s.along,
        },
      );
    if (spec.id === 'ar-vena-contracta')
      ctx.aorticNeckPlacement = venaContractaPlacement(
        hud.aorticNeck,
        extras.segment[0],
        extras.segment[1],
        hud.sector.pxPerCm,
      );
  }
  if (extras.contour) ctx.segmentStructures = contourStructures(hud, extras.contour);
  if (extras.stripPoints) ctx.atNyquistEdge = atNyquistEdge(hud.strip, extras.stripPoints);
  if (spec.tool === 'simpson' && spec.placement)
    ctx.cutByDepth = cutBySectorDepth(hud, spec.placement.structures);
  if (extras.longAxisCm !== undefined) ctx.longAxisCm = extras.longAxisCm;
  if (extras.trueLongAxisCm) ctx.trueLongAxisCm = extras.trueLongAxisCm;
  return evaluateTechnique(spec, ctx);
}

export function specFor(id: string | null): MeasurementSpec | undefined {
  return id ? getMeasurementSpec(id) : undefined;
}
