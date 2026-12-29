import type { GateInfo } from '@/simulator/core/protocol';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import { getMeasurementSpec, type MeasurementSpec } from './protocol';

/** Shoelace polygon area in cm² from display-pixel vertices and `pxPerCm`. */
export function polygonAreaCm2(
  points: readonly { x: number; y: number }[],
  pxPerCm: number,
): number {
  if (points.length < 3 || !(pxPerCm > 0)) return 0;
  let twice = 0;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const a = points[j]!;
    const b = points[i]!;
    twice += a.x * b.y - b.x * a.y;
  }
  return (Math.abs(twice) * 0.5) / (pxPerCm * pxPerCm);
}

/** Map an un-inverted sector-cm contour point to display pixels using `SectorMapping`. */
export function sectorCmToPixel(
  m: SectorMapping,
  p: { x: number; y: number },
): { x: number; y: number } {
  return {
    x: m.apexX + p.x * m.pxPerCm * (m.invertLR ? -1 : 1),
    y: m.apexY + p.y * m.pxPerCm,
  };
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
  const angle =
    /diastole/.test(spec.phase) || mitralVti
      ? gate.phaseAngleDeg.diastole
      : gate.phaseAngleDeg.systole;
  return angle != null && Number.isFinite(angle) ? angle : null;
}

export function specFor(id: string | null): MeasurementSpec | undefined {
  return id ? getMeasurementSpec(id) : undefined;
}

/**
 * Find the maximal wall-to-wall RVD1 over the full basal third. At the hinge the
 * septum and free wall can flare into the tricuspid inlet. Ignore that transition
 * while the span is still dropping by >1.5 mm across the neighbouring half-cm
 * bands. Comparing the bands preserves local maxima and keeps the actual chord.
 */
export function maximalBasalChord<T extends { valueCm: number }>(
  height: number,
  chordAt: (level: number) => T | undefined,
  resolutionCm = 0.08,
): T | undefined {
  if (!(height > 0)) return;
  const levels = Math.ceil(height / (3 * Math.min(resolutionCm, 0.08)));
  const step = height / (3 * levels);
  const radius = Math.ceil(0.5 / step);
  const chords = Array.from({ length: levels + radius + 1 }, (_, i) => chordAt(i * step));
  const meanWidth = (i: number, dir: number) => {
    let sum = 0,
      count = 0;
    for (let k = 1; k <= radius; k++) {
      const c = chords[i + k * dir];
      if (c) {
        sum += c.valueCm;
        count++;
      }
    }
    return count >= 2 ? sum / count : undefined;
  };
  let best: T | undefined;
  for (let i = 0; i <= levels; i++) {
    const chord = chords[i];
    if (!chord || (best && chord.valueCm <= best.valueCm)) continue;
    const before = meanWidth(i, -1),
      after = meanWidth(i, 1);
    if (before === undefined || after === undefined || before - after > 0.15) continue;
    best = chord;
  }
  return best;
}
