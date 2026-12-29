import { heartAnchors, type HeartModel, type HeartPose } from './heartModel';
import { rvCrescent } from './rv';

/**
 * Find the maximal wall-to-wall RVD1 over the full basal third. At the hinge the
 * septum and free wall can flare into the tricuspid inlet. Ignore that transition
 * while the span is still dropping by >1.5 mm across the neighbouring half-cm
 * bands. Comparing the bands preserves local maxima and keeps the actual chord.
 */
export function maximalBasalChord<T extends { valueCm: number }>(
  height: number, chordAt: (level: number) => T | undefined, resolutionCm = 0.08,
): T | undefined {
  if (!(height > 0)) return;
  const levels = Math.ceil(height / (3 * Math.min(resolutionCm, 0.08)));
  const step = height / (3 * levels);
  const radius = Math.ceil(0.5 / step);
  const chords = Array.from({ length: levels + radius + 1 }, (_, i) => chordAt(i * step));
  const meanWidth = (i: number, dir: number) => {
    let sum = 0, count = 0;
    for (let k = 1; k <= radius; k++) {
      const c = chords[i + k * dir];
      if (c) { sum += c.valueCm; count++; }
    }
    return count >= 2 ? sum / count : undefined;
  };
  let best: T | undefined;
  for (let i = 0; i <= levels; i++) {
    const chord = chords[i];
    if (!chord || (best && chord.valueCm <= best.valueCm)) continue;
    const before = meanWidth(i, -1), after = meanWidth(i, 1);
    if (before === undefined || after === undefined || before - after > 0.15) continue;
    best = chord;
  }
  return best;
}

/** Independent reference on the 3D compact-wall surface along the tricuspid inflow.
 * The simulated RV tip may be displaced laterally or limited by LV length. */
export function rvDimensions(heart: HeartModel, edPose: HeartPose) {
  const anchors = heartAnchors(heart);
  const { tvCenter: base, rvApexFrac } = anchors;
  const zBase = base.z + edPose.tvZ;
  const height = heart.lv.lengthCm * rvApexFrac - zBase;
  const az = Math.atan2(base.y, base.x);
  const radii = new Float64Array(3);
  const chordAt = (level: number) => {
    rvCrescent(heart, edPose, anchors, base.x, base.y, zBase + level, az, radii);
    return { valueCm: radii[2]! - radii[1]!, innerRadius: radii[1]! };
  };
  const tip = chordAt(height);
  const lengthCm = Math.hypot(height, tip.innerRadius - Math.hypot(base.x, base.y));
  const midDiameterCm = chordAt(height / 2).valueCm;
  const basalDiameterCm = maximalBasalChord(height, chordAt)?.valueCm ?? heart.anatomy.rv.basalDiameterCm;
  return { basalDiameterCm, midDiameterCm, lengthCm };
}
