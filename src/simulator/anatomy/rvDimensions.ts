import { heartAnchors, type HeartModel, type HeartPose } from './heartModel';
import { rvCrescent } from './rv';
import { maximalBasalChord } from '@/simulator/measurements/contourMath';

export { maximalBasalChord };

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
