import { qConjugate, qMul } from '@/core/quat';
import { radToDeg } from '@/core/vec3';
import { orientationAtSkin, type ProbeControl } from './pose';

/** Angular separation in local twist, fan and rock axes. Legacy acquisitions used absolute dial tolerances. */
export function probeAngleDifferences(a: ProbeControl, b: ProbeControl) {
  if (!a.grip && !b.grip) {
    return {
      twist: Math.abs(a.rotationDeg - b.rotationDeg),
      fan: Math.abs(a.tiltDeg - b.tiltDeg),
      rock: Math.abs(a.rockDeg - b.rockDeg),
    };
  }
  const relative = qMul(qConjugate(orientationAtSkin(a)), orientationAtSkin(b));
  const sineHalf = Math.hypot(relative.x, relative.y, relative.z);
  // Components of the shortest rotation vector in the first probe's frame (degrees).
  const scale = sineHalf ? radToDeg(2 * Math.atan2(sineHalf, Math.abs(relative.w))) / sineHalf : 0;
  return { twist: Math.abs(relative.z) * scale, fan: Math.abs(relative.x) * scale, rock: Math.abs(relative.y) * scale };
}
