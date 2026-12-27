import { degToRad, dot, v3, type Vec3 } from '@/core/vec3';
import { torsoToHeart, type HeartModel } from '@/simulator/anatomy/heartModel';
import type { HeartSectionClassifier } from './rightAtrialFocus';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { beamFrameFromPose, poseFromControl, steerSectorInPlane, type ProbeControl } from '@/simulator/probe/pose';

const cache = new WeakMap<object, { thorax: ThoraxModel; key: string; shift: number }>();

/** Centre the occupied LA and, in a volume heart, the sinuses in the PLAX sector.
 * In-plane electronic steering leaves the footprint, slice and perpendicular papillary plane fixed.
 */
export function framePlaxAtrium(
  probe: ProbeControl,
  heart: HeartModel,
  thorax: ThoraxModel,
  anatomy: object,
  classifiers: () => HeartSectionClassifier[],
  margin = 36,
  wideVolumeSector = false,
  sinusOutsideSector = false,
): ProbeControl {
  if (!probe.grip?.steering) return probe;
  const g = probe.grip,
    old = g.steering!;
  const key = [
    probe.u,
    probe.v,
    probe.tiltDeg,
    probe.rockDeg,
    probe.rotationDeg,
    old.at0,
    old.at90,
    margin,
    wideVolumeSector,
    sinusOutsideSector,
  ].join('/');
  let entry = cache.get(anatomy);
  if (!entry || entry.thorax !== thorax || entry.key !== key) {
    const beam = beamFrameFromPose(poseFromControl(thorax, probe));
    const o = torsoToHeart(heart.frame, beam.origin);
    const local = (v: Vec3) =>
      v3(dot(v, heart.frame.ex), dot(v, heart.frame.ey), dot(v, heart.frame.ez));
    const x = local(beam.lateral),
      z = local(beam.forward);
    const sample = makeSample();
    let laLo = Infinity;
    let laHi = -Infinity;
    let rootLo = Infinity;
    let rootHi = -Infinity;
    for (const [phase, classify] of classifiers().entries()) {
      for (let angle = -75; angle <= 75; angle += 1.5) {
        const a = degToRad(angle),
          c = Math.cos(a),
          s = Math.sin(a);
        const dx = x.x * s + z.x * c,
          dy = x.y * s + z.y * c,
          dz = x.z * s + z.z * c;
        for (let r = 2; r <= 18; r += 0.2) {
          const px = o.x + r * dx;
          const py = o.y + r * dy;
          const pz = o.z + r * dz;
          if (!classify(px, py, pz, sample)) continue;
          if (sample.structure === Structure.LaCavity) {
            laLo = Math.min(laLo, angle);
            laHi = Math.max(laHi, angle);
            if (!wideVolumeSector || phase !== 0) break;
          } else if (wideVolumeSector && phase === 0 && sample.structure === Structure.AorticRoot) {
            rootLo = Math.min(rootLo, angle);
            rootHi = Math.max(rootHi, angle);
          }
        }
      }
    }
    const centre = (lo: number, hi: number, limit: number): number => {
      if (hi - lo > 2 * limit) return (hi + lo) / 2;
      if (hi > limit) return hi - limit;
      if (lo < -limit) return lo + limit;
      return 0;
    };
    const atrialShift = centre(laLo, laHi, margin);
    let shift = atrialShift;
    // When the sinus already crosses the sector edge, move towards it
    // in pairs of 1.5° scan lines. This leaves room for the moving root
    // without letting a single hit at the LA roof shift the cursor axis.
    if (sinusOutsideSector && shift > 0) shift = 3 * Math.ceil(shift / 3);
    if (wideVolumeSector) {
      const bothShift = centre(Math.min(laLo, rootLo), Math.max(laHi, rootHi), 45);
      const extra = bothShift - atrialShift;
      // Use the extra aperture to include the root while preserving the long-axis ventricle.
      if (Math.abs(extra) >= 12) shift += Math.max(-10, Math.min(10, extra));
    }
    entry = { thorax, key, shift };
    cache.set(anatomy, entry);
  }
  return steerSectorInPlane(probe, entry.shift, 'reference');
}
