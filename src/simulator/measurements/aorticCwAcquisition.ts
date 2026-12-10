import { add, dot, radToDeg, scale } from '@/core/vec3';
import { heartDirToTorso, torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { Structure } from '@/simulator/anatomy/tissue';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
import { lvotSectionAt, ventricularBlood } from '@/simulator/doppler/lvotSection';
import type { AutoDopplerTargetResult } from './autoDopplerTarget';
import { outflowEjectionFrames } from './lvotPwAcquisition';

/** Rank whole CW rays passing from ventricular blood through the acquired aortic root.
 * A native CT can label subannular blood as LV cavity. Its registered hinge still
 * identifies the valve plane; a separate PW sample volume is unnecessary for CW. */
export function aorticCwCursorFromCine(
  cine: CineBuffer,
  reference: CineFrame,
): AutoDopplerTargetResult {
  const failure = (message: string): AutoDopplerTargetResult => ({
    ok: false,
    target: 'av-cw',
    reason: 'structure-not-visible',
    message,
  });
  const frames = outflowEjectionFrames(cine, reference);
  if (!frames) return failure('Adquiere un latido apical estable para seguir la eyección aórtica.');
  const { lines, samples, sectorRad, depthCm } = reference.spec;
  const dr = depthCm / samples;
  const blood = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  let best:
    { score: number; thetaRad: number; rCm: number; angleDeg: number; signalMps: number } | undefined;
  for (let line = 1; line < lines - 1; line++) {
    const thetaRad = ((line + 0.5) / lines - 0.5) * sectorRad;
    let total = 0,
      depth = 0,
      worstAngle = 0,
      visible = 0;
    for (const frame of frames) {
      const ray = add(
        scale(frame.beam.forward, Math.cos(thetaRad)),
        scale(frame.beam.lateral, Math.sin(thetaRad)),
      );
      let lastBlood = -samples,
        peak = 0,
        station = 0,
        angle = 90;
      for (let k = 0; k < samples; k++) {
        const label = frame.structure[line * samples + k]!;
        if (ventricularBlood(label)) lastBlood = k;
        if (label !== Structure.AorticRoot || (k - lastBlood) * dr > 2.5) continue;
        const r = (k + 0.5) * dr;
        const point = torsoToHeart(frame.scene.heart.frame, add(frame.beam.origin, scale(ray, r)));
        const section = lvotSectionAt(frame.flow, frame.scene.heartPose, point);
        if (
          !section ||
          section.axialCm < -0.25 ||
          section.axialCm > 1.8 ||
          section.radialCm > section.radiusCm
        )
          continue;
        sampleFlow(
          frame.flow,
          frame.tables,
          frame.scene.heartPose,
          frame.phase,
          point.x,
          point.y,
          point.z,
          blood,
          label,
        );
        if (!blood.present) continue;
        const velocity = heartDirToTorso(frame.scene.heart.frame, {
          x: blood.vx,
          y: blood.vy,
          z: blood.vz,
        });
        const forward = dot(ray, velocity);
        if (forward <= peak) continue;
        const speed = Math.hypot(velocity.x, velocity.y, velocity.z);
        peak = forward;
        angle = radToDeg(Math.acos(Math.min(1, forward / speed)));
        station = r;
      }
      if (peak > 0.05 && angle <= 30) {
        visible++;
        total += peak;
        depth += station;
        worstAngle = Math.max(worstAngle, angle);
      }
    }
    if (visible < 2) continue;
    const signalMps = total / frames.length;
    const score = signalMps * Math.cos((worstAngle * Math.PI) / 180);
    if (!best || score > best.score)
      best = { score, thetaRad, rCm: depth / visible, angleDeg: worstAngle, signalMps };
  }
  if (!best)
    return failure(
      'El cine no muestra una línea CW que atraviese el tracto y la raíz aórtica durante la eyección.',
    );
  return {
    ok: true,
    target: 'av-cw',
    modality: 'cw',
    thetaRad: best.thetaRad,
    rCm: best.rCm,
    aorticEjection: { angleDeg: best.angleDeg, signalMps: best.signalMps },
    summary: 'CW centrado en la eyección transaórtica.',
  };
}
