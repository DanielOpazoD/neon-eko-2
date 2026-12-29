import type { CaseDefinition } from '@/cases/schema';
import type { CycleState } from '@/simulator/cardiac-cycle/cycleState';
import { heartAnchorsKey } from './anchors';
import { classifyHeart, computeHeartPose, heartAnchors, type HeartModel } from './heartModel';
import { makeSample, Structure } from './tissue';

const byKey = new Map<string, number>();
const RA_SCALE_CACHE_MAX = 64;

function raBodyScaleKey(heart: HeartModel, endSystole: CycleState): string {
  const trialKey = heartAnchorsKey({ ...heart, calibratingChambers: true, raBodyScale: undefined });
  return JSON.stringify([
    trialKey,
    endSystole.phase,
    endSystole.timeInBeatS,
    endSystole.rrS,
    endSystole.lvVolumeMl,
    endSystole.edvMl,
    endSystole.esvMl,
    endSystole.contraction,
    endSystole.longitudinal,
    endSystole.rvLongitudinal,
    endSystole.atrialContraction,
    endSystole.atrialHold,
    endSystole.mvOpen,
    endSystole.avOpen,
    endSystole.pvOpen,
    endSystole.tvOpen,
    endSystole.registration?.tvOpen ?? null,
    endSystole.ejectionProgress ?? null,
    endSystole.mrEffectiveAreaCm2 ?? null,
    endSystole.rvRelaxationWindow ?? null,
    endSystole.ivcCollapse ?? null,
    endSystole.material?.ringContraction ?? null,
    endSystole.aorticPressure,
    endSystole.mitralFlowMlps,
    endSystole.aorticFlowMlps,
  ]);
}

/** Fit the reservoir body around its registered vascular and tricuspid attachments. The native tricuspid
 * vestibule, septal face and venous openings are part of the classifier's clipping geometry.
 * Their contributions cannot be obtained by multiplying three ellipsoid radii. */
export function sizedRightAtrialBody(
  _c: CaseDefinition,
  heart: HeartModel,
  endSystole: CycleState,
): number {
  const key = raBodyScaleKey(heart, endSystole);
  const kept = byKey.get(key);
  if (kept !== undefined) {
    byKey.delete(key);
    byKey.set(key, kept);
    return kept;
  }
  const scale = fitRightAtrialBody(heart, endSystole);
  if (byKey.size >= RA_SCALE_CACHE_MAX) {
    const oldest = byKey.keys().next().value;
    if (oldest !== undefined) byKey.delete(oldest);
  }
  byKey.set(key, scale);
  return scale;
}

export function fitRightAtrialBody(heart: HeartModel, endSystole: CycleState): number {
  const h = 0.31,
    q = makeSample();
  // Keep the registered caval and appendage insertions and the same valve pose at every trial.
  // atrialReferenceHeart inherits this scale. Keep the quadrature on its calibrated
  // geometry even when the live analytic classifier carries finer surface relief.
  // The live heart can already have cached surface anchors. Rebuild the reference
  // course of the great vessels before posing the same end-systolic instant.
  const trial = { ...heart, _anchors: undefined, calibratingChambers: true };
  const a = heartAnchors(trial);
  // Quantification uses live annular displacement but the leaflet positions
  // used to register this census, including late end-systole in MR.
  const pose = computeHeartPose(trial, {
    ...endSystole,
    tvOpen: endSystole.registration?.tvOpen ?? endSystole.tvOpen,
    registration: undefined,
  });
  function volume(scale: number) {
    trial.raBodyScale = scale;
    const centre = a.raCenter,
      radius = a.raR;
    let count = 0;
    for (let z = centre.z - radius.z - 0.8; z < a.tvCenter.z + pose.tvZ + 1; z += h)
      for (let y = centre.y - radius.y - 1; y < centre.y + radius.y + 2; y += h)
        for (let x = centre.x - radius.x - 1; x < a.avCenter.x + 1; x += h)
          if (
            classifyHeart(trial, pose, x + pose.swingX, y, z, q) &&
            q.structure === Structure.RaCavity
          )
            count++;
    return count * h ** 3;
  }
  const target = heart.anatomy.ra.volumeMl;
  let scale = 1;
  for (let i = 0; i < 4; i++) {
    const measured = volume(scale);
    if (measured <= 0 || Math.abs(measured - target) < 0.7) break;
    scale = Math.max(0.75, Math.min(1.25, scale * Math.sqrt(target / measured)));
  }
  return scale;
}
