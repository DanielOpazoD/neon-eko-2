// Auditing only. Reintersect the registered 3D heart at each acquisition phase, independently of CW site tags.
import { add, dot, scale } from '/src/core/vec3.ts';
import { torsoToHeart, heartDirToTorso } from '/src/simulator/anatomy/heartFrame.ts';
import { computeHeartPose } from '/src/simulator/anatomy/heartModel.ts';
import { makeSample, Structure } from '/src/simulator/anatomy/tissue.ts';
import { cycleStateAt } from '/src/simulator/cardiac-cycle/cycleModel.ts';
import { sampleFlow } from '/src/simulator/doppler/flow-primitives/flowField.ts';
import { ventricularBlood } from '/src/simulator/doppler/lvotSection.ts';
import { CwSite } from '/src/simulator/core/strip/outflowQuality.ts';

export const bloodSites = {
  ventricular: [Structure.LvCavity, Structure.Lvot],
  aortic: [Structure.AorticRoot, Structure.AscendingAorta],
};

export function sampleNativeOutflow(frame, theta) {
  const { flow, scene, beam, tables, phase } = frame;
  const pose = scene.heartPose;
  const sample = makeSample(),
    velocity = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  const endDiastole = computeHeartPose(scene.heart, cycleStateAt(tables, 0));
  const tissue = flow.anatomy?.classifier({ apparatus: pose, motion: { pose, endDiastole } });
  const section = flow.anatomy?.lvotSection?.(pose);
  if (!tissue || !section) throw Error('Se requiere el volumen nativo registrado');
  const ray = add(scale(beam.forward, Math.cos(theta)), scale(beam.lateral, Math.sin(theta)));
  const profile = [];
  for (let k = 0; k <= Math.floor(frame.spec.depthCm * 40); k++) {
    const depth = k / 40,
      point = torsoToHeart(scene.heart.frame, add(beam.origin, scale(ray, depth)));
    const cross = section(point.x, point.y, point.z);
    if (!cross || cross.axialCm < -2.2 || cross.axialCm > 2 || cross.radialCm > cross.radiusCm * 1.3)
      continue;
    const valid = tissue(point.x, point.y, point.z, sample);
    const label = valid ? sample.structure : 0;
    let speed = 0;
    if (
      ventricularBlood(label) ||
      label === Structure.AorticRoot ||
      label === Structure.AscendingAorta
    ) {
      sampleFlow(flow, tables, pose, phase, point.x, point.y, point.z, velocity, label);
      if (velocity.present)
        speed = dot(
          ray,
          heartDirToTorso(scene.heart.frame, { x: velocity.vx, y: velocity.vy, z: velocity.vz }),
        );
    }
    // Range (cm), signed distance from the annulus (cm), fractional radius, tissue ID and
    // local projected velocity (m/s, positive away from the transducer).
    profile.push([depth, cross.axialCm, cross.radialCm / cross.radiusCm, label, speed]);
  }
  return { frameId: frame.frameId, timeS: frame.timeS, phase, profile };
}

// Reuse the physical CW aperture's recorded source columns. Only the antegrade direction within the selected beat counts.
export function cwSourceColumns(core, beat, marks) {
  const s = core.strips;
  const rows = [];
  for (let i = 0; i < s.cwOrigins.length; i++) {
    const o = s.cwOrigins[i],
      phase = s.stripPhase[i];
    if (!o || s.stripBeatIndex[i] !== beat || phase < marks.ejectionStart || phase > marks.ejectionEnd)
      continue;
    rows.push({
      timeS: s.stripSampleTime[i],
      phase,
      column: i,
      aorta: o[CwSite.Aorta],
      lvot: o[CwSite.Proximal],
      atrium: o[CwSite.LeftAtrium],
    });
  }
  return rows.sort((a, b) => a.timeS - b.timeS);
}
