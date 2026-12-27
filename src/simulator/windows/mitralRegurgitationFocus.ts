import { add, dot, scale, sub, type Vec3 } from '@/core/vec3';
import { computeHeartPose, heartToTorso, type HeartModel } from '../anatomy/heartModel';
import type { ThoraxModel } from '../anatomy/thoraxModel';
import { cycleStateAt, type BeatTables } from '../cardiac-cycle/cycleModel';
import type { FlowFieldParams } from '../doppler/flow-primitives/flowField';
import {
  mitralJetAngle,
  mitralRegurgitantOrigin,
  mrJetInitialDirection,
} from '../doppler/flow-primitives/regurgitantJets';
import {
  beamFrameFromPose,
  controlAimingAt,
  nudgedControl,
  poseFromControl,
  type ProbeControl,
} from '../probe/pose';

/** Fan from the existing window to the systolic jet neck while retaining the view's marker orientation. */
export function focusMitralRegurgitation(
  base: ProbeControl,
  heart: HeartModel,
  thorax: ThoraxModel,
  tables: BeatTables,
  flow: FlowFieldParams,
): ProbeControl {
  if (!(flow.mrEroCm2 > 0)) return base;
  const q = tables.mrFlowMlps;
  let peak = 0;
  for (let i = 1; i < q.length; i++) if (q[i]! > q[peak]!) peak = i;
  if (q[peak]! <= 1) return base;
  const hp = computeHeartPose(heart, cycleStateAt(tables, peak / q.length, flow.flowPeaks));
  const direction = mrJetInitialDirection(mitralJetAngle(flow, hp));
  const point = add(mitralRegurgitantOrigin(flow, hp), scale(direction, 0.35));
  point.x += hp.swingX;
  const beam = beamFrameFromPose(poseFromControl(thorax, base));
  const aimed = controlAimingAt(
    thorax,
    base.u,
    base.v,
    heartToTorso(heart.frame, point),
    beam.lateral,
    base.pressure,
  );
  // In SAM the coaptation travels appreciably during systole. Register the sector to
  // the neck over the active part of the beat, preserving a well-centred static view.
  const samples: { centre: Vec3; weight: number; radius: number }[] = [];
  const stride = Math.max(1, Math.floor(q.length / 96));
  for (let i = 0; i < q.length; i += stride) {
    const weight = q[i]! / q[peak]!;
    if (weight < 0.35) continue;
    const pose = computeHeartPose(heart, cycleStateAt(tables, i / q.length, flow.flowPeaks));
    const axis = mrJetInitialDirection(mitralJetAngle(flow, pose));
    const centre = add(mitralRegurgitantOrigin(flow, pose), scale(axis, 0.2));
    centre.x += pose.swingX;
    samples.push({
      centre: heartToTorso(heart.frame, centre),
      weight,
      radius: Math.max(0.09, Math.sqrt((pose.state.mrEffectiveAreaCm2 ?? 0) / Math.PI)),
    });
  }
  const score = (tilt: number) => {
    const b = beamFrameFromPose(poseFromControl(thorax, nudgedControl(aimed, tilt, 0)));
    let sum = 0;
    for (const s of samples) {
      const off = dot(sub(s.centre, b.origin), b.normal) / s.radius;
      sum += s.weight * Math.exp(-0.5 * off * off);
    }
    return sum;
  };
  let bestTilt = 0;
  let best = score(0);
  for (const tilt of [-3, -2, -1, -0.5, 0.5, 1, 2, 3]) {
    const value = score(tilt);
    if (value > best + 0.02 * samples.length) {
      best = value;
      bestTilt = tilt;
    }
  }
  return bestTilt ? nudgedControl(aimed, bestTilt, 0) : aimed;
}
