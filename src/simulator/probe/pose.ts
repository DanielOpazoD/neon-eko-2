import type { Quat } from '@/core/quat';
import { qFromAxisAngle, qFromBasis, qMul, qRotate } from '@/core/quat';
import type { Vec3 } from '@/core/vec3';
import { add, cross, degToRad, dot, normalize, radToDeg, scale, sub, v3 } from '@/core/vec3';
import { skinNormal, skinZ, type ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { windowFromSkin } from '@/simulator/windows/skinWindow';

/**
 * Probe pose model (spec 4.3, 33, 58). The user manipulates a ProbeControl (skin position u,v +
 * rotation/tilt/rock + pressure). The pose is stored as position + quaternion; the beam frame is
 * derived. `rotationDeg` = 0 means the index marker points toward the patient's right shoulder;
 * positive = clockwise as seen by the operator. `tiltDeg` fans the plane (rotation about the marker
 * axis); `rockDeg` angulates within the plane (rotation about the plane normal).
 */
export interface ProbeControl {
  u: number; // skin x (cm, patient's left positive)
  v: number; // skin y (cm, superior positive)
  rotationDeg: number;
  tiltDeg: number;
  rockDeg: number;
  pressure: number; // 0..1
  /** Orientation relative to the skin at the start of a hand manoeuvre. Older saved poses contain only Euler angles. */
  grip?: ProbeGrip;
}

export type ProbeDials = Omit<ProbeControl, 'grip'>;
export type ProbeSteering = {
  at0: number;
  at90: number;
  /** Direction and magnitude of the extra PLAX steering beyond the measurement beam. */
  plaxSurveyRotationDeg?: number;
  plaxSurveyShiftDeg?: number;
  /** Skin point (cm) where this in-plane electronic steering was established. */
  anchor?: { u: number; v: number };
};
export type ProbeGrip = Pick<ProbeControl, 'rotationDeg' | 'tiltDeg' | 'rockDeg'> & {
  orientation: Quat;
  /** Lateral offsets of the sector centre at dial 0° and 90°, expressed in degrees. */
  steering?: ProbeSteering;
};
/** Distance (cm) from a steering anchor beyond which a manual slide releases residual electronic steering. */
export const STEERING_ANCHOR_MAX_CM = 1.5;
const X = v3(1, 0, 0), Y = v3(0, 1, 0), Z = v3(0, 0, 1);

/** Project the long-axis steering direction onto the current imaging plane. */
function sectorSteering(grip: ProbeGrip | undefined, rotationDeg: number): number {
  if (!grip?.steering) return 0;
  const angle = degToRad(rotationDeg);
  return degToRad(grip.steering.at0 * Math.cos(angle) + grip.steering.at90 * Math.sin(angle));
}

export function orientationAtSkin(c: ProbeControl): Quat {
  const g = c.grip;
  if (!g) {
    // The original rotation/tilt/rock convention, for saved controls and the inverse aiming solver.
    return qMul(qFromAxisAngle(Z, degToRad(c.rotationDeg)),
      qMul(qFromAxisAngle(X, degToRad(c.tiltDeg)), qFromAxisAngle(Y, degToRad(c.rockDeg))));
  }
  if (c.tiltDeg === g.tiltDeg && c.rockDeg === g.rockDeg && c.rotationDeg === g.rotationDeg) return g.orientation;
  const tilt = qFromAxisAngle(X, degToRad(c.tiltDeg - g.tiltDeg));
  const rock = qFromAxisAngle(Y, degToRad(c.rockDeg - g.rockDeg));
  const twist = qFromAxisAngle(Z, degToRad(c.rotationDeg - g.rotationDeg));
  const hand = qMul(tilt, qMul(rock, twist));
  if (!g.steering) return qMul(g.orientation, hand);
  // The wrist turns the shaft. Steering toward the aortic root is in-plane in PLAX
  // and has zero lateral component in the perpendicular papillary plane.
  const shaft = qMul(g.orientation, qFromAxisAngle(Y, -sectorSteering(g, g.rotationDeg)));
  return qMul(qMul(shaft, hand), qFromAxisAngle(Y, sectorSteering(g, c.rotationDeg)));
}

export function gripAt(c: ProbeControl): ProbeGrip {
  return {
    rotationDeg: c.rotationDeg, tiltDeg: c.tiltDeg, rockDeg: c.rockDeg, orientation: orientationAtSkin(c),
    ...(c.grip?.steering ? { steering: c.grip.steering } : {}),
  };
}

/** Shift the sector centre inside the acquired slice. The footprint, shaft and manual
 * tilt/rotation axes stay in place, including when the operator starts their next gesture. */
export function steerSectorInPlane(
  probe: ProbeControl, shiftDeg: number, purpose: 'reference' | 'survey' = 'survey',
): ProbeControl {
  if (!shiftDeg) return probe;
  const grip = gripAt(probe);
  const rotation = degToRad(probe.rotationDeg);
  const steering: ProbeSteering = {
    at0: (grip.steering?.at0 ?? 0) + shiftDeg * Math.cos(rotation),
    at90: (grip.steering?.at90 ?? 0) + shiftDeg * Math.sin(rotation),
    anchor: grip.steering?.anchor ?? { u: probe.u, v: probe.v },
  };
  // A guided sinus recovery can add another shift after the hand has
  // turned. Compose the two directions separately from the shaft offset.
  if (purpose === 'survey' && windowFromSkin(probe.u, probe.v) === 'parasternal') {
    const previous = grip.steering?.plaxSurveyRotationDeg;
    const axis = previous ?? probe.rotationDeg;
    const delta = degToRad(probe.rotationDeg - axis);
    const along = (previous === undefined ? 0 : grip.steering?.plaxSurveyShiftDeg ?? 20) + shiftDeg * Math.cos(delta);
    const across = shiftDeg * Math.sin(delta);
    steering.plaxSurveyRotationDeg = axis + radToDeg(Math.atan2(across, along));
    steering.plaxSurveyShiftDeg = Math.hypot(along, across);
  }
  return {
    ...probe,
    grip: {
      ...grip,
      orientation: qMul(grip.orientation, qFromAxisAngle(Y, degToRad(shiftDeg))),
      steering,
    },
  };
}

/**
 * The first 3 cm of ascending aorta reach +58° from the PLAX measurement
 * axis. Leave 2° for the wall, using the available aperture before adding
 * any steering. The physical shaft and perpendicular PSAX plane stay put.
 */
export function framePlaxOutflow(probe: ProbeControl, sectorDeg = 80): ProbeControl {
  const shift = Math.min(20, Math.max(0, 60 - sectorDeg / 2));
  return steerSectorInPlane(probe, shift);
}

/** The Color box and M-mode rays refer to the canonical, already steered, PLAX beam. */
export function plaxSurveyOffsetDeg(probe: ProbeControl, rotationDeg = probe.rotationDeg): number {
  const steering = probe.grip?.steering;
  if (steering?.plaxSurveyRotationDeg === undefined) return 0;
  return (steering.plaxSurveyShiftDeg ?? 20) * Math.cos(degToRad(rotationDeg - steering.plaxSurveyRotationDeg));
}

/**
 * Release residual in-plane electronic steering (`grip.steering`) once a manual slide moves the probe
 * more than `STEERING_ANCHOR_MAX_CM` (1.5 cm) from the steering anchor or crosses into another acoustic
 * window (`windowFromSkin`). Preserves `orientationAtSkin(probe)` exactly and keeps the dials continuous
 * so the 2D image never jumps while `shaftOrientation` realigns with the beam and subsequent rotations
 * (e.g. A4C → A2C) do not inject phantom rock.
 */
export function clearResidualSteering(probe: ProbeControl, from?: ProbeControl): ProbeControl {
  const steering = probe.grip?.steering;
  if (!steering) return probe;
  const anchor = steering.anchor ?? (from ? { u: from.u, v: from.v } : undefined);
  if (!anchor) return probe;
  const movedFar = Math.hypot(probe.u - anchor.u, probe.v - anchor.v) > STEERING_ANCHOR_MAX_CM;
  const changedWindow = windowFromSkin(probe.u, probe.v) !== windowFromSkin(anchor.u, anchor.v);
  if (!movedFar && !changedWindow) {
    if (!steering.anchor && from && (probe.u !== from.u || probe.v !== from.v)) {
      return {
        ...probe,
        grip: {
          ...probe.grip!,
          steering: { ...steering, anchor },
        },
      };
    }
    return probe;
  }
  return {
    ...probe,
    grip: {
      rotationDeg: probe.rotationDeg,
      tiltDeg: probe.tiltDeg,
      rockDeg: probe.rockDeg,
      orientation: orientationAtSkin(probe),
    },
  };
}

/** A new angular gesture acts on the probe as currently held. Repeated ticks on one dial keep the same origin. */
export function manipulateProbe(from: ProbeControl, to: ProbeControl): ProbeControl {
  const base = clearResidualSteering(
    from.u === to.u && from.v === to.v ? from : { ...from, u: to.u, v: to.v },
    from,
  );
  const keys = ['rotationDeg', 'tiltDeg', 'rockDeg'] as const;
  if (keys.every(k => base[k] === to[k])) return base.grip === to.grip ? to : { ...to, grip: base.grip };
  const g = base.grip;
  const rebase = !g || keys.some(k => base[k] === to[k] && base[k] !== g[k]);
  return { ...to, grip: rebase ? gripAt(base) : g };
}

/** The tilt and rock dial limits (`clampProbe` in the store). */
export const TILT_LIMIT_DEG = 70;
export const ROCK_LIMIT_DEG = 60;
/** Dials this far (degrees) from the probe as held are re-read before a limit stops a gesture (`stepProbe`). */
const DIAL_DRIFT_DEG = 0.01;

/** The shaft's orientation relative to the skin: the held orientation without the sector's in-plane steering. */
export function shaftAtSkin(c: ProbeControl): Quat {
  const q = orientationAtSkin(c);
  const steer = sectorSteering(c.grip, c.rotationDeg);
  return steer ? qMul(q, qFromAxisAngle(Y, -steer)) : q;
}

/**
 * The probe as held, its tilt and rock dials read again from where the shaft points. The dials sum the hand's
 * gestures, and 3D turns do not commute: after a change of window they can read 70° on a shaft 13-26° off the skin
 * normal. Tilt and rock come from the skin-normal row of R = Rz(rotation)·Rx(tilt)·Ry(rock), which does not depend on
 * the rotation, so the rotation dial and the steering stay and the orientation is exactly the same. Of the readings of
 * that row (tilt or 180° − tilt, rock + 180°, rock ± 360°) the one nearest the dials is kept only when that dial
 * itself lies past 90°, so an over-the-pole dial does not wrap while an in-limit shaft with drifted dials stays on the
 * principal branch.
 */
export function reheldDials(c: ProbeControl): ProbeControl {
  const shaft = shaftAtSkin(c);
  const e0 = qRotate(shaft, X).z, e1 = qRotate(shaft, Y).z, e2 = qRotate(shaft, Z).z;
  const tilt = (Math.asin(Math.max(-1, Math.min(1, e1))) * 180) / Math.PI;
  const rock = (Math.atan2(-e0, e2) * 180) / Math.PI;
  const near = (k: number) => k - 360 * Math.round((k - c.rockDeg) / 360);
  let tiltDeg = tilt;
  let rockDeg = Math.abs(c.rockDeg) > 90 ? near(rock) : rock;
  if (Math.abs(c.tiltDeg) > 90) {
    for (const t of [180 - tilt, -180 - tilt]) {
      const k = near(rock + 180);
      if (Math.abs(t - c.tiltDeg) + Math.abs(k - c.rockDeg) < Math.abs(tiltDeg - c.tiltDeg) + Math.abs(rockDeg - c.rockDeg))
        [tiltDeg, rockDeg] = [t, k];
    }
  }
  const grip = gripAt(c);
  return { ...c, tiltDeg, rockDeg, grip: { ...grip, tiltDeg, rockDeg } };
}

const clampDialMove = (b: number, d: number, lim: number): number =>
  d > 0 ? Math.max(b, Math.min(lim, b + d)) : Math.min(b, Math.max(-lim, b + d));

/**
 * A hand gesture (degrees) on the probe as held: the store's nudge and the hints' candidate moves. When a pressed
 * dial would cross its limit and that dial has drifted from the probe, only that pressed dial is read again
 * (`reheldDials`) and the limit is checked on that reading, so a dial sum cannot stop a probe that is well inside it
 * and an unpressed dial never jumps. The orientation never jumps: a dial the gesture does not move is left as it is,
 * a crossed axis stopped at its real limit stays at its current reading even on multi-axis calls, and the moved one
 * only stops short of its limit, never turns back. A press the limit stops leaves the probe as it was.
 */
export function stepProbe(
  from: ProbeControl,
  delta: Partial<Pick<ProbeControl, 'rotationDeg' | 'tiltDeg' | 'rockDeg'>>,
): ProbeControl {
  const limits = [['tiltDeg', TILT_LIMIT_DEG], ['rockDeg', ROCK_LIMIT_DEG]] as const;
  let base = clearResidualSteering(from);
  let baseGrip: ProbeGrip | undefined;
  let held: ProbeControl | undefined;
  const next: Partial<Pick<ProbeControl, 'tiltDeg' | 'rockDeg'>> = {};
  for (const [k, lim] of limits) {
    const d = delta[k] ?? 0;
    if (!d) continue;
    if (Math.abs(from[k] + d) > lim) {
      held ??= reheldDials(base);
      if (Math.abs(held[k] - from[k]) > DIAL_DRIFT_DEG) {
        const movedFromHeld = clampDialMove(held[k], d, lim);
        if (movedFromHeld === held[k]) {
          next[k] = from[k];
        } else {
          if (!baseGrip) {
            baseGrip = gripAt(base);
            base = { ...base, grip: baseGrip };
          }
          base[k] = held[k];
          baseGrip[k] = held[k];
          next[k] = movedFromHeld;
        }
        continue;
      }
    }
    next[k] = clampDialMove(from[k], d, lim);
  }
  const rotation = base.rotationDeg + (delta.rotationDeg ?? 0);
  const to: ProbeControl = { ...base, rotationDeg: ((((rotation + 180) % 360) + 360) % 360) - 180, ...next };
  if (!delta.rotationDeg && limits.every(([k]) => to[k] === base[k])) return base === from ? from : base;
  return manipulateProbe(base, to);
}

/** A control moved by a tilt and a rotation (degrees), within the app's limits (`clampProbe` in the store). */
export function nudgedControl(
  base: ProbeControl,
  tiltDeg: number,
  rotationDeg: number,
): ProbeControl {
  const rotation = ((((base.rotationDeg + rotationDeg + 180) % 360) + 360) % 360) - 180;
  const tilt = Math.max(-70, Math.min(70, base.tiltDeg + tiltDeg));
  return manipulateProbe(base, { ...base, rotationDeg: rotation, tiltDeg: tilt });
}

export interface ProbePose {
  position: Vec3; // torso frame, on (or slightly into) the skin
  shaftOrientation: Quat;
  orientation: Quat; // local basis: right = marker/lateral (screen right), up = elevation normal, forward = beam
}

export interface BeamFrame {
  origin: Vec3;
  forward: Vec3; // beam axis into the body
  lateral: Vec3; // in-plane, toward the index marker side (= screen right)
  normal: Vec3; // plane normal (elevation)
  contact: number; // 0..1 contact quality
}

export const RIGHT_SHOULDER_DIR: Vec3 = normalize(v3(-1, 1, 0));

/** How far under the skin the probe pressure puts the beam origin (cm), along the skin normal. */
export function probeCompressionCm(pressure: number): number {
  return 0.3 + 0.5 * Math.max(0, Math.min(1, pressure));
}

export function poseFromControl(t: ThoraxModel, c: ProbeControl): ProbePose {
  const n = skinNormal(t, c.u, c.v); // outward
  const into = scale(n, -1);
  // reference marker direction projected onto tangent plane
  let m0 = sub(RIGHT_SHOULDER_DIR, scale(n, dot(RIGHT_SHOULDER_DIR, n)));
  m0 = normalize(m0);
  const up0 = cross(into, m0); // elevation normal (right-handed with right=m0, forward=into)
  const qBase = qFromBasis(m0, up0, into);
  const orientation = qMul(qBase, orientationAtSkin(c));
  const skinPoint = v3(c.u, c.v, skinZ(t, c.u, c.v));
  const position = add(skinPoint, scale(into, probeCompressionCm(c.pressure)));
  const steer = sectorSteering(c.grip, c.rotationDeg);
  const shaftOrientation = steer ? qMul(orientation, qFromAxisAngle(Y, -steer)) : orientation;
  return { position, orientation, shaftOrientation };
}

export function beamFrameFromPose(pose: ProbePose, contact = 1): BeamFrame {
  const forward = qRotate(pose.orientation, v3(0, 0, 1));
  const lateral = qRotate(pose.orientation, v3(1, 0, 0));
  const normal = qRotate(pose.orientation, v3(0, 1, 0));
  return { origin: pose.position, forward, lateral, normal, contact };
}

/** Contact quality from pressure: too little pressure = partial coupling; excess adds nothing. */
export function contactQuality(pressure: number): number {
  const p = Math.max(0, Math.min(1, pressure));
  return p < 0.35 ? p / 0.35 : 1;
}

/**
 * Solve a ProbeControl that aims the beam from skin point (u,v) at a target point with a given
 * in-plane direction (the direction that should appear as screen-right). Used to compute canonical
 * view poses from anatomy (spec 5, 50) — never to teleport the user.
 */
export function controlAimingAt(
  t: ThoraxModel,
  u: number,
  v: number,
  target: Vec3,
  screenRightDir: Vec3,
  pressure = 0.6,
): ProbeControl {
  // Iteratively fit rotation/tilt/rock: cheap coordinate descent on angle error (deterministic). The beam leaves the
  // origin the pressure pushes under the skin, not the skin point: aimed from the skin, every canonical centre line
  // missed its target by 0.16-0.40 cm (0.16-0.39 cm out of the plane), and the great-vessel short axis cut the aortic
  // cusps 1.6 mm above its coaptation target (decision 139).
  const n = skinNormal(t, u, v);
  const origin = add(v3(u, v, skinZ(t, u, v)), scale(n, -probeCompressionCm(pressure)));
  const desiredForward = normalize(sub(target, origin));
  const desiredLateral = normalize(
    sub(screenRightDir, scale(desiredForward, dot(screenRightDir, desiredForward))),
  );
  let best: ProbeControl = { u, v, rotationDeg: 0, tiltDeg: 0, rockDeg: 0, pressure };
  let bestErr = Infinity;
  const evalErr = (c: ProbeControl): number => {
    const bf = beamFrameFromPose(poseFromControl(t, c));
    const e1 = 1 - dot(bf.forward, desiredForward);
    const e2 = 1 - dot(bf.lateral, desiredLateral);
    return e1 + e2;
  };
  for (let rot = -180; rot < 180; rot += 10) {
    const c = { ...best, rotationDeg: rot };
    const e = evalErr(c);
    if (e < bestErr) {
      bestErr = e;
      best = c;
    }
  }
  const steps = [8, 4, 2, 1, 0.5, 0.25];
  for (const step of steps) {
    for (let iter = 0; iter < 6; iter++) {
      for (const key of ['rotationDeg', 'tiltDeg', 'rockDeg'] as const) {
        for (const dir of [-1, 1]) {
          const c = { ...best, [key]: best[key] + dir * step };
          const e = evalErr(c);
          if (e < bestErr) {
            bestErr = e;
            best = c;
          }
        }
      }
    }
  }
  return best;
}
