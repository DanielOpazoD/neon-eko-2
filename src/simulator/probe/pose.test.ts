import assert from 'node:assert/strict';
import test, { describe } from 'node:test';
import { loadCaseById } from '@/cases';
import { qAngleBetween } from '@/core/quat';
import { cross, dot, length, normalize, radToDeg, sub, v3 } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { createThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { getViewTarget } from '@/simulator/windows/viewDefinitions';
import { canonicalControl } from '@/simulator/windows/viewTargets';
import {
  beamFrameFromPose,
  contactQuality,
  controlAimingAt,
  nudgedControl,
  orientationAtSkin,
  poseFromControl,
  probeCompressionCm,
  reheldDials,
  stepProbe,
  type ProbeControl,
} from './pose';

const normalCase = loadCaseById('normal-excellent');
const thorax = createThoraxModel(normalCase.bodyHabitus, normalCase.acousticWindow, {
  position: 'left-lateral',
  respiration: 'expiration',
  headElevationDeg: 15,
});

test('beamFrameFromPose produces an orthonormal right-handed basis', () => {
  const samples: ProbeControl[] = [
    { u: 2.5, v: 0.5, rotationDeg: 0, tiltDeg: 0, rockDeg: 0, pressure: 0.6 },
    { u: 4.0, v: -1.5, rotationDeg: 45, tiltDeg: -22, rockDeg: 18, pressure: 0.8 },
    { u: 9.2, v: -6.0, rotationDeg: -135, tiltDeg: 35, rockDeg: -25, pressure: 0.4 },
  ];

  for (const ctrl of samples) {
    const pose = poseFromControl(thorax, ctrl);
    const bf = beamFrameFromPose(pose, contactQuality(ctrl.pressure));

    assert.ok(Math.abs(length(bf.forward) - 1) < 1e-6);
    assert.ok(Math.abs(length(bf.lateral) - 1) < 1e-6);
    assert.ok(Math.abs(length(bf.normal) - 1) < 1e-6);

    assert.ok(Math.abs(dot(bf.forward, bf.lateral)) < 1e-6);
    assert.ok(Math.abs(dot(bf.forward, bf.normal)) < 1e-6);
    assert.ok(Math.abs(dot(bf.lateral, bf.normal)) < 1e-6);

    // local basis: x = lateral, y = normal, z = forward => lateral × normal = forward
    const handedness = dot(cross(bf.lateral, bf.normal), bf.forward);
    assert.ok(Math.abs(handedness - 1) < 1e-6, `expected right-handed basis, got ${handedness}`);
  }
});

test('probeCompressionCm and contactQuality clamp pressure cleanly', () => {
  assert.equal(probeCompressionCm(-1), 0.3);
  assert.equal(probeCompressionCm(0), 0.3);
  assert.equal(probeCompressionCm(0.5), 0.55);
  assert.equal(probeCompressionCm(1), 0.8);
  assert.equal(probeCompressionCm(5), 0.8);

  assert.equal(contactQuality(-0.5), 0);
  assert.equal(contactQuality(0), 0);
  assert.ok(Math.abs(contactQuality(0.175) - 0.5) < 1e-9);
  assert.equal(contactQuality(0.35), 1);
  assert.equal(contactQuality(0.9), 1);
  assert.equal(contactQuality(2), 1);
});

test('nudgedControl wraps rotation into [-180, 180) and clamps tilt to [-70, 70]', () => {
  const base: ProbeControl = {
    u: 3,
    v: 0,
    rotationDeg: 170,
    tiltDeg: 60,
    rockDeg: 5,
    pressure: 0.6,
  };
  const wrappedPos = nudgedControl(base, 25, 25);
  assert.equal(wrappedPos.rotationDeg, -165);
  assert.equal(wrappedPos.tiltDeg, 70);
  assert.equal(wrappedPos.rockDeg, 5);

  const wrappedNeg = nudgedControl({ ...base, rotationDeg: -175, tiltDeg: -65 }, -20, -20);
  assert.equal(wrappedNeg.rotationDeg, 165);
  assert.equal(wrappedNeg.tiltDeg, -70);
});

test('controlAimingAt aligns beam forward and in-plane lateral within 1 degree', () => {
  const target = normalCase.anatomy.heartPosition.baseCm;
  const screenRight = normalize(v3(-0.6, 0.75, 0.2));
  const ctrl = controlAimingAt(thorax, 3.2, 0.5, target, screenRight, 0.65);
  const bf = beamFrameFromPose(poseFromControl(thorax, ctrl));

  const desiredForward = normalize(sub(target, bf.origin));
  const fwdErrDeg =
    (Math.acos(Math.max(-1, Math.min(1, dot(bf.forward, desiredForward)))) * 180) / Math.PI;

  const projRight = normalize(
    sub(screenRight, {
      x: desiredForward.x * dot(screenRight, desiredForward),
      y: desiredForward.y * dot(screenRight, desiredForward),
      z: desiredForward.z * dot(screenRight, desiredForward),
    }),
  );
  const latErrDeg =
    (Math.acos(Math.max(-1, Math.min(1, dot(bf.lateral, projRight)))) * 180) / Math.PI;

  assert.ok(fwdErrDeg < 1.0, `forward aiming error too large: ${fwdErrDeg.toFixed(3)} deg`);
  assert.ok(latErrDeg < 1.0, `lateral aiming error too large: ${latErrDeg.toFixed(3)} deg`);
});

test('twisting a tilted probe turns around its current shaft while a subsequent fan pivots about the new marker', () => {
  const start = { u: 8.8, v: -4.5, rotationDeg: 130, tiltDeg: 26, rockDeg: -18, pressure: 0.6 };
  const frame = (c: ProbeControl) => beamFrameFromPose(poseFromControl(thorax, c));
  const before = frame(start);
  const turn = nudgedControl(start, 0, -64);
  const turned = frame(turn);
  assert.ok(length(sub(before.forward, turned.forward)) < 1e-10);
  assert.ok(Math.abs(dot(before.lateral, turned.lateral) - Math.cos(64 * Math.PI / 180)) < 1e-10);
  const fan = nudgedControl(turn, 7, 0);
  const fanned = frame(fan);
  assert.ok(length(sub(turned.lateral, fanned.lateral)) < 1e-10);
  assert.ok(Math.abs(dot(turned.forward, fanned.forward) - Math.cos(7 * Math.PI / 180)) < 1e-10);
  const untwist = frame(nudgedControl(fan, 0, 90));
  assert.ok(length(sub(fanned.forward, untwist.forward)) < 1e-10);
  assert.deepEqual(before.origin, untwist.origin);
});

describe('The tilt and rock limits hold the probe as held, not a drifted dial sum', () => {
  const { heart, thorax: restThorax } = buildCaseModels(normalCase, REST_PATIENT);
  // PLAX and PSAX-PM steer the sector; the PSAX-PM and A2C presets are gestures from the PLAX and A4C grips
  const presets = ['plax', 'psax-pm', 'a4c', 'a2c'].map((id) => canonicalControl(getViewTarget(id), heart, restThorax));
  const turn = (a: ProbeControl, b: ProbeControl) => radToDeg(qAngleBetween(orientationAtSkin(a), orientationAtSkin(b)));
  let seed = 7;
  const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;

  test('reading the dials again keeps the orientation, the rotation dial and the steering', () => {
    const plain: ProbeControl = { u: 3, v: 0, rotationDeg: 40, tiltDeg: 25, rockDeg: -15, pressure: 0.6 };
    const held = reheldDials(plain);
    assert.ok(Math.abs(held.tiltDeg - 25) < 1e-9 && Math.abs(held.rockDeg + 15) < 1e-9);
    for (const preset of presets) {
      let c = preset;
      for (let g = 0; g < 60; g++) {
        const re = reheldDials(c);
        assert.ok(turn(c, re) < 1e-4, `${turn(c, re)}°`);
        assert.equal(re.rotationDeg, c.rotationDeg);
        assert.deepEqual(re.grip?.steering, c.grip?.steering);
        const key = (['rotationDeg', 'tiltDeg', 'rockDeg'] as const)[Math.floor(rnd() * 3)]!;
        c = stepProbe(c, { [key]: (rnd() < 0.5 ? -1 : 1) * 3 * (1 + Math.floor(rnd() * 5)) });
      }
    }
  });

  test('every 3° press turns the probe at most ~3°, and a press is never stopped by a dial short of the real limit', () => {
    for (const preset of presets) {
      for (let run = 0; run < 40; run++) {
        let c = preset;
        for (let g = 0; g < 40; g++) {
          const key = (['rotationDeg', 'tiltDeg', 'rockDeg'] as const)[Math.floor(rnd() * 3)]!;
          const sign = rnd() < 0.5 ? -1 : 1;
          for (let n = 1 + Math.floor(rnd() * 10); n > 0; n--) {
            const next = stepProbe(c, { [key]: 3 * sign });
            assert.ok(turn(c, next) < 3.15, `${key} ${turn(c, next).toFixed(2)}°`);
            // a press toward a limit the probe is a degree or more inside always turns it
            const limit = key === 'tiltDeg' ? 70 : key === 'rockDeg' ? 60 : 0;
            if (limit && Math.abs(c[key] + 3 * sign) > limit && sign * reheldDials(c)[key] < limit - 1)
              assert.ok(turn(c, next) > 0.99, `${key} ${c[key]} → ${next[key]}`);
            c = next;
          }
        }
      }
    }
  });

  const plainAt = (tiltDeg: number, rockDeg: number): ProbeControl => ({ u: 3, v: 0, rotationDeg: 0, tiltDeg, rockDeg, pressure: 0.6 });
  const rockQ = (deg: number) => ({ x: 0, y: Math.sin((deg * Math.PI) / 360), z: 0, w: Math.cos((deg * Math.PI) / 360) });
  test('a dial that drifted to its limit still turns the probe, and the limits stand where they did', () => {
    // a grip whose tilt dial reads 69 on a probe held square to the skin
    const drifted: ProbeControl = { u: 3, v: 0, rotationDeg: 0, tiltDeg: 69, rockDeg: 0, pressure: 0.6,
      grip: { rotationDeg: 0, tiltDeg: 69, rockDeg: 0, orientation: { x: 0, y: 0, z: 0, w: 1 } } };
    let c = drifted;
    for (let i = 0; i < 10; i++) c = stepProbe(c, { tiltDeg: 3 });
    assert.ok(Math.abs(turn(drifted, c) - 30) < 1e-6, `${turn(drifted, c)}°`);
    assert.ok(Math.abs(c.tiltDeg - 30) < 1e-6);
    // a press the limit stops leaves the probe as it was, dials and grip included
    const past: ProbeControl = { ...drifted, grip: { ...drifted.grip!, orientation: { x: Math.sin((75 * Math.PI) / 360), y: 0, z: 0, w: Math.cos((75 * Math.PI) / 360) } } };
    assert.equal(stepProbe(past, { tiltDeg: 3 }), past);
    // read again, a dial keeps the reading nearest its value: a rock dial at 170 on a probe rocked 200° reads 200, not -160
    const over: ProbeControl = { ...plainAt(0, 170), grip: { rotationDeg: 0, tiltDeg: 0, rockDeg: 160, orientation: rockQ(190) } };
    assert.ok(Math.abs(reheldDials(over).rockDeg - 200) < 1e-6, `${reheldDials(over).rockDeg}`);
    // the dials of a probe that has not drifted stop at the limits as before
    const plain: ProbeControl = { u: 3, v: 0, rotationDeg: 170, tiltDeg: 60, rockDeg: 55, pressure: 0.6 };
    assert.equal(stepProbe(plain, { tiltDeg: 25 }).tiltDeg, 70);
    assert.equal(stepProbe(plain, { rockDeg: 9 }).rockDeg, 60);
    assert.equal(stepProbe(plain, { rotationDeg: 25 }).rotationDeg, -165);
  });
});
