import assert from 'node:assert/strict';
import test, { describe } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { loadCaseById } from '@/cases';
import { qAngleBetween } from '@/core/quat';
import { cross, dot, length, normalize, radToDeg, sub, v3 } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { createThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { poseHints } from '@/simulator/view-recognition/viewQuality';
import { getViewTarget } from '@/simulator/windows/viewDefinitions';
import { canonicalBeam, canonicalControl } from '@/simulator/windows/viewTargets';
import { Slider } from '@/ui/controls';
import {
  beamFrameFromPose,
  clearResidualSteering,
  contactQuality,
  controlAimingAt,
  manipulateProbe,
  nudgedControl,
  orientationAtSkin,
  poseFromControl,
  probeCompressionCm,
  reheldDials,
  steerSectorInPlane,
  stepProbe,
  type ProbeControl,
} from './pose';
import { useSimStore } from '@/app/store';
import { lerpControl } from './interpolate';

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

  test('pressing one dial never jumps an unpressed dial, and a small 0.28° drift still turns across the limit', () => {
    for (const preset of presets) {
      for (let run = 0; run < 40; run++) {
        let c = preset;
        for (let g = 0; g < 40; g++) {
          const key = (['rotationDeg', 'tiltDeg', 'rockDeg'] as const)[Math.floor(rnd() * 3)]!;
          const sign = rnd() < 0.5 ? -1 : 1;
          for (let n = 1 + Math.floor(rnd() * 10); n > 0; n--) {
            const next = stepProbe(c, { [key]: 3 * sign });
            assert.ok(turn(c, next) <= 3.1, `${key} ${turn(c, next).toFixed(3)}°`);
            if (key === 'tiltDeg') assert.equal(next.rockDeg, c.rockDeg, `rock jumped on tilt: ${c.rockDeg} -> ${next.rockDeg}`);
            if (key === 'rockDeg') assert.equal(next.tiltDeg, c.tiltDeg, `tilt jumped on rock: ${c.tiltDeg} -> ${next.tiltDeg}`);
            if (key === 'rotationDeg') {
              assert.equal(next.tiltDeg, c.tiltDeg);
              assert.equal(next.rockDeg, c.rockDeg);
            }
            const limit = key === 'tiltDeg' ? 70 : key === 'rockDeg' ? 60 : 0;
            if (limit && Math.abs(c[key] + 3 * sign) > limit && sign * reheldDials(c)[key] < limit - 1)
              assert.ok(turn(c, next) > 0.99, `${key} ${c[key]} -> ${next[key]}`);
            c = next;
          }
        }
      }
    }
    // a 0.28° drift right below the 60° rock limit (rockDeg 59.25, reheld 58.97) still turns > 0.99°
    const smallDrift: ProbeControl = {
      ...plainAt(0, 59.25),
      grip: { rotationDeg: 0, tiltDeg: 0, rockDeg: 59.25, orientation: rockQ(58.97) },
    };
    const turned = stepProbe(smallDrift, { rockDeg: 3 });
    assert.ok(turn(smallDrift, turned) > 0.99, `small drift turned only ${turn(smallDrift, turned).toFixed(3)}°`);
    assert.equal(turned.tiltDeg, smallDrift.tiltDeg);
  });

  test('multi-axis calls freeze a stopped axis without jumping it, and early-return compares against base', () => {
    const tiltQ = (deg: number) => ({ x: Math.sin((deg * Math.PI) / 360), y: 0, z: 0, w: Math.cos((deg * Math.PI) / 360) });
    // tilt dial reads 69 while the shaft is physically at 75° (stopped past limit): moving rock or rotation never jumps tilt
    const stoppedTilt: ProbeControl = {
      ...plainAt(69, 10),
      grip: { rotationDeg: 0, tiltDeg: 69, rockDeg: 10, orientation: tiltQ(75) },
    };
    const diag = stepProbe(stoppedTilt, { tiltDeg: 3, rockDeg: 3 });
    assert.equal(diag.tiltDeg, 69, `stopped tilt jumped to ${diag.tiltDeg}`);
    assert.equal(diag.rockDeg, 13);
    assert.ok(Math.abs(turn(stoppedTilt, diag) - 3) < 1e-6, `${turn(stoppedTilt, diag)}°`);

    const withRot = stepProbe(stoppedTilt, { tiltDeg: 3, rotationDeg: 10 });
    assert.equal(withRot.tiltDeg, 69, `stopped tilt jumped on rotation to ${withRot.tiltDeg}`);
    assert.equal(withRot.rotationDeg, 10);
    assert.ok(Math.abs(turn(stoppedTilt, withRot) - 10) < 1e-6, `${turn(stoppedTilt, withRot)}°`);

    // rock=59, held=56, delta=+3 -> to.rockDeg=59 === from.rockDeg, yet the probe legitimately turns +3° from base=56
    const returnToSameDial: ProbeControl = {
      ...plainAt(0, 59),
      grip: { rotationDeg: 0, tiltDeg: 0, rockDeg: 59, orientation: rockQ(56) },
    };
    const stepped = stepProbe(returnToSameDial, { rockDeg: 3 });
    assert.equal(stepped.rockDeg, 59);
    assert.ok(Math.abs(turn(returnToSameDial, stepped) - 3) < 1e-6, `expected 3° turn, got ${turn(returnToSameDial, stepped)}°`);

    // past-limit return toward zero moves smoothly by the requested step without jumping the unpressed dial
    const pastLimit: ProbeControl = {
      ...plainAt(75, 12),
      grip: { rotationDeg: 0, tiltDeg: 75, rockDeg: 12, orientation: tiltQ(75) },
    };
    const back = stepProbe(pastLimit, { tiltDeg: -3 });
    assert.equal(back.tiltDeg, 72);
    assert.equal(back.rockDeg, 12);
    assert.ok(Math.abs(turn(pastLimit, back) - 3) < 1e-6, `${turn(pastLimit, back)}°`);
  });

  test('guided plax -> subcostal-4c walk never jumps an unpressed dial and keeps each 3° step <= 3.1°', () => {
    const view = getViewTarget('subcostal-4c');
    const canon = canonicalBeam(view, heart, restThorax);
    const target = canonicalControl(view, heart, restThorax);
    let c: ProbeControl = { ...canonicalControl(getViewTarget('plax'), heart, restThorax), u: target.u, v: target.v };
    const angles = (p: ProbeControl) => {
      const bf = beamFrameFromPose(poseFromControl(restThorax, p));
      const k = dot(canon.lateral, bf.normal);
      const rp = normalize(sub(canon.lateral, v3(bf.normal.x * k, bf.normal.y * k, bf.normal.z * k)));
      return {
        plane: radToDeg(Math.acos(Math.min(1, Math.abs(dot(canon.normal, bf.normal))))),
        inPlane: radToDeg(Math.acos(Math.min(1, Math.max(-1, dot(rp, bf.lateral))))),
      };
    };
    let m = angles(c);
    for (let i = 0; i < 60; i++) {
      const [h] = poseHints(view, heart, restThorax, c, m.plane, m.inPlane, 0, canon);
      if (!h) break;
      let key: 'rotationDeg' | 'tiltDeg' | 'rockDeg' | null = null;
      let deg = 0;
      let rx: RegExpExecArray | null;
      if ((rx = /^Rota (\d+)° en sentido (horario|antihorario)/.exec(h))) {
        key = 'rotationDeg';
        deg = (rx[2] === 'horario' ? 1 : -1) * +rx[1]!;
      } else if ((rx = /^Abanica el haz (\d+)° .*\(Alt\+(↑|↓)\)/.exec(h))) {
        key = 'tiltDeg';
        deg = (rx[2] === '↑' ? 1 : -1) * +rx[1]!;
      } else if ((rx = /^Rockea (\d+)° (hacia el lado|en contra)/.exec(h))) {
        key = 'rockDeg';
        deg = (rx[2] === 'hacia el lado' ? 1 : -1) * +rx[1]!;
      } else if (/^Marcador al revés/.test(h)) {
        key = 'rotationDeg';
        deg = 180;
      } else {
        break;
      }
      // execute the suggested move in 3° increments (just like repeated key presses)
      const sign = Math.sign(deg);
      let rem = Math.abs(deg);
      while (rem > 0) {
        const chunk = Math.min(3, rem);
        const next = stepProbe(c, { [key]: sign * chunk });
        assert.ok(turn(c, next) <= 3.1, `plax->sc4c step ${key} ${sign * chunk}° turned ${turn(c, next).toFixed(3)}°`);
        if (key === 'tiltDeg') assert.equal(next.rockDeg, c.rockDeg);
        if (key === 'rockDeg') assert.equal(next.tiltDeg, c.tiltDeg);
        if (key === 'rotationDeg') {
          assert.equal(next.tiltDeg, c.tiltDeg);
          assert.equal(next.rockDeg, c.rockDeg);
        }
        c = next;
        rem -= chunk;
      }
      m = angles(c);
    }
    assert.ok(m.plane < 5 && m.inPlane < 10, `plax->sc4c ended at plane=${m.plane.toFixed(1)}° inPlane=${m.inPlane.toFixed(1)}°`);
  });

  test('reheldDials stays on the principal branch when dials drifted inside ±90° so stepProbe never freezes an in-limit shaft', () => {
    // Shaft physically at (tilt=-4.5, rock=-56.8) with drifted dials (66.2, 60.0):
    // over-the-pole (184.5, 123.2) had smaller L1 distance (181.5 vs 187.5) and falsely froze stepProbe
    const drifted: ProbeControl = {
      ...plainAt(66.2, 60.0),
      grip: {
        rotationDeg: 0,
        tiltDeg: 66.2,
        rockDeg: 60.0,
        orientation: orientationAtSkin(plainAt(-4.5, -56.8)),
      },
    };
    const re = reheldDials(drifted);
    assert.ok(Math.abs(re.tiltDeg - -4.5) < 1e-6, `tilt ${re.tiltDeg}`);
    assert.ok(Math.abs(re.rockDeg - -56.8) < 1e-6, `rock ${re.rockDeg}`);
    assert.ok(turn(drifted, re) < 1e-4, `orientation drift ${turn(drifted, re)}°`);

    // Pressing +rock past the 60° dial limit re-reads rock on the principal branch and turns smoothly by +3°
    const rocked = stepProbe(drifted, { rockDeg: 3 });
    assert.notEqual(rocked, drifted);
    assert.ok(Math.abs(rocked.rockDeg - -53.8) < 1e-6, `rocked ${rocked.rockDeg}`);
    assert.equal(rocked.tiltDeg, drifted.tiltDeg);
    assert.ok(Math.abs(turn(drifted, rocked) - 3) < 1e-6, `rock turn ${turn(drifted, rocked)}°`);

    // Pressing +tilt past the 70° dial limit re-reads tilt on the principal branch and turns smoothly by +5°
    const tilted = stepProbe(drifted, { tiltDeg: 5 });
    assert.notEqual(tilted, drifted);
    assert.ok(Math.abs(tilted.tiltDeg - 0.5) < 1e-6, `tilted ${tilted.tiltDeg}`);
    assert.equal(tilted.rockDeg, drifted.rockDeg);
    assert.ok(Math.abs(turn(drifted, tilted) - 5) < 1e-6, `tilt turn ${turn(drifted, tilted)}°`);
  });

  test('Slider clamps --fill percentage to [0, 100]% when a re-read dial stands past its range', () => {
    const fillOf = (value: number, min: number, max: number) => {
      const html = renderToStaticMarkup(createElement(Slider, { label: 'Dial', value, min, max, onChange: () => {} }));
      const m = /--fill:([^;"]+)/.exec(html);
      assert.ok(m, html);
      return m[1]!;
    };
    assert.equal(fillOf(-63.1, -60, 60), '0%');
    assert.equal(fillOf(75, -70, 70), '100%');
    assert.equal(fillOf(0, -60, 60), '50%');
    assert.equal(fillOf(10, 10, 10), '0%');
  });
});

describe('Residual grip.steering cleanup on manual slide', () => {
  const { heart, thorax: restThorax } = buildCaseModels(normalCase, REST_PATIENT);

  test('sliding manually > 1.5 cm or across windows clears PLAX/A4C steering without jumping orientation or dials, eliminating phantom rock on A4C -> A2C', () => {
    const plax = canonicalControl(getViewTarget('plax'), heart, restThorax);
    const a4c = canonicalControl(getViewTarget('a4c'), heart, restThorax);
    assert.ok(plax.grip?.steering, 'PLAX preset carries electronic steering');
    assert.deepEqual(plax.grip.steering.anchor, { u: plax.u, v: plax.v });

    // Local slide (<= 1.5 cm inside parasternal) and local rotation (PLAX -> PSAX-PM) keep steering intact.
    const smallSlide = manipulateProbe(plax, { ...plax, u: plax.u + 0.5, v: plax.v });
    assert.deepEqual(smallSlide.grip?.steering, plax.grip.steering);
    const psaxPm = nudgedControl(plax, 0, 90);
    assert.deepEqual(psaxPm.grip?.steering, plax.grip.steering);

    // Manual store slide from PLAX to the apical window clears residual steering cleanly.
    const saved = useSimStore.getState();
    try {
      useSimStore.setState({ probe: plax, frozen: false });
      useSimStore.getState().setProbe({ u: a4c.u, v: a4c.v });
      const atApex = useSimStore.getState().probe;
      assert.equal(atApex.grip?.steering, undefined, 'steering cleared on cross-window slide');
      assert.deepEqual(orientationAtSkin(atApex), orientationAtSkin(plax), '2D beam orientation is preserved bit-for-bit');
      assert.ok(
        radToDeg(qAngleBetween(orientationAtSkin(plax), orientationAtSkin(atApex))) < 1e-4,
        '2D beam orientation does not jump when clearing steering',
      );
      assert.equal(atApex.rotationDeg, plax.rotationDeg);
      assert.equal(atApex.tiltDeg, plax.tiltDeg);
      assert.equal(atApex.rockDeg, plax.rockDeg);

      // Shaft orientation is realigned with the acoustic beam once steering is cleared.
      const poseAtApex = poseFromControl(restThorax, atApex);
      assert.deepEqual(poseAtApex.shaftOrientation, poseAtApex.orientation, 'shaftOrientation realigns with beam orientation');

      // Rotating -60° (manual A4C -> A2C) turns purely about the beam axis with zero phantom rock.
      const before = beamFrameFromPose(poseAtApex);
      useSimStore.getState().nudgeProbe({ rotationDeg: -60 });
      const rotated = useSimStore.getState().probe;
      const after = beamFrameFromPose(poseFromControl(restThorax, rotated));
      const rockErrDeg = radToDeg(Math.acos(Math.min(1, Math.max(-1, dot(before.forward, after.forward)))));
      assert.ok(rockErrDeg < 1e-6, `expected zero phantom rock on -60° rotation, got ${rockErrDeg}°`);

      // A4C overview steering (-6°) stays on local turns, clears on >1.5 cm slide via nudgeProbe.
      const a4cOverview = steerSectorInPlane(a4c, -6);
      assert.ok(a4cOverview.grip?.steering);
      useSimStore.setState({ probe: a4cOverview, frozen: false });
      useSimStore.getState().nudgeProbe({ tiltDeg: 4 });
      assert.ok(useSimStore.getState().probe.grip?.steering, 'local tilt keeps A4C overview steering');
      const beforeSlide = useSimStore.getState().probe;
      useSimStore.getState().nudgeProbe({ u: 2.0 });
      const slidFar = useSimStore.getState().probe;
      assert.equal(slidFar.grip?.steering, undefined, 'slide > 1.5 cm releases A4C steering');
      assert.deepEqual(orientationAtSkin(slidFar), orientationAtSkin(beforeSlide), 'A4C slide preserves beam orientation without jump');

      // Legacy steering without an anchor releases once cumulative small slides exceed 1.5 cm.
      const legacy: ProbeControl = {
        ...plax,
        grip: { ...plax.grip!, steering: { at0: plax.grip.steering.at0, at90: plax.grip.steering.at90 } },
      };
      useSimStore.setState({ probe: legacy, frozen: false });
      useSimStore.getState().nudgeProbe({ u: 0.6 });
      assert.ok(useSimStore.getState().probe.grip?.steering?.anchor, 'first small slide stamps anchor');
      useSimStore.getState().nudgeProbe({ u: 0.6 });
      assert.ok(useSimStore.getState().probe.grip?.steering, '1.2 cm still inside threshold');
      useSimStore.getState().nudgeProbe({ u: 0.6 });
      assert.equal(useSimStore.getState().probe.grip?.steering, undefined, '1.8 cm clears legacy steering');
    } finally {
      useSimStore.setState({ probe: saved.probe, frozen: saved.frozen });
    }

    // Direct helper check: clearResidualSteering is a no-op when unsteered or within 1.5 cm in the same window.
    assert.equal(clearResidualSteering(plax), plax);

    // lerpControl preserves/stamps steering anchor even when interpolating legacy grips without an anchor.
    const legacyFrom: ProbeControl = {
      ...plax,
      grip: { ...plax.grip!, steering: { at0: plax.grip.steering.at0, at90: plax.grip.steering.at90 } },
    };
    const midFromLegacy = lerpControl(legacyFrom, a4c, 0.5);
    assert.deepEqual(midFromLegacy.grip?.steering?.anchor, { u: plax.u, v: plax.v });
    const legacyTo: ProbeControl = {
      ...a4c,
      grip: {
        rotationDeg: a4c.rotationDeg,
        tiltDeg: a4c.tiltDeg,
        rockDeg: a4c.rockDeg,
        orientation: orientationAtSkin(a4c),
        steering: { at0: -6, at90: 0 },
      },
    };
    const midToLegacy = lerpControl(plax, legacyTo, 0.5);
    assert.deepEqual(midToLegacy.grip?.steering?.anchor, { u: a4c.u, v: a4c.v });
  });
});
