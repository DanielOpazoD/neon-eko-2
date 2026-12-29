import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { heartAnchors, computeHeartPose, createHeartModel } from '@/simulator/anatomy/heartModel';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { CardiacClock } from './clock';
import { caseOutflow } from './outflow';
import { BREATH_PERIOD_S, INSPIRATION_FRACTION } from './respiration';
import { tricuspidRegurgitation } from './rightHeartFlow';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Tissue } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import { buildChainedBeatTables, computePhaseMarks } from '@/simulator/core/beatChaining';
import { inPhaseWindow } from '@/simulator/measurements/phaseWindow';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { autoTraceSpectralEnvelope } from '@/simulator/core/strip/autoTrace';
import { SpectralRayCache } from '@/simulator/core/strip/spectralRayCache';
import type { StripCtx } from '@/simulator/core/stripEngine';
import { createSpectralFrameTiming } from '@/simulator/doppler/dopplerPerf';
import { clampCursorTheta } from '@/simulator/renderer/beamGeometry';
import { buildFlowParams, sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
import {
  lvIsoTransientCmps,
  rvIsoTransientCmps,
} from '@/simulator/doppler/flow-primitives/regurgitantJets';
import {
  displaySpectrum,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { valveClickSignal } from '@/simulator/doppler/spectral/valveClicks';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { buildBeatTables, cycleStateAt, valveEventTimes } from './cycleModel';
import { ecgSample } from './ecg';
import { eWaveShape } from './timing';

// Locate the sample on the acquired sector. A fixed screen angle refers to a different jet after recentering a preset.
function locateDopplerCursor(caseId: string, viewId: 'a4c' | 'a5c', target: 'av-cw' | 'lvot-pw') {
  const c = loadCaseById(caseId);
  const core = new SimulatorCore(c, baseInput({ modality: '2d', quality: 'low' }));
  try {
    const { heart, thorax } = core.models;
    const probe = canonicalControl(getViewTarget(viewId), heart, thorax);
    core.setInput(baseInput({ probe, modality: '2d', quality: 'low' }));
    for (let i = 0; i < 16; i++) core.step(0.05, false);
    const result = target === 'lvot-pw'
      ? core.request({ kind: 'autoLvotGate' })
      : core.request({ kind: 'autoDopplerTarget', target });
    assert.ok(result && (result.kind === 'autoLvotGate' || result.kind === 'autoDopplerTarget') && result.result.ok);
    return { thetaDeg: result.result.thetaRad * 180 / Math.PI, depthCm: result.result.rCm };
  } finally {
    core.dispose();
  }
}

describe('Cardiac cycle model & Doppler hemodynamic physiology', () => {
  it('orders phase landmarks and valve events physiologically, and suppresses A-wave in atrial fibrillation', () => {
    const inp = baseInput();
    inp.rendererBackend = 'procedural';
    inp.quality = 'low';

    const normalCore = new SimulatorCore(loadCaseById('normal-excellent-window'), inp);
    const normalMarks = normalCore.phaseMarks();
    const normalValves = valveEventTimes(normalCore.models.tables);

    assert.ok(normalMarks.ejectionStart > 0 && normalMarks.ejectionStart < normalMarks.ejectionEnd);
    assert.ok(normalMarks.ejectionEnd < normalMarks.mitralOpen);
    assert.ok(normalMarks.mitralOpen < normalMarks.eEnd);
    assert.ok(normalMarks.eEnd <= normalMarks.aStart);
    assert.ok(normalMarks.aStart < normalMarks.aEnd);
    assert.equal(normalMarks.hasAWave, true);
    assert.ok(normalValves.aortic[0] < normalValves.aortic[1]);
    assert.ok(normalValves.mitral[0] > normalValves.aortic[1]);
    normalCore.dispose();

    const afCore = new SimulatorCore(makeAfTestCase(), inp);
    const afMarks = afCore.phaseMarks();
    assert.equal(afMarks.hasAWave, false);
    afCore.dispose();
  });

  it('contracts LV volume from end-diastole to end-systole with distinct EF in normal vs HFrEF', () => {
    const inp = baseInput();
    inp.rendererBackend = 'procedural';
    inp.quality = 'low';

    const normalCore = new SimulatorCore(loadCaseById('normal-excellent-window'), inp);
    const normalMarks = normalCore.phaseMarks();
    const edNormal = cycleStateAt(normalCore.models.tables, 0);
    const esNormal = cycleStateAt(normalCore.models.tables, normalMarks.endSystole);
    assert.ok(edNormal.lvVolumeMl > esNormal.lvVolumeMl);
    const efNormal = ((edNormal.lvVolumeMl - esNormal.lvVolumeMl) / edNormal.lvVolumeMl) * 100;
    assert.ok(efNormal >= 52 && efNormal <= 74, `Unexpected normal EF: ${efNormal.toFixed(1)}%`);
    normalCore.dispose();

    const hfCore = new SimulatorCore(loadCaseById('hfref-severe-mr'), inp);
    const hfMarks = hfCore.phaseMarks();
    const edHf = cycleStateAt(hfCore.models.tables, 0);
    const esHf = cycleStateAt(hfCore.models.tables, hfMarks.endSystole);
    assert.ok(edHf.lvVolumeMl > esHf.lvVolumeMl);
    const efHf = ((edHf.lvVolumeMl - esHf.lvVolumeMl) / edHf.lvVolumeMl) * 100;
    assert.ok(efHf < 36, `Expected reduced EF (<36%) in HFrEF, got ${efHf.toFixed(1)}%`);
    assert.ok(edHf.lvVolumeMl > edNormal.lvVolumeMl, 'HFrEF LV EDV should be dilated vs normal');
    hfCore.dispose();
  });

  it('differentiates pathological hemodynamic jets across severe AS, primary MR, and obstructive HOCM', () => {
    const normalTruth = computeGroundTruth(loadCaseById('normal-excellent-window'));
    const asTruth = computeGroundTruth(loadCaseById('aortic-stenosis-severe'));
    const mrTruth = computeGroundTruth(loadCaseById('mvp-primary-mr'));
    const hocmTruth = computeGroundTruth(loadCaseById('hocm-sam'));

    // Severe AS: Vmax >= 4.0 m/s, mean gradient >= 40 mmHg, AVA <= 1.0 cm2
    assert.ok(normalTruth.aorticValve.vmaxMps < 1.8);
    assert.ok(
      asTruth.aorticValve.vmaxMps >= 4.0,
      `Expected severe AS Vmax >= 4.0, got ${asTruth.aorticValve.vmaxMps}`,
    );
    assert.ok(asTruth.aorticValve.meanGradientMmHg >= 40);
    assert.ok(asTruth.aorticValve.continuityAvaCm2 <= 1.0);

    // Primary severe MR: high-velocity regurgitant jet and large EROA
    assert.ok(mrTruth.regurgitation.mr !== null);
    assert.ok(mrTruth.regurgitation.mr.eroaCm2 >= 0.4);
    assert.ok(mrTruth.regurgitation.mr.regurgitantVolumeMl >= 60);

    // Obstructive HOCM: dynamic LVOT obstruction with peak gradient >= 30 mmHg and asymmetric septal hypertrophy
    assert.equal(hocmTruth.lvot.dynamicObstruction, true);
    assert.ok(hocmTruth.lvot.peakGradientMmHg >= 30);
    assert.ok(hocmTruth.lv.ivsdCm >= 1.5);
  });

  it('places the severe aortic case peak in mid-systole (pulsus tardus) while preserving forward volume and jet speed', () => {
    const c = loadCaseById('aortic-stenosis-severe');
    for (const bpm of [55, 68, 85]) {
      const rr = 60 / bpm;
      const beat = buildBeatTables(rr, c.physiology, c.rhythm, c.hemodynamics);
      const previous = buildBeatTables(rr, c.physiology, c.rhythm, {
        ...c.hemodynamics, aorticPeakEjectionFraction: undefined,
      });
      assert.deepEqual(beat.timings, previous.timings);
      const dt = rr / beat.n;
      const flow = beat.aorticFlowMlps;
      const peak = Math.max(...flow);
      const peakTime = (flow.indexOf(peak) + 0.5) * dt;
      const et = beat.timings.ejectionEndS - beat.timings.ejectionStartS;
      assert.ok(Math.abs((peakTime - beat.timings.ejectionStartS) / et - 0.5) <= dt / et);
      const forwardMl = dt * flow.reduce((sum, q) => sum + q, 0);
      assert.ok(Math.abs(forwardMl - (c.physiology.edvMl - c.physiology.esvMl)) < 0.1);
      // At fixed area, Qmax sets jet Vmax and the integral of Q² sets the mean Bernoulli gradient.
      assert.ok(Math.abs(peak / Math.max(...previous.aorticFlowMlps) - 1) < 0.01);
      const sumSquares = (series: Float32Array) => series.reduce((sum, q) => sum + q * q, 0);
      assert.ok(Math.abs(sumSquares(flow) / sumSquares(previous.aorticFlowMlps) - 1) < 0.01);
    }
  });

  it('ejects forward early during prolapse and accounts for both outlets in each LV volume step', () => {
    const c = loadCaseById('mvp-primary-mr');
    for (const n of [256, 512, 1024]) {
      const t = buildBeatTables(60 / c.rhythm.heartRateBpm, c.physiology, c.rhythm, c.hemodynamics, {
        n, outflow: caseOutflow(c),
      });
      const dt = t.rrS / n;
      const { ejectionStartS: start, ejectionEndS: end } = t.timings;
      let forward = 0, earlyForward = 0, regurgitant = 0;
      // Before MVC, the remaining A-wave volume still has to enter the LV.
      let remaining = t.mitralFlowMlps.reduce((sum, q, i) =>
        (i + 0.5) * dt < t.timings.mvcS ? sum + q * dt : sum, 0);
      assert.ok(remaining > 0);
      for (let i = 0; i < n; i++) {
        const time = (i + 0.5) * dt;
        const q = t.aorticFlowMlps[i]!;
        assert.ok(q >= 0 && (q === 0 || (time > start && time < end)));
        forward += q * dt;
        if (time < start + (end - start) / 3) earlyForward += q * dt;
        regurgitant += t.mrFlowMlps[i]! * dt;
        if (time < t.timings.mitralOpenS) {
          if (time >= t.timings.mvcS) assert.equal(t.mitralFlowMlps[i], 0);
          remaining -= t.mitralFlowMlps[i]! * dt;
          assert.ok(Math.abs(t.lvVolumeMl[i]! + remaining + forward + regurgitant - t.edvMl) < 0.001);
        }
      }
      assert.ok(earlyForward > 0.6 * forward && earlyForward < forward);
      assert.ok(Math.abs(forward + regurgitant - t.strokeVolumeMl) < 0.001);
    }
  });

  it('produces faithful healthy A4C transmitral E/A curves at the mitral leaflet tips without systolic bleed', () => {
    const c = loadCaseById('normal-excellent-window');
    const inp = baseInput();
    inp.rendererBackend = 'procedural';
    inp.quality = 'low';
    const core = new SimulatorCore(c, inp);
    const { heart, tables, thorax } = core.models;
    const flow = buildFlowParams(c, heart, tables, thorax);
    const a4cControl = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const beam = beamFrameFromPose(poseFromControl(thorax, a4cControl), 1);
    const A = heartAnchors(heart);
    const hf = heart.frame;
    const tm = tables.timings;

    // 1. E-wave morphology: brisk normal AT (60-80 ms), asymmetric (AT < 0.45*DT), non-convex linear deceleration
    assert.ok(
      tm.eAccelS >= 0.06 && tm.eAccelS <= 0.08,
      `Normal mitral E acceleration time should be 60–80 ms, got ${(tm.eAccelS * 1000).toFixed(1)} ms`,
    );
    const midDecel = eWaveShape(tm.eAccelS + 0.5 * tm.eDecelS, tm.eAccelS, tm.eDecelS);
    assert.ok(
      midDecel <= 0.505 && midDecel >= 0.44,
      `E-wave mid-deceleration should be linear/faintly concave (0.44–0.505), got ${midDecel.toFixed(3)}`,
    );

    // 2. MVC follows the R peak by only a few ms, after the QRS onset.
    let rPeakS = 0;
    let rPeakV = -Infinity;
    for (let i = 0; i < 200; i++) {
      const t = (i / 200) * 0.1;
      const v = ecgSample(t, tables.rrS, c.rhythm, 0, c.seed);
      if (v > rPeakV) {
        rPeakV = v;
        rPeakS = t;
      }
    }
    const mvcToRMs = (tables.rrS - tm.aEndS + rPeakS) * 1000;
    const marks = computePhaseMarks(tables);
    assert.equal(inPhaseWindow('late-diastole', 0.999, marks), true);
    assert.equal(inPhaseWindow('late-diastole', 0.001, marks), true);
    assert.equal(inPhaseWindow('late-diastole', (tm.mvcS + 0.001) / tm.rrS, marks), false);
    assert.ok(
      Math.abs(mvcToRMs) <= 5,
      `Mitral closure should sit within 5 ms of the R peak, got ${mvcToRMs.toFixed(1)} ms`,
    );

    // 3. Place PW gate at the anatomical mitral leaflet tips in the A4C plane
    const hpDia = computeHeartPose(heart, cycleStateAt(tables, (tm.mitralOpenS + tm.eAccelS) / tables.rrS));
    const tipWorld = {
      x: hf.origin.x + hf.ex.x * A.mvCenter.x + hf.ey.x * A.mvCenter.y + hf.ez.x * (hpDia.zAnn + 1.2),
      y: hf.origin.y + hf.ex.y * A.mvCenter.x + hf.ey.y * A.mvCenter.y + hf.ez.y * (hpDia.zAnn + 1.2),
      z: hf.origin.z + hf.ex.z * A.mvCenter.x + hf.ey.z * A.mvCenter.y + hf.ez.z * (hpDia.zAnn + 1.2),
    };
    const vx = tipWorld.x - beam.origin.x;
    const vy = tipWorld.y - beam.origin.y;
    const vz = tipWorld.z - beam.origin.z;
    const fwd = vx * beam.forward.x + vy * beam.forward.y + vz * beam.forward.z;
    const lat = vx * beam.lateral.x + vy * beam.lateral.y + vz * beam.lateral.z;
    const rTips = Math.hypot(fwd, lat);
    const theta = Math.atan2(lat, fwd);
    const dx = beam.forward.x * Math.cos(theta) + beam.lateral.x * Math.sin(theta);
    const dy = beam.forward.y * Math.cos(theta) + beam.lateral.y * Math.sin(theta);
    const dz = beam.forward.z * Math.cos(theta) + beam.lateral.z * Math.sin(theta);
    const px = beam.origin.x + dx * rTips;
    const py = beam.origin.y + dy * rTips;
    const pz = beam.origin.z + dz * rTips;
    const hx = (px - hf.origin.x) * hf.ex.x + (py - hf.origin.y) * hf.ex.y + (pz - hf.origin.z) * hf.ex.z;
    const hy = (px - hf.origin.x) * hf.ey.x + (py - hf.origin.y) * hf.ey.y + (pz - hf.origin.z) * hf.ey.z;
    const hz = (px - hf.origin.x) * hf.ez.x + (py - hf.origin.y) * hf.ez.y + (pz - hf.origin.z) * hf.ez.z;
    const dhx = dx * hf.ex.x + dy * hf.ex.y + dz * hf.ex.z;
    const dhy = dx * hf.ey.x + dy * hf.ey.y + dz * hf.ey.z;
    const dhz = dx * hf.ez.x + dy * hf.ez.y + dz * hf.ez.z;

    const sample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    // Probe a native bin on the early downslope. The spectral ray sees
    // the rounded velocity while the volume solver keeps the original Q.
    const bin = Math.floor((tm.mitralOpenS + tm.eAccelS + 0.01) * tables.n / tables.rrS);
    const phase = (bin + 0.5) / tables.n;
    const elapsed = phase * tables.rrS - tm.mitralOpenS;
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    const ray = { dx: 0, dy: 0, dz: -1, mitral: 0, aorticRegurgitation: 0 };
    sampleFlow(flow, tables, pose, phase, flow.mvCenter.x + pose.swingX, flow.mvCenter.y,
      pose.zAnn + 1.2, sample, undefined, ray);
    const bulk = tables.mitralFlowMlps[bin]! / (100 * tables.mvEffectiveAreaCm2);
    const peak = c.physiology.ePeakMps;
    assert.ok(Math.abs(bulk - peak * (1 - (elapsed - tm.eAccelS) / tm.eDecelS) ** 1.06) < 1e-6);
    assert.ok(Math.abs(ray.mitral - peak * eWaveShape(elapsed, tm.eAccelS, tm.eDecelS)) < 1e-6);
    assert.ok(ray.mitral > bulk);
    let peakE = 0;
    let peakA = 0;
    let maxSystolicAbs = 0;
    let maxDiastasisAbs = 0;
    for (let i = 0; i < 240; i++) {
      const ph = i / 240;
      const t = ph * tables.rrS;
      const hp = computeHeartPose(heart, cycleStateAt(tables, ph));
      sampleFlow(flow, tables, hp, ph, hx, hy, hz, sample);
      const vAxial = sample.present ? -(sample.vx * dhx + sample.vy * dhy + sample.vz * dhz) : 0;
      if (t >= tm.ejectionStartS && t <= tm.ejectionEndS) {
        maxSystolicAbs = Math.max(maxSystolicAbs, Math.abs(vAxial));
      } else if (t >= tm.mitralOpenS && t < tm.aStartS) {
        peakE = Math.max(peakE, vAxial);
        if (t > tm.eEndS + 0.01 && t < tm.aStartS - 0.01) {
          maxDiastasisAbs = Math.max(maxDiastasisAbs, Math.abs(vAxial));
        }
      } else if (t >= tm.aStartS) {
        peakA = Math.max(peakA, vAxial);
      }
    }

    const expectedE = c.physiology.ePeakMps;
    const expectedA = c.physiology.aPeakMps;
    assert.ok(
      Math.abs(peakE - expectedE) / expectedE < 0.08,
      `A4C mitral tips E peak (${peakE.toFixed(3)} m/s) should match case truth (${expectedE} m/s) within 8%`,
    );
    assert.ok(
      Math.abs(peakA - expectedA) / expectedA < 0.08,
      `A4C mitral tips A peak (${peakA.toFixed(3)} m/s) should match case truth (${expectedA} m/s) within 8%`,
    );
    const eaRatio = peakE / peakA;
    assert.ok(
      eaRatio >= 1.35 && eaRatio <= 1.6,
      `Healthy A4C transmitral E/A ratio should stay ~1.45, got ${eaRatio.toFixed(2)}`,
    );
    assert.ok(
      maxSystolicAbs < 0.06,
      `A4C mitral tips gate should stay clean below wall filter in systole, got ${maxSystolicAbs.toFixed(3)} m/s`,
    );
    assert.ok(
      maxDiastasisAbs < 0.02,
      `Healthy 65 bpm transmitral diastasis should return to baseline, got ${maxDiastasisAbs.toFixed(3)} m/s`,
    );

    // 4. Displayed valve clicks stay crisp near baseline without saturating the ±scale edges
    const sPw = spectralDefaultsFor('pw');
    const clickDisplay = new Float32Array(SPECTRAL_BINS);
    displaySpectrum(new Float32Array(SPECTRAL_BINS), sPw, 101, 1.0, 0.48, clickDisplay, 2.5, 0.72);
    const edgeBrightness = Math.max(clickDisplay[2]!, clickDisplay[SPECTRAL_BINS - 3]!);
    const nearBaselineBrightness = Math.max(
      clickDisplay[Math.floor(SPECTRAL_BINS * 0.42)]!,
      clickDisplay[Math.floor(SPECTRAL_BINS * 0.58)]!,
    );
    assert.ok(
      nearBaselineBrightness > 0.55,
      `Valve click should remain clearly visible near baseline (${nearBaselineBrightness.toFixed(2)})`,
    );
    assert.ok(
      edgeBrightness < 0.2,
      `Valve click should fade before full ±Nyquist edge (${edgeBrightness.toFixed(2)})`,
    );

    // 5. 3D valve-click polarity at mitral tips in A4C: MVO snaps toward probe (+), MVC snaps toward LA (-)
    const mvEvents = valveEventTimes(tables).mitral;
    const hpOpen = computeHeartPose(heart, cycleStateAt(tables, mvEvents[0] / tables.rrS));
    const hpClose = computeHeartPose(heart, cycleStateAt(tables, mvEvents[1] / tables.rrS));
    const tipPts = [hx, hy, hz];
    const rayDir = { x: dhx, y: dhy, z: dhz };
    const mvoSig = valveClickSignal(heart, hpOpen, tables, mvEvents[0], tipPts, rayDir);
    const mvcSig = valveClickSignal(heart, hpClose, tables, mvEvents[1], tipPts, rayDir);
    assert.ok(
      mvoSig.weight > 0.25 && mvoSig.direction > 0.6,
      `A4C mitral opening click should project upward toward probe, got weight=${mvoSig.weight.toFixed(2)} dir=${mvoSig.direction.toFixed(2)}`,
    );
    assert.ok(
      mvcSig.weight > 0.25 && mvcSig.direction < -0.6,
      `A4C mitral closing click should project downward toward LA, got weight=${mvcSig.weight.toFixed(2)} dir=${mvcSig.direction.toFixed(2)}`,
    );

    core.dispose();
  });

  it('measures high-fidelity PW auto-trace values on healthy A4C mitral inflow and syncs depth-limited Nyquist on A5C LVOT', () => {
    const c = loadCaseById('normal-excellent-window');
    const runPw = (
      viewId: 'a4c' | 'a5c',
      gateCm: number,
      thetaDeg: number,
      scaleMps: number,
      shiftMps: number,
    ) => {
      const inp = baseInput();
      inp.rendererBackend = 'procedural';
      inp.quality = 'low';
      inp.modality = 'pw';
      inp.gateDepthCm = gateCm;
      inp.cursorThetaRad = (thetaDeg * Math.PI) / 180;
      inp.spectral = {
        ...inp.spectral,
        scaleMps,
        baselineShiftMps: shiftMps,
        sweepSpeedMmPerS: 50,
        gateLengthCm: 0.4,
        wallFilterMps: 0.08,
        gainDb: 0,
      };
      inp.display = { width: 640, height: 640 };
      const core = new SimulatorCore(c, inp);
      inp.probe = canonicalControl(getViewTarget(viewId), core.models.heart, core.models.thorax);
      core.setInput(inp);
      // Sweep ~1.75 s (< 2.0 s strip width) so beat 1 is complete and never wraps across the sweep head
      for (let i = 0; i < 52; i++) core.step(1 / 30, false, { render2d: false });
      const frame = core.step(1 / 30);
      assert.ok(frame !== null, 'Expected rendered frame after stepping PW strip');
      const res = core.request({ kind: 'autoTrace', x0: 0, x1: frame.strip.width - 1 });
      core.dispose();
      return { frame, res };
    };

    // 1. A4C Mitral PW auto-trace accuracy vs case physiology
    // Diastolic leaflet tips on the recentred normal A4C sector.
    const mitral = { thetaDeg: 0.7, depthCm: 9.42 };
    const a4c = runPw('a4c', mitral.depthCm, mitral.thetaDeg, 1.0, 0);
    assert.ok(a4c.res && a4c.res.kind === 'autoTrace');
    const v = a4c.res.velocitiesMps;
    const spc = a4c.res.secondsPerColumn;
    let start = -1;
    let end = -1;
    for (let i = 10; i < v.length - 10; i++) {
      if (start < 0 && v[i]! > 0.15) start = i;
      else if (start >= 0 && v[i]! <= 0.05) {
        let cont = false;
        for (let k = i; k < Math.min(v.length, i + 45); k++) if (v[k]! > 0.25) cont = true;
        if (!cont && i - start > 60) {
          end = i;
          break;
        }
      }
    }
    assert.ok(start >= 0 && end > start, 'Expected at least one complete mitral diastolic beat on strip');
    let ePeak = 0;
    let eIdx = start;
    for (let k = start; k < Math.min(end, start + Math.round(0.18 / spc)); k++) {
      if (v[k]! > ePeak) {
        ePeak = v[k]!;
        eIdx = k;
      }
    }
    let aPeak = 0;
    for (let k = eIdx + Math.round(0.18 / spc); k < end; k++) aPeak = Math.max(aPeak, v[k]!);
    let mvVtiCm = 0;
    for (let k = start; k < end; k++) mvVtiCm += Math.max(0, v[k]!) * spc * 100;
    let i85 = eIdx;
    let i25 = eIdx;
    for (let k = eIdx; k < Math.min(end, eIdx + Math.round(0.25 / spc)); k++) {
      if (v[k]! <= 0.85 * ePeak && i85 === eIdx) i85 = k;
      if (v[k]! <= 0.25 * ePeak) {
        i25 = k;
        break;
      }
    }
    const slope = (v[i85]! - v[i25]!) / Math.max(1e-6, (i25 - i85) * spc);
    const dtMs = (ePeak / Math.max(1e-6, slope)) * 1000;

    assert.ok(Math.abs(ePeak - 0.8) / 0.8 < 0.05, `Auto-traced E (${ePeak.toFixed(3)}) outside ±5% of 0.80 m/s`);
    assert.ok(
      aPeak >= 0.5 && aPeak <= 0.58,
      `Auto-traced axial A (${aPeak.toFixed(3)}) outside clinical [0.50, 0.58] m/s`,
    );
    assert.ok(dtMs >= 165 && dtMs <= 200, `Auto-traced DT (${dtMs.toFixed(1)} ms) outside [165, 200] ms`);
    assert.ok(mvVtiCm >= 13.0 && mvVtiCm <= 15.0, `Auto-traced MV VTI (${mvVtiCm.toFixed(2)} cm) outside [13, 15] cm`);

    // 2. Depth-limited PW Nyquist synchronization on deep A5C LVOT gate
    const lvot = locateDopplerCursor(c.id, 'a5c', 'lvot-pw');
    const a5c = runPw('a5c', lvot.depthCm, lvot.thetaDeg, 1.5, -0.35);
    assert.ok(a5c.res && a5c.res.kind === 'autoTrace');
    const nyquist = a5c.frame.strip.nyquistMps!;
    assert.ok(nyquist < 1.0, `Expected depth-limited Nyquist < 1.0 m/s at ${lvot.depthCm} cm, got ${nyquist.toFixed(3)}`);
    assert.ok(
      Math.abs(a5c.frame.strip.topValue - (nyquist - 0.35)) < 1e-4 &&
        Math.abs(a5c.frame.strip.bottomValue - (-nyquist - 0.35)) < 1e-4,
      `Strip top/bottom [${a5c.frame.strip.bottomValue.toFixed(3)}, ${a5c.frame.strip.topValue.toFixed(3)}] must match depth-limited Nyquist ±${nyquist.toFixed(3)} - 0.35`,
    );
    let lvotPeak = 0;
    for (const vel of a5c.res.velocitiesMps) lvotPeak = Math.max(lvotPeak, Math.abs(Math.min(0, vel)));
    assert.ok(
      lvotPeak >= 0.95 && lvotPeak <= 1.15,
      `Baseline-shifted A5C LVOT PW peak should read unaliased ~1.04 m/s, got ${lvotPeak.toFixed(3)} m/s`,
    );

    // 3. ASE PW VTI invariance across Doppler gain (-8 dB vs +8 dB) and sweep speed (25 vs 50 mm/s)
    const runBeatVti = (sweepMmPerS: number, gainDb: number) => {
      const inp = baseInput();
      inp.rendererBackend = 'procedural';
      inp.quality = 'low';
      inp.modality = 'pw';
      inp.gateDepthCm = mitral.depthCm;
      inp.cursorThetaRad = (mitral.thetaDeg * Math.PI) / 180;
      inp.spectral = {
        ...inp.spectral,
        scaleMps: 1.0,
        baselineShiftMps: 0,
        sweepSpeedMmPerS: sweepMmPerS,
        gateLengthCm: 0.4,
        wallFilterMps: 0.08,
        gainDb,
      };
      inp.display = { width: 320, height: 320 };
      const core = new SimulatorCore(c, inp);
      inp.probe = canonicalControl(getViewTarget('a4c'), core.models.heart, core.models.thorax);
      core.setInput(inp);
      const steps = sweepMmPerS === 25 ? 85 : 52;
      for (let i = 0; i < steps; i++) core.step(1 / 30, false, { render2d: false });
      const frame = core.step(1 / 30);
      assert.ok(frame !== null);
      const st = core.spectralStrip;
      const res = core.request({ kind: 'autoTrace', x0: 0, x1: frame.strip.width - 1 });
      core.dispose();
      assert.ok(res && res.kind === 'autoTrace');
      let vti = 0;
      for (let i = 0; i < res.velocitiesMps.length; i++) {
        if (st.beatIndex[i] === 0) vti += Math.max(0, res.velocitiesMps[i]!) * res.secondsPerColumn * 100;
      }
      return vti;
    };
    const vtiLowGain = runBeatVti(50, -8);
    const vtiHighGain = runBeatVti(50, 8);
    const vtiSlowSweep = runBeatVti(25, 0);
    assert.ok(
      Math.abs(vtiHighGain - vtiLowGain) < 0.15,
      `PW VTI must remain gain-invariant (-8 dB: ${vtiLowGain.toFixed(2)} cm vs +8 dB: ${vtiHighGain.toFixed(2)} cm)`,
    );
    assert.ok(
      Math.abs(vtiSlowSweep - vtiLowGain) / Math.max(1e-6, vtiLowGain) < 0.03,
      `PW VTI must remain invariant across 25 vs 50 mm/s sweep (${vtiSlowSweep.toFixed(2)} vs ${vtiLowGain.toFixed(2)} cm)`,
    );
  });

  it('achieves ASE outer-envelope CW fidelity across severe AS, HOCM dagger, and severe MR with gain and sweep invariance', () => {
    const cwCaches = new WeakMap<SimulatorCore, SpectralRayCache>();
    const sampleCwBeat = (
      core: SimulatorCore,
      viewId: 'a5c' | 'a4c',
      thetaDeg: number,
      scaleMps: number,
      gainDb = 0,
      sweepMmPerS = 50,
    ) => {
      const { heart, thorax, tables } = core.models;
      const ctrl = canonicalControl(getViewTarget(viewId), heart, thorax);
      const beam = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      const inp = baseInput();
      inp.modality = 'cw';
      inp.probe = ctrl;
      inp.cursorThetaRad = (thetaDeg * Math.PI) / 180;
      inp.spectral = { ...spectralDefaultsFor('cw'), scaleMps, gainDb, sweepSpeedMmPerS: sweepMmPerS };
      core.setInput(inp);
      const ctx = (core as unknown as { stripCtx(): StripCtx }).stripCtx();
      const spec = {
        lines: 128,
        samples: 256,
        depthCm: inp.settings.depthCm,
        sectorRad: (inp.settings.sectorDeg * Math.PI) / 180,
        focusCm: inp.settings.focusCm,
        elevationSamples: 1,
      };
      let cache = cwCaches.get(core);
      if (!cache) {
        cache = new SpectralRayCache();
        cwCaches.set(core, cache);
      }
      const theta = clampCursorTheta(inp.cursorThetaRad, spec.sectorRad);
      const ct = Math.cos(theta), sn = Math.sin(theta);
      const rayDir = {
        x: beam.forward.x * ct + beam.lateral.x * sn,
        y: beam.forward.y * ct + beam.lateral.y * sn,
        z: beam.forward.z * ct + beam.lateral.z * sn,
      };
      const cols = 160;
      const spc = (100 / sweepMmPerS) / cols;
      const strip = new Float32Array(cols * SPECTRAL_BINS);
      const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
      const ts = makeSample();
      const timing = createSpectralFrameTiming();
      for (let col = 0; col < cols; col++) {
        const t = col * spc;
        const phase = (t % tables.rrS) / tables.rrS;
        const moment = {
          phase,
          rrS: tables.rrS,
          beatIndex: 0,
          tablesVersion: ctx.tablesVersion,
          tables,
          flow: ctx.flow,
          scene: ctx.scene(phase),
        };
        const { column } = cache.sampleColumn(beam, rayDir, spec, phase, col, col, t, moment, ctx, fs, ts, timing);
        strip.set(column, col * SPECTRAL_BINS);
      }
      const trace = autoTraceSpectralEnvelope(strip, cols, cols, inp.spectral, 0, cols - 1, false);
      const beatCols = Math.min(cols, Math.round(tables.rrS / spc));
      const beatVel = trace.velocitiesMps.slice(0, beatCols);
      let peakCol = 0;
      let peakMag = 0;
      for (let i = 0; i < beatVel.length; i++) {
        if (Math.abs(beatVel[i]!) > peakMag) {
          peakMag = Math.abs(beatVel[i]!);
          peakCol = i;
        }
      }
      return { summary: summarizeEnvelope(beatVel, spc), tPeakMs: peakCol * spc * 1000 };
    };

    // 1. Severe Aortic Stenosis (A5C): traces outer AV jet (not LVOT), gain- and sweep-invariant
    const asCore = new SimulatorCore(loadCaseById('aortic-stenosis-severe'), baseInput());
    const av = locateDopplerCursor('aortic-stenosis-severe', 'a5c', 'av-cw');
    const asLow = sampleCwBeat(asCore, 'a5c', av.thetaDeg, 6.0, -8, 50);
    const asMid = sampleCwBeat(asCore, 'a5c', av.thetaDeg, 6.0, 0, 50);
    const asHigh = sampleCwBeat(asCore, 'a5c', av.thetaDeg, 6.0, 8, 50);
    const asSlow = sampleCwBeat(asCore, 'a5c', av.thetaDeg, 6.0, 0, 25);
    const asFast = sampleCwBeat(asCore, 'a5c', av.thetaDeg, 6.0, 0, 100);
    asCore.dispose();

    assert.ok(
      asMid.summary.vmaxMps >= 4.0 && asMid.summary.vmaxMps <= 4.55,
      `Severe AS CW Vmax should reflect the ~4.1–4.3 m/s projected AV jet, got ${asMid.summary.vmaxMps.toFixed(2)} m/s`,
    );
    assert.ok(
      asMid.summary.vtiCm >= 85 && asMid.summary.vtiCm <= 105,
      `Severe AS CW VTI should lie in [85, 105] cm, got ${asMid.summary.vtiCm.toFixed(1)} cm`,
    );
    assert.ok(
      asMid.summary.meanGradientMmHg >= 40,
      `Severe AS CW mean gradient should exceed 40 mmHg, got ${asMid.summary.meanGradientMmHg.toFixed(1)} mmHg`,
    );
    assert.ok(
      Math.abs(asHigh.summary.vmaxMps - asLow.summary.vmaxMps) < 0.05 &&
        Math.abs(asHigh.summary.vtiCm - asLow.summary.vtiCm) < 1.0,
      `Severe AS CW must be gain-invariant (-8 dB: ${asLow.summary.vtiCm.toFixed(1)} vs +8 dB: ${asHigh.summary.vtiCm.toFixed(1)} cm)`,
    );
    assert.ok(
      Math.abs(asSlow.summary.vtiCm - asMid.summary.vtiCm) / asMid.summary.vtiCm < 0.05 &&
        Math.abs(asFast.summary.vtiCm - asMid.summary.vtiCm) / asMid.summary.vtiCm < 0.05,
      `Severe AS CW VTI must be sweep-invariant (25:${asSlow.summary.vtiCm.toFixed(1)}, 50:${asMid.summary.vtiCm.toFixed(1)}, 100:${asFast.summary.vtiCm.toFixed(1)} cm)`,
    );

    // 2. HOCM with SAM (A5C): dynamic late-peaking dagger peaks later in systole than severe AS
    const hocmCore = new SimulatorCore(loadCaseById('hocm-sam'), baseInput());
    const obstruction = locateDopplerCursor('hocm-sam', 'a5c', 'lvot-pw');
    const hocmLow = sampleCwBeat(hocmCore, 'a5c', obstruction.thetaDeg, 6.0, -8, 50);
    const hocmHigh = sampleCwBeat(hocmCore, 'a5c', obstruction.thetaDeg, 6.0, 8, 50);
    hocmCore.dispose();
    assert.ok(
      hocmLow.summary.vmaxMps >= 3.4 && hocmLow.summary.vmaxMps <= 4.1,
      `HOCM CW LVOT dagger Vmax should lie in [3.4, 4.1] m/s, got ${hocmLow.summary.vmaxMps.toFixed(2)} m/s`,
    );
    assert.ok(
      hocmLow.tPeakMs > asMid.tPeakMs + 50,
      `HOCM dagger should peak markedly later in systole (${hocmLow.tPeakMs.toFixed(0)} ms) than AS dome (${asMid.tPeakMs.toFixed(0)} ms)`,
    );
    assert.ok(
      Math.abs(hocmHigh.summary.vmaxMps - hocmLow.summary.vmaxMps) < 0.05,
      'HOCM CW Vmax must be gain-invariant',
    );

    // 3. Hold the anatomy and pressure fixed and compare a holosystolic
    // orifice with the shorter late-systolic leak of the prolapse case.
    const prolapse = loadCaseById('mvp-primary-mr');
    const holo = structuredClone(prolapse);
    holo.hemodynamics.regurgitation.mr!.timing = 'holosystolic';
    const mrCore = new SimulatorCore(holo, baseInput());
    const mrLow = sampleCwBeat(mrCore, 'a4c', -3, 6.5, -8, 50);
    const mrHigh = sampleCwBeat(mrCore, 'a4c', -3, 6.5, 8, 50);
    mrCore.dispose();
    assert.ok(
      mrLow.summary.vmaxMps >= 4.4 && mrLow.summary.vtiCm >= 140,
      `Primary MR CW should capture holosystolic high-velocity jet, got Vmax=${mrLow.summary.vmaxMps.toFixed(2)} m/s VTI=${mrLow.summary.vtiCm.toFixed(1)} cm`,
    );
    assert.ok(
      Math.abs(mrHigh.summary.vmaxMps - mrLow.summary.vmaxMps) < 0.05,
      'Primary MR CW Vmax must be gain-invariant',
    );
    const lateCore = new SimulatorCore(prolapse, baseInput());
    const lateLow = sampleCwBeat(lateCore, 'a4c', -3, 6.5, -8, 50);
    const lateHigh = sampleCwBeat(lateCore, 'a4c', -3, 6.5, 8, 50);
    lateCore.dispose();
    assert.ok(lateLow.summary.vmaxMps >= 4.4 && lateLow.tPeakMs > mrLow.tPeakMs);
    assert.ok(lateLow.summary.vtiCm > 90 && lateLow.summary.vtiCm < 0.8 * mrLow.summary.vtiCm);
    assert.ok(Math.abs(lateHigh.summary.vmaxMps - lateLow.summary.vmaxMps) < 0.05);
  });

  it('reproduces clinically accurate, gain-invariant TDI mitral and tricuspid annular velocities across normal and HFrEF', () => {
    const cores = new Map<'normal-excellent-window' | 'hfref-severe-mr', SimulatorCore>();
    const bestPts = new Map<string, { x: number; y: number; z: number }>();
    const tdiCaches = new Map<string, SpectralRayCache>();
    try {
      const measureTdi = (caseId: 'normal-excellent-window' | 'hfref-severe-mr', side: 'septal' | 'lateral' | 'rv', gainDb: number) => {
        let core = cores.get(caseId);
        if (!core) {
          core = new SimulatorCore(loadCaseById(caseId), baseInput());
          cores.set(caseId, core);
        }
        const { heart, thorax, tables } = core.models;
        const ctrl = canonicalControl(getViewTarget('a4c'), heart, thorax);
        const beam = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
        const A = heartAnchors(heart);
        const hf = heart.frame;
        const ts = makeSample();
        const ptKey = `${caseId}:${side}`;
        let bestPt = bestPts.get(ptKey);
        if (!bestPt) {
          const ctx = (core as unknown as { stripCtx(): StripCtx }).stripCtx();
          const hp0 = computeHeartPose(heart, cycleStateAt(tables, 0.5));
          const sign = side === 'lateral' ? 1 : -1;
          const cx = side === 'rv' ? A.tvCenter.x : A.mvCenter.x;
          const cy = side === 'rv' ? A.tvCenter.y : A.mvCenter.y;
          const r0 = side === 'rv' ? A.tvR : A.mvR;
          bestPt = { x: cx + sign * (r0 + 0.5), y: cy, z: hp0.zAnn + 0.8 };
          let bestHits = -1;
          for (let dz = 0.4; dz <= 1.6; dz += 0.2) {
            for (let dr = 0.25; dr <= 1.2; dr += 0.1) {
              const hx = cx + sign * (r0 + dr);
              const hz = (side === 'rv' ? A.tvCenter.z : 0) + hp0.zAnn * 0.5 + dz;
              const wx = hf.origin.x + hf.ex.x * hx + hf.ey.x * cy + hf.ez.x * hz;
              const wy = hf.origin.y + hf.ex.y * hx + hf.ey.y * cy + hf.ez.y * hz;
              const wz = hf.origin.z + hf.ex.z * hx + hf.ey.z * cy + hf.ez.z * hz;
              let hits = 0;
              for (const ph of [0.15, 0.25, 0.52, 0.62, 0.88]) {
                if (sceneClassifier(ctx.scene(ph))(wx, wy, wz, ts) !== 0 && ts.tissue === Tissue.Myocardium)
                  hits++;
              }
              if (hits > bestHits) {
                bestHits = hits;
                bestPt = { x: hx, y: cy, z: hz };
              }
            }
          }
          bestPts.set(ptKey, bestPt);
        }
        const wx = hf.origin.x + hf.ex.x * bestPt.x + hf.ey.x * bestPt.y + hf.ez.x * bestPt.z;
        const wy = hf.origin.y + hf.ex.y * bestPt.x + hf.ey.y * bestPt.y + hf.ez.y * bestPt.z;
        const wz = hf.origin.z + hf.ex.z * bestPt.x + hf.ey.z * bestPt.y + hf.ez.z * bestPt.z;
        const vx = wx - beam.origin.x;
        const vy = wy - beam.origin.y;
        const vz = wz - beam.origin.z;
        const fwd = vx * beam.forward.x + vy * beam.forward.y + vz * beam.forward.z;
        const lat = vx * beam.lateral.x + vy * beam.lateral.y + vz * beam.lateral.z;

        const inp = baseInput();
        inp.modality = 'tdi';
        inp.probe = ctrl;
        inp.gateDepthCm = Math.hypot(fwd, lat);
        inp.cursorThetaRad = Math.atan2(lat, fwd);
        inp.spectral = { ...spectralDefaultsFor('tdi'), gainDb, sweepSpeedMmPerS: 50 };
        core.setInput(inp);
        const tdiCtx = (core as unknown as { stripCtx(): StripCtx }).stripCtx();
        const spec = {
          lines: 128,
          samples: 256,
          depthCm: inp.settings.depthCm,
          sectorRad: (inp.settings.sectorDeg * Math.PI) / 180,
          focusCm: inp.settings.focusCm,
          elevationSamples: 1,
        };
        let cache = tdiCaches.get(ptKey);
        if (!cache) {
          cache = new SpectralRayCache();
          tdiCaches.set(ptKey, cache);
        }
        const theta = clampCursorTheta(inp.cursorThetaRad, spec.sectorRad);
        const ct = Math.cos(theta), sn = Math.sin(theta);
        const rayDir = {
          x: beam.forward.x * ct + beam.lateral.x * sn,
          y: beam.forward.y * ct + beam.lateral.y * sn,
          z: beam.forward.z * ct + beam.lateral.z * sn,
        };
        const cols = 140;
        const spc = (100 / 50) / cols;
        const { vMin, vMax } = spectralRange(inp.spectral);
        const beatCols = Math.min(cols, Math.round(tables.rrS / spc));
        const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
        const timing = createSpectralFrameTiming();
        const tm = tables.timings;
        let sPrime = 0;
        let ePrime = 0;
        let aPrime = 0;
        for (let col = 0; col < beatCols; col++) {
          const t = col * spc;
          const phase = (t % tables.rrS) / tables.rrS;
          const moment = {
            phase,
            rrS: tables.rrS,
            beatIndex: 0,
            tablesVersion: tdiCtx.tablesVersion,
            tables,
            flow: tdiCtx.flow,
            scene: tdiCtx.scene(phase),
          };
          const { column } = cache.sampleColumn(beam, rayDir, spec, phase, col, col, t, moment, tdiCtx, fs, ts, timing);
          let maxVal = 0;
          let bestV = 0;
          for (let b = 0; b < SPECTRAL_BINS; b++) {
            const val = column[b]!;
            const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * (vMax - vMin);
            if (Math.abs(v) > 0.015 && val > maxVal) {
              maxVal = val;
              bestV = v;
            }
          }
          if (maxVal > 0.35) {
            if (t >= tm.ejectionStartS && t <= tm.ejectionEndS + 0.02 && bestV > sPrime) sPrime = bestV;
            if (t >= tm.mitralOpenS && t < tm.aStartS && -bestV > ePrime) ePrime = -bestV;
            if (t >= tm.aStartS && -bestV > aPrime) aPrime = -bestV;
          }
        }
        return { sCmps: sPrime * 100, eCmps: ePrime * 100, aCmps: aPrime * 100 };
      };

      const normSepLow = measureTdi('normal-excellent-window', 'septal', -8);
      const normSepHigh = measureTdi('normal-excellent-window', 'septal', 8);
      const normLat = measureTdi('normal-excellent-window', 'lateral', 0);
      const normRv = measureTdi('normal-excellent-window', 'rv', 0);

      assert.ok(
        normSepLow.eCmps >= 9.8 && normSepLow.eCmps <= 11.4,
        `Normal septal e' should read ~10.5 cm/s (target 11.0), got ${normSepLow.eCmps.toFixed(1)} cm/s`,
      );
      assert.ok(
        normLat.eCmps >= 12.4 && normLat.eCmps <= 14.3 && normLat.eCmps > normSepLow.eCmps + 1.5,
        `Normal lateral e' (${normLat.eCmps.toFixed(1)}) should exceed septal e' (${normSepLow.eCmps.toFixed(1)})`,
      );
      assert.ok(
        normSepLow.sCmps >= 6.0 && normSepLow.aCmps >= 6.0,
        `Normal septal s' (${normSepLow.sCmps.toFixed(1)}) and a' (${normSepLow.aCmps.toFixed(1)}) should be clearly preserved`,
      );
      assert.ok(
        Math.abs(normSepHigh.eCmps - normSepLow.eCmps) < 0.3 &&
          Math.abs(normSepHigh.sCmps - normSepLow.sCmps) < 0.3,
        `TDI septal e'/s' must be gain-invariant (-8 dB vs +8 dB)`,
      );
      const avgEPrime = 0.5 * (normSepLow.eCmps + normLat.eCmps);
      const eOverEPrime = 80 / avgEPrime;
      assert.ok(eOverEPrime < 8.0, `Normal average E/e' should be < 8, got ${eOverEPrime.toFixed(1)}`);
      assert.ok(
        normRv.sCmps >= 11.5 && normRv.sCmps <= 13.5,
        `Normal RV tricuspid S' should read ~12.3 cm/s (target 13.0), got ${normRv.sCmps.toFixed(1)} cm/s`,
      );

      const hfSepLow = measureTdi('hfref-severe-mr', 'septal', -8);
      const hfSepHigh = measureTdi('hfref-severe-mr', 'septal', 8);
      const hfLat = measureTdi('hfref-severe-mr', 'lateral', 0);
      const hfRv = measureTdi('hfref-severe-mr', 'rv', 0);
      assert.ok(
        hfSepLow.eCmps >= 3.4 && hfSepLow.eCmps <= 4.5,
        `HFrEF septal e' at -8 dB should read ~3.9 cm/s (target 4.0), got ${hfSepLow.eCmps.toFixed(1)} cm/s`,
      );
      assert.ok(
        Math.abs(hfSepHigh.eCmps - hfSepLow.eCmps) < 0.3,
        `HFrEF deep-gate TDI e' must stay gain-invariant (-8 dB: ${hfSepLow.eCmps.toFixed(1)} vs +8 dB: ${hfSepHigh.eCmps.toFixed(1)} cm/s)`,
      );
      assert.ok(
        hfLat.eCmps >= 4.2 && hfLat.eCmps <= 5.5 && hfLat.eCmps > hfSepLow.eCmps,
        `HFrEF lateral e' (${hfLat.eCmps.toFixed(1)}) should reflect reduced ~4.8 cm/s relaxation`,
      );
      assert.ok(
        hfRv.sCmps >= 7.5 && hfRv.sCmps <= 9.5,
        `HFrEF RV S' should reflect impaired RV systolic velocity (~8.3 cm/s), got ${hfRv.sCmps.toFixed(1)} cm/s`,
      );
    } finally {
      for (const core of cores.values()) core.dispose();
    }

    // Biphasic IVC/IVR annular transients exist cleanly in both LV and RV TDI, scale down in HFrEF, and stay 0 outside isovolumic windows
    const normModels = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const hfModels = buildCaseModels(loadCaseById('hfref-severe-mr'), REST_PATIENT);
    const scanIso = (
      fn: typeof lvIsoTransientCmps,
      models: typeof normModels,
      t0: number,
      t1: number,
    ) => {
      let hi = 0;
      let lo = 0;
      for (let i = 0; i <= 80; i++) {
        const t = t0 + ((t1 - t0) * i) / 80;
        const v = fn(models.heart, models.tables, t / models.tables.rrS);
        hi = Math.max(hi, v);
        lo = Math.min(lo, v);
      }
      return { hi, lo };
    };
    const tmN = normModels.tables.timings;
    const lvIvcN = scanIso(lvIsoTransientCmps, normModels, 0.004, tmN.ejectionStartS);
    const lvIvrN = scanIso(lvIsoTransientCmps, normModels, tmN.ejectionEndS, tmN.mitralOpenS);
    const rvIvcN = scanIso(rvIsoTransientCmps, normModels, 0.004, tmN.pulmonaryOpenS);
    const tmH = hfModels.tables.timings;
    const lvIvcH = scanIso(lvIsoTransientCmps, hfModels, 0.004, tmH.ejectionStartS);
    assert.ok(
      lvIvcN.hi >= 3.2 && lvIvcN.lo <= -3.2,
      `Normal LV TDI IVC should be clearly biphasic (±3.2–4.5 cm/s), got [${lvIvcN.lo.toFixed(1)}, ${lvIvcN.hi.toFixed(1)}]`,
    );
    assert.ok(
      lvIvrN.hi >= 2.2 && lvIvrN.lo <= -2.2,
      `Normal LV TDI IVR should be clearly biphasic (±2.2–3.5 cm/s), got [${lvIvrN.lo.toFixed(1)}, ${lvIvrN.hi.toFixed(1)}]`,
    );
    assert.ok(
      rvIvcN.hi >= 3.2 && rvIvcN.lo <= -3.2,
      `Normal RV TDI IVC should show biphasic pre-ejection spike, got [${rvIvcN.lo.toFixed(1)}, ${rvIvcN.hi.toFixed(1)}]`,
    );
    assert.ok(
      lvIvcH.hi < lvIvcN.hi * 0.55,
      `HFrEF LV IVC (${lvIvcH.hi.toFixed(1)}) should be proportionally blunted vs normal (${lvIvcN.hi.toFixed(1)})`,
    );
    assert.equal(
      lvIsoTransientCmps(
        normModels.heart,
        normModels.tables,
        (0.5 * (tmN.ejectionStartS + tmN.ejectionEndS)) / normModels.tables.rrS,
      ),
      0,
      'IVC/IVR transient must stay strictly zero during mid-ejection',
    );
  });

  it('keeps right-heart TR timing, TV inflow area, and RA reservoir decoupled from left-heart parameters', () => {
    // 1. TR spans RV IVCT -> RV ejection -> RV IVRT and does not depend on LV ejectionStartS/ejectionEndS
    const ph = loadCaseById('pulmonary-hypertension-rv');
    const { tables: phTables } = buildCaseModels(ph, REST_PATIENT);
    const tm = phTables.timings;
    const baseTr = tricuspidRegurgitation(ph.hemodynamics, tm, phTables.rrS, phTables.n);
    const shiftedLvTm = {
      ...tm,
      ejectionStartS: tm.ejectionStartS + 0.04,
      ejectionEndS: tm.ejectionEndS - 0.04,
    };
    const shiftedTr = tricuspidRegurgitation(ph.hemodynamics, shiftedLvTm, phTables.rrS, phTables.n);
    assert.deepEqual(
      Array.from(baseTr.velocityMps),
      Array.from(shiftedTr.velocityMps),
      'TR waveform must be driven by RV valve timings, not LV ejectionStartS/ejectionEndS',
    );
    const dt = phTables.rrS / phTables.n;
    const idxIvct = Math.floor((tm.pulmonaryOpenS - 0.01) / dt);
    const idxIvrt = Math.floor((0.5 * (tm.pulmonaryCloseS + tm.tricuspidOpenS)) / dt);
    const idxAfterTvOpen = Math.floor((tm.tricuspidOpenS + 0.015) / dt);
    assert.ok(baseTr.velocityMps[idxIvct]! > 0.5, `Expected TR flow during RV IVCT, got ${baseTr.velocityMps[idxIvct]}`);
    assert.ok(baseTr.velocityMps[idxIvrt]! > 0.5, `Expected TR flow during RV IVRT, got ${baseTr.velocityMps[idxIvrt]}`);
    assert.equal(baseTr.velocityMps[idxAfterTvOpen], 0, 'TR must cease once tricuspid valve opens');
    let peakV = 0;
    for (let i = 0; i < baseTr.velocityMps.length; i++) peakV = Math.max(peakV, baseTr.velocityMps[i]!);
    assert.ok(Math.abs(peakV - baseTr.vmaxMps) < 0.02, `TR peak (${peakV}) must match Bernoulli vmax (${baseTr.vmaxMps})`);

    // 2. Flow field uses tables.tvEffectiveAreaCm2 directly, not mvEffectiveAreaCm2 * 1.35 (independent of MR)
    const mrCase = loadCaseById('mvp-primary-mr');
    const mrModels = buildCaseModels(mrCase, REST_PATIENT);
    const mrFlow = buildFlowParams(mrCase, mrModels.heart, mrModels.tables, mrModels.thorax);
    assert.equal(mrFlow.tvAreaCm2, mrModels.tables.tvEffectiveAreaCm2);
    assert.ok(
      Math.abs(mrFlow.tvAreaCm2 - mrModels.tables.mvEffectiveAreaCm2 * 1.35) > 2.0,
      'Severe MR inflates MV flow area; TV flow area must stay decoupled on its own right-heart balance',
    );

    // 3. RA reservoir depends on ra.volumeMl, never la.volumeMl
    const normal = loadCaseById('normal-excellent-window');
    const baseRa = heartAnchors(createHeartModel(normal.anatomy, normal.physiology, undefined, normal.seed)).raReservoir;
    const bigLa = heartAnchors(
      createHeartModel(
        { ...normal.anatomy, la: { ...normal.anatomy.la, volumeMl: 120 } },
        normal.physiology,
        undefined,
        normal.seed,
      ),
    ).raReservoir;
    const bigRa = heartAnchors(
      createHeartModel(
        { ...normal.anatomy, ra: { ...normal.anatomy.ra, volumeMl: 110 } },
        normal.physiology,
        undefined,
        normal.seed,
      ),
    ).raReservoir;
    assert.equal(bigLa, baseRa, 'Changing LA volume must not alter RA reservoir');
    assert.ok(bigRa > baseRa + 0.05, `Dilating RA volume must raise RA reservoir (${baseRa} -> ${bigRa})`);
  });

  it('attenuates tamponade RV collapse during both held and tidal inspiration', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');
    const { heart, tables } = buildCaseModels(c, REST_PATIENT);
    const held = buildCaseModels(c, { ...REST_PATIENT, respiration: 'inspiration' });
    const t = tables.timings.mitralOpenS + 0.02;
    const phase = t / tables.rrS;
    const endExpiration = computeHeartPose(heart, cycleStateAt(tables, phase)).rvCollapse;
    const endInspiration = computeHeartPose(held.heart, cycleStateAt(held.tables, phase)).rvCollapse;
    assert.ok(endInspiration > 0 && endInspiration < endExpiration);
    for (const [time, expected] of [[0, endExpiration], [BREATH_PERIOD_S * INSPIRATION_FRACTION, endInspiration]] as const) {
      const ivcBreath = { startS: time - t, maxCollapse: c.anatomy.ivc.collapsePct / 100 };
      const state = cycleStateAt({ ...tables, ivcBreath }, phase);
      assert.ok(state.mvOpen > 0);
      assert.ok(Math.abs(computeHeartPose(heart, state).rvCollapse - expected) < 1e-8);
    }
  });

  it('drives tricuspid excursion (rvLongitudinal / TAPSE) from RV volume in free-breathing and AF without inspiratory collapse', () => {
    // 1. Tamponade inspiration: RV SV rises (50 -> 60 mL) while LV SV drops; TAPSE must NOT collapse with LV contraction
    const tamp = loadCaseById('pericardial-effusion-tamponade');
    const tampRr = 60 / tamp.rhythm.heartRateBpm;
    const tampNom = buildBeatTables(tampRr, tamp.physiology, tamp.rhythm, tamp.hemodynamics, {
      outflow: caseOutflow(tamp),
    });
    let prevTamp = tampNom;
    let sawRvSurge = false;
    for (let b = 0; b < 10; b++) {
      const bt = buildChainedBeatTables(
        tamp,
        { beatIndex: b, rrS: tampRr, previousRrS: tampRr, timeInBeatS: 0, phase: 0, timeS: b * tampRr },
        b * tampRr,
        true,
        prevTamp,
        tampNom,
      );
      if (bt.pulmonaryStrokeVolumeMl > tampNom.pulmonaryStrokeVolumeMl * 1.15) sawRvSurge = true;
      let rvMin = Infinity,
        rvMax = -Infinity,
        sPrimePeak = 0;
      for (let i = 0; i < bt.n; i++) {
        rvMin = Math.min(rvMin, bt.rvLongitudinal[i]!);
        rvMax = Math.max(rvMax, bt.rvLongitudinal[i]!);
        sPrimePeak = Math.max(sPrimePeak, bt.rvLongitudinalVelocity[i]! * tamp.physiology.tapseCm);
      }
      const tapseCm = (rvMax - rvMin) * tamp.physiology.tapseCm;
      assert.ok(
        tapseCm >= tamp.physiology.tapseCm * 0.94,
        `Tamponade beat ${b} (pvSV=${bt.pulmonaryStrokeVolumeMl.toFixed(1)} mL) collapsed TAPSE to ${tapseCm.toFixed(2)} cm`,
      );
      assert.ok(
        bt.endRvLongitudinal < 0.16,
        `Tamponade beat ${b} left excessive endRvLongitudinal=${bt.endRvLongitudinal.toFixed(3)}`,
      );
      assert.ok(
        Math.abs(sPrimePeak - tamp.physiology.sPrimeTricuspidCmps) / tamp.physiology.sPrimeTricuspidCmps < 0.03,
        `Tamponade beat ${b} RV S′ ${sPrimePeak.toFixed(2)} vs declared ${tamp.physiology.sPrimeTricuspidCmps}`,
      );
      prevTamp = bt;
    }
    assert.ok(sawRvSurge, 'Expected inspiratory RV stroke volume augmentation (>15%) in tamponade');

    // 1b. Independent RV diastolic solver keeps tricuspid TDI e′/a′ physiological across 18 chained free-breathing beats
    // (no e′ explosion > 20 cm/s on tamponade/normal/AR and no a′ collapse to ~1 cm/s on MS/HFrEF).
    for (const id of [
      'pericardial-effusion-tamponade',
      'normal-excellent-window',
      'mitral-stenosis-severe',
      'hfref-severe-mr',
      'aortic-regurgitation-severe',
    ] as const) {
      const c = loadCaseById(id);
      const nom = buildBeatTables(60 / c.rhythm.heartRateBpm, c.physiology, c.rhythm, c.hemodynamics, {
        outflow: caseOutflow(c),
      });
      const clk = new CardiacClock(c.rhythm, c.seed);
      let prev = nom;
      let timeS = 0;
      const expectedRvEPrime = (c.physiology.tapseCm / c.physiology.mapseCm) * c.physiology.ePrimeSeptalCmps;
      for (let b = 0; b < 18; b++) {
        const cur = clk.current;
        const bt = buildChainedBeatTables(c, cur, timeS, true, prev, nom);
        const dt = bt.rrS / bt.n;
        const tm = bt.timings;
        const earlyEnd = tm.hasAWave ? tm.aStartS : bt.rrS;
        let rvMin = Infinity,
          rvMax = -Infinity,
          sPeak = 0,
          ePeak = 0,
          aPeak = 0;
        for (let i = 0; i < bt.n; i++) {
          const t = (i + 0.5) * dt;
          const l = bt.rvLongitudinal[i]!;
          rvMin = Math.min(rvMin, l);
          rvMax = Math.max(rvMax, l);
          const v = bt.rvLongitudinalVelocity[i]! * c.physiology.tapseCm;
          if (t >= tm.pulmonaryOpenS && t <= tm.pulmonaryCloseS) sPeak = Math.max(sPeak, v);
          if (t >= tm.tricuspidOpenS && t <= earlyEnd) ePeak = Math.max(ePeak, -v);
          if (tm.hasAWave && t >= tm.aStartS && t <= tm.aEndS) aPeak = Math.max(aPeak, -v);
        }
        assert.ok(rvMin >= -1e-4 && rvMax <= 1.001, `${id} b=${b}: rvLongitudinal out of [0,1] (${rvMin}..${rvMax})`);
        assert.ok(
          (rvMax - rvMin) * c.physiology.tapseCm >= c.physiology.tapseCm * 0.94,
          `${id} b=${b}: TAPSE excursion ${((rvMax - rvMin) * c.physiology.tapseCm).toFixed(2)} cm collapsed`,
        );
        assert.ok(
          Math.abs(sPeak - c.physiology.sPrimeTricuspidCmps) / c.physiology.sPrimeTricuspidCmps < 0.03,
          `${id} b=${b}: RV S′ ${sPeak.toFixed(2)} vs ${c.physiology.sPrimeTricuspidCmps}`,
        );
        assert.ok(
          ePeak <= 20 && Math.abs(ePeak - expectedRvEPrime) / expectedRvEPrime < 0.12,
          `${id} b=${b}: RV e′ ${ePeak.toFixed(2)} cm/s out of physiological range (target ${expectedRvEPrime.toFixed(2)})`,
        );
        assert.ok(
          aPeak >= 3.5 && aPeak <= 20,
          `${id} b=${b}: RV a′ ${aPeak.toFixed(2)} cm/s collapsed or exploded`,
        );
        prev = bt;
        clk.advance(cur.rrS);
        timeS += cur.rrS;
      }
    }

    // 2. All 10 cases under free-breathing preserve TAPSE within 5% across full respiratory cycles
    for (const { id } of CASE_INPUTS) {
      const c = loadCaseById(id);
      const rrS = 60 / c.rhythm.heartRateBpm;
      const nom = buildBeatTables(rrS, c.physiology, c.rhythm, c.hemodynamics, {
        outflow: caseOutflow(c),
      });
      let prev = nom;
      for (let b = 0; b < 8; b++) {
        const bt = buildChainedBeatTables(
          c,
          { beatIndex: b, rrS, previousRrS: rrS, timeInBeatS: 0, phase: 0, timeS: b * rrS },
          b * rrS,
          true,
          prev,
          nom,
        );
        let rvMin = Infinity,
          rvMax = -Infinity;
        for (let i = 0; i < bt.n; i++) {
          rvMin = Math.min(rvMin, bt.rvLongitudinal[i]!);
          rvMax = Math.max(rvMax, bt.rvLongitudinal[i]!);
        }
        const spanCm = (rvMax - rvMin) * c.physiology.tapseCm;
        const errPct = (Math.abs(spanCm - c.physiology.tapseCm) / c.physiology.tapseCm) * 100;
        assert.ok(
          errPct <= 5,
          `${id} beat ${b}: free-breathing rvLongitudinal excursion ${spanCm.toFixed(2)} vs ${c.physiology.tapseCm} cm`,
        );
        prev = bt;
      }
    }

    // 3. AF chained beats preserve finite smooth RV longitudinal motion and Starling modulation
    const af = makeAfTestCase();
    const nomAf = buildBeatTables(60 / af.rhythm.heartRateBpm, af.physiology, af.rhythm, af.hemodynamics, {
      outflow: caseOutflow(af),
    });
    const clock = new CardiacClock(af.rhythm, af.seed);
    let prevAf = nomAf;
    let tAf = 0;
    const afSpans: number[] = [];
    for (let b = 0; b < 6; b++) {
      const cur = clock.current;
      const bt = buildChainedBeatTables(af, cur, tAf, false, prevAf, nomAf);
      let rvMin = Infinity,
        rvMax = -Infinity;
      for (let i = 0; i < bt.n; i++) {
        rvMin = Math.min(rvMin, bt.rvLongitudinal[i]!);
        rvMax = Math.max(rvMax, bt.rvLongitudinal[i]!);
      }
      const span = (rvMax - rvMin) * af.physiology.tapseCm;
      assert.ok(Number.isFinite(span) && span > 1.2 && span <= af.physiology.tapseCm * 1.05);
      afSpans.push(span);
      prevAf = bt;
      clock.advance(cur.rrS);
      tAf += cur.rrS;
    }
    assert.ok(Math.max(...afSpans) > Math.min(...afSpans), 'AF RV longitudinal excursion should vary with RR');
  });
});
