import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { DEFAULT_SPECTRAL } from '@/simulator/doppler/spectral/spectrum';
import {
  COLOR_BLEND,
  COLOR_DARK_CHROMA_BOOST,
  COLOR_EDGE_W_HI,
  COLOR_EDGE_W_LO,
  COLOR_VEL_ALPHA_BASE,
  COLOR_VEL_ALPHA_HI,
  COLOR_VEL_ALPHA_LO,
  colorMap,
} from '@/simulator/renderer/postprocess/colorMap';
import { GLSL_PRESENT_FRAG } from '@/simulator/renderer/gpu/glslImage';
import { buildFlowParams, sampleFlow, sampleTrFlow, type FlowSample } from '../flow-primitives/flowField';
import { inflowJet, inflowAxial } from '../flow-primitives/jetProfiles';
import { jetVelocityEddy } from '../flow-primitives/regurgitantJets';
import { colorBoxForView, DEFAULT_COLOR, overlayColorField, type ColorSettings } from './colorDoppler';
import type { ScanLut } from '@/simulator/renderer/scanConvert';

test('R76.1: laminar Color feathering softens slow post-wall-filter borders while turbKeep preserves turbulent mosaic zero-crossings', () => {
  // Velocity feathering window must span real post-wall-filter laminar speeds (0.20..0.38 m/s at 0.66 m/s Nyquist)
  assert.ok(COLOR_VEL_ALPHA_HI >= 0.50, `COLOR_VEL_ALPHA_HI=${COLOR_VEL_ALPHA_HI} must cover post-wall-filter speeds`);
  assert.ok(COLOR_VEL_ALPHA_BASE <= 0.40, `COLOR_VEL_ALPHA_BASE=${COLOR_VEL_ALPHA_BASE} must dissolve slow laminar rims`);
  assert.ok(COLOR_EDGE_W_HI >= 0.90 && COLOR_EDGE_W_LO <= 0.16);
  assert.match(GLSL_PRESENT_FRAG, /mix\(velAlphaRaw, 1\.0, smoothstep\(0\.18, 0\.45, vari\)\)/);

  // Two-pixel LUT: pixel 0 = slow laminar edge (v=0.22 m/s, var=0.02), pixel 1 = turbulent zero-crossing (v=0.22 m/s, var=0.65)
  const lut: ScanLut = {
    key: 'r76-test',
    lines: 2,
    samples: 2,
    idx: new Int32Array([0, 1]),
    inPix: new Int32Array([0, 1]),
    inIdx: new Int32Array([0, 1]),
    inWl: new Uint16Array([0, 0]),
    inWs: new Uint16Array([0, 0]),
    inDl: new Uint8Array([0, 0]),
    inDs: new Uint8Array([0, 0]),
    wl: new Float32Array([0, 0]),
    ws: new Float32Array([0, 0]),
    li: new Int16Array([0, 0]),
    si: new Int16Array([0, 1]),
    rCm: new Float32Array([6, 6]),
    theta: new Float32Array([0, 0]),
    edgeCov: new Uint8Array([31, 31]),
  };
  const cfg: ColorSettings = {
    ...DEFAULT_COLOR,
    scaleMps: 0.66,
    boxRMinCm: 1,
    boxRMaxCm: 15,
    boxThetaMinRad: -0.5,
    boxThetaMaxRad: 0.5,
  };
  const vel = new Float32Array([0.22, 0.22, 0.22, 0.22]);
  const vari = new Float32Array([0.02, 0.65, 0.02, 0.65]);
  const pow = new Float32Array([0.95, 0.95, 0.95, 0.95]);
  const rgba = new Uint8ClampedArray([10, 10, 10, 255, 10, 10, 10, 255]);
  overlayColorField(rgba, lut, vel, vari, cfg, pow, 'gray');

  const lamPure: [number, number, number] = [0, 0, 0];
  colorMap(0.22, cfg.scaleMps, 0.02, true, lamPure, 0, 'vivid');
  const fullAlpha = COLOR_BLEND + COLOR_DARK_CHROMA_BOOST;
  const unfeatheredLamR = Math.round(lamPure[0] * fullAlpha + 10 * (1 - fullAlpha));
  assert.ok(
    rgba[0]! < unfeatheredLamR - 25,
    `slow laminar border R=${rgba[0]} should feather markedly below unfeathered ${unfeatheredLamR}`,
  );
  // Turbulent mosaic at the same low aliased speed must retain high opacity via turbKeep
  const turbPure: [number, number, number] = [0, 0, 0];
  colorMap(0.22, cfg.scaleMps, 0.65, true, turbPure, 0, 'vivid');
  const expectedTurbG = Math.round(turbPure[1] * fullAlpha + 10 * (1 - fullAlpha));
  assert.ok(
    Math.abs(rgba[5]! - expectedTurbG) <= 2,
    `turbulent mosaic G=${rgba[5]} must preserve full opacity (expected ${expectedTurbG})`,
  );
});

test('R76.2: inflowJet organic off-axis margin ripple keeps centerline PW E/A/Vp velocity 100% invariant', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);
  const peakEPhase = (tables.timings.mitralOpenS + tables.timings.eAccelS) / tables.rrS;
  const outCenter: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  const area = flow.mvAreaCm2;
  const r = flow.mvR * 1.05;
  const qPeak = sampleTable(tables.mitralFlowMlps, peakEPhase);
  inflowJet(
    tables,
    tables.mitralFlowMlps,
    peakEPhase,
    60,
    0,
    0,
    1.2,
    r,
    area,
    (zr) => inflowAxial(zr, heart.lv.lengthCm, false),
    0.04,
    outCenter,
  );
  const expectedCenter = (qPeak / area / 100) * inflowAxial(1.2, heart.lv.lengthCm, false);
  assert.ok(
    Math.abs(outCenter.vz - expectedCenter) < 1e-6,
    `centerline mitral E velocity drifted: ${outCenter.vz} vs ${expectedCenter}`,
  );
  // Off-axis distal margin (zr=2.2 cm, rho=0.9*r) varies gently with azimuth (non-circular organic contour)
  const speeds: number[] = [];
  for (let k = 0; k < 8; k++) {
    const a = (k * Math.PI) / 4;
    const sample: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    inflowJet(
      tables,
      tables.mitralFlowMlps,
      peakEPhase,
      60,
      Math.cos(a) * r * 0.9,
      Math.sin(a) * r * 0.9,
      2.2,
      r,
      area,
      (zr) => inflowAxial(zr, heart.lv.lengthCm, false),
      0.04,
      sample,
    );
    speeds.push(sample.vz);
  }
  const spread = Math.max(...speeds) - Math.min(...speeds);
  assert.ok(spread > 0.015, `expected subtle azimuthal variation on distal inflow margin, got spread=${spread.toFixed(4)}`);
});

test('R76.3: severe AR PLAX jet stays continuous across diastolic mitral-inflow collision and keeps developed core mixing', () => {
  const c = loadCaseById('aortic-regurgitation-severe');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const ctrl = canonicalControl(getViewTarget('plax'), heart, thorax);
  const box = colorBoxForView('plax', 16, (80 * Math.PI) / 180);
  const core = new SimulatorCore(
    c,
    {
      probe: ctrl,
      patient: REST_PATIENT,
      settings: { ...DEFAULT_ACQUISITION, depthCm: 16 },
      modality: 'color',
      frozen: false,
      cineOffset: 0,
      color: { ...DEFAULT_COLOR, ...box },
      spectral: { ...DEFAULT_SPECTRAL },
      cursorThetaRad: 0,
      gateDepthCm: 8,
      quality: 'medium',
      display: { width: 640, height: 480 },
      rendererBackend: 'procedural',
      anatomy: 'analytic',
      artifactOverrides: null,
      needSegments: false,
      needStructure: true,
    },
    { createGpu: () => ({ renderer: null, reason: 'test-cpu' }) },
  );

  let diastolicChecks = 0;
  let continuousChecks = 0;
  for (let i = 0; i < 65; i++) {
    const out = core.step(1 / 30);
    const f = core.lastFrame;
    const cf = core.lastColorField.field;
    if (!out || !f || !cf) continue;
    const ph = core.currentPhase;
    if (ph < 0.50 || ph > 0.93) continue;
    const S = f.spec.samples;
    const L = f.spec.lines;
    const l0 = Math.floor(L * 0.45);
    const l1 = Math.floor(L * 0.78);
    let maxZeroGap = 0;
    let curGap = 0;
    let started = false;
    let activeLines = 0;
    for (let li = l0; li <= l1; li++) {
      let has = false;
      for (let si = Math.floor(S * 0.42); si <= Math.floor(S * 0.68); si++) {
        if (cf.vel[li * S + si] === cf.vel[li * S + si]) {
          has = true;
          break;
        }
      }
      if (has) {
        activeLines++;
        if (started && curGap > maxZeroGap) maxZeroGap = curGap;
        curGap = 0;
        started = true;
      } else if (started) {
        curGap++;
      }
    }
    if (activeLines >= 10) {
      diastolicChecks++;
      if (maxZeroGap <= 2) continuousChecks++;
    }
  }
  core.dispose();
  assert.ok(diastolicChecks >= 3, `expected >= 3 diastolic AR color frames, got ${diastolicChecks}`);
  assert.equal(
    continuousChecks,
    diastolicChecks,
    `AR PLAX jet must stay continuous without multi-line mid-jet dropout (${continuousChecks}/${diastolicChecks})`,
  );
});

test('R76.4: significant TR carries developed core spectral broadening in RA while keeping VC/RV laminar and multi-mode eddy bounded', () => {
  const ph = loadCaseById('pulmonary-hypertension-rv');
  const { heart, thorax, tables } = buildCaseModels(ph, REST_PATIENT);
  const flow = buildFlowParams(ph, heart, tables, thorax);
  const sysPhase = 0.22;
  const hp = computeHeartPose(heart, cycleStateAt(tables, sysPhase));
  const ox = hp.valves?.tv ? hp.valves.tv.cx : flow.tvCenter.x;
  const oy = flow.tvCenter.y;
  const oz = flow.tvCenter.z + hp.tvZ + 0.3;

  // On centerline 1.5 cm into RA (developed turbulent core): non-zero mixingWidthMps breaks horizontal zebra bands
  const raCore: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  sampleTrFlow(flow, tables, hp, sysPhase, ox + 0.15, oy, oz - 1.5, raCore, undefined, Structure.RaCavity);
  assert.equal(raCore.present, 1);
  assert.ok((raCore.mixingWidthMps ?? 0) > 0.12, `expected RA core mixingWidthMps > 0.12, got ${raCore.mixingWidthMps}`);

  // Inside RV tenting pocket (RvCavity): stays strictly laminar with zero artificial core broadening
  const rvNeck: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  sampleTrFlow(flow, tables, hp, sysPhase, ox, oy, oz - 0.1, rvNeck, undefined, Structure.RvCavity);
  assert.ok(rvNeck.dispersion <= 0.081, `RvCavity TR pocket must stay laminar (disp=${rvNeck.dispersion})`);
  assert.equal(rvNeck.mixingWidthMps ?? 0, 0);

  // Multi-mode jetVelocityEddy stays strictly bounded in [-1, 1] with zero azimuthal mean
  let azSum = 0;
  for (let k = 0; k < 60; k++) {
    const phi = (2 * Math.PI * k) / 60;
    const e = jetVelocityEddy(2.1, 0.24, phi, 0.55);
    assert.ok(Math.abs(e) <= 1.0001, `jetVelocityEddy out of [-1, 1]: ${e}`);
    azSum += e;
  }
  assert.ok(Math.abs(azSum / 60) < 1e-6, `jetVelocityEddy must have zero azimuthal mean, got ${azSum / 60}`);

  // Also check sampleFlow blood check stays clean
  const sCheck: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  sampleFlow(flow, tables, hp, sysPhase, ox, oy, oz - 1.5, sCheck, Structure.RaCavity);
  assert.equal(sCheck.present, 1);
  assert.equal(Tissue.Blood >= 0, true);
});
