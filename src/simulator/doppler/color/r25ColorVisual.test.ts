import test from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, heartAnchors } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import {
  ColorFieldDriver,
  HeartFrameBeam,
  sampleColorFlowBox,
  type ColorSamplingInput,
  type ColorUpdateContext,
} from '@/simulator/core/colorFieldDriver';
import {
  buildFlowParams,
  sampleFlow,
  type FlowFieldParams,
  type FlowSample,
} from '@/simulator/doppler/flow-primitives/flowField';
import { mitralRegurgitantOrigin } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { pulsedAcquisition } from '@/simulator/renderer/pulseTiming';
import {
  allocColorField,
  colorBoxForView,
  computeColorField,
  DEFAULT_COLOR,
  VIEW_COLOR_BOX_PRESETS,
  type ColorSettings,
} from './colorDoppler';
import { computeDopplerBoxBounds } from '@/simulator/renderer/gpu/deferredDoppler';
import { beamFrameFromPose, poseFromControl, type BeamFrame, type ProbeControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import {
  allocPolarFrame,
  CALIBRATED_SPEC,
  DEFAULT_ACQUISITION,
  type PolarFrame,
  type Scene,
} from '@/simulator/renderer/types';
import { focusMitralRegurgitation } from '@/simulator/windows/mitralRegurgitationFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

interface RenderedColorView {
  caseDef: ReturnType<typeof loadCaseById>;
  models: ReturnType<typeof buildCaseModels>;
  flow: FlowFieldParams;
  ctrl: ProbeControl;
  beam: BeamFrame;
  scene: Scene;
  frame: PolarFrame;
  color: ColorSettings;
  vel: Float32Array;
  variance: Float32Array;
  power: Float32Array;
}

const renderer = new ProceduralSliceRenderer();
const SPEC = CALIBRATED_SPEC;

function renderCanonicalColor(
  caseId: string,
  viewId: string,
  phase: number,
  overrideCtrl?: (
    base: ProbeControl,
    models: ReturnType<typeof buildCaseModels>,
    flow: FlowFieldParams,
  ) => ProbeControl,
  colorOverrides?: Partial<ColorSettings>,
): RenderedColorView {
  const caseDef = loadCaseById(caseId);
  const models = buildCaseModels(caseDef, REST_PATIENT);
  const flow = buildFlowParams(caseDef, models.heart, models.tables, models.thorax);
  const baseCtrl = canonicalControl(getViewTarget(viewId), models.heart, models.thorax);
  const ctrl = overrideCtrl ? overrideCtrl(baseCtrl, models, flow) : baseCtrl;
  const beam = beamFrameFromPose(poseFromControl(models.thorax, ctrl));
  const hp = computeHeartPose(models.heart, cycleStateAt(models.tables, phase, flow.flowPeaks));
  const scene: Scene = {
    heart: models.heart,
    thorax: models.thorax,
    heartPose: hp,
    physics: scenePhysicsFor(caseDef, DEFAULT_ACQUISITION),
  };
  const frame = allocPolarFrame(SPEC);
  renderer.render(scene, beam, SPEC, phase, frame);

  const box = colorBoxForView(viewId, SPEC.depthCm, SPEC.sectorRad);
  const color: ColorSettings = { ...DEFAULT_COLOR, ...box, persistence: 0, ...colorOverrides };
  const driver = new ColorFieldDriver();
  driver.resize(SPEC.lines * SPEC.samples);
  const ctx: ColorUpdateContext = {
    frame,
    scene,
    heart: models.heart,
    flow,
    tables: models.tables,
    beam,
    spec: SPEC,
    phase,
    probe: ctrl,
    color,
    frequencyMHz: DEFAULT_ACQUISITION.frequencyMHz,
    harmonics: DEFAULT_ACQUISITION.harmonics,
    modelVersion: 1,
    timeS: 0,
    frameIntervalS: 1 / 30,
    seed: caseDef.seed,
  };
  const stepped = driver.step(ctx);
  return {
    caseDef,
    models,
    flow,
    ctrl,
    beam,
    scene,
    frame,
    color,
    vel: stepped.vel!,
    variance: stepped.variance!,
    power: stepped.power!,
  };
}

test('R25 #1: PLAX Color ROI box preserves 0.68 m/s Nyquist, covers 100% of LA & MVP Coanda jet, and frames MS jet', () => {
  assert.deepEqual(VIEW_COLOR_BOX_PRESETS.plax, {
    boxRMinCm: 4.2,
    boxRMaxCm: 13.8,
    boxThetaMinRad: -0.38,
    boxThetaMaxRad: 0.64,
  });

  const sectorRad = (80 * Math.PI) / 180;
  const box = colorBoxForView('plax', 16, sectorRad);
  assert.deepEqual(box, VIEW_COLOR_BOX_PRESETS.plax, 'PLAX ROI preset must fit cleanly inside 80° sector without clipping');
  const acq = pulsedAcquisition(box.boxRMaxCm, 2.5, DEFAULT_COLOR.scaleMps);
  assert.equal(acq.scaleMps, 0.68, `PLAX boxRMaxCm=${box.boxRMaxCm} must preserve 0.68 m/s Nyquist`);

  // MVP primary MR PLAX @0.22: 100% LA coverage and bold anterior-wall eccentric Coanda jet
  const mvp = renderCanonicalColor('mvp-primary-mr', 'plax', 0.22);
  const dr = SPEC.depthCm / SPEC.samples;
  const half = SPEC.sectorRad / 2;
  let laTotal = 0;
  let laInBox = 0;
  let laColored = 0;
  for (let li = 0; li < SPEC.lines; li++) {
    const theta = -half + ((li + 0.5) / SPEC.lines) * SPEC.sectorRad;
    for (let si = 0; si < SPEC.samples; si++) {
      const idx = li * SPEC.samples + si;
      if (mvp.frame.tissue[idx] !== Tissue.Blood || mvp.frame.structure[idx] !== Structure.LaCavity) continue;
      const r = (si + 0.5) * dr;
      laTotal++;
      if (
        r >= box.boxRMinCm &&
        r <= box.boxRMaxCm &&
        theta >= box.boxThetaMinRad &&
        theta <= box.boxThetaMaxRad
      ) {
        laInBox++;
      }
      if (Number.isFinite(mvp.vel[idx]!)) laColored++;
    }
  }
  assert.ok(laTotal > 1000);
  assert.equal(laInBox, laTotal, `Expected 100% of PLAX LaCavity inside ROI box, got ${laInBox}/${laTotal}`);
  assert.ok(laColored >= 800, `Expected bold PLAX eccentric Coanda MR jet (>= 800 px), got ${laColored}`);

  // Rheumatic severe MS PLAX @0.65: 100% LA coverage + well-framed distal LV candle-flame jet
  const ms = renderCanonicalColor('mitral-stenosis-severe', 'plax', 0.65);
  const hb = new HeartFrameBeam(ms.models.heart, ms.beam, SPEC);
  const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  let msLaTotal = 0;
  let msLaInBox = 0;
  let msJetTotal = 0;
  let msJetInBox = 0;
  for (let li = 0; li < SPEC.lines; li++) {
    const theta = -half + ((li + 0.5) / SPEC.lines) * SPEC.sectorRad;
    hb.line(li);
    for (let si = 0; si < SPEC.samples; si++) {
      const idx = li * SPEC.samples + si;
      if (ms.frame.tissue[idx] !== Tissue.Blood) continue;
      const st = ms.frame.structure[idx]!;
      const r = (si + 0.5) * dr;
      const inBox =
        r >= box.boxRMinCm &&
        r <= box.boxRMaxCm &&
        theta >= box.boxThetaMinRad &&
        theta <= box.boxThetaMaxRad;
      if (st === Structure.LaCavity) {
        msLaTotal++;
        if (inBox) msLaInBox++;
      } else if (st === Structure.LvCavity) {
        sampleFlow(
          ms.flow,
          ms.models.tables,
          ms.scene.heartPose,
          0.65,
          hb.ox + hb.dx * r,
          hb.oy + hb.dy * r,
          hb.oz + hb.dz * r,
          fs,
          st,
        );
        if (fs.present && Math.hypot(fs.vx, fs.vy, fs.vz) >= 1.0) {
          msJetTotal++;
          if (inBox) msJetInBox++;
        }
      }
    }
  }
  assert.equal(msLaInBox, msLaTotal, `Expected 100% MS PLAX LaCavity inside ROI box, got ${msLaInBox}/${msLaTotal}`);
  assert.ok(msJetTotal > 500 && msJetInBox / msJetTotal >= 0.72, `Expected distal MS jet framed in PLAX box, got ${msJetInBox}/${msJetTotal}`);
});

test('R25 #2a: MR elevational slice closes canonical A4C coaptation black gap and preserves laminar LV PISA', () => {
  const dr = SPEC.depthCm / SPEC.samples;

  for (const cfg of [
    { caseId: 'mvp-primary-mr', maxLaGapCm: 0.1, minLvPisaPx: 100, minLaJetPx: 1000, requireContinuous: true },
    { caseId: 'hfref-severe-mr', maxLaGapCm: 0.12, minLvPisaPx: 5, minLaJetPx: 500, requireContinuous: false },
  ] as const) {
    const view = renderCanonicalColor(cfg.caseId, 'a4c', 0.22);
    const hb = new HeartFrameBeam(view.models.heart, view.beam, SPEC);
    const orig = mitralRegurgitantOrigin(view.flow, view.scene.heartPose);

    // Check raw sampleColorFlowBox dispersion in LvCavity (must stay laminar <= 0.10)
    const bnd = computeDopplerBoxBounds(SPEC, view.color);
    const nBox = bnd.boxW * bnd.boxH;
    const raw = new Float32Array(nBox * 4);
    const disp = new Float32Array(nBox);
    const vPerp = new Float32Array(nBox);
    const phases = new Float64Array(bnd.boxH).fill(0.22);
    sampleColorFlowBox(
      {
        frame: view.frame,
        scene: view.scene,
        heart: view.models.heart,
        flow: view.flow,
        tables: view.models.tables,
        beam: view.beam,
        spec: SPEC,
        phase: 0.22,
        color: view.color,
      },
      bnd,
      0,
      phases,
      raw,
      undefined,
      { disp, vPerp },
    );

    let laBloodMinR = Infinity;
    let laColMinR = Infinity;
    let laColPx = 0;
    let lvPisaMaxR = -Infinity;
    let lvPisaPx = 0;
    let lvMaxDisp = 0;

    for (let li = bnd.liMin; li <= bnd.liMax; li++) {
      hb.line(li);
      for (let si = bnd.siMin; si <= bnd.siMax; si++) {
        const idx = li * SPEC.samples + si;
        if (view.frame.tissue[idx] !== Tissue.Blood) continue;
        const st = view.frame.structure[idx]!;
        const r = (si + 0.5) * dr;
        const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
        if (st === Structure.LaCavity) {
          if (r < laBloodMinR) laBloodMinR = r;
          if (Number.isFinite(view.vel[idx]!)) {
            laColPx++;
            if (r < laColMinR) laColMinR = r;
          }
        } else if (st === Structure.LvCavity) {
          if (raw[g * 4 + 2]! > 0) {
            lvMaxDisp = Math.max(lvMaxDisp, disp[g]!);
          }
          const hx = hb.ox + hb.dx * r - view.scene.heartPose.swingX;
          const hy = hb.oy + hb.dy * r;
          const hz = hb.oz + hb.dz * r;
          if (Number.isFinite(view.vel[idx]!) && Math.hypot(hx - orig.x, hy - orig.y, hz - orig.z) < 2.2) {
            lvPisaPx++;
            if (r > lvPisaMaxR) lvPisaMaxR = r;
          }
        }
      }
    }

    const laGapCm = laColMinR - laBloodMinR;
    assert.ok(
      laGapCm <= cfg.maxLaGapCm,
      `${cfg.caseId} A4C: expected LA black gap <= ${cfg.maxLaGapCm} cm, got ${laGapCm.toFixed(2)} cm`,
    );
    assert.ok(
      lvPisaPx >= cfg.minLvPisaPx,
      `${cfg.caseId} A4C: expected visible LV PISA (>= ${cfg.minLvPisaPx} px), got ${lvPisaPx}`,
    );
    assert.ok(
      laColPx >= cfg.minLaJetPx,
      `${cfg.caseId} A4C: expected rich LA MR jet (>= ${cfg.minLaJetPx} px), got ${laColPx}`,
    );
    assert.ok(
      lvMaxDisp <= 0.1,
      `${cfg.caseId} A4C: LvCavity must stay strictly laminar (maxDisp <= 0.10), got ${lvMaxDisp.toFixed(3)}`,
    );
    if (cfg.requireContinuous) {
      const hourglassGapCm = laColMinR - lvPisaMaxR;
      assert.ok(
        hourglassGapCm <= 0.15,
        `${cfg.caseId} A4C: expected continuous LV PISA -> LA jet hourglass (<= 0.15 cm), got ${hourglassGapCm.toFixed(2)} cm`,
      );
    }
  }
});

test('R25 #2a: CPU/GPU 1:1 parity, zero non-MR & pre-SAM HOCM bleed, and zero on-plane focus-mr neck inflation', () => {
  // 1. HeartFrameBeam elevation normal is unit-length and orthogonal to every scanline
  const mvp = renderCanonicalColor('mvp-primary-mr', 'a4c', 0.22);
  const hb = new HeartFrameBeam(mvp.models.heart, mvp.beam, SPEC, mvp.color);
  assert.ok(Math.abs(Math.hypot(hb.nhx, hb.nhy, hb.nhz) - 1) < 1e-6);
  for (const li of [0, Math.floor(SPEC.lines / 2), SPEC.lines - 1]) {
    hb.line(li);
    const dot = hb.nhx * hb.dx + hb.nhy * hb.dy + hb.nhz * hb.dz;
    assert.ok(Math.abs(dot) < 1e-6, `Beam normal must be orthogonal to scanline ${li}, dot=${dot}`);
  }

  // 2. Exact 1:1 parity between CPU ColorFieldDriver (colorSampler) and GPU raw flow box (sampleColorFlowBox)
  const bnd = computeDopplerBoxBounds(SPEC, mvp.color);
  const nBox = bnd.boxW * bnd.boxH;
  const raw = new Float32Array(nBox * 4);
  const disp = new Float32Array(nBox);
  const vPerp = new Float32Array(nBox);
  const mixingWidth = new Float32Array(nBox);
  const phases = new Float64Array(bnd.boxH).fill(0.22);
  const samplingInput: ColorSamplingInput = {
    frame: mvp.frame,
    scene: mvp.scene,
    heart: mvp.models.heart,
    flow: mvp.flow,
    tables: mvp.models.tables,
    beam: mvp.beam,
    spec: SPEC,
    phase: 0.22,
    color: mvp.color,
  };
  sampleColorFlowBox(samplingInput, bnd, 0, phases, raw, undefined, { disp, vPerp, mixingWidth });
  const fromGpuBox = allocColorField(SPEC.lines * SPEC.samples);
  computeColorField(
    mvp.frame,
    mvp.color,
    null,
    (_idx, li, si, o) => {
      const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
      const off = g * 4;
      o.v = raw[off]!;
      o.present = raw[off + 2]!;
      o.vWall = raw[off + 3]!;
      o.disp = disp[g]!;
      o.vPerp = vPerp[g]!;
      o.mixingWidthMps = mixingWidth[g]!;
    },
    fromGpuBox,
    { frequencyMHz: DEFAULT_ACQUISITION.frequencyMHz, harmonics: DEFAULT_ACQUISITION.harmonics, signalPower: 1 },
    { realization: 0, seed: mvp.caseDef.seed },
  );
  let maxVelDiff = 0;
  let compared = 0;
  for (let i = 0; i < mvp.vel.length; i++) {
    const a = mvp.vel[i]!;
    const b = fromGpuBox.vel[i]!;
    assert.equal(Number.isFinite(a), Number.isFinite(b), `Mask mismatch at sample ${i}`);
    if (Number.isFinite(a)) {
      maxVelDiff = Math.max(maxVelDiff, Math.abs(a - b));
      compared++;
    }
  }
  assert.ok(compared > 1000 && maxVelDiff < 1e-5, `CPU vs GPU box parity failed: compared=${compared}, maxDiff=${maxVelDiff}`);

  // 3. Zero bleed on pre-SAM HOCM (@0.18) and non-MR normal heart (@0.22)
  for (const [caseId, viewId, phase] of [
    ['hocm-sam', 'plax', 0.18],
    ['hocm-sam', 'a4c', 0.18],
    ['normal-excellent-window', 'a4c', 0.22],
  ] as const) {
    const v = renderCanonicalColor(caseId, viewId, phase, undefined, { parallelReceive: false });
    assert.ok(sampleTable(v.models.tables.mrFlowMlps, phase) <= 1, `${caseId} @${phase} must have no systolic MR flow`);
    const b = computeDopplerBoxBounds(SPEC, v.color);
    const boxRaw = new Float32Array(b.boxW * b.boxH * 4);
    sampleColorFlowBox(
      {
        frame: v.frame,
        scene: v.scene,
        heart: v.models.heart,
        flow: v.flow,
        tables: v.models.tables,
        beam: v.beam,
        spec: SPEC,
        phase,
        color: v.color,
      },
      b,
      0,
      new Float64Array(b.boxH).fill(phase),
      boxRaw,
    );
    const beamH = new HeartFrameBeam(v.models.heart, v.beam, SPEC, v.color);
    const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    const dr = SPEC.depthCm / SPEC.samples;
    let laColored = 0;
    for (let li = b.liMin; li <= b.liMax; li++) {
      beamH.line(li);
      for (let si = b.siMin; si <= b.siMax; si++) {
        const idx = li * SPEC.samples + si;
        if (v.frame.tissue[idx] !== Tissue.Blood) continue;
        const st = v.frame.structure[idx]!;
        if (st === Structure.LaCavity && Number.isFinite(v.vel[idx]!)) laColored++;
        const r = (si + 0.5) * dr;
        sampleFlow(
          v.flow,
          v.models.tables,
          v.scene.heartPose,
          phase,
          beamH.ox + beamH.dx * r,
          beamH.oy + beamH.dy * r,
          beamH.oz + beamH.dz * r,
          fs,
          st,
        );
        const expectedV = fs.present ? -(fs.vx * beamH.ax + fs.vy * beamH.ay + fs.vz * beamH.az) : 0;
        const g = (li - b.liMin) * b.boxW + (si - b.siMin);
        assert.ok(
          Math.abs(boxRaw[g * 4]! - expectedV) < 1e-5,
          `${caseId} ${viewId} @${phase}: non-MR/pre-SAM sample diverged from on-plane sampleFlow`,
        );
      }
    }
    assert.equal(laColored, 0, `${caseId} ${viewId} @${phase}: expected 0 colored LA pixels, got ${laColored}`);
  }

  // 4. focus-mr on-plane views: zero artificial neck inflation
  for (const [caseId, viewId] of [
    ['mvp-primary-mr', 'plax'],
    ['hfref-severe-mr', 'a4c'],
  ] as const) {
    const focused = renderCanonicalColor(
      caseId,
      viewId,
      0.22,
      (base, m, fl) => focusMitralRegurgitation(base, m.heart, m.thorax, m.tables, fl),
      { parallelReceive: false },
    );
    const b = computeDopplerBoxBounds(SPEC, focused.color);
    const boxRaw = new Float32Array(b.boxW * b.boxH * 4);
    sampleColorFlowBox(
      {
        frame: focused.frame,
        scene: focused.scene,
        heart: focused.models.heart,
        flow: focused.flow,
        tables: focused.models.tables,
        beam: focused.beam,
        spec: SPEC,
        phase: 0.22,
        color: focused.color,
      },
      b,
      0,
      new Float64Array(b.boxH).fill(0.22),
      boxRaw,
    );
    const beamH = new HeartFrameBeam(focused.models.heart, focused.beam, SPEC, focused.color);
    const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    const dr = SPEC.depthCm / SPEC.samples;
    let neckTotal = 0;
    let neckInflated = 0;
    for (let li = b.liMin; li <= b.liMax; li++) {
      beamH.line(li);
      for (let si = b.siMin; si <= b.siMax; si++) {
        const idx = li * SPEC.samples + si;
        if (focused.frame.tissue[idx] !== Tissue.Blood) continue;
        const st = focused.frame.structure[idx]!;
        if (st !== Structure.LaCavity && st !== Structure.LvCavity) continue;
        const r = (si + 0.5) * dr;
        const hz = beamH.oz + beamH.dz * r;
        if (Math.abs(hz - focused.scene.heartPose.zAnn) >= 0.8) continue;
        sampleFlow(
          focused.flow,
          focused.models.tables,
          focused.scene.heartPose,
          0.22,
          beamH.ox + beamH.dx * r,
          beamH.oy + beamH.dy * r,
          hz,
          fs,
          st,
        );
        const g = (li - b.liMin) * b.boxW + (si - b.siMin);
        const boxPresent = boxRaw[g * 4 + 2]! > 0;
        if (!boxPresent && !fs.present) continue;
        neckTotal++;
        const planeV = fs.present ? -(fs.vx * beamH.ax + fs.vy * beamH.ay + fs.vz * beamH.az) : 0;
        if (Math.abs(boxRaw[g * 4]! - planeV) > 0.05) neckInflated++;
      }
    }
    assert.ok(neckTotal > 100);
    assert.equal(neckInflated, 0, `focus-mr ${caseId} ${viewId}: expected 0 inflated neck samples, got ${neckInflated}/${neckTotal}`);
  }
});

test('R25 #2b: Ostium-anchored SVC confluence removes false A4C RaCavity red blob while preserving SVC flow > 0.35 m/s', () => {
  // 1. Normal tubular SVC mid-segment systolic velocity stays > 0.35 m/s (~0.39 m/s)
  const normCase = loadCaseById('normal-excellent');
  const normModels = buildCaseModels(normCase, REST_PATIENT);
  const normFlow = buildFlowParams(normCase, normModels.heart, normModels.tables, normModels.thorax);
  const A = heartAnchors(normModels.heart);
  const tm = normModels.tables.timings;
  const phSys = (tm.pulmonaryOpenS + 0.5 * (tm.pulmonaryCloseS - tm.pulmonaryOpenS)) / normModels.tables.rrS;
  const hpSys = computeHeartPose(normModels.heart, cycleStateAt(normModels.tables, phSys, normFlow.flowPeaks));
  const svcMid = {
    x: 0.5 * (A.svcM.x + A.svcA.x),
    y: 0.5 * (A.svcM.y + A.svcA.y),
    z: 0.5 * (A.svcM.z + A.svcA.z),
  };
  const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  sampleFlow(normFlow, normModels.tables, hpSys, phSys, svcMid.x, svcMid.y, svcMid.z, fs, Structure.Svc);
  const svcMidSpeed = Math.hypot(fs.vx, fs.vy, fs.vz);
  assert.ok(
    fs.present === 1 && svcMidSpeed > 0.35 && svcMidSpeed < 0.45,
    `Expected normal tubular svcMid systolic speed in (0.35, 0.45) m/s, got ${svcMidSpeed.toFixed(3)} m/s`,
  );

  // 2. Canonical A4C @0.22 in normal-excellent-window: RaCavity RED === 0 while Structure.Svc still shows faint flow
  const normA4c = renderCanonicalColor('normal-excellent-window', 'a4c', 0.22);
  let normRaRed = 0;
  let normSvcCol = 0;
  for (let i = 0; i < normA4c.vel.length; i++) {
    if (normA4c.frame.tissue[i] !== Tissue.Blood) continue;
    const st = normA4c.frame.structure[i]!;
    const v = normA4c.vel[i]!;
    if (!Number.isFinite(v)) continue;
    if (st === Structure.RaCavity && v > 0) normRaRed++;
    if (st === Structure.Svc) normSvcCol++;
  }
  assert.equal(normRaRed, 0, `Expected 0 RED pixels in normal A4C RaCavity, got ${normRaRed}`);
  assert.ok(normSvcCol >= 5, `Expected realistic faint venous flow in Structure.Svc lumen, got ${normSvcCol} px`);

  // 3. Canonical A4C @0.22 in mvp-primary-mr: RaCavity SVC-roof RED === 0 while Structure.Svc still shows faint flow
  const mvpA4c = renderCanonicalColor('mvp-primary-mr', 'a4c', 0.22);
  const dr = SPEC.depthCm / SPEC.samples;
  let mvpRaRoofRed = 0;
  let mvpSvcCol = 0;
  for (let li = 0; li < SPEC.lines; li++) {
    for (let si = 0; si < SPEC.samples; si++) {
      const idx = li * SPEC.samples + si;
      if (mvpA4c.frame.tissue[idx] !== Tissue.Blood) continue;
      const st = mvpA4c.frame.structure[idx]!;
      const v = mvpA4c.vel[idx]!;
      if (!Number.isFinite(v)) continue;
      const r = (si + 0.5) * dr;
      if (st === Structure.RaCavity && v > 0 && r > 13.0) mvpRaRoofRed++;
      if (st === Structure.Svc) mvpSvcCol++;
    }
  }
  assert.equal(mvpRaRoofRed, 0, `Expected 0 SVC-roof RED pixels in MVP A4C RaCavity, got ${mvpRaRoofRed}`);
  assert.ok(mvpSvcCol >= 5, `Expected realistic faint venous flow in MVP Structure.Svc lumen, got ${mvpSvcCol} px`);
});
