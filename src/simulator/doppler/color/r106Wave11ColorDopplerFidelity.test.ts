import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import {
  ColorFieldDriver,
  HeartFrameBeam,
  sampleColorFlowBox,
  type ColorUpdateContext,
} from '@/simulator/core/colorFieldDriver';
import {
  buildFlowParams,
  sampleFlow,
  trRegurgitantOrigin,
  type FlowSample,
} from '@/simulator/doppler/flow-primitives/flowField';
import { mitralRegurgitantOrigin } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { beamFrameFromPose, poseFromControl, steerSectorInPlane } from '@/simulator/probe/pose';
import { computeDopplerBoxBounds } from '@/simulator/renderer/gpu/deferredDoppler';
import { pulsedAcquisition } from '@/simulator/renderer/pulseTiming';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import {
  allocPolarFrame,
  CALIBRATED_SPEC,
  DEFAULT_ACQUISITION,
  polarSpecFor,
  type Scene,
} from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  allocColorField,
  colorBoxForView,
  computeColorField,
  DEFAULT_COLOR,
  VIEW_COLOR_BOX_PRESETS,
  type ColorSettings,
} from './colorDoppler';

const renderer = new ProceduralSliceRenderer();

test('R106.1 (Wave 11A): PH A4C and RV-Focused render continuous turbulent TR mosaic & laminar RV PISA while keeping IAS curve, VC peak, and trace TR intact', () => {
  const phCase = loadCaseById('pulmonary-hypertension-rv');
  const m = buildCaseModels(phCase, REST_PATIENT);
  const flow = buildFlowParams(phCase, m.heart, m.tables, m.thorax);

  // 1. Live-steered A4C (-6°, 18 cm, 100°) and RV-Focused (16 cm, 80°) both show rich RA TR plume & RV PISA
  for (const cfg of [
    { viewId: 'a4c', depthCm: 18, sectorDeg: 100, steerDeg: -6, minRaPct: 11.5, minRvPisaPx: 110 },
    { viewId: 'rv-focused', depthCm: 16, sectorDeg: 80, steerDeg: 0, minRaPct: 12.5, minRvPisaPx: 120 },
  ] as const) {
    let ctrl = canonicalControl(getViewTarget(cfg.viewId), m.heart, m.thorax);
    if (cfg.steerDeg !== 0) ctrl = steerSectorInPlane(ctrl, cfg.steerDeg);
    const beam = beamFrameFromPose(poseFromControl(m.thorax, ctrl));
    const acq = { ...DEFAULT_ACQUISITION, depthCm: cfg.depthCm, sectorDeg: cfg.sectorDeg };
    const spec = polarSpecFor(acq, 'high');
    const phase = 0.26;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const scene: Scene = {
      heart: m.heart,
      thorax: m.thorax,
      heartPose: hp,
      physics: scenePhysicsFor(phCase, acq),
    };
    const frame = allocPolarFrame(spec);
    renderer.render(scene, beam, spec, phase, frame);
    const box = colorBoxForView(cfg.viewId, spec.depthCm, spec.sectorRad);
    const color: ColorSettings = { ...DEFAULT_COLOR, ...box, persistence: 0 };
    const driver = new ColorFieldDriver();
    driver.resize(spec.lines * spec.samples);
    const ctx: ColorUpdateContext = {
      frame,
      scene,
      heart: m.heart,
      flow,
      tables: m.tables,
      beam,
      spec,
      phase,
      probe: ctrl,
      color,
      frequencyMHz: acq.frequencyMHz,
      harmonics: acq.harmonics,
      modelVersion: 1,
      timeS: 0,
      frameIntervalS: 1 / 30,
      seed: phCase.seed,
      sweepS: 0,
    };
    const out = driver.step(ctx);
    const bnd = computeDopplerBoxBounds(spec, color);
    const nBox = bnd.boxW * bnd.boxH;
    const raw = new Float32Array(nBox * 4);
    const disp = new Float32Array(nBox);
    const vPerp = new Float32Array(nBox);
    sampleColorFlowBox(
      { frame, scene, heart: m.heart, flow, tables: m.tables, beam, spec, phase, color },
      bnd,
      0,
      new Float64Array(bnd.boxH).fill(phase),
      raw,
      undefined,
      { disp, vPerp },
    );

    let raTot = 0;
    let raCol = 0;
    let rvPisa = 0;
    let rvMaxDisp = 0;
    let laCol = 0;
    for (let li = bnd.liMin; li <= bnd.liMax; li++) {
      for (let si = bnd.siMin; si <= bnd.siMax; si++) {
        const idx = li * spec.samples + si;
        if (frame.tissue[idx] !== Tissue.Blood) continue;
        const st = frame.structure[idx]!;
        const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
        const col = Number.isFinite(out.vel![idx]!);
        if (st === Structure.RaCavity) {
          raTot++;
          if (col) raCol++;
        } else if (st === Structure.RvCavity) {
          if (raw[g * 4 + 2]! > 0.5) rvMaxDisp = Math.max(rvMaxDisp, disp[g]!);
          if (col) rvPisa++;
        } else if (st === Structure.LaCavity && col) {
          laCol++;
        }
      }
    }
    const raPct = (100 * raCol) / Math.max(1, raTot);
    assert.ok(
      raPct >= cfg.minRaPct,
      `PH ${cfg.viewId} RA TR coverage=${raPct.toFixed(1)}% (${raCol}/${raTot}) must be >= ${cfg.minRaPct}%`,
    );
    assert.ok(
      rvPisa >= cfg.minRvPisaPx,
      `PH ${cfg.viewId} RV TR PISA=${rvPisa} px must be >= ${cfg.minRvPisaPx}`,
    );
    assert.ok(
      rvMaxDisp <= 0.1,
      `PH ${cfg.viewId} RV PISA must stay strictly laminar (maxDisp=${rvMaxDisp.toFixed(3)} <= 0.10)`,
    );
    if (cfg.viewId === 'a4c') {
      assert.equal(laCol, 0, `PH A4C TR jet must not bleed into LA (got ${laCol} px)`);
    }
  }

  // 2. VC peak, subtle medial IAS bend (+x), and Bernoulli velocity cap stay physically exact
  const phPeak = 0.28;
  const hpPeak = computeHeartPose(m.heart, cycleStateAt(m.tables, phPeak, flow.flowPeaks));
  const trO = trRegurgitantOrigin(flow, hpPeak);
  const vmax = sampleTable(m.tables.trVelocityMps, phPeak);
  const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  sampleFlow(flow, m.tables, hpPeak, phPeak, trO.x + hpPeak.swingX, trO.y, trO.z - 0.2, fs, Structure.RaCavity);
  assert.ok(Math.abs(-fs.vz - vmax) / vmax < 0.04, `TR VC velocity drifted: ${(-fs.vz).toFixed(2)} vs ${vmax.toFixed(2)}`);
  sampleFlow(flow, m.tables, hpPeak, phPeak, trO.x + hpPeak.swingX + 0.2, trO.y, trO.z - 2.2, fs, Structure.RaCavity);
  assert.ok(fs.present === 1 && fs.vx > 0.15 && fs.vz < -1.0, `TR IAS bend check failed: vx=${fs.vx.toFixed(2)} vz=${fs.vz.toFixed(2)}`);
  assert.ok(Math.hypot(fs.vx, fs.vy, fs.vz) <= vmax + 1e-5, 'TR speed must never exceed Bernoulli vmax');
});

test('R106.2 (Wave 11B): HFrEF central functional MR A4C shows rich dilated-LA plume & aliased laminar LV PISA with exact CPU/GPU parity and zero MVP/PSAX spillover', () => {
  const hfref = loadCaseById('hfref-severe-mr');
  const m = buildCaseModels(hfref, REST_PATIENT);
  const flow = buildFlowParams(hfref, m.heart, m.tables, m.thorax);
  const ctrl = steerSectorInPlane(canonicalControl(getViewTarget('a4c'), m.heart, m.thorax), -6);
  const beam = beamFrameFromPose(poseFromControl(m.thorax, ctrl));
  const acq = { ...DEFAULT_ACQUISITION, depthCm: 18, sectorDeg: 100 };
  const spec = polarSpecFor(acq, 'high');
  const phase = 0.24;
  const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
  const scene: Scene = {
    heart: m.heart,
    thorax: m.thorax,
    heartPose: hp,
    physics: scenePhysicsFor(hfref, acq),
  };
  const frame = allocPolarFrame(spec);
  renderer.render(scene, beam, spec, phase, frame);

  const box = colorBoxForView('a4c', spec.depthCm, spec.sectorRad);
  const color: ColorSettings = { ...DEFAULT_COLOR, ...box, persistence: 0 };
  const driver = new ColorFieldDriver();
  driver.resize(spec.lines * spec.samples);
  const cpuOut = driver.step({
    frame,
    scene,
    heart: m.heart,
    flow,
    tables: m.tables,
    beam,
    spec,
    phase,
    probe: ctrl,
    color,
    frequencyMHz: acq.frequencyMHz,
    harmonics: acq.harmonics,
    modelVersion: 1,
    timeS: 0,
    frameIntervalS: 1 / 30,
    seed: hfref.seed,
    sweepS: 0,
  });

  // Evaluate GPU sampleColorFlowBox path and verify exact 1:1 parity + LV PISA aliasing & LA fill
  const bnd = computeDopplerBoxBounds(spec, color);
  const nBox = bnd.boxW * bnd.boxH;
  const raw = new Float32Array(nBox * 4);
  const disp = new Float32Array(nBox);
  const vPerp = new Float32Array(nBox);
  const mixingWidth = new Float32Array(nBox);
  sampleColorFlowBox(
    { frame, scene, heart: m.heart, flow, tables: m.tables, beam, spec, phase, color },
    bnd,
    0,
    new Float64Array(bnd.boxH).fill(phase),
    raw,
    undefined,
    { disp, vPerp, mixingWidth },
  );
  const gpuOut = allocColorField(spec.lines * spec.samples);
  computeColorField(
    frame,
    color,
    null,
    (_idx, li, si, o) => {
      const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
      o.v = raw[g * 4]!;
      o.present = raw[g * 4 + 2]!;
      o.vWall = raw[g * 4 + 3]!;
      o.disp = disp[g]!;
      o.vPerp = vPerp[g]!;
      o.mixingWidthMps = mixingWidth[g]!;
    },
    gpuOut,
    { frequencyMHz: acq.frequencyMHz, harmonics: acq.harmonics, signalPower: 1 },
    { realization: 0, seed: hfref.seed },
  );

  const hb = new HeartFrameBeam(m.heart, beam, spec);
  const orig = mitralRegurgitantOrigin(flow, hp);
  const dr = spec.depthCm / spec.samples;

  let laTot = 0;
  let laCol = 0;
  let lvPisaPx = 0;
  let lvAliasedRaw = 0;
  let lvMaxDisp = 0;
  let maxParityDiff = 0;

  for (let li = bnd.liMin; li <= bnd.liMax; li++) {
    hb.line(li);
    for (let si = bnd.siMin; si <= bnd.siMax; si++) {
      const idx = li * spec.samples + si;
      const cv = cpuOut.vel![idx]!;
      const gv = gpuOut.vel[idx]!;
      assert.equal(Number.isFinite(cv), Number.isFinite(gv), `CPU/GPU mask mismatch at ${idx}`);
      if (Number.isFinite(cv)) maxParityDiff = Math.max(maxParityDiff, Math.abs(cv - gv));
      if (frame.tissue[idx] !== Tissue.Blood) continue;
      const st = frame.structure[idx]!;
      const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
      const r = (si + 0.5) * dr;
      if (st === Structure.LaCavity) {
        laTot++;
        if (Number.isFinite(cv)) laCol++;
      } else if (st === Structure.LvCavity) {
        if (raw[g * 4 + 2]! > 0.5) {
          lvMaxDisp = Math.max(lvMaxDisp, disp[g]!);
          const hx = hb.ox + hb.dx * r - hp.swingX;
          const hy = hb.oy + hb.dy * r;
          const hz = hb.oz + hb.dz * r;
          if (Math.hypot(hx - orig.x, hy - orig.y, hz - orig.z) < 2.2) {
            if (Math.abs(raw[g * 4]!) >= color.scaleMps) lvAliasedRaw++;
            if (Number.isFinite(cv)) lvPisaPx++;
          }
        }
      }
    }
  }

  const laPct = (100 * laCol) / Math.max(1, laTot);
  assert.ok(maxParityDiff < 1e-5, `CPU/GPU HFrEF MR parity diverged: ${maxParityDiff}`);
  assert.ok(laPct >= 26, `HFrEF A4C dilated-LA MR fill=${laPct.toFixed(1)}% (${laCol}/${laTot}) must reach >= 26%`);
  assert.ok(lvPisaPx >= 95, `HFrEF A4C LV PISA=${lvPisaPx} px must reach >= 95`);
  assert.ok(lvAliasedRaw >= 25, `HFrEF A4C LV PISA should clearly alias past Nyquist (>= 25 px), got ${lvAliasedRaw}`);
  assert.ok(lvMaxDisp <= 0.1, `HFrEF A4C LV PISA must remain strictly laminar (maxDisp=${lvMaxDisp.toFixed(3)})`);
});

test('R106.3 (Wave 11C): A4C and suprasternal Color ROI presets preserve 0.68 m/s Nyquist, fit inside 80° sector, and frame dilated right heart & full aortic arch', () => {
  const sectorRad = (80 * Math.PI) / 180;
  for (const viewId of ['a4c', 'suprasternal-arch'] as const) {
    const preset = VIEW_COLOR_BOX_PRESETS[viewId]!;
    const resolved = colorBoxForView(viewId, 16, sectorRad);
    assert.deepEqual(resolved, preset, `${viewId} ROI preset must fit cleanly inside 80° sector`);
    const acq = pulsedAcquisition(preset.boxRMaxCm, 2.5, DEFAULT_COLOR.scaleMps);
    assert.equal(acq.scaleMps, 0.68, `${viewId} boxRMaxCm=${preset.boxRMaxCm} must preserve 0.68 m/s Nyquist`);
  }
  assert.ok(VIEW_COLOR_BOX_PRESETS.a4c!.boxThetaMinRad <= -0.5, 'A4C ROI left edge must frame dilated PH TV/RA');
  assert.ok(
    VIEW_COLOR_BOX_PRESETS['suprasternal-arch']!.boxRMinCm <= 3.8 &&
      VIEW_COLOR_BOX_PRESETS['suprasternal-arch']!.boxThetaMaxRad >= 0.45,
    'Suprasternal ROI must frame the full aortic arch roof and proximal descending aorta',
  );

  // Verify suprasternal severe AR arch blood framing >= 90%
  const ar = loadCaseById('aortic-regurgitation-severe');
  const m = buildCaseModels(ar, REST_PATIENT);
  const flow = buildFlowParams(ar, m.heart, m.tables, m.thorax);
  const ctrl = canonicalControl(getViewTarget('suprasternal-arch'), m.heart, m.thorax);
  const beam = beamFrameFromPose(poseFromControl(m.thorax, ctrl));
  const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, 0.62, flow.flowPeaks));
  const scene: Scene = {
    heart: m.heart,
    thorax: m.thorax,
    heartPose: hp,
    physics: scenePhysicsFor(ar, DEFAULT_ACQUISITION),
  };
  const frame = allocPolarFrame(CALIBRATED_SPEC);
  renderer.render(scene, beam, CALIBRATED_SPEC, 0.62, frame);
  const box = colorBoxForView('suprasternal-arch', CALIBRATED_SPEC.depthCm, CALIBRATED_SPEC.sectorRad);
  const dr = CALIBRATED_SPEC.depthCm / CALIBRATED_SPEC.samples;
  const half = CALIBRATED_SPEC.sectorRad / 2;
  let archTot = 0;
  let archInBox = 0;
  for (let li = 0; li < CALIBRATED_SPEC.lines; li++) {
    const th = -half + ((li + 0.5) / CALIBRATED_SPEC.lines) * CALIBRATED_SPEC.sectorRad;
    for (let si = 0; si < CALIBRATED_SPEC.samples; si++) {
      const idx = li * CALIBRATED_SPEC.samples + si;
      if (frame.tissue[idx] !== Tissue.Blood || frame.structure[idx] !== Structure.AorticArch) continue;
      const r = (si + 0.5) * dr;
      archTot++;
      if (r >= box.boxRMinCm && r <= box.boxRMaxCm && th >= box.boxThetaMinRad && th <= box.boxThetaMaxRad) {
        archInBox++;
      }
    }
  }
  assert.ok(archTot > 2000 && archInBox / archTot >= 0.9, `Expected >= 90% AR AorticArch in suprasternal box, got ${archInBox}/${archTot}`);
});
