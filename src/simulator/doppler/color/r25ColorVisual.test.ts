import test from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { computeHeartPose, heartAnchors } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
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
import { sampleSvcAndCoronarySinusFlow } from '@/simulator/doppler/flow-primitives/systemicVeins';
import { mitralRegurgitantOrigin } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { pulsedAcquisition } from '@/simulator/renderer/pulseTiming';
import {
  allocColorField,
  colorBloomSamples,
  colorBoxForView,
  computeColorField,
  DEFAULT_COLOR,
  VIEW_COLOR_BOX_PRESETS,
  type ColorSettings,
} from './colorDoppler';
import { colorLinePhaseOffset, wrapPhase } from './colorSweep';
import { computeDopplerBoxBounds } from '@/simulator/renderer/gpu/deferredDoppler';
import { colorFrameTimeS, colorReceiveLines } from '@/simulator/renderer/frameRate';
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
// Eccentric P2 jet at the developed, leaflet-guided part of the crescendo.
const PROLAPSE_PHASE = 0.30;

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
  sweepS = 0,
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
    sweepS,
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

  // MVP primary MR PLAX during prolapse: 100% LA coverage and strong anterior-wall eccentric Coanda jet (>= 900 px)
  const mvp = renderCanonicalColor('mvp-primary-mr', 'plax', PROLAPSE_PHASE);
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
  assert.ok(laColored >= 900, `Expected strong PLAX eccentric Coanda MR jet (>= 900 px), got ${laColored}`);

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

test('R25 #2a: MR Gaussian elevational slice closes canonical A4C gap and preserves laminar LV PISA', () => {
  const dr = SPEC.depthCm / SPEC.samples;

  for (const cfg of [
    { caseId: 'mvp-primary-mr', maxLaGapCm: 0.15, minLvPisaPx: 80, minLaJetPx: 1000, requireContinuous: true },
    { caseId: 'hfref-severe-mr', maxLaGapCm: 0.25, minLvPisaPx: 0, minLaJetPx: 400, requireContinuous: false },
  ] as const) {
    const phase = cfg.caseId === 'mvp-primary-mr' ? PROLAPSE_PHASE : 0.22;
    const view = renderCanonicalColor(cfg.caseId, 'a4c', phase);
    const hb = new HeartFrameBeam(view.models.heart, view.beam, SPEC);
    const orig = mitralRegurgitantOrigin(view.flow, view.scene.heartPose);

    // Check raw sampleColorFlowBox dispersion in LvCavity (must stay laminar <= 0.10)
    const bnd = computeDopplerBoxBounds(SPEC, view.color);
    const nBox = bnd.boxW * bnd.boxH;
    const raw = new Float32Array(nBox * 4);
    const disp = new Float32Array(nBox);
    const vPerp = new Float32Array(nBox);
    const phases = new Float64Array(bnd.boxH).fill(phase);
    sampleColorFlowBox(
      {
        frame: view.frame,
        scene: view.scene,
        heart: view.models.heart,
        flow: view.flow,
        tables: view.models.tables,
        beam: view.beam,
        spec: SPEC,
        phase,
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

test('R25 #2a: No focus-mr LA over-inflation, no psax-mv axial MR bleed, and strictly monotonic off-plane fanning', () => {
  const dr = SPEC.depthCm / SPEC.samples;

  // (a) mvp-primary-mr a4c (focus: 'mr'): LA colored area stays within <= +20% of on-plane baseline
  {
    const foc = renderCanonicalColor(
      'mvp-primary-mr',
      'a4c',
      PROLAPSE_PHASE,
      (base, m, fl) => focusMitralRegurgitation(base, m.heart, m.thorax, m.tables, fl),
    );
    const hb = new HeartFrameBeam(foc.models.heart, foc.beam, SPEC, foc.color);
    const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    const onPlaneField = allocColorField(SPEC.lines * SPEC.samples);
    computeColorField(
      foc.frame,
      foc.color,
      null,
      (idx, li, si, o) => {
        hb.line(li);
        if (foc.frame.tissue[idx] !== Tissue.Blood) {
          o.present = 0;
          return;
        }
        const r = (si + 0.5) * dr;
        sampleFlow(
          foc.flow,
          foc.models.tables,
          foc.scene.heartPose,
          PROLAPSE_PHASE,
          hb.ox + hb.dx * r,
          hb.oy + hb.dy * r,
          hb.oz + hb.dz * r,
          fs,
          foc.frame.structure[idx],
        );
        const vAx = -(fs.vx * hb.ax + fs.vy * hb.ay + fs.vz * hb.az);
        const vSq = fs.vx * fs.vx + fs.vy * fs.vy + fs.vz * fs.vz;
        o.v = vAx;
        o.disp = fs.dispersion;
        o.mixingWidthMps = fs.mixingWidthMps ?? 0;
        o.vPerp = Math.sqrt(Math.max(0, vSq - vAx * vAx));
        o.present = fs.present;
      },
      onPlaneField,
      { frequencyMHz: DEFAULT_ACQUISITION.frequencyMHz, harmonics: DEFAULT_ACQUISITION.harmonics, signalPower: 1 },
      { realization: 0, seed: foc.caseDef.seed },
    );
    let baseLa = 0;
    let newLa = 0;
    for (let i = 0; i < foc.vel.length; i++) {
      if (foc.frame.tissue[i] !== Tissue.Blood || foc.frame.structure[i] !== Structure.LaCavity) continue;
      if (Number.isFinite(onPlaneField.vel[i]!)) baseLa++;
      if (Number.isFinite(foc.vel[i]!)) newLa++;
    }
    const inflationPct = ((newLa - baseLa) / Math.max(1, baseLa)) * 100;
    assert.ok(baseLa > 400);
    assert.ok(
      inflationPct >= -5 && inflationPct <= 22,
      `Expected mvp a4c:foc LA colored area within [-5%, +22%] of baseline, got ${inflationPct.toFixed(1)}% (${baseLa} -> ${newLa})`,
    );
  }

  // (b) psax-mv short-axis guard: |nhz| > 0.65 skips MR elevation -> zero axial MR bleed
  for (const caseId of ['mvp-primary-mr', 'hfref-severe-mr'] as const) {
    const psax = renderCanonicalColor(caseId, 'psax-mv', 0.22);
    const hb = new HeartFrameBeam(psax.models.heart, psax.beam, SPEC, psax.color);
    assert.ok(Math.abs(hb.nhz) > 0.65, `${caseId} psax-mv expected |nhz| > 0.65, got ${Math.abs(hb.nhz).toFixed(3)}`);
    const bnd = computeDopplerBoxBounds(SPEC, psax.color);
    const raw = new Float32Array(bnd.boxW * bnd.boxH * 4);
    sampleColorFlowBox(
      {
        frame: psax.frame,
        scene: psax.scene,
        heart: psax.models.heart,
        flow: psax.flow,
        tables: psax.models.tables,
        beam: psax.beam,
        spec: SPEC,
        phase: 0.22,
        color: psax.color,
      },
      bnd,
      0,
      new Float64Array(bnd.boxH).fill(0.22),
      raw,
    );
    const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    for (let li = bnd.liMin; li <= bnd.liMax; li++) {
      hb.line(li);
      for (let si = bnd.siMin; si <= bnd.siMax; si++) {
        const idx = li * SPEC.samples + si;
        if (psax.frame.tissue[idx] !== Tissue.Blood) continue;
        const r = (si + 0.5) * dr;
        sampleFlow(
          psax.flow,
          psax.models.tables,
          psax.scene.heartPose,
          0.22,
          hb.ox + hb.dx * r,
          hb.oy + hb.dy * r,
          hb.oz + hb.dz * r,
          fs,
          psax.frame.structure[idx],
        );
        const expV = fs.present ? -(fs.vx * hb.ax + fs.vy * hb.ay + fs.vz * hb.az) : 0;
        const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
        assert.ok(
          Math.abs(raw[g * 4]! - expV) < 1e-5,
          `${caseId} psax-mv: short-axis axial bleed detected (got ${raw[g * 4]!}, expected ${expV})`,
        );
      }
    }
  }

  // (c) Monotonic off-plane fanning decay on real sampleColorFlowBox (no bimodal ghost-jet valley)
  for (const caseId of ['hfref-severe-mr', 'mvp-primary-mr'] as const) {
    const c = loadCaseById(caseId);
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const ctrl = focusMitralRegurgitation(
      canonicalControl(getViewTarget('a4c'), m.heart, m.thorax),
      m.heart,
      m.thorax,
      m.tables,
      flow,
    );
    const beam0 = beamFrameFromPose(poseFromControl(m.thorax, ctrl));
    const phase = caseId === 'mvp-primary-mr' ? PROLAPSE_PHASE : 0.22;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const scene: Scene = { heart: m.heart, thorax: m.thorax, heartPose: hp, physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) };
    const orig = mitralRegurgitantOrigin(flow, hp);
    const synthFrame = allocPolarFrame(SPEC);
    synthFrame.tissue.fill(Tissue.Blood);
    synthFrame.structure.fill(Structure.LaCavity);
    const color: ColorSettings = {
      ...DEFAULT_COLOR,
      ...colorBoxForView('a4c', SPEC.depthCm, SPEC.sectorRad),
      persistence: 0,
      parallelReceive: false,
    };
    const bnd = computeDopplerBoxBounds(SPEC, color);
    const phases = new Float64Array(bnd.boxH).fill(phase);
    const raw = new Float32Array(bnd.boxW * bnd.boxH * 4);
    const peaks: number[] = [];
    for (let di = 0; di <= 9; di++) {
      const d = di * 0.1;
      const shiftedBeam: BeamFrame = {
        ...beam0,
        origin: {
          x: beam0.origin.x + d * beam0.normal.x,
          y: beam0.origin.y + d * beam0.normal.y,
          z: beam0.origin.z + d * beam0.normal.z,
        },
      };
      const hb = new HeartFrameBeam(m.heart, shiftedBeam, SPEC, color);
      sampleColorFlowBox(
        { frame: synthFrame, scene, heart: m.heart, flow, tables: m.tables, beam: shiftedBeam, spec: SPEC, phase, color },
        bnd,
        0,
        phases,
        raw,
      );
      let maxV = 0;
      for (let li = bnd.liMin; li <= bnd.liMax; li++) {
        hb.line(li);
        for (let si = bnd.siMin; si <= bnd.siMax; si++) {
          const r = (si + 0.5) * dr;
          const hz = hb.oz + hb.dz * r;
          if (hz > orig.z - 0.2 || hz < orig.z - 0.9) continue;
          const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
          if (raw[g * 4 + 2]! > 0) maxV = Math.max(maxV, Math.abs(raw[g * 4]!));
        }
      }
      peaks.push(maxV);
    }
    assert.ok(peaks[0]! > 3.0 && peaks[9]! < 0.2 * peaks[0]!, `${caseId} fanning must decay off-plane: ${peaks.map(v => v.toFixed(2))}`);
    for (let i = 1; i < peaks.length; i++) {
      assert.ok(
        peaks[i]! <= peaks[i - 1]! + 1e-4,
        `${caseId} bimodal fanning valley at d=${(i * 0.1).toFixed(1)}cm: ${peaks.map(v => v.toFixed(2)).join(', ')}`,
      );
    }
  }
});

test('R25 #2a: CPU/GPU 1:1 parity (including bloomSamples > 0 & sweepS > 0) and zero non-MR / pre-SAM bleed', () => {
  // 1. HeartFrameBeam elevation normal is unit-length and orthogonal to every scanline
  const mvp = renderCanonicalColor('mvp-primary-mr', 'a4c', 0.22);
  const hb = new HeartFrameBeam(mvp.models.heart, mvp.beam, SPEC, mvp.color);
  assert.ok(Math.abs(Math.hypot(hb.nhx, hb.nhy, hb.nhz) - 1) < 1e-6);
  for (const li of [0, Math.floor(SPEC.lines / 2), SPEC.lines - 1]) {
    hb.line(li);
    const dot = hb.nhx * hb.dx + hb.nhy * hb.dy + hb.nhz * hb.dz;
    assert.ok(Math.abs(dot) < 1e-6, `Beam normal must be orthogonal to scanline ${li}, dot=${dot}`);
  }

  // 2. Exact 1:1 CPU <-> GPU parity with bloomSamples > 0 (gainDb = 10) AND sweepS > 0
  const box = colorBoxForView('a4c', SPEC.depthCm, SPEC.sectorRad);
  const bloomColor: Partial<ColorSettings> = { gainDb: 10 };
  const sweepS = colorFrameTimeS(DEFAULT_ACQUISITION, { ...DEFAULT_COLOR, ...box, ...bloomColor });
  assert.ok(sweepS > 0.01);
  const swept = renderCanonicalColor('mvp-primary-mr', 'a4c', 0.22, undefined, bloomColor, sweepS);
  const bnd = computeDopplerBoxBounds(SPEC, swept.color);
  const bloom = colorBloomSamples(swept.color.gainDb);
  assert.ok(bloom > 0, `Expected bloomSamples > 0 at gainDb=10, got ${bloom}`);
  const receivers = swept.color.parallelReceive ? colorReceiveLines(swept.color) : 0;
  const phases = new Float64Array(bnd.boxH);
  for (let li = bnd.liMin; li <= bnd.liMax; li++) {
    phases[li - bnd.liMin] = wrapPhase(
      0.22 + colorLinePhaseOffset(li, bnd.liMin, bnd.liMax, sweepS, swept.models.tables.rrS, receivers),
    );
  }
  const nBox = bnd.boxW * bnd.boxH;
  const raw = new Float32Array(nBox * 4);
  const disp = new Float32Array(nBox);
  const vPerp = new Float32Array(nBox);
  const mixingWidth = new Float32Array(nBox);
  const samplingInput: ColorSamplingInput = {
    frame: swept.frame,
    scene: swept.scene,
    heart: swept.models.heart,
    flow: swept.flow,
    tables: swept.models.tables,
    beam: swept.beam,
    spec: SPEC,
    phase: 0.22,
    color: swept.color,
  };
  sampleColorFlowBox(samplingInput, bnd, bloom, phases, raw, undefined, { disp, vPerp, mixingWidth });
  const fromGpuBox = allocColorField(SPEC.lines * SPEC.samples);
  computeColorField(
    swept.frame,
    swept.color,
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
    { realization: 0, seed: swept.caseDef.seed },
  );
  let maxVelDiff = 0;
  let compared = 0;
  for (let i = 0; i < swept.vel.length; i++) {
    const a = swept.vel[i]!;
    const b = fromGpuBox.vel[i]!;
    assert.equal(Number.isFinite(a), Number.isFinite(b), `Bloom+sweep CPU/GPU mask mismatch at sample ${i}`);
    if (Number.isFinite(a)) {
      maxVelDiff = Math.max(maxVelDiff, Math.abs(a - b));
      compared++;
    }
  }
  assert.ok(compared > 1000 && maxVelDiff < 1e-5, `CPU vs GPU bloom+sweep parity failed: compared=${compared}, maxDiff=${maxVelDiff}`);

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
});

test('R25 #2b: Smooth structure-independent SVC taper removes A4C RaCavity blob with zero boundary cliff or undefined mismatch', () => {
  // 1. Normal tubular SVC mid-segment systolic velocity stays > 0.35 m/s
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
    fs.present === 1 && svcMidSpeed > 0.35 && svcMidSpeed < 0.42,
    `Expected normal tubular svcMid systolic speed in (0.35, 0.42) m/s, got ${svcMidSpeed.toFixed(3)} m/s`,
  );

  // 2. Zero step cliff across the moving Svc <-> RaCavity boundary & exact undefined parity across 5 cases x 3 phases
  const q = makeSample();
  for (const caseId of [
    'normal-excellent-window',
    'mvp-primary-mr',
    'hfref-severe-mr',
    'pericardial-effusion-tamponade',
    'pulmonary-hypertension-rv',
  ] as const) {
    const c = loadCaseById(caseId);
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const anc = heartAnchors(m.heart);
    for (const ph of [0.22, 0.28, 0.65]) {
      const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, ph, flow.flowPeaks));
      let prevSpd = -1;
      let prevSt = -1;
      for (let i = 0; i <= 100; i++) {
        const u = i / 100;
        const x = anc.svcM.x + u * (anc.svcA.x - anc.svcM.x);
        const y = anc.svcM.y + u * (anc.svcA.y - anc.svcM.y);
        const z = anc.svcM.z + u * (anc.svcA.z - anc.svcM.z);
        classifyHeart(m.heart, hp, x + hp.swingX, y, z, q);
        const st = q.structure;
        if (st !== Structure.Svc && st !== Structure.RaCavity) continue;
        const fClass: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
        const fUndef: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
        sampleSvcAndCoronarySinusFlow(flow, m.tables, hp, ph, x, y, z, fClass, st);
        sampleSvcAndCoronarySinusFlow(flow, m.tables, hp, ph, x, y, z, fUndef, undefined);
        const sClass = Math.hypot(fClass.vx, fClass.vy, fClass.vz);
        const sUndef = Math.hypot(fUndef.vx, fUndef.vy, fUndef.vz);
        assert.ok(
          Math.abs(sClass - sUndef) < 1e-9,
          `${caseId} @${ph} u=${u.toFixed(2)}: classified (${sClass.toFixed(4)}) vs undefined (${sUndef.toFixed(4)}) mismatch`,
        );
        if (prevSt !== -1 && prevSt !== st) {
          assert.ok(
            Math.abs(sClass - prevSpd) < 0.02,
            `${caseId} @${ph}: step cliff across Svc<->RaCavity (${prevSpd.toFixed(3)} -> ${sClass.toFixed(3)} m/s)`,
          );
        }
        prevSpd = sClass;
        prevSt = st;
      }
    }
  }

  // 3. Canonical A4C @0.22 in normal-excellent-window: RaCavity RED <= 5 px (strictly at roof ostium) & SVC lumen visible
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
  assert.ok(normRaRed <= 5, `Expected <= 5 ostial RED pixels in normal A4C RaCavity, got ${normRaRed}`);
  assert.ok(normSvcCol >= 5, `Expected realistic faint venous flow in Structure.Svc lumen, got ${normSvcCol} px`);

  // 4. Canonical A4C @0.22 in mvp-primary-mr: RaCavity SVC-roof RED === 0 while Structure.Svc retains antegrade flow
  const mvpA4c = renderCanonicalColor('mvp-primary-mr', 'a4c', 0.22);
  const dr = SPEC.depthCm / SPEC.samples;
  let mvpRaRoofRed = 0;
  let mvpSvcTotal = 0;
  let mvpSvcFlow = 0;
  const hbMvp = new HeartFrameBeam(mvpA4c.models.heart, mvpA4c.beam, SPEC);
  for (let li = 0; li < SPEC.lines; li++) {
    hbMvp.line(li);
    for (let si = 0; si < SPEC.samples; si++) {
      const idx = li * SPEC.samples + si;
      if (mvpA4c.frame.tissue[idx] !== Tissue.Blood) continue;
      const st = mvpA4c.frame.structure[idx]!;
      const r = (si + 0.5) * dr;
      const v = mvpA4c.vel[idx]!;
      if (st === Structure.RaCavity && Number.isFinite(v) && v > 0 && r > 13.0) mvpRaRoofRed++;
      if (st === Structure.Svc) {
        mvpSvcTotal++;
        sampleFlow(
          mvpA4c.flow,
          mvpA4c.models.tables,
          mvpA4c.scene.heartPose,
          0.22,
          hbMvp.ox + hbMvp.dx * r,
          hbMvp.oy + hbMvp.dy * r,
          hbMvp.oz + hbMvp.dz * r,
          fs,
          st,
        );
        if (fs.present && Math.hypot(fs.vx, fs.vy, fs.vz) >= 0.05) mvpSvcFlow++;
      }
    }
  }
  assert.equal(mvpRaRoofRed, 0, `Expected 0 SVC-roof RED pixels in MVP A4C RaCavity, got ${mvpRaRoofRed}`);
  assert.ok(
    mvpSvcTotal > 50 && mvpSvcFlow / mvpSvcTotal >= 0.85,
    `Expected physiological venous flow in MVP Structure.Svc lumen, got ${mvpSvcFlow}/${mvpSvcTotal}`,
  );
});
