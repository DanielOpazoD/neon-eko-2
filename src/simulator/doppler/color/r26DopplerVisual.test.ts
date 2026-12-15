import test from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, heartAnchors } from '@/simulator/anatomy/heartModel';
import { mitralFreeEdge } from '@/simulator/anatomy/mitralValve';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import {
  ColorFieldDriver,
  HeartFrameBeam,
  sampleColorFlowBox,
  type ColorSamplingInput,
  type ColorUpdateContext,
} from '@/simulator/core/colorFieldDriver';
import { baseInput } from '@/simulator/core/baseInput';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import type { SimInput } from '@/simulator/core/protocol';
import { sampleCmmLineVelocity } from '@/simulator/core/strip/cmmVelocitySampler';
import type { StripCtx } from '@/simulator/core/stripEngine';
import {
  buildFlowParams,
  sampleFlow,
  trRegurgitantOriginX,
  type FlowFieldParams,
  type FlowSample,
} from '@/simulator/doppler/flow-primitives/flowField';
import {
  conventionalPropagation,
  flowPropagationCmps,
  INFLOW_CORE_CM,
  inflowAxial,
} from '@/simulator/doppler/flow-primitives/jetProfiles';
import {
  mitralRegurgitantOrigin,
  mrJetInitialDirection,
} from '@/simulator/doppler/flow-primitives/regurgitantJets';
import {
  LV_SYSTOLIC_TDI_GAIN,
  prepareClutterContext,
  sampleClutterAxialVelocity,
  sampleTissueVelocity,
} from '@/simulator/doppler/flow-primitives/tissueClutterVelocity';
import {
  allocColorField,
  colorBloomSamples,
  colorBoxForView,
  computeColorField,
  DEFAULT_COLOR,
  VIEW_COLOR_BOX_PRESETS,
  type ColorSettings,
} from './colorDoppler';
import { colorWallFilterRangeMps } from './kasaiEstimator';
import { colorLinePhaseOffset, wrapPhase } from './colorSweep';
import { computeDopplerBoxBounds } from '@/simulator/renderer/gpu/deferredDoppler';
import { colorFrameTimeS, colorReceiveLines } from '@/simulator/renderer/frameRate';
import { pulsedAcquisition } from '@/simulator/renderer/pulseTiming';
import { beamFrameFromPose, nudgedControl, poseFromControl, type BeamFrame, type ProbeControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import {
  allocPolarFrame,
  CALIBRATED_SPEC,
  DEFAULT_ACQUISITION,
  type PolarFrame,
  type Scene,
} from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { findDopplerTargetFromPolar, type DopplerTargetId } from '@/simulator/measurements/autoDopplerTarget';
import { trCursorInPlane } from '@/simulator/measurements/tricuspidWindow';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore } from '@/app/store';
import { runAutoDopplerTarget } from '@/ui/display/autoMeasurementRunners';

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
const DR = SPEC.depthCm / SPEC.samples;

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

test('R26 #7a: PH severe TR closes TV leaflet gap, preserves laminar RV PISA, isolates left heart/short-axis/trace TR, fans monotonically, and keeps CPU/GPU 1:1', () => {
  // 1. Canonical A4C and RV-focused @0.28: continuous RV PISA -> RA TR jet hourglass + laminar RvCavity + zero left-heart bleed
  for (const viewId of ['a4c', 'rv-focused'] as const) {
    const ph = renderCanonicalColor('pulmonary-hypertension-rv', viewId, 0.28);
    const hp = ph.scene.heartPose;
    assert.equal(
      trRegurgitantOriginX(ph.flow, hp),
      hp.valves.tv.cx,
      'Significant TR must track systolic hp.valves.tv.cx',
    );
    const ox = trRegurgitantOriginX(ph.flow, hp);
    const oy = ph.flow.tvCenter.y;
    const oz = ph.flow.tvCenter.z + hp.tvZ + 0.3;

    const bnd = computeDopplerBoxBounds(SPEC, ph.color);
    const nBox = bnd.boxW * bnd.boxH;
    const raw = new Float32Array(nBox * 4);
    const disp = new Float32Array(nBox);
    const vPerp = new Float32Array(nBox);
    sampleColorFlowBox(
      {
        frame: ph.frame,
        scene: ph.scene,
        heart: ph.models.heart,
        flow: ph.flow,
        tables: ph.models.tables,
        beam: ph.beam,
        spec: SPEC,
        phase: 0.28,
        color: ph.color,
      },
      bnd,
      0,
      new Float64Array(bnd.boxH).fill(0.28),
      raw,
      undefined,
      { disp, vPerp },
    );

    const hb = new HeartFrameBeam(ph.models.heart, ph.beam, SPEC, ph.color);
    const fsOnPlane: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    let raColMinR = Infinity;
    let raColPx = 0;
    let rvPisaMaxR = -Infinity;
    let rvPisaPx = 0;
    let rvMaxDisp = 0;
    let laMaxDisp = 0;
    let leftHeartDelta = 0;

    for (let li = bnd.liMin; li <= bnd.liMax; li++) {
      hb.line(li);
      for (let si = bnd.siMin; si <= bnd.siMax; si++) {
        const idx = li * SPEC.samples + si;
        if (ph.frame.tissue[idx] !== Tissue.Blood) continue;
        const st = ph.frame.structure[idx]!;
        const r = (si + 0.5) * DR;
        const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
        if (st === Structure.RaCavity) {
          if (Number.isFinite(ph.vel[idx]!)) {
            raColPx++;
            if (r < raColMinR) raColMinR = r;
          }
        } else if (st === Structure.RvCavity) {
          if (raw[g * 4 + 2]! > 0) rvMaxDisp = Math.max(rvMaxDisp, disp[g]!);
          const hx = hb.ox + hb.dx * r - hp.swingX;
          const hy = hb.oy + hb.dy * r;
          const hz = hb.oz + hb.dz * r;
          if (Number.isFinite(ph.vel[idx]!) && Math.hypot(hx - ox, hy - oy, hz - oz) < 2.4) {
            rvPisaPx++;
            if (r > rvPisaMaxR) rvPisaMaxR = r;
          }
        } else if (st === Structure.LaCavity || st === Structure.LvCavity) {
          if (st === Structure.LaCavity && raw[g * 4 + 2]! > 0) {
            laMaxDisp = Math.max(laMaxDisp, disp[g]!);
          }
          sampleFlow(
            ph.flow,
            ph.models.tables,
            hp,
            0.28,
            hb.ox + hb.dx * r,
            hb.oy + hb.dy * r,
            hb.oz + hb.dz * r,
            fsOnPlane,
            st,
          );
          const expectedV = fsOnPlane.present
            ? -(fsOnPlane.vx * hb.ax + fsOnPlane.vy * hb.ay + fsOnPlane.vz * hb.az)
            : 0;
          leftHeartDelta = Math.max(leftHeartDelta, Math.abs(raw[g * 4]! - expectedV));
        }
      }
    }

    const hourglassGapCm = raColMinR - rvPisaMaxR;
    assert.ok(
      hourglassGapCm <= 0.1,
      `PH ${viewId}: expected continuous RV PISA -> RA TR jet hourglass (<= 0.10 cm), got ${hourglassGapCm.toFixed(2)} cm`,
    );
    assert.ok(raColPx >= 150, `PH ${viewId}: expected rich RA TR jet (>= 150 px), got ${raColPx}`);
    assert.ok(rvPisaPx >= 35, `PH ${viewId}: expected visible RV PISA/neck (>= 35 px), got ${rvPisaPx}`);
    assert.ok(
      rvMaxDisp <= 0.1,
      `PH ${viewId}: RvCavity must remain strictly laminar (<= 0.10), got ${rvMaxDisp.toFixed(3)}`,
    );
    assert.ok(
      laMaxDisp <= 0.12 && leftHeartDelta < 1e-5,
      `PH ${viewId}: TR must not bleed into left heart (laMaxDisp=${laMaxDisp.toFixed(3)}, delta=${leftHeartDelta})`,
    );
  }

  // 2. Short-axis guard (psax-av |nhz| > 0.65) and trace-TR guard (normal-excellent-window trEroCm2 == null) skip TR elevation
  for (const [caseId, viewId] of [
    ['pulmonary-hypertension-rv', 'psax-av'],
    ['normal-excellent-window', 'a4c'],
  ] as const) {
    const v = renderCanonicalColor(caseId, viewId, 0.28, undefined, { parallelReceive: false });
    const hb = new HeartFrameBeam(v.models.heart, v.beam, SPEC, v.color);
    if (viewId === 'psax-av') {
      assert.ok(Math.abs(hb.nhz) > 0.65, `Expected psax-av |nhz| > 0.65, got ${Math.abs(hb.nhz).toFixed(3)}`);
    } else {
      assert.equal(v.flow.trEroCm2, null, 'normal-excellent-window must have undeclared trace TR');
      assert.equal(
        trRegurgitantOriginX(v.flow, v.scene.heartPose),
        v.flow.tvCenter.x,
        'Trace TR must keep tvCenter.x fallback',
      );
    }
    const bnd = computeDopplerBoxBounds(SPEC, v.color);
    const raw = new Float32Array(bnd.boxW * bnd.boxH * 4);
    sampleColorFlowBox(
      {
        frame: v.frame,
        scene: v.scene,
        heart: v.models.heart,
        flow: v.flow,
        tables: v.models.tables,
        beam: v.beam,
        spec: SPEC,
        phase: 0.28,
        color: v.color,
      },
      bnd,
      0,
      new Float64Array(bnd.boxH).fill(0.28),
      raw,
    );
    const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    for (let li = bnd.liMin; li <= bnd.liMax; li++) {
      hb.line(li);
      for (let si = bnd.siMin; si <= bnd.siMax; si++) {
        const idx = li * SPEC.samples + si;
        if (v.frame.tissue[idx] !== Tissue.Blood) continue;
        const st = v.frame.structure[idx]!;
        if (st !== Structure.RvCavity && st !== Structure.RaCavity) continue;
        const r = (si + 0.5) * DR;
        sampleFlow(
          v.flow,
          v.models.tables,
          v.scene.heartPose,
          0.28,
          hb.ox + hb.dx * r,
          hb.oy + hb.dy * r,
          hb.oz + hb.dz * r,
          fs,
          st,
        );
        const expectedV = fs.present ? -(fs.vx * hb.ax + fs.vy * hb.ay + fs.vz * hb.az) : 0;
        const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
        assert.ok(
          Math.abs(raw[g * 4]! - expectedV) < 1e-5,
          `${caseId} ${viewId}: unexpected TR elevation bleed (got ${raw[g * 4]!}, expected ${expectedV})`,
        );
      }
    }
  }

  // 3. Strictly monotonic off-plane fanning decay for PH severe TR (no bimodal valley)
  {
    const c = loadCaseById('pulmonary-hypertension-rv');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.28;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const scene: Scene = { heart: m.heart, thorax: m.thorax, heartPose: hp, physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) };
    const ctrl = canonicalControl(getViewTarget('a4c'), m.heart, m.thorax);
    const baseBeam = beamFrameFromPose(poseFromControl(m.thorax, ctrl));
    const hbBase = new HeartFrameBeam(m.heart, baseBeam, SPEC);
    const ox = trRegurgitantOriginX(flow, hp);
    const oy = flow.tvCenter.y;
    const oz = flow.tvCenter.z + hp.tvZ + 0.3;
    // Center beam0 squarely on the TR orifice plane so d = 0 is exact on-plane peak
    const dToPlane = (ox + hp.swingX - hbBase.ox) * hbBase.nhx + (oy - hbBase.oy) * hbBase.nhy + (oz - hbBase.oz) * hbBase.nhz;
    const beam0: BeamFrame = {
      ...baseBeam,
      origin: {
        x: baseBeam.origin.x + dToPlane * baseBeam.normal.x,
        y: baseBeam.origin.y + dToPlane * baseBeam.normal.y,
        z: baseBeam.origin.z + dToPlane * baseBeam.normal.z,
      },
    };
    const synthFrame = allocPolarFrame(SPEC);
    synthFrame.tissue.fill(Tissue.Blood);
    synthFrame.structure.fill(Structure.RaCavity);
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
          const r = (si + 0.5) * DR;
          const hz = hb.oz + hb.dz * r;
          if (hz > oz - 0.2 || hz < oz - 0.9) continue;
          const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
          if (raw[g * 4 + 2]! > 0) maxV = Math.max(maxV, Math.abs(raw[g * 4]!));
        }
      }
      peaks.push(maxV);
    }
    assert.ok(
      peaks[0]! > 3.0 && peaks[9]! < 0.25 * peaks[0]!,
      `PH TR fanning must decay smoothly off-plane: ${peaks.map((v) => v.toFixed(2)).join(', ')}`,
    );
    for (let i = 1; i < peaks.length; i++) {
      assert.ok(
        peaks[i]! <= peaks[i - 1]! + 1e-4,
        `PH TR bimodal fanning valley at d=${(i * 0.1).toFixed(1)}cm: ${peaks.map((v) => v.toFixed(2)).join(', ')}`,
      );
    }
  }

  // 4. Exact 1:1 CPU vs GPU parity for PH TR with bloomSamples > 0 and sweepS > 0
  {
    const box = colorBoxForView('a4c', SPEC.depthCm, SPEC.sectorRad);
    const bloomColor: Partial<ColorSettings> = { gainDb: 10 };
    const sweepS = colorFrameTimeS(DEFAULT_ACQUISITION, { ...DEFAULT_COLOR, ...box, ...bloomColor });
    const swept = renderCanonicalColor('pulmonary-hypertension-rv', 'a4c', 0.28, undefined, bloomColor, sweepS);
    const bnd = computeDopplerBoxBounds(SPEC, swept.color);
    const bloom = colorBloomSamples(swept.color.gainDb);
    assert.ok(bloom > 0);
    const receivers = swept.color.parallelReceive ? colorReceiveLines(swept.color) : 0;
    const phases = new Float64Array(bnd.boxH);
    for (let li = bnd.liMin; li <= bnd.liMax; li++) {
      phases[li - bnd.liMin] = wrapPhase(
        0.28 + colorLinePhaseOffset(li, bnd.liMin, bnd.liMax, sweepS, swept.models.tables.rrS, receivers),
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
      phase: 0.28,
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
      assert.equal(Number.isFinite(a), Number.isFinite(b), `PH TR CPU/GPU mask mismatch at ${i}`);
      if (Number.isFinite(a)) {
        maxVelDiff = Math.max(maxVelDiff, Math.abs(a - b));
        compared++;
      }
    }
    assert.ok(compared > 250 && maxVelDiff < 1e-5, `PH TR CPU/GPU parity failed: compared=${compared}, maxDiff=${maxVelDiff}`);
  }
});

test('R26 #7b: PH A4C lateral LV/LA red clutter drops to 0 px at default WF while preserving LaWall taper, low-WF wall flash, and spectral TDI gain', () => {
  const ph = renderCanonicalColor('pulmonary-hypertension-rv', 'a4c', 0.28);
  let lvLatColored = 0;
  let laWallColored = 0;
  for (let i = 0; i < ph.vel.length; i++) {
    if (!Number.isFinite(ph.vel[i]!)) continue;
    const st = ph.frame.structure[i]!;
    if (st === Structure.LvWallLateral) lvLatColored++;
    if (st === Structure.LaWall) laWallColored++;
  }
  assert.equal(lvLatColored, 0, `Expected 0 default-WF LvWallLateral clutter px in PH A4C, got ${lvLatColored}`);
  assert.equal(laWallColored, 0, `Expected 0 default-WF LaWall clutter px in PH A4C, got ${laWallColored}`);

  // LaWall tapers smoothly from basal mitral annulus toward LA roof
  const hp = ph.scene.heartPose;
  const A = heartAnchors(ph.models.heart);
  const clutterCtx = prepareClutterContext(ph.models.heart, ph.models.tables, hp, 0.28, ph.flow.flowPeaks);
  const vAnn = Math.abs(
    sampleClutterAxialVelocity(
      clutterCtx,
      ph.models.heart,
      A.mvCenter.x + A.mvR + hp.swingX,
      A.mvCenter.y,
      clutterCtx.annulusZ,
      Tissue.Myocardium,
      Structure.LaWall,
      0,
      0,
      -1,
    ),
  );
  const vRoof = Math.abs(
    sampleClutterAxialVelocity(
      clutterCtx,
      ph.models.heart,
      A.mvCenter.x + A.mvR + hp.swingX,
      A.mvCenter.y,
      clutterCtx.annulusZ - 2 * clutterCtx.laRz,
      Tissue.Myocardium,
      Structure.LaWall,
      0,
      0,
      -1,
    ),
  );
  assert.ok(vAnn > 0.05 && vRoof < 0.25 * vAnn, `Expected LaWall roof taper: vAnn=${vAnn.toFixed(4)}, vRoof=${vRoof.toFixed(4)}`);

  // Lowering wall filter to the packet minimum still produces rich myocardial wall flash
  const wfMin = colorWallFilterRangeMps(DEFAULT_COLOR.scaleMps).min;
  const phLowWf = renderCanonicalColor('pulmonary-hypertension-rv', 'a4c', 0.28, undefined, { wallFilterMps: wfMin });
  let lowWfWallPx = 0;
  for (let i = 0; i < phLowWf.vel.length; i++) {
    if (phLowWf.frame.tissue[i] === Tissue.Myocardium && Number.isFinite(phLowWf.vel[i]!)) lowWfWallPx++;
  }
  assert.ok(lowWfWallPx >= 500, `Expected strong low-WF myocardial wall flash (>= 500 px), got ${lowWfWallPx}`);

  // Spectral TDI sampleTissueVelocity keeps LV_SYSTOLIC_TDI_GAIN (1.24) untouched
  const norm = loadCaseById('normal-excellent');
  const normM = buildCaseModels(norm, REST_PATIENT);
  const normA = heartAnchors(normM.heart);
  const tdiSample = sampleTissueVelocity(
    normM.heart,
    normM.tables,
    0.22,
    normA.mvCenter.x - normA.mvR,
    normA.mvCenter.y,
    0.4,
    Structure.LvWallSeptal,
    0,
  );
  const rawLong = normM.heart.physiology.mapseCm * sampleTable(normM.tables.longitudinalVelocity, 0.22) / 100;
  assert.ok(
    Math.abs(tdiSample.vz - rawLong * LV_SYSTOLIC_TDI_GAIN) < 0.015,
    `Spectral TDI must keep LV_SYSTOLIC_TDI_GAIN=1.24 (vz=${tdiSample.vz.toFixed(4)} vs ${(rawLong * LV_SYSTOLIC_TDI_GAIN).toFixed(4)})`,
  );
});

test('R26 #8a: MS A4C distal candle-flame tapers organically past zr > 5.75 cm while keeping real A4C CMM Vp (+4 cm) accurate', () => {
  assert.equal(VIEW_COLOR_BOX_PRESETS.a4c!.boxRMinCm, 2.6);
  const box = colorBoxForView('a4c', 16, (80 * Math.PI) / 180);
  assert.equal(box.boxRMinCm, 2.6);
  assert.equal(pulsedAcquisition(box.boxRMaxCm, 2.5, DEFAULT_COLOR.scaleMps).scaleMps, DEFAULT_COLOR.scaleMps);

  const ms = renderCanonicalColor('mitral-stenosis-severe', 'a4c', 0.65);
  const hp = ms.scene.heartPose;
  const hb = new HeartFrameBeam(ms.models.heart, ms.beam, SPEC, ms.color);
  const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };

  // Check radial candle-flame narrowing across distal apical zr bins
  const counts = new Map<number, number>();
  let clippedByTop = 0;
  for (let li = 0; li < SPEC.lines; li++) {
    hb.line(li);
    for (let si = 0; si < SPEC.samples; si++) {
      const idx = li * SPEC.samples + si;
      if (ms.frame.tissue[idx] !== Tissue.Blood || ms.frame.structure[idx] !== Structure.LvCavity) continue;
      const r = (si + 0.5) * DR;
      const hx = hb.ox + hb.dx * r;
      const hy = hb.oy + hb.dy * r;
      const hz = hb.oz + hb.dz * r;
      sampleFlow(ms.flow, ms.models.tables, hp, 0.65, hx, hy, hz, fs, Structure.LvCavity);
      if (fs.present && Math.hypot(fs.vx, fs.vy, fs.vz) > 0.35) {
        if (r < box.boxRMinCm) clippedByTop++;
        const bin = Math.round((hz - hp.zAnn) * 2) / 2;
        counts.set(bin, (counts.get(bin) ?? 0) + 1);
      }
    }
  }
  const c55 = counts.get(5.5) ?? 0;
  const c60 = counts.get(6.0) ?? 0;
  const c65 = counts.get(6.5) ?? 0;
  const c70 = counts.get(7.0) ?? 0;
  assert.equal(clippedByTop, 0, `MS A4C apical flame tip must fade inside boxRMinCm=2.6 (clipped=${clippedByTop})`);
  assert.ok(
    c55 > 400 && c60 < c55 && c65 < c55 * 0.3 && c70 <= c65,
    `Expected organic MS flame taper past 5.75 cm: zr5.5=${c55}, zr6.0=${c60}, zr6.5=${c65}, zr7.0=${c70}`,
  );

  // inflowAxial is bit-identical up to +4 cm beyond tips (zr <= 5.8 cm) even in early diastole (lengthNow = 6.84 cm)
  assert.equal(
    inflowAxial(INFLOW_CORE_CM + 4, 6.84, true),
    inflowAxial(INFLOW_CORE_CM + 4, 6.84, false),
    'inflowAxial(+4 cm beyond tips) must stay bit-identical for stenotic mitral inflow in early diastole',
  );
  const vp = conventionalPropagation(
    ms.models.tables,
    ms.caseDef.physiology.mapseCm,
    ms.models.heart.lv.lengthCm,
    ms.models.tables.mvEffectiveAreaCm2,
    ms.flow.inflowWaveCmps,
  );
  assert.ok(
    Math.abs(vp - ms.flow.inflowPropagationCmps) < 1.5,
    `MS conventionalPropagation Vp must remain invariant (${vp.toFixed(1)} vs ${ms.flow.inflowPropagationCmps.toFixed(1)} cm/s)`,
  );

  // Real A4C CMM cursor velocity ratio at +4 cm and measured Vp on mitral-stenosis-severe
  {
    const c = loadCaseById('mitral-stenosis-severe');
    const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
    const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const inp = baseInput({ probe, modality: '2d', quality: 'low', display: { width: 480, height: 380 } });
    const core = new SimulatorCore(c, inp);
    try {
      for (let i = 0; i < 18; i++) core.step(0.05, false);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
      const rTips = tgt.result.rCm;
      const theta = tgt.result.thetaRad;
      core.setInput({ ...inp, modality: 'cmm', cursorThetaRad: theta, gateDepthCm: rTips });
      core.step(1 / 30);
      const internals = core as unknown as {
        stripCtx(): StripCtx;
        cine: { newest: { spec: typeof SPEC; beam: BeamFrame } };
      };
      const ctx = internals.stripCtx();
      const { spec, beam } = internals.cine.newest;
      const S = spec.samples;
      const siTips = Math.max(0, Math.min(S - 1, Math.round((rTips / spec.depthCm) * S - 0.5)));
      const si4 = Math.max(0, Math.min(S - 1, Math.round(((rTips - 4.0) / spec.depthCm) * S - 0.5)));
      const lineAmp = new Float32Array(S);
      const lineSt = new Uint8Array(S);
      const lineTr = new Float32Array(S);
      const lineTi = new Uint8Array(S);
      const cmmFs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
      const tm = tables.timings;
      const t0 = tm.mitralOpenS;
      const eEnd = Math.min(tables.rrS, t0 + 0.5, tm.hasAWave ? Math.max(tm.aStartS, t0 + tm.eAccelS + 0.05) : Infinity);
      const winEnd = Math.min(tables.rrS, tm.hasAWave ? tm.aStartS + 0.06 : tables.rrS);
      let vTips = 0;
      let v4 = 0;
      const vTipsSeries: number[] = [];
      const v4Series: number[] = [];
      const ts: number[] = [];
      for (let t = t0; t < winEnd; t += 0.002) {
        const ph = t / tables.rrS;
        const sc = ctx.scene(ph);
        ctx.procedural.renderMmodeLine(sc, beam, spec, S, theta, 0, lineAmp, lineSt, lineTr, lineTi);
        const cmm = sampleCmmLineVelocity(beam, spec, ph, theta, sc, S, lineSt, lineTr, lineTi, ctx, cmmFs);
        const vt = Number.isFinite(cmm.velocity[siTips]) ? cmm.velocity[siTips]! : 0;
        const v4c = Number.isFinite(cmm.velocity[si4]) ? cmm.velocity[si4]! : 0;
        if (t <= eEnd) vTips = Math.max(vTips, vt);
        v4 = Math.max(v4, v4c);
        vTipsSeries.push(vt);
        v4Series.push(v4c);
        ts.push(t);
      }
      const iso = 0.5 * vTips;
      let tTips50 = -1;
      let t450 = -1;
      for (let i = 0; i < ts.length; i++) {
        if (tTips50 < 0 && vTipsSeries[i]! >= iso) tTips50 = ts[i]!;
        if (t450 < 0 && v4Series[i]! >= iso) t450 = ts[i]!;
      }
      const measVp = tTips50 >= 0 && t450 > tTips50 ? 4.0 / (t450 - tTips50) : NaN;
      const truthVp = flowPropagationCmps(c);
      assert.ok(
        vTips > 1.0 && v4 / vTips >= 0.53,
        `MS A4C CMM beam must keep v4/vTips >= 0.53 at +4 cm, got ${(v4 / Math.max(1e-6, vTips)).toFixed(3)}`,
      );
      assert.ok(
        Number.isFinite(measVp) && Math.abs(measVp - truthVp) / truthVp < 0.15,
        `MS A4C CMM Vp (${measVp.toFixed(1)} cm/s) must sit within 15% of truth (${truthVp} cm/s)`,
      );
    } finally {
      core.dispose();
    }
  }
});

test('R26 #8b: HOCM A5C carries LVOT->AorticRoot mosaic across the normal AV and anchors posterior SAM MR origin cleanly', () => {
  // 1. Late-systolic HOCM A5C @0.34: LVOT -> AorticRoot mosaic fills proximal sinuses of Valsalva
  const hocmA5c = renderCanonicalColor('hocm-sam', 'a5c', 0.34);
  const bnd = computeDopplerBoxBounds(SPEC, hocmA5c.color);
  const raw = new Float32Array(bnd.boxW * bnd.boxH * 4);
  const disp = new Float32Array(bnd.boxW * bnd.boxH);
  const vPerp = new Float32Array(bnd.boxW * bnd.boxH);
  sampleColorFlowBox(
    {
      frame: hocmA5c.frame,
      scene: hocmA5c.scene,
      heart: hocmA5c.models.heart,
      flow: hocmA5c.flow,
      tables: hocmA5c.models.tables,
      beam: hocmA5c.beam,
      spec: SPEC,
      phase: 0.34,
      color: hocmA5c.color,
    },
    bnd,
    0,
    new Float64Array(bnd.boxH).fill(0.34),
    raw,
    undefined,
    { disp, vPerp },
  );
  let rootTotal = 0;
  let rootColored = 0;
  let rootMosaic = 0;
  for (let li = bnd.liMin; li <= bnd.liMax; li++) {
    for (let si = bnd.siMin; si <= bnd.siMax; si++) {
      const idx = li * SPEC.samples + si;
      if (hocmA5c.frame.tissue[idx] !== Tissue.Blood || hocmA5c.frame.structure[idx] !== Structure.AorticRoot) continue;
      const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
      rootTotal++;
      if (Number.isFinite(hocmA5c.vel[idx]!)) rootColored++;
      if (raw[g * 4 + 2]! > 0 && disp[g]! >= 0.45) rootMosaic++;
    }
  }
  assert.ok(
    rootTotal > 500 && rootColored / rootTotal >= 0.8 && rootMosaic / rootTotal >= 0.85,
    `Expected HOCM A5C AorticRoot mosaic fill >= 80%, got colored=${rootColored}/${rootTotal}, mosaic=${rootMosaic}/${rootTotal}`,
  );

  // 1b. Live anatomical -4.25° A5C preset also carries crisp mosaic entering AorticRoot with zero LA bleed
  for (const phase of [0.28, 0.34] as const) {
    const a5cLive = renderCanonicalColor('hocm-sam', 'a5c', phase, (base) => nudgedControl(base, -4.25, 0));
    const bndLive = computeDopplerBoxBounds(SPEC, a5cLive.color);
    const rawLive = new Float32Array(bndLive.boxW * bndLive.boxH * 4);
    const dispLive = new Float32Array(bndLive.boxW * bndLive.boxH);
    const vPerpLive = new Float32Array(bndLive.boxW * bndLive.boxH);
    sampleColorFlowBox(
      {
        frame: a5cLive.frame,
        scene: a5cLive.scene,
        heart: a5cLive.models.heart,
        flow: a5cLive.flow,
        tables: a5cLive.models.tables,
        beam: a5cLive.beam,
        spec: SPEC,
        phase,
        color: a5cLive.color,
      },
      bndLive,
      0,
      new Float64Array(bndLive.boxH).fill(phase),
      rawLive,
      undefined,
      { disp: dispLive, vPerp: vPerpLive },
    );
    let liveRootTotal = 0;
    let liveRootCol = 0;
    let liveRootMosaic = 0;
    let liveLaCol = 0;
    for (let li = bndLive.liMin; li <= bndLive.liMax; li++) {
      for (let si = bndLive.siMin; si <= bndLive.siMax; si++) {
        const idx = li * SPEC.samples + si;
        if (a5cLive.frame.tissue[idx] !== Tissue.Blood) continue;
        const st = a5cLive.frame.structure[idx]!;
        const g = (li - bndLive.liMin) * bndLive.boxW + (si - bndLive.siMin);
        if (st === Structure.AorticRoot) {
          liveRootTotal++;
          if (Number.isFinite(a5cLive.vel[idx]!)) liveRootCol++;
          if (rawLive[g * 4 + 2]! > 0 && dispLive[g]! >= 0.45) liveRootMosaic++;
        } else if (st === Structure.LaCavity && Number.isFinite(a5cLive.vel[idx]!)) {
          liveLaCol++;
        }
      }
    }
    assert.ok(
      liveRootTotal > 200 && liveRootCol / liveRootTotal >= 0.85 && liveRootMosaic / liveRootTotal >= 0.9,
      `HOCM live -4.25° A5C @${phase}: expected crisp AorticRoot mosaic (>= 85%), got col=${liveRootCol}/${liveRootTotal}, mosaic=${liveRootMosaic}/${liveRootTotal}`,
    );
    assert.equal(liveLaCol, 0, `HOCM live -4.25° A5C @${phase} must not bleed into LaCavity, got ${liveLaCol} px`);
  }

  // 2. SAM MR origin clamped to zAnn + 0.85 cm on analytic anatomy (skipped when p.anatomy / Rodero is set)
  const hpHocm = hocmA5c.scene.heartPose;
  assert.ok(hpHocm.valves.mitral.samBlend > 0.5);
  const samOrig = mitralRegurgitantOrigin(hocmA5c.flow, hpHocm);
  assert.ok(
    samOrig.z <= hpHocm.zAnn + 0.85 + 1e-6,
    `SAM MR origin z (${samOrig.z.toFixed(2)}) must stay <= zAnn + 0.85 (${(hpHocm.zAnn + 0.85).toFixed(2)})`,
  );
  assert.ok(samOrig.y < 0, `SAM MR origin should anchor posteriorly (y < 0), got y=${samOrig.y.toFixed(2)}`);
  const roderoStubFlow: FlowFieldParams = {
    ...hocmA5c.flow,
    anatomy: {
      mitralImagingPoint: (_hp, pt) => pt,
      ivcOffset: [0, 0, 0],
    },
  };
  const roderoOrig = mitralRegurgitantOrigin(roderoStubFlow, hpHocm);
  assert.ok(
    roderoOrig.z > hpHocm.zAnn + 0.85,
    `Rodero CT anatomy must bypass analytic zAnn+0.85 clamp (got z=${roderoOrig.z.toFixed(2)})`,
  );

  const mvpCase = loadCaseById('mvp-primary-mr');
  const mvpM = buildCaseModels(mvpCase, REST_PATIENT);
  const mvpFlow = buildFlowParams(mvpCase, mvpM.heart, mvpM.tables, mvpM.thorax);
  const mvpHp = computeHeartPose(mvpM.heart, cycleStateAt(mvpM.tables, 0.22, mvpFlow.flowPeaks));
  assert.equal(mvpHp.valves.mitral.samBlend, 0);
  const mvpA: [number, number, number] = [0, 0, 0];
  const mvpB: [number, number, number] = [0, 0, 0];
  mitralFreeEdge(mvpHp.valves.mitral, 0, 0, mvpA);
  mitralFreeEdge(mvpHp.valves.mitral, 1, 0, mvpB);
  const mvpOrig = mitralRegurgitantOrigin(mvpFlow, mvpHp);
  assert.ok(
    Math.abs(mvpOrig.z - 0.5 * (mvpA[2] + mvpB[2])) < 1e-9,
    'Non-SAM mitralRegurgitantOrigin must stay exact A2/P2 midpoint',
  );

  // 3. Posterolateral SAM MR enters LA cleanly in PLAX & A3C while early-systolic @0.18 stays clean
  const samDir = mrJetInitialDirection(hocmA5c.flow.mrJetDirRad);
  const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  sampleFlow(
    hocmA5c.flow,
    hocmA5c.models.tables,
    hpHocm,
    0.34,
    samOrig.x + samDir.x * 0.4 + hpHocm.swingX,
    samOrig.y + samDir.y * 0.4,
    samOrig.z + samDir.z * 0.4,
    fs,
    Structure.LvCavity,
  );
  assert.ok(
    fs.present === 1 && fs.vy < -1.0 && fs.vx > 0.8,
    `SAM MR orifice pocket must bridge cleanly through LvCavity toward LA, got (${fs.vx.toFixed(2)}, ${fs.vy.toFixed(2)}, ${fs.vz.toFixed(2)})`,
  );
  const hocmEarly = renderCanonicalColor('hocm-sam', 'plax', 0.18);
  let earlyLaCol = 0;
  for (let i = 0; i < hocmEarly.vel.length; i++) {
    if (hocmEarly.frame.tissue[i] === Tissue.Blood && hocmEarly.frame.structure[i] === Structure.LaCavity && Number.isFinite(hocmEarly.vel[i]!)) {
      earlyLaCol++;
    }
  }
  assert.equal(earlyLaCol, 0, `Pre-SAM HOCM @0.18 must have 0 LA MR pixels, got ${earlyLaCol}`);
});

test('R26 #9: Auto-Doppler target hygiene — unknown target rejection, presetAnim sync wait, TR angle readout, and newSession displayedFrame reset', async () => {
  // 1. Unknown target never falls through to TR-CW on A4C or PLAX
  for (const viewId of ['a4c', 'plax'] as const) {
    const view = renderCanonicalColor('normal-excellent-window', viewId, 0.28);
    for (const badTarget of ['mitral-cw', 'bogus-target'] as unknown as DopplerTargetId[]) {
      const res = findDopplerTargetFromPolar(view.frame.structure, SPEC, badTarget);
      assert.equal(res.ok, false, `Expected ${badTarget} on ${viewId} to fail`);
      if (!res.ok) {
        assert.equal(res.reason, 'structure-not-visible');
        assert.equal(res.message, 'Objetivo Doppler no reconocido.');
      }
    }
  }

  // 2. trCursorInPlane reports measured beam-jet angle in misaligned-view message while preserving <=20° / <=0.45 cm gates
  {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const baseInp: SimInput = {
      ...baseInput(),
      probe: ctrl,
      modality: 'color',
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
      sessionEpoch: 1,
    };
    const core = new SimulatorCore(c, baseInp);
    try {
      core.step(0.05);
      const mis = core.request({ kind: 'autoDopplerTarget', target: 'tr-cw' });
      assert.ok(mis?.kind === 'autoDopplerTarget' && !mis.result.ok);
      assert.equal(mis.result.reason, 'misaligned-view');
      assert.match(mis.result.message, /\d+°/, `Expected measured beam-jet angle in TR message, got: ${mis.result.message}`);

      // Aimed apical TR window still passes cleanly
      const aim = core.request({ kind: 'trWindow', window: 'apical' });
      assert.ok(aim?.kind === 'trWindow');
      core.setInput({ ...baseInp, probe: aim.aim.control });
      for (let i = 0; i < 16; i++) core.step(0.05, false);
      const synced = core.step(0.1);
      assert.equal(synced?.acquisition?.probe.u, aim.aim.control.u);
      const ok = core.request({ kind: 'autoDopplerTarget', target: 'tr-cw' });
      assert.ok(ok?.kind === 'autoDopplerTarget' && ok.result.ok, `Aimed TR window must succeed: ${JSON.stringify(ok)}`);

      // Distinct !inSector message: shallow depthCm clips the aligned in-plane jet without falsely claiming "fuera de plano"
      const newestFrame = (core as unknown as { cine: { newest: CineFrame } }).cine.newest;
      const shallowRes = trCursorInPlane({
        ...newestFrame,
        spec: { ...newestFrame.spec, depthCm: 5.0 },
      });
      assert.equal(shallowRes.ok, false);
      if (!shallowRes.ok) {
        assert.equal(shallowRes.reason, 'misaligned-view');
        assert.match(shallowRes.message, /fuera del sector visible/i);
        assert.doesNotMatch(shallowRes.message, /fuera de plano/i);
      }

      // 3. SimulatorCore newSession clears stale displayedFrame before next step
      core.setInput({ ...baseInp, sessionEpoch: 2 });
      const afterReset = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
      assert.ok(afterReset?.kind === 'autoDopplerTarget' && !afterReset.result.ok);
      assert.equal(
        afterReset.result.reason,
        'no-frame',
        `newSession must clear displayedFrame so stale frame is never reused (got ${JSON.stringify(afterReset.result)})`,
      );
    } finally {
      core.dispose();
    }
  }

  // 4. runAutoDopplerTarget awaits presetAnim === null and HUD probe sync before requesting autoDopplerTarget
  {
    const original = useSimStore.getState();
    const origHud = useHudStore.getState().hud;
    const origReq = frameBus.request;
    try {
      const m = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
      const plaxProbe = canonicalControl(getViewTarget('plax'), m.heart, m.thorax);
      const a4cProbe = canonicalControl(getViewTarget('a4c'), m.heart, m.thorax);
      let reqCount = 0;
      let observedPresetAnim: unknown = 'unset';
      let observedHudProbe: ProbeControl | null = null;
      frameBus.request = async (req) => {
        if (req.kind === 'autoDopplerTarget') {
          reqCount++;
          observedPresetAnim = useSimStore.getState().presetAnim;
          observedHudProbe = useHudStore.getState().hud?.acquisition?.probe ?? null;
          return {
            kind: 'autoDopplerTarget',
            result: {
              ok: true,
              target: req.target,
              modality: 'm-mode',
              rCm: 10.2,
              thetaRad: -0.25,
              summary: 'TAPSE listo.',
            },
          };
        }
        return null;
      };

      const sessionEpoch = original.sessionEpoch;
      const caseId = original.caseId;
      useSimStore.setState({
        ...original,
        probe: { ...plaxProbe },
        presetAnim: {
          from: { ...plaxProbe },
          to: { ...a4cProbe },
          startMs: Date.now(),
          durationMs: 250,
          viewId: 'a4c',
        },
        frozen: false,
      });
      useHudStore.setState({
        hud: {
          ...(origHud ?? ({} as NonNullable<typeof origHud>)),
          frozen: false,
          acquisition: {
            ...(origHud?.acquisition ?? ({} as NonNullable<NonNullable<typeof origHud>['acquisition']>)),
            caseId,
            sessionEpoch,
            probe: { ...plaxProbe },
          },
        } as NonNullable<typeof origHud>,
      });

      const pending = runAutoDopplerTarget('tapse');
      // Still mid-glide: request must NOT have fired yet
      await new Promise((r) => setTimeout(r, 25));
      assert.equal(reqCount, 0, 'runAutoDopplerTarget must wait while presetAnim is active');

      // Animation ends on A4C probe, but HUD still has stale PLAX acquisition: still must wait!
      useSimStore.setState({ probe: { ...a4cProbe }, presetAnim: null });
      await new Promise((r) => setTimeout(r, 25));
      assert.equal(reqCount, 0, 'runAutoDopplerTarget must wait for HUD probe sync after presetAnim ends');

      // Worker publishes synced A4C HUD frame -> request fires immediately!
      useHudStore.setState({
        hud: {
          ...(useHudStore.getState().hud!),
          acquisition: {
            ...(useHudStore.getState().hud!.acquisition!),
            caseId,
            sessionEpoch,
            probe: { ...a4cProbe },
          },
        },
      });
      const res = await pending;
      assert.equal(res.ok, true);
      assert.equal(reqCount, 1);
      assert.equal(observedPresetAnim, null);
      assert.deepEqual(observedHudProbe, a4cProbe);

      // 4b. Mid-glide freeze or sessionEpoch/case change aborts cleanly without issuing frameBus.request or unfreezing
      reqCount = 0;
      useSimStore.setState({
        ...original,
        caseId,
        sessionEpoch,
        modality: '2d',
        probe: { ...plaxProbe },
        presetAnim: {
          from: { ...plaxProbe },
          to: { ...a4cProbe },
          startMs: Date.now(),
          durationMs: Number.NaN, // non-finite durationMs guard
          viewId: 'a4c',
        },
        frozen: false,
      });
      const abortedByFreeze = runAutoDopplerTarget('tapse');
      await new Promise((r) => setTimeout(r, 15));
      useSimStore.setState({ frozen: true });
      const freezeRes = await abortedByFreeze;
      assert.equal(freezeRes.ok, false);
      assert.equal(reqCount, 0, 'Mid-glide freeze must abort before frameBus.request');
      assert.equal(useSimStore.getState().frozen, true, 'Mid-glide freeze must never be unfrozen');
      assert.equal(useSimStore.getState().modality, '2d', 'Aborted target must not mutate modality');
    } finally {
      frameBus.request = origReq;
      useHudStore.setState({ hud: origHud });
      useSimStore.setState(original, true);
    }
  }
});
