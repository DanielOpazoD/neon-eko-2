import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import {
  ColorFieldDriver,
  sampleColorFlowBox,
} from '@/simulator/core/colorFieldDriver';
import type { SimOutput } from '@/simulator/core/protocol';
import { colorBoxForView, DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import {
  buildFlowParams,
  sampleFlow,
  type FlowSample,
} from '@/simulator/doppler/flow-primitives/flowField';
import { INFLOW_CORE_CM } from '@/simulator/doppler/flow-primitives/jetProfiles';
import {
  beamFrameFromPose,
  nudgedControl,
  poseFromControl,
  steerSectorInPlane,
} from '@/simulator/probe/pose';
import { computeDopplerBoxBounds } from '@/simulator/renderer/gpu/deferredDoppler';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import {
  A5C_2D_FRAMING_TILT_DEG,
  a4cCwValveCursor,
  activeA4cCwValve,
  defaultA4cCwValveForCase,
  isUntouchedPresetPose,
  pwCursorForView,
  spectralCursorForView,
  spectralDefaultForView,
} from '@/app/store/acquisitionSlice';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample } from '@/simulator/anatomy/tissue';
import { probeAngleDifferences } from '@/simulator/probe/poseComparison';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore } from '@/app/store';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { heartDirToTorso } from '@/simulator/anatomy/heartFrame';
import { add, dot, scale, v3 } from '@/core/vec3';

const SPEC = polarSpecFor({ ...DEFAULT_ACQUISITION, persistence: 0 }, 'high');

describe('R49 · Clinical Doppler Polish (AS A5C Sinus Plume, MS Inflow Feathering, Smart CW/TDI Cursor)', () => {
  it('fills the aortic root with post-stenotic turbulent mosaic in BOTH -4.25° anatomical and canonical AS A5C while keeping centerline CW peak exact and LA clean', () => {
    const c = loadCaseById('aortic-stenosis-severe');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, heart, tables, thorax);

    for (const [label, useNudge, phase] of [
      ['AS A5C preset(-4.25) @0.25', true, 0.25],
      ['AS A5C preset(-4.25) @0.30', true, 0.3],
      ['AS A5C canonical @0.25', false, 0.25],
    ] as const) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
      let ctrl = canonicalControl(getViewTarget('a5c')!, heart, thorax);
      if (useNudge) ctrl = nudgedControl(ctrl, -4.25, 0);
      const beam = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
      const scene = { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) };
      const frame = allocPolarFrame(SPEC);
      new ProceduralSliceRenderer().render(scene, beam, SPEC, phase, frame);

      const color = { ...DEFAULT_COLOR, ...colorBoxForView('a5c', SPEC.depthCm, SPEC.sectorRad), persistence: 0 };
      const driver = new ColorFieldDriver();
      driver.resize(SPEC.lines * SPEC.samples);
      const stepped = driver.step({
        frame,
        scene,
        heart,
        flow,
        tables,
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
        seed: c.seed,
        sweepS: 0,
      });

      const bnd = computeDopplerBoxBounds(SPEC, color);
      const raw = new Float32Array(bnd.boxW * bnd.boxH * 4);
      const disp = new Float32Array(bnd.boxW * bnd.boxH);
      const vPerp = new Float32Array(bnd.boxW * bnd.boxH);
      sampleColorFlowBox(
        { frame, scene, heart, flow, tables, beam, spec: SPEC, phase, color },
        bnd,
        0,
        new Float64Array(bnd.boxH).fill(phase),
        raw,
        undefined,
        { disp, vPerp },
      );

      let rootTot = 0;
      let rootCol = 0;
      let rootMosaic = 0;
      let laCol = 0;
      for (let li = bnd.liMin; li <= bnd.liMax; li++) {
        for (let si = bnd.siMin; si <= bnd.siMax; si++) {
          const idx = li * SPEC.samples + si;
          if (frame.tissue[idx] !== Tissue.Blood) continue;
          const st = frame.structure[idx]!;
          const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
          if (st === Structure.AorticRoot) {
            rootTot++;
            if (Number.isFinite(stepped.vel![idx]!)) rootCol++;
            if (raw[g * 4 + 2]! > 0 && disp[g]! >= 0.45) rootMosaic++;
          } else if (st === Structure.LaCavity && Number.isFinite(stepped.vel![idx]!)) {
            laCol++;
          }
        }
      }
      assert.ok(rootTot > 200, `${label}: expected >200 AorticRoot blood samples, got ${rootTot}`);
      assert.ok(
        rootCol / rootTot >= 0.85,
        `${label}: expected >=85% colored AorticRoot fill, got ${rootCol}/${rootTot}`,
      );
      assert.ok(
        rootMosaic / rootTot >= 0.9,
        `${label}: expected >=90% turbulent sinus mosaic, got ${rootMosaic}/${rootTot}`,
      );
      assert.equal(laCol, 0, `${label}: zero color bleed into LaCavity, got ${laCol}`);
    }

    // Centerline rho=0 peak aortic stenosis velocity stays strictly driven by vena-contracta vTract (exact CW Vmax)
    // across severe, moderate, and mild AS (including downstream tAv = 2.0..3.0 cm where vTract decays).
    const ROOT_EXCURSION = 0.85;
    const hpPeak = computeHeartPose(heart, cycleStateAt(tables, 0.25, flow.flowPeaks));
    const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    let peakCenter = 0;
    for (let tAv = 0.0; tAv <= 2.5; tAv += 0.05) {
      sampleFlow(
        flow,
        tables,
        hpPeak,
        0.25,
        flow.avCenter.x + flow.avAxis.x * tAv + hpPeak.swingX,
        flow.avCenter.y + flow.avAxis.y * tAv,
        flow.avCenter.z + hpPeak.zAnn * ROOT_EXCURSION + flow.avAxis.z * tAv,
        fs,
        Structure.AorticRoot,
      );
      if (fs.present) peakCenter = Math.max(peakCenter, Math.hypot(fs.vx, fs.vy, fs.vz));
    }
    assert.ok(
      Math.abs(peakCenter - 4.3618) < 0.01,
      `AS centerline peak velocity must remain invariant (~4.36 m/s), got ${peakCenter.toFixed(4)} m/s`,
    );
    // Mild & moderate AS (avAreaCm2 = 1.5, 1.9): downstream centerline at tAv=2.0..3.0 cm stays dominated by vTract
    for (const area of [1.5, 1.9] as const) {
      const modFlow = { ...flow, avAreaCm2: area };
      const qao = (tables.aorticFlowMlps[Math.round(0.25 * tables.aorticFlowMlps.length)] ?? 0) / 100;
      const vPeakExpected = qao / area;
      for (const tAv of [0.5, 2.0, 3.0] as const) {
        sampleFlow(
          modFlow,
          tables,
          hpPeak,
          0.25,
          modFlow.avCenter.x + modFlow.avAxis.x * tAv + hpPeak.swingX,
          modFlow.avCenter.y + modFlow.avAxis.y * tAv,
          modFlow.avCenter.z + hpPeak.zAnn * ROOT_EXCURSION + modFlow.avAxis.z * tAv,
          fs,
          Structure.AorticRoot,
        );
        const got = fs.present ? Math.hypot(fs.vx, fs.vy, fs.vz) : 0;
        assert.ok(
          got <= vPeakExpected * 1.02 && got > 0.5,
          `AS avArea=${area} tAv=${tAv}: centerline speed ${got.toFixed(3)} m/s out of bounds (vPeak=${vPeakExpected.toFixed(3)})`,
        );
      }
    }

    // Non-stenotic normal A5C stays laminar (never activates stenotic sinus turbulence)
    const norm = loadCaseById('normal-excellent-window');
    const nm = buildCaseModels(norm, REST_PATIENT);
    const nFlow = buildFlowParams(norm, nm.heart, nm.tables, nm.thorax);
    const nHp = computeHeartPose(nm.heart, cycleStateAt(nm.tables, 0.25, nFlow.flowPeaks));
    const nFs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    sampleFlow(
      nFlow,
      nm.tables,
      nHp,
      0.25,
      nFlow.avCenter.x + nFlow.avAxis.x * 0.6 + nHp.swingX,
      nFlow.avCenter.y + nFlow.avAxis.y * 0.6,
      nFlow.avCenter.z + nHp.zAnn * ROOT_EXCURSION + nFlow.avAxis.z * 0.6,
      nFs,
      Structure.AorticRoot,
    );
    assert.ok(nFs.dispersion < 0.25, `Normal A5C root must stay laminar, got disp=${nFs.dispersion.toFixed(3)}`);
  });

  it('feathers the distal MS mitral inflow laterally while preserving exact centerline speed and clean tips', () => {
    const ms = loadCaseById('mitral-stenosis-severe');
    const { heart, thorax, tables } = buildCaseModels(ms, REST_PATIENT);
    const flow = buildFlowParams(ms, heart, tables, thorax);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.65));
    const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };

    // Include MS anterior-leaflet doming shift (+0.38 cm for mvArea=1.1 cm²) to probe true jet centerline rho=0
    const msDomeShiftY = 0.38;
    const sampleAt = (zr: number, rho: number) => {
      sampleFlow(
        flow,
        tables,
        hp,
        0.65,
        flow.mvCenter.x + hp.swingX + rho,
        flow.mvCenter.y + msDomeShiftY,
        hp.zAnn + zr,
        fs,
        Structure.LvCavity,
      );
      return fs.present ? fs.vz : 0;
    };

    // True centerline (rho=0) at leaflet tips (zr = INFLOW_CORE_CM) preserves exact full MS jet (~1.98 m/s)
    const vTipsCenter = sampleAt(INFLOW_CORE_CM, 0);
    assert.ok(vTipsCenter > 1.9, `MS true leaflet-tip centerline velocity should exceed 1.9 m/s, got ${vTipsCenter.toFixed(3)}`);

    // Mid-cavity downstream (zr = 4.0 cm) tapers smoothly across rho: centerline > mid-radius > outer shear
    const vMid0 = sampleAt(4.0, 0);
    const vMidHalf = sampleAt(4.0, 0.55);
    const vMidEdge = sampleAt(4.0, 1.0);
    const vMidFar = sampleAt(4.0, 1.45);
    assert.ok(
      vMid0 > vMidHalf && vMidHalf > vMidEdge && vMidEdge > vMidFar,
      `MS mid-LV radial profile must decrease smoothly outward: ${vMid0.toFixed(2)} > ${vMidHalf.toFixed(2)} > ${vMidEdge.toFixed(2)} > ${vMidFar.toFixed(2)}`,
    );
    // Broadened shear feathering keeps a gentle positive velocity skirt at outer radius rather than a cliff to zero
    assert.ok(
      vMidEdge > 0.25 && vMidEdge < vMid0 * 0.78,
      `Expected smooth feathered outer velocity skirt at rho=1.0 cm, got ${vMidEdge.toFixed(3)} vs center ${vMid0.toFixed(3)}`,
    );
  });

  it('places default CW (A5C) and TDI (A4C with steering compensation, RV-focused) cursors accurately while respecting manual drags and exam privacy', () => {
    // Pure function contract & clamping
    assert.deepEqual(pwCursorForView('suprasternal-arch', 16, (80 * Math.PI) / 180), {
      cursorThetaRad: 0.22,
      gateDepthCm: 9.5,
    });
    const cwA5c = spectralCursorForView('cw', 'a5c', 16, (80 * Math.PI) / 180);
    assert.equal(cwA5c.cursorThetaRad, -0.06);
    assert.equal(cwA5c.gateDepthCm, 12.5);

    const tdiA4cCanon = spectralCursorForView('tdi', 'a4c', 18, (100 * Math.PI) / 180, 0);
    assert.equal(tdiA4cCanon.cursorThetaRad, -0.22);
    assert.equal(tdiA4cCanon.gateDepthCm, 10.9);

    const tdiA4cSteered = spectralCursorForView('tdi', 'a4c', 18, (100 * Math.PI) / 180, -6);
    assert.ok(
      Math.abs(tdiA4cSteered.cursorThetaRad - (-0.22 + (6 * Math.PI) / 180)) < 1e-9,
      `Expected -6° steered A4C TDI cursor ~-0.115 rad, got ${tdiA4cSteered.cursorThetaRad}`,
    );

    const tdiRv = spectralCursorForView('tdi', 'rv-focused', 16, (80 * Math.PI) / 180);
    assert.equal(tdiRv.cursorThetaRad, -0.33);
    assert.equal(tdiRv.gateDepthCm, 12.0);

    const savedSim = useSimStore.getState();
    const savedHud = useHudStore.getState();
    try {
      // 1) A5C -> CW aims through aortic valve (-0.06, 12.5); switching to M-mode resets to neutral (0.05, 9)
      useHudStore.setState({
        hud: { view: { bestViewId: 'a5c', score: 85 } } as unknown as SimOutput,
      });
      useSimStore.setState({
        mode: 'sandbox',
        modality: '2d',
        targetViewId: 'a5c',
        presetAnim: null,
        cursorThetaRad: 0.05,
        gateDepthCm: 9,
        cursorCustom: false,
        frozen: false,
      });
      useSimStore.getState().setModality('cw');
      assert.equal(useSimStore.getState().cursorThetaRad, -0.06);
      assert.equal(useSimStore.getState().gateDepthCm, 12.5);
      useSimStore.getState().setModality('m-mode');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.05);
      assert.equal(useSimStore.getState().gateDepthCm, 9);

      // 2) A4C overview with rotationDeg ~130° and steerSectorInPlane(-6°) recovers exact -6° in-plane shift
      const c = loadCaseById('hfpef-concentric-lvh');
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const a4cOverview = steerSectorInPlane(canonicalControl(getViewTarget('a4c')!, heart, thorax), -6);
      useHudStore.setState({
        hud: { view: { bestViewId: 'a4c', score: 84 } } as unknown as SimOutput,
      });
      useSimStore.setState({
        mode: 'sandbox',
        modality: '2d',
        probe: a4cOverview,
        targetViewId: 'a4c',
        presetAnim: null,
        settings: { ...DEFAULT_ACQUISITION, depthCm: 18, sectorDeg: 100 },
        cursorThetaRad: 0.05,
        gateDepthCm: 9,
        cursorCustom: false,
        frozen: false,
      });
      useSimStore.getState().setModality('tdi');
      assert.ok(
        Math.abs(useSimStore.getState().cursorThetaRad - (-0.22 + (6 * Math.PI) / 180)) < 1e-6,
        `Steered A4C TDI must hit septal annulus (~-0.115 rad), got ${useSimStore.getState().cursorThetaRad}`,
      );
      assert.equal(useSimStore.getState().gateDepthCm, 10.9);

      // 3) RV-focused -> TDI hits lateral tricuspid annulus (-0.33, 12.0); unsteered probe
      const rvCanon = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);
      useHudStore.setState({
        hud: { view: { bestViewId: 'rv-focused', score: 88 } } as unknown as SimOutput,
      });
      useSimStore.setState({
        modality: '2d',
        probe: rvCanon,
        targetViewId: 'rv-focused',
        cursorCustom: false,
      });
      useSimStore.getState().setModality('tdi');
      assert.equal(useSimStore.getState().cursorThetaRad, -0.33);
      assert.equal(useSimStore.getState().gateDepthCm, 12.0);

      // 3b) P1 #1 regression: switching to TDI mid-glide (PLAX -> A4C overview) uses presetAnim.to steering (-6°), NOT in-flight PLAX steering (+12°)
      const plaxSteered = steerSectorInPlane(canonicalControl(getViewTarget('plax')!, heart, thorax), 12);
      useSimStore.setState({
        modality: '2d',
        probe: plaxSteered,
        presetAnim: { from: plaxSteered, to: a4cOverview, startMs: 0, durationMs: 1200, viewId: 'a4c' },
        targetViewId: 'a4c',
        settings: { ...DEFAULT_ACQUISITION, depthCm: 18, sectorDeg: 100 },
        cursorCustom: false,
      });
      useSimStore.getState().setModality('tdi');
      assert.ok(
        Math.abs(useSimStore.getState().cursorThetaRad - (-0.22 + (6 * Math.PI) / 180)) < 1e-6,
        `Mid-glide PLAX->A4C TDI must use destination -6° steering (~-0.115 rad), got ${useSimStore.getState().cursorThetaRad}`,
      );

      // 3c) P1 #2 regression: A4C overview (-6° steer) tilted anteriorly into A5C -> CW compensates -6° (+0.025 rad)
      useHudStore.setState({
        hud: { view: { bestViewId: 'a5c', score: 82 } } as unknown as SimOutput,
      });
      useSimStore.setState({
        modality: '2d',
        probe: a4cOverview,
        presetAnim: null,
        targetViewId: 'a4c',
        cursorCustom: false,
      });
      useSimStore.getState().setModality('cw');
      assert.ok(
        Math.abs(useSimStore.getState().cursorThetaRad - (-0.06 + (6 * Math.PI) / 180)) < 1e-6,
        `Steered A4C->A5C CW must compensate -6° (~+0.045 rad), got ${useSimStore.getState().cursorThetaRad}`,
      );

      // 3d) P1 #3 regression: unrecognized plane (hud.view.bestViewId === null) and null viewId cleanly reset to neutral (0.05, 9)
      useHudStore.setState({
        hud: { view: { bestViewId: null, score: 15 } } as unknown as SimOutput,
      });
      useSimStore.setState({
        modality: 'tdi',
        targetViewId: 'rv-focused',
        cursorThetaRad: -0.33,
        gateDepthCm: 12.0,
        cursorCustom: false,
      });
      useSimStore.getState().setModality('m-mode');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.05);
      assert.equal(useSimStore.getState().gateDepthCm, 9);
      // Unrecognized plane with stale targetViewId='rv-focused' must NOT snap TDI to -0.33
      useSimStore.getState().setModality('tdi');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.05);
      assert.equal(useSimStore.getState().gateDepthCm, 9);

      // 4) Manual drag sets cursorCustom=true and survives modality changes
      useHudStore.setState({
        hud: { view: { bestViewId: 'rv-focused', score: 88 } } as unknown as SimOutput,
      });
      useSimStore.getState().setCursor(0.16, 10.2);
      assert.equal(useSimStore.getState().cursorCustom, true);
      useSimStore.getState().setModality('2d');
      useSimStore.getState().setModality('tdi');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.16);
      assert.equal(useSimStore.getState().gateDepthCm, 10.2);

      // 5) Exam mode NEVER auto-moves cursor on CW or TDI
      useSimStore.setState({
        mode: 'exam',
        examFinished: false,
        modality: '2d',
        targetViewId: 'a5c',
        cursorThetaRad: 0.05,
        gateDepthCm: 9,
        cursorCustom: false,
        cursorByMode: {},
      });
      useHudStore.setState({
        hud: { view: { bestViewId: 'a5c', score: 90 } } as unknown as SimOutput,
      });
      useSimStore.getState().setModality('cw');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.05);
      assert.equal(useSimStore.getState().gateDepthCm, 9);
      useHudStore.setState({
        hud: { view: { bestViewId: 'a4c', score: 90 } } as unknown as SimOutput,
      });
      useSimStore.getState().setModality('tdi');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.05);
      assert.equal(useSimStore.getState().gateDepthCm, 9);

      // 6) R90 cursorByMode + clinical daily defaults: ASE diastolic workflow in A4C (PW -> drag -> TDI -> CW -> PW -> 2D -> PW)
      useHudStore.setState({
        hud: { view: { bestViewId: 'a4c', score: 86 } } as unknown as SimOutput,
      });
      useSimStore.setState({
        mode: 'sandbox',
        examFinished: false,
        modality: '2d',
        probe: a4cOverview,
        targetViewId: 'a4c',
        presetAnim: null,
        settings: { ...DEFAULT_ACQUISITION, depthCm: 18, sectorDeg: 100 },
        cursorThetaRad: 0.05,
        gateDepthCm: 9,
        cursorCustom: false,
        cursorByMode: {},
        frozen: false,
      });
      const steer6 = (6 * Math.PI) / 180;
      useSimStore.getState().setModality('pw');
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - steer6) < 1e-6, 'A4C PW lands on mitral tips');
      assert.equal(useSimStore.getState().gateDepthCm, 9.4);
      // User fine-tunes PW mitral tips gate
      useSimStore.getState().setCursor(0.09, 9.7);
      // Switching to TDI does NOT stay stuck at PW mitral tips — opens on septal annulus
      useSimStore.getState().setModality('tdi');
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - (-0.22 + steer6)) < 1e-6, 'A4C TDI opens on septal annulus');
      assert.equal(useSimStore.getState().gateDepthCm, 10.9);
      // Switching to CW opens on TR jet (not mitral tips or septal annulus)
      useSimStore.getState().setModality('cw');
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - (-0.48 + steer6)) < 1e-6, 'A4C CW opens on TR jet');
      assert.equal(useSimStore.getState().gateDepthCm, 11.4);
      // Switching to M-mode opens on lateral tricuspid annulus for TAPSE
      useSimStore.getState().setModality('m-mode');
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - (-0.58 + steer6)) < 1e-6, 'A4C M-mode opens on TAPSE');
      assert.equal(useSimStore.getState().gateDepthCm, 12.6);
      // Returning to PW (or via 2D toggle) restores user's exact mitral-tip position!
      useSimStore.getState().setModality('pw');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.09);
      assert.equal(useSimStore.getState().gateDepthCm, 9.7);
      useSimStore.getState().setModality('2d');
      useSimStore.getState().setModality('pw');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.09);
      assert.equal(useSimStore.getState().gateDepthCm, 9.7);

      // Additional R90 daily clinical defaults: A5C PW (LVOT), PSAX-AV PW (PA/RVOT), RV-focused M-mode/CW, PLAX M-mode, SC-IVC M-mode
      assert.deepEqual(spectralCursorForView('pw', 'a5c', 16, (80 * Math.PI) / 180), {
        cursorThetaRad: -0.06,
        gateDepthCm: 10.9,
      });
      assert.deepEqual(spectralCursorForView('pw', 'psax-av', 16, (80 * Math.PI) / 180), {
        cursorThetaRad: 0.26,
        gateDepthCm: 5.57,
      });
      assert.deepEqual(spectralCursorForView('m-mode', 'rv-focused', 16, (80 * Math.PI) / 180), {
        cursorThetaRad: -0.31,
        gateDepthCm: 12.6,
      });
      assert.deepEqual(spectralCursorForView('cw', 'rv-focused', 16, (80 * Math.PI) / 180), {
        cursorThetaRad: -0.18,
        gateDepthCm: 11.4,
      });
      assert.deepEqual(spectralCursorForView('m-mode', 'plax', 16, (80 * Math.PI) / 180), {
        cursorThetaRad: -0.04,
        gateDepthCm: 8.0,
      });
      assert.deepEqual(spectralCursorForView('m-mode', 'subcostal-ivc', 16, (80 * Math.PI) / 180), {
        cursorThetaRad: 0.0,
        gateDepthCm: 10.5,
      });
    } finally {
      useSimStore.setState(savedSim);
      useHudStore.setState(savedHud);
    }
  });

  it('R93 Ola 1a: entering CW from untouched A5C 2D preset aligns to canonical outflow plane while preserving 2D, PW, manual moves, and exam mode', async () => {
    const savedSim = useSimStore.getState();
    const savedHud = useHudStore.getState();
    try {
      const cwModelCache = new Map<string, {
        heart: ReturnType<typeof buildCaseModels>['heart'];
        thorax: ReturnType<typeof buildCaseModels>['thorax'];
        tables: ReturnType<typeof buildCaseModels>['tables'];
        flow: ReturnType<typeof buildFlowParams>;
      }>();
      const getCwModels = (caseId: 'hocm-sam' | 'aortic-stenosis-severe') => {
        let entry = cwModelCache.get(caseId);
        if (!entry) {
          const c = loadCaseById(caseId);
          const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
          entry = { heart, thorax, tables, flow: buildFlowParams(c, heart, tables, thorax) };
          cwModelCache.set(caseId, entry);
        }
        return entry;
      };
      const peakAlongCwRay = (
        caseId: 'hocm-sam' | 'aortic-stenosis-severe',
        phase: number,
        probe: ReturnType<typeof canonicalControl>,
        thetaRad: number,
      ) => {
        const { heart, thorax, tables, flow } = getCwModels(caseId);
        const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
        const cls = sceneClassifier({ heart, heartPose: pose, thorax });
        const bm = beamFrameFromPose(poseFromControl(thorax, probe), 1);
        const dx = Math.cos(thetaRad) * bm.forward.x + Math.sin(thetaRad) * bm.lateral.x;
        const dy = Math.cos(thetaRad) * bm.forward.y + Math.sin(thetaRad) * bm.lateral.y;
        const dz = Math.cos(thetaRad) * bm.forward.z + Math.sin(thetaRad) * bm.lateral.z;
        const q = makeSample();
        const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
        let bestAbs = 0;
        let bestAngle = 90;
        for (let r = 6; r <= 14.5; r += 0.1) {
          const tx = bm.origin.x + r * dx;
          const ty = bm.origin.y + r * dy;
          const tz = bm.origin.z + r * dz;
          cls(tx, ty, tz, q);
          const hp = torsoToHeart(heart.frame, { x: tx, y: ty, z: tz });
          sampleFlow(flow, tables, pose, phase, hp.x + pose.swingX, hp.y, hp.z, fs, q.structure);
          if (fs.present) {
            const f = heart.frame;
            const vxT = f.ex.x * fs.vx + f.ey.x * fs.vy + f.ez.x * fs.vz;
            const vyT = f.ex.y * fs.vx + f.ey.y * fs.vy + f.ez.y * fs.vz;
            const vzT = f.ex.z * fs.vx + f.ey.z * fs.vy + f.ez.z * fs.vz;
            const spd = Math.hypot(vxT, vyT, vzT);
            const proj = Math.abs(-(vxT * dx + vyT * dy + vzT * dz));
            if (proj > bestAbs) {
              bestAbs = proj;
              bestAngle = (Math.acos(Math.min(1, proj / Math.max(1e-6, spd))) * 180) / Math.PI;
            }
          }
        }
        return { peakMps: bestAbs, angleDeg: bestAngle };
      };

      for (const [cid, phase] of [
        ['hocm-sam', 0.36],
        ['aortic-stenosis-severe', 0.22],
      ] as const) {
        const { heart, thorax } = getCwModels(cid);
        const canon = canonicalControl(getViewTarget('a5c'), heart, thorax);
        const framed = nudgedControl(canon, A5C_2D_FRAMING_TILT_DEG, 0);

        // 1) A5C preset in 2D keeps exact -4.25° framing pose
        useHudStore.setState({ hud: { view: { bestViewId: 'a5c', score: 80 } } as unknown as SimOutput });
        useSimStore.setState({
          mode: 'sandbox',
          examFinished: false,
          caseId: cid,
          anatomy: 'analytic',
          patient: REST_PATIENT,
          modality: '2d',
          frozen: false,
          probe: framed,
          targetViewId: 'a5c',
          presetAnim: null,
          a5cFramedPreset: { framed, outflow: canon },
          cursorByMode: {},
          cursorCustom: false,
          settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
        });
        assert.ok(isUntouchedPresetPose(framed, useSimStore.getState().probe));

        // 2) Switching 2D -> PW keeps -4.25° framed pose so LVOT PW VTI is completely unchanged
        useSimStore.getState().setModality('pw');
        assert.ok(isUntouchedPresetPose(framed, useSimStore.getState().probe), `${cid}: PW must stay on framed A5C`);

        // 3) Switching PW -> CW steps onto canonical 0° outflow plane and recovers full canonical peak
        useSimStore.getState().setModality('cw');
        const cwState = useSimStore.getState();
        assert.ok(isUntouchedPresetPose(canon, cwState.probe), `${cid}: CW must step to canonical outflow`);
        assert.equal(cwState.a5cFramedPreset, null);
        const canonMetrics = peakAlongCwRay(cid, phase, canon, cwState.cursorThetaRad);
        const liveMetrics = peakAlongCwRay(cid, phase, cwState.probe, cwState.cursorThetaRad);
        const framedMetrics = peakAlongCwRay(cid, phase, framed, cwState.cursorThetaRad);
        assert.ok(
          liveMetrics.peakMps >= canonMetrics.peakMps * 0.97 && liveMetrics.peakMps > framedMetrics.peakMps * 2.0,
          `${cid}: CW peak ${liveMetrics.peakMps.toFixed(2)} must match canonical ${canonMetrics.peakMps.toFixed(2)} (framed was ${framedMetrics.peakMps.toFixed(2)})`,
        );
        assert.ok(
          liveMetrics.angleDeg <= canonMetrics.angleDeg + 0.1,
          `${cid}: CW angle ${liveMetrics.angleDeg.toFixed(1)}° must be <= canonical ${canonMetrics.angleDeg.toFixed(1)}°`,
        );

        // 4) Manual probe nudge clears a5cFramedPreset and CW NEVER overrides learner placement
        useSimStore.setState({
          modality: '2d',
          probe: framed,
          a5cFramedPreset: { framed, outflow: canon },
          cursorByMode: {},
          cursorCustom: false,
        });
        useSimStore.getState().nudgeProbe({ tiltDeg: 1.2 });
        const manualProbe = useSimStore.getState().probe;
        assert.equal(useSimStore.getState().a5cFramedPreset, null);
        useSimStore.getState().setModality('cw');
        const diffManual = probeAngleDifferences(manualProbe, useSimStore.getState().probe);
        assert.ok(
          Math.abs(diffManual.fan) < 1e-6 && Math.abs(diffManual.rock) < 1e-6 && Math.abs(diffManual.twist) < 1e-6,
          `${cid}: manual probe move must never be overridden by CW`,
        );

        // 5) Exam mode NEVER shifts the probe on setModality('cw')
        useSimStore.setState({
          mode: 'exam',
          examFinished: false,
          modality: '2d',
          probe: framed,
          a5cFramedPreset: { framed, outflow: canon },
        });
        useSimStore.getState().setModality('cw');
        assert.ok(isUntouchedPresetPose(framed, useSimStore.getState().probe), `${cid}: exam mode must never auto-shift probe`);
      }

      // 6) Full animated path: startPresetView('a5c') in 2D -> settle animation -> setModality('cw') steps to canonical outflow
      useSimStore.setState({
        mode: 'sandbox',
        examFinished: false,
        caseId: 'hocm-sam',
        anatomy: 'analytic',
        patient: REST_PATIENT,
        modality: '2d',
        frozen: false,
        presetAnim: null,
        a5cFramedPreset: null,
        cursorByMode: {},
        cursorCustom: false,
      });
      await useSimStore.getState().startPresetView('a5c', { byLearner: true });
      const anim2d = useSimStore.getState().presetAnim;
      assert.ok(anim2d && anim2d.viewId === 'a5c', '2D A5C preset should start glide animation');
      useSimStore.getState().tickPresetAnimation(anim2d.startMs + anim2d.durationMs + 50);
      assert.equal(useSimStore.getState().presetAnim, null);
      const { heart: hH, thorax: tH } = getCwModels('hocm-sam');
      const canonH = canonicalControl(getViewTarget('a5c'), hH, tH);
      const framedH = nudgedControl(canonH, A5C_2D_FRAMING_TILT_DEG, 0);
      assert.ok(
        isUntouchedPresetPose(framedH, useSimStore.getState().probe),
        `settled 2D A5C preset sits on ${A5C_2D_FRAMING_TILT_DEG}° framing pose`,
      );
      assert.ok(useSimStore.getState().a5cFramedPreset !== null, 'settled 2D A5C retains a5cFramedPreset');
      useSimStore.getState().setModality('cw');
      assert.ok(isUntouchedPresetPose(canonH, useSimStore.getState().probe), 'entering CW after settled 2D A5C animation steps to canonical outflow');
      assert.equal(useSimStore.getState().a5cFramedPreset, null);

      // 7) Calling startPresetView('a5c') directly in CW mode skips the -4.25° framing tilt
      useSimStore.setState({
        modality: 'cw',
        presetAnim: null,
        a5cFramedPreset: null,
      });
      await useSimStore.getState().startPresetView('a5c', { byLearner: true });
      const animTo = useSimStore.getState().presetAnim?.to ?? useSimStore.getState().probe;
      assert.ok(isUntouchedPresetPose(canonH, animTo), 'startPresetView(a5c) while in CW must aim directly at canonical outflow');
      assert.equal(useSimStore.getState().a5cFramedPreset, null);
    } finally {
      useSimStore.setState(savedSim);
      useHudStore.setState(savedHud);
    }
  });

  it('R93 Ola 1b: calibrated A5C av-cw alignment hits HOCM & Severe AS peaks within ±5.5% (preserving canonical & store handoff) while ±8° manual tilt drops peak >= 35%', async () => {
    const cases = [
      { id: 'hocm-sam' as const, truthVmax: 4.0, minCanonVmax: 3.65 },
      { id: 'aortic-stenosis-severe' as const, truthVmax: 4.48, minCanonVmax: 4.1 },
    ];
    for (const { id, truthVmax, minCanonVmax } of cases) {
      const c = loadCaseById(id);
      const cur = spectralCursorForView('cw', 'a5c', 16, (80 * Math.PI) / 180, 0);
      const initBase = {
        probe: { u: 3.4, v: 0.4, rotationDeg: 25, tiltDeg: 6, rockDeg: -4, pressure: 0.55 },
        patient: REST_PATIENT,
        settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
        modality: '2d' as const,
        frozen: false,
        cineOffset: 0,
        color: { ...DEFAULT_COLOR },
        spectral: spectralDefaultsFor('cw'),
        cursorThetaRad: cur.cursorThetaRad,
        gateDepthCm: cur.gateDepthCm,
        quality: 'low' as const,
        display: { width: 640, height: 480 },
        rendererBackend: 'procedural' as const,
        anatomy: 'analytic' as const,
        imageFormation: 'lattice' as const,
        artifactOverrides: null,
        needSegments: false,
        needStructure: true,
        sessionEpoch: 0,
        hintViewId: null,
        paused: false,
      };
      const core = new SimulatorCore(c, initBase);
      try {
        const { heart, thorax } = core.models;
        const canon = canonicalControl(getViewTarget('a5c'), heart, thorax);
        const base = { ...initBase, probe: canon };
        core.setInput(base);
        for (let i = 0; i < 4; i++) core.step(0.05, false);
        const avCw = core.request({ kind: 'canonicalControl', viewId: 'a5c', focus: 'av-cw' });
        assert.ok(avCw?.kind === 'canonicalControl', `${id}: focus av-cw must resolve`);

        const measureVmax = (probe: typeof canon) => {
          core.setInput({ ...base, probe, modality: '2d' });
          core.setInput({
            ...base,
            probe,
            modality: 'cw',
            cursorThetaRad: cur.cursorThetaRad,
            gateDepthCm: cur.gateDepthCm,
          });
          for (let i = 0; i < 24; i++) core.step(0.10, false, { render2d: false });
          const tr = core.request({ kind: 'autoTraceBeat' });
          return tr?.kind === 'autoTraceBeat' && tr.result.ok ? tr.result.vmaxMps : 0;
        };

        // Canonical A5C with calibrated cursor (-0.06, 12.5) stays accurate (TC 4D / inline / orchestrator)
        const canonVmax = measureVmax(canon);
        assert.ok(
          canonVmax >= minCanonVmax,
          `${id}: canonical A5C CW Vmax at -0.06 rad must be >= ${minCanonVmax} m/s (got ${canonVmax.toFixed(2)})`,
        );

        const alignedVmax = measureVmax(avCw.control);
        const relErr = Math.abs(alignedVmax - truthVmax) / truthVmax;
        assert.ok(
          relErr <= 0.055,
          `${id}: aligned A5C CW Vmax ${alignedVmax.toFixed(2)} m/s must be within ±5.5% of ${truthVmax} m/s (err ${(relErr * 100).toFixed(1)}%)`,
        );

        const misPos = measureVmax(nudgedControl(avCw.control, 8, 0));
        const misNeg = measureVmax(nudgedControl(avCw.control, -8, 0));
        assert.ok(
          misPos <= alignedVmax * 0.65,
          `${id}: +8° manual tilt must drop CW peak >= 35% (got ${misPos.toFixed(2)} vs ${alignedVmax.toFixed(2)})`,
        );
        assert.ok(
          misNeg <= alignedVmax * 0.65,
          `${id}: -8° manual tilt must drop CW peak >= 35% (got ${misNeg.toFixed(2)} vs ${alignedVmax.toFixed(2)})`,
        );
      } finally {
        core.dispose();
      }
    }

    // Store handoff with stubbed frameBus returning distinct canonical & av-cw poses + rejection resilience
    const savedSim = useSimStore.getState();
    const savedReq = frameBus.request;
    try {
      const c = loadCaseById('aortic-stenosis-severe');
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const canon = canonicalControl(getViewTarget('a5c'), heart, thorax);
      const framed = nudgedControl(canon, A5C_2D_FRAMING_TILT_DEG, 0);
      const avCwPose = { ...canon, u: canon.u + 1.8, v: canon.v - 1.1 };

      frameBus.request = async (req) => {
        if (req.kind === 'canonicalControl' && req.viewId === 'a5c') {
          return { kind: 'canonicalControl', control: req.focus === 'av-cw' ? avCwPose : canon };
        }
        return null;
      };
      useSimStore.setState({
        mode: 'sandbox',
        examFinished: false,
        caseId: 'aortic-stenosis-severe',
        anatomy: 'analytic',
        patient: REST_PATIENT,
        modality: '2d',
        frozen: false,
        presetAnim: null,
        a5cFramedPreset: null,
      });
      await useSimStore.getState().startPresetView('a5c', { byLearner: true });
      const anim2d = useSimStore.getState().presetAnim;
      assert.ok(
        anim2d && isUntouchedPresetPose(framed, anim2d.to),
        `2D A5C targets ${A5C_2D_FRAMING_TILT_DEG}° framed pose`,
      );
      useSimStore.getState().tickPresetAnimation(anim2d.startMs + anim2d.durationMs + 50);
      useSimStore.getState().setModality('cw');
      assert.ok(
        isUntouchedPresetPose(avCwPose, useSimStore.getState().probe),
        '2D A5C -> CW steps onto worker av-cw pose via a5cFramedPreset.outflow',
      );

      // Directly pressing A5C while in CW goes straight to av-cw
      await useSimStore.getState().startPresetView('a5c', { byLearner: true });
      const cwAnim = useSimStore.getState().presetAnim;
      assert.ok(
        isUntouchedPresetPose(avCwPose, cwAnim ? cwAnim.to : useSimStore.getState().probe),
        'A5C pressed in CW targets av-cw directly',
      );

      // Rejection on optional av-cw request must NOT break base 2D A5C preset
      frameBus.request = async (req) => {
        if (req.kind === 'canonicalControl' && req.focus === 'av-cw') {
          throw new Error('stale worker');
        }
        if (req.kind === 'canonicalControl' && req.viewId === 'a5c') {
          return { kind: 'canonicalControl', control: canon };
        }
        return null;
      };
      useSimStore.setState({ modality: '2d', presetAnim: null, a5cFramedPreset: null });
      await useSimStore.getState().startPresetView('a5c', { byLearner: true });
      const resAnim = useSimStore.getState().presetAnim;
      assert.ok(resAnim && isUntouchedPresetPose(framed, resAnim.to), '2D A5C still resolves when av-cw rejects');
      assert.ok(
        useSimStore.getState().a5cFramedPreset &&
          isUntouchedPresetPose(canon, useSimStore.getState().a5cFramedPreset!.outflow),
        'fallback outflow stays canonical when av-cw rejects',
      );
    } finally {
      frameBus.request = savedReq;
      useSimStore.setState(savedSim);
    }
  });

  it('R93 Ola 2: A4C CW defaults to VM on mitral lesions (measuring MS PHT & MR Vmax) and VT on non-mitral cases with 1-click VM|VT parity', () => {
    // 1) Case-aware default valve selection across clinical phenotypes
    assert.equal(defaultA4cCwValveForCase('mitral-stenosis-severe'), 'mitral');
    assert.equal(defaultA4cCwValveForCase('hfref-severe-mr'), 'mitral');
    assert.equal(defaultA4cCwValveForCase('mvp-primary-mr'), 'mitral');
    assert.equal(defaultA4cCwValveForCase('normal-excellent-window'), 'tricuspid');
    assert.equal(defaultA4cCwValveForCase('pulmonary-hypertension-rv'), 'tricuspid');
    assert.equal(defaultA4cCwValveForCase('hfpef-concentric-lvh'), 'tricuspid');
    assert.equal(defaultA4cCwValveForCase('hocm-sam'), 'tricuspid');
    assert.equal(defaultA4cCwValveForCase('aortic-stenosis-severe'), 'tricuspid');
    assert.equal(defaultA4cCwValveForCase('aortic-regurgitation-severe'), 'tricuspid');
    assert.equal(defaultA4cCwValveForCase('inferior-rwma'), 'tricuspid');
    assert.equal(defaultA4cCwValveForCase('pericardial-effusion-tamponade'), 'tricuspid');
    assert.equal(defaultA4cCwValveForCase(undefined), 'tricuspid');

    // 2) Active valve detection respects in-plane steering (-6° A4C overview)
    const steer6 = (6 * Math.PI) / 180;
    const vmCur = a4cCwValveCursor('mitral', 18, (100 * Math.PI) / 180, -6);
    const vtCur = a4cCwValveCursor('tricuspid', 18, (100 * Math.PI) / 180, -6);
    assert.ok(Math.abs(vmCur.cursorThetaRad - steer6) < 1e-6);
    assert.ok(Math.abs(vtCur.cursorThetaRad - (-0.48 + steer6)) < 1e-6);
    assert.equal(activeA4cCwValve(vmCur.cursorThetaRad, -6), 'mitral');
    assert.equal(activeA4cCwValve(vtCur.cursorThetaRad, -6), 'tricuspid');

    // 3) End-to-end Severe MS A4C CW with default VM cursor captures E peak (±10%) and PHT (±15%) in 1 click,
    //    and VT cursor captures systolic TR velocity (~3.08 m/s)
    const msCase = loadCaseById('mitral-stenosis-severe');
    const msInit = {
      probe: { u: 3.4, v: 0.4, rotationDeg: 25, tiltDeg: 6, rockDeg: -4, pressure: 0.55 },
      patient: REST_PATIENT,
      settings: { ...DEFAULT_ACQUISITION, depthCm: 18, sectorDeg: 100, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
      modality: 'cw' as const,
      frozen: false,
      cineOffset: 0,
      color: { ...DEFAULT_COLOR },
      spectral: spectralDefaultsFor('cw'),
      cursorThetaRad: vmCur.cursorThetaRad,
      gateDepthCm: vmCur.gateDepthCm,
      quality: 'low' as const,
      display: { width: 640, height: 480 },
      rendererBackend: 'procedural' as const,
      anatomy: 'analytic' as const,
      imageFormation: 'lattice' as const,
      artifactOverrides: null,
      needSegments: false,
      needStructure: true,
      sessionEpoch: 0,
      hintViewId: null,
      paused: false,
    };
    const core = new SimulatorCore(msCase, msInit);
    try {
      const { heart, thorax } = core.models;
      const a4cOverview = steerSectorInPlane(canonicalControl(getViewTarget('a4c'), heart, thorax), -6);
      const msBase = { ...msInit, probe: a4cOverview };
      core.setInput(msBase);
      for (let i = 0; i < 25; i++) core.step(0.10, false, { render2d: false });
      core.step(0.06, false, { render2d: false });
      const pht = core.request({ kind: 'autoMeasureStrip', target: 'mitral-pht' });
      assert.ok(
        pht?.kind === 'autoMeasureStrip' &&
          pht.result.ok &&
          pht.result.target === 'mitral-pht' &&
          pht.result.pht !== null,
      );
      assert.ok(
        Math.abs(pht.result.e.velocityMps - 2.0) / 2.0 <= 0.1,
        `MS A4C CW VM E peak ${pht.result.e.velocityMps.toFixed(2)} must be within ±10% of 2.0 m/s`,
      );
      assert.ok(
        Math.abs(pht.result.pht.phtMs - 200) / 200 <= 0.15,
        `MS A4C CW VM PHT ${pht.result.pht.phtMs.toFixed(1)} ms must be within ±15% of 200 ms`,
      );

      // Switch cursor to VT -> captures systolic TR jet (~3.08 m/s)
      core.setInput({ ...msBase, modality: '2d' });
      core.setInput({ ...msBase, modality: 'cw', cursorThetaRad: vtCur.cursorThetaRad, gateDepthCm: vtCur.gateDepthCm });
      for (let i = 0; i < 25; i++) core.step(0.10, false, { render2d: false });
      core.step(0.06, false, { render2d: false });
      const tr = core.request({ kind: 'autoTraceBeat' });
      assert.ok(
        tr?.kind === 'autoTraceBeat' && tr.result.ok && tr.result.vmaxMps >= 2.6,
        `MS A4C CW VT must capture TR jet >= 2.6 m/s (got ${tr?.kind === 'autoTraceBeat' && tr.result.ok ? tr.result.vmaxMps.toFixed(2) : 'FAIL'})`,
      );
    } finally {
      core.dispose();
    }
  });

  it('R94 PR #100: shadow-guarded focusTrCw aligns A4C & RV-focused TR CW within <20° ASE & ±4.5% Vmax, and preserves store VM|VT / CW->2D->CW / manual-probe / exam-mode guards', async () => {
    // 1) Worker canonicalControl(focus: 'tr-cw') aligns PH & HFrEF on BOTH A4C and RV-focused
    for (const caseId of ['pulmonary-hypertension-rv', 'hfref-severe-mr', 'mitral-stenosis-severe'] as const) {
      const c = loadCaseById(caseId);
      const initBase = {
        probe: { u: 3.4, v: 0.4, rotationDeg: 25, tiltDeg: 6, rockDeg: -4, pressure: 0.55 },
        patient: REST_PATIENT,
        settings: { ...DEFAULT_ACQUISITION, depthCm: 18, sectorDeg: 100, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
        modality: '2d' as const,
        frozen: false,
        cineOffset: 0,
        color: { ...DEFAULT_COLOR },
        spectral: spectralDefaultsFor('cw'),
        cursorThetaRad: 0,
        gateDepthCm: 11,
        quality: 'low' as const,
        display: { width: 640, height: 480 },
        rendererBackend: 'procedural' as const,
        anatomy: 'analytic' as const,
        imageFormation: 'lattice' as const,
        artifactOverrides: null,
        needSegments: false,
        needStructure: true,
        sessionEpoch: 0,
        hintViewId: null,
        paused: false,
      };
      const core = new SimulatorCore(c, initBase);
      try {
        const { heart, thorax } = core.models;
        for (let vIdx = 0; vIdx < 2; vIdx++) {
          const viewId = (['a4c', 'rv-focused'] as const)[vIdx]!;
          const baseCtrl = canonicalControl(getViewTarget(viewId), heart, thorax);
          const initInp = { ...initBase, probe: baseCtrl, sessionEpoch: vIdx };
          core.setInput(initInp);
          core.step(0.05, false);
          const trReq = core.request({ kind: 'canonicalControl', viewId, focus: 'tr-cw' });
          assert.ok(trReq?.kind === 'canonicalControl', `${caseId} ${viewId}: focus tr-cw must resolve`);
          assert.ok(typeof trReq.cursorThetaRad === 'number' && typeof trReq.gateDepthCm === 'number');
          core.setInput({
            ...initInp,
            probe: trReq.control,
            modality: 'cw',
            cursorThetaRad: trReq.cursorThetaRad,
            gateDepthCm: trReq.gateDepthCm,
            spectral: { ...spectralDefaultsFor('cw'), scaleMps: 5, baselineShiftMps: -0.5 },
          });
          for (let i = 0; i < 19; i++) core.step(0.10, false, { render2d: false });
          const lastHud = core.step(0.05, true);
          const check = core.request({ kind: 'autoDopplerTarget', target: 'tr-cw' });
          assert.ok(
            check?.kind === 'autoDopplerTarget' && check.result.ok,
            `${caseId} ${viewId}: trCursorInPlane must pass (<20° ASE): ${check?.kind === 'autoDopplerTarget' && !check.result.ok ? check.result.message : 'no-response'}`,
          );
          const trace = core.request({ kind: 'autoTraceBeat' });
          const truthTr = core.truth.rightHeart.trVmaxMps!;
          assert.ok(trace?.kind === 'autoTraceBeat' && trace.result.ok, `${caseId} ${viewId}: TR CW trace must succeed`);
          const errPct = Math.abs(trace.result.vmaxMps - truthTr) / truthTr;
          assert.ok(
            errPct <= 0.045,
            `${caseId} ${viewId}: CW TR Vmax ${trace.result.vmaxMps.toFixed(2)} vs truth ${truthTr.toFixed(2)} (err ${(errPct * 100).toFixed(1)}% > 4.5%)`,
          );
          assert.equal(lastHud?.view?.bestViewId, viewId, `${caseId} ${viewId}: aligned pose keeps ${viewId}`);
          assert.ok(
            (lastHud?.view?.shadowFraction ?? 1) < 0.25,
            `${caseId} ${viewId}: rib shadow ${(lastHud?.view?.shadowFraction ?? 1).toFixed(2)} must stay < 0.25`,
          );
        }
      } finally {
        core.dispose();
      }
    }

    // 2) Store handoff: PH A4C 2D -> CW -> 2D, Severe MS VM|VT toggle, manual nudge guard, exam mode guard, rejection resilience
    const savedReq = frameBus.request;
    const savedSim = useSimStore.getState();
    try {
      const ph = loadCaseById('pulmonary-hypertension-rv');
      const { heart, thorax } = buildCaseModels(ph, REST_PATIENT);
      const canonA4c = canonicalControl(getViewTarget('a4c'), heart, thorax);
      const overviewA4c = steerSectorInPlane(canonA4c, -6);
      const trPose = nudgedControl(canonA4c, 4.5, -5.0);
      frameBus.request = async (req) => {
        if (req.kind === 'canonicalControl' && req.viewId === 'a4c') {
          return {
            kind: 'canonicalControl',
            control: canonA4c,
            trCw: { control: trPose, cursorThetaRad: -0.5, gateDepthCm: 11.2 },
          };
        }
        return null;
      };

      // PH A4C (VT default): 2D preset stores trCwPreset -> CW aligns to trPose -> 2D restores overviewA4c
      useSimStore.setState({
        mode: 'sandbox',
        caseId: 'pulmonary-hypertension-rv',
        anatomy: 'analytic',
        modality: '2d',
        frozen: false,
        presetAnim: null,
        trCwPreset: null,
        cursorCustom: false,
        cursorByMode: {},
        settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
      });
      await useSimStore.getState().startPresetView('a4c', { byLearner: true });
      const anim = useSimStore.getState().presetAnim!;
      useSimStore.getState().tickPresetAnimation(anim.startMs + anim.durationMs + 50);
      assert.ok(isUntouchedPresetPose(overviewA4c, useSimStore.getState().probe));
      assert.equal(useSimStore.getState().trCwPreset?.alignedForTr, false);

      useSimStore.getState().setModality('cw');
      assert.ok(isUntouchedPresetPose(trPose, useSimStore.getState().probe), 'PH A4C 2D -> CW aligns to tr-cw pose');
      assert.equal(useSimStore.getState().trCwPreset?.alignedForTr, true);
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - -0.5) < 1e-3);

      useSimStore.getState().setModality('2d');
      assert.ok(isUntouchedPresetPose(overviewA4c, useSimStore.getState().probe), 'Exiting CW restores clean 2D A4C pose');
      assert.equal(useSimStore.getState().trCwPreset?.alignedForTr, false);

      // Blocker #1 roundtrip A — PH (VT default): CW -> VM -> 2D -> CW keeps VM pose & mitral cursor in sync
      useSimStore.getState().setModality('cw');
      useSimStore.getState().selectA4cCwValve('mitral');
      const savedPhVmTheta = useSimStore.getState().cursorThetaRad;
      assert.ok(isUntouchedPresetPose(overviewA4c, useSimStore.getState().probe), 'PH CW -> VM restores base A4C pose');
      useSimStore.getState().setModality('2d');
      useSimStore.getState().setModality('cw');
      assert.ok(
        isUntouchedPresetPose(overviewA4c, useSimStore.getState().probe),
        'PH CW -> VM -> 2D -> CW stays on base A4C pose matching saved VM cursor',
      );
      assert.equal(useSimStore.getState().trCwPreset?.alignedForTr, false);
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - savedPhVmTheta) < 1e-6);

      // Blocker #1 roundtrip B — Severe MS (VM default, built from MS anatomy): CW -> VT -> 2D -> CW keeps TR pose & cursor in sync
      const ms = loadCaseById('mitral-stenosis-severe');
      const msModels = buildCaseModels(ms, REST_PATIENT);
      const msCanonA4c = canonicalControl(getViewTarget('a4c'), msModels.heart, msModels.thorax);
      const msOverviewA4c = steerSectorInPlane(msCanonA4c, -6);
      const msTrPose = nudgedControl(msCanonA4c, 4.0, -4.5);
      frameBus.request = async (req) => {
        if (req.kind === 'canonicalControl' && req.viewId === 'a4c') {
          return {
            kind: 'canonicalControl',
            control: msCanonA4c,
            trCw: { control: msTrPose, cursorThetaRad: -0.49, gateDepthCm: 10.6 },
          };
        }
        return null;
      };
      useSimStore.setState({
        caseId: 'mitral-stenosis-severe',
        modality: '2d',
        presetAnim: null,
        trCwPreset: null,
        cursorCustom: false,
        cursorByMode: {},
      });
      await useSimStore.getState().startPresetView('a4c', { byLearner: true });
      const msAnim = useSimStore.getState().presetAnim!;
      useSimStore.getState().tickPresetAnimation(msAnim.startMs + msAnim.durationMs + 50);

      useSimStore.getState().setModality('cw');
      assert.ok(isUntouchedPresetPose(msOverviewA4c, useSimStore.getState().probe), 'Severe MS A4C CW stays on VM plane');
      assert.equal(useSimStore.getState().trCwPreset?.alignedForTr, false);

      useSimStore.getState().selectA4cCwValve('tricuspid');
      const savedMsVtTheta = useSimStore.getState().cursorThetaRad;
      assert.ok(isUntouchedPresetPose(msTrPose, useSimStore.getState().probe), 'Clicking VT aligns to MS tr-cw pose');
      assert.equal(useSimStore.getState().trCwPreset?.alignedForTr, true);

      useSimStore.getState().setModality('2d');
      assert.ok(isUntouchedPresetPose(msOverviewA4c, useSimStore.getState().probe), 'MS VT -> 2D restores base A4C pose');
      useSimStore.getState().setModality('cw');
      assert.ok(
        isUntouchedPresetPose(msTrPose, useSimStore.getState().probe),
        'Severe MS CW -> VT -> 2D -> CW returns to TR-aligned pose matching saved VT cursor',
      );
      assert.equal(useSimStore.getState().trCwPreset?.alignedForTr, true);
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - savedMsVtTheta) < 1e-6);

      useSimStore.getState().selectA4cCwValve('mitral');
      assert.ok(isUntouchedPresetPose(msOverviewA4c, useSimStore.getState().probe), 'Clicking VM restores MS A4C VM pose');
      assert.equal(useSimStore.getState().trCwPreset?.alignedForTr, false);

      // Manual probe nudge clears trCwPreset so learner placement is never overridden
      useSimStore.getState().nudgeProbe({ tiltDeg: 3 });
      assert.equal(useSimStore.getState().trCwPreset, null);
      const manualProbe = useSimStore.getState().probe;
      useSimStore.getState().selectA4cCwValve('tricuspid');
      assert.ok(isUntouchedPresetPose(manualProbe, useSimStore.getState().probe), 'Manual probe stays untouched on VT');

      // Missing optional trCw payload must NOT break base A4C preset
      frameBus.request = async (req) => {
        if (req.kind === 'canonicalControl' && req.viewId === 'a4c') return { kind: 'canonicalControl', control: msCanonA4c };
        return null;
      };
      useSimStore.setState({ modality: '2d', presetAnim: null, trCwPreset: null });
      await useSimStore.getState().startPresetView('a4c', { byLearner: true });
      assert.ok(useSimStore.getState().presetAnim, 'Base A4C preset resolves even without trCw payload');
      assert.equal(useSimStore.getState().trCwPreset, null);
    } finally {
      frameBus.request = savedReq;
      useSimStore.setState(savedSim);
    }
  });

  it('R94 PR #100: PLAX M-mode cursor places -0.04 rad below MV tips for LV cavity (pure cavity, >=67° to LV axis) and +0.12 rad on mitral leaflets for HOCM SAM & severe MS', () => {
    const lvCur = spectralCursorForView('m-mode', 'plax', 16, (80 * Math.PI) / 180, 0, 'normal-excellent-window');
    assert.ok(Math.abs(lvCur.cursorThetaRad - -0.04) < 1e-6, `Expected LV PLAX M-mode -0.04, got ${lvCur.cursorThetaRad}`);

    for (const [caseId, minFs, maxFs] of [
      ['normal-excellent-window', 25, 35],
      ['hfref-severe-mr', 4, 12],
      ['hfpef-concentric-lvh', 24, 35],
    ] as const) {
      const caseCur = spectralCursorForView('m-mode', 'plax', 16, (80 * Math.PI) / 180, 0, caseId);
      assert.ok(Math.abs(caseCur.cursorThetaRad - -0.04) < 1e-6);
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const plax = canonicalControl(getViewTarget('plax'), heart, thorax);
      const bf = beamFrameFromPose(poseFromControl(thorax, plax));
      const dir = add(scale(bf.forward, Math.cos(caseCur.cursorThetaRad)), scale(bf.lateral, Math.sin(caseCur.cursorThetaRad)));
      const lvAxis = heartDirToTorso(heart.frame, v3(0, 0, 1));
      const angleToAxisDeg = (Math.acos(Math.min(1, Math.abs(dot(dir, lvAxis)))) * 180) / Math.PI;
      assert.ok(angleToAxisDeg >= 67, `${caseId}: ray angle to LV long axis ${angleToAxisDeg.toFixed(1)}° must be >= 67°`);

      const edPose = computeHeartPose(heart, cycleStateAt(tables, 0.0));
      const esPose = computeHeartPose(heart, cycleStateAt(tables, 0.34));
      const scanCavity = (hp: ReturnType<typeof computeHeartPose>) => {
        const s = makeSample();
        let first = -1;
        let last = -1;
        let papHits = 0;
        let mvHits = 0;
        for (let r = 2.5; r <= 14.5; r += 0.05) {
          const pt = torsoToHeart(heart.frame, add(bf.origin, scale(dir, r)));
          classifyHeart(heart, hp, pt.x, pt.y, pt.z, s);
          if (s.structure === Structure.PapillaryMuscle) papHits++;
          if (s.structure === Structure.MitralAnterior || s.structure === Structure.MitralPosterior) mvHits++;
          if (s.structure === Structure.LvCavity) {
            if (first < 0) first = r;
            last = r;
          } else if (first >= 0 && r - last > 0.3) break;
        }
        return { diam: first >= 0 ? last - first : 0, papHits, mvHits };
      };
      const ed = scanCavity(edPose);
      const es = scanCavity(esPose);
      assert.equal(ed.papHits + es.papHits, 0, `${caseId}: PLAX M-mode ray must clear papillary muscles`);
      assert.equal(ed.mvHits + es.mvHits, 0, `${caseId}: PLAX M-mode LV ray must clear mitral leaflets`);
      const fs = ((ed.diam - es.diam) / ed.diam) * 100;
      assert.ok(
        fs >= minFs && fs <= maxFs,
        `${caseId} PLAX M-mode (-0.04 rad): EDD=${ed.diam.toFixed(2)}, ESD=${es.diam.toFixed(2)}, FS=${fs.toFixed(1)}% expected [${minFs}, ${maxFs}]%`,
      );
    }

    // HOCM SAM & severe MS keep mitral-leaflet level (+0.12 rad) so M-mode displays SAM & reduced E-F slope
    for (const caseId of ['hocm-sam', 'mitral-stenosis-severe'] as const) {
      const mvCur = spectralCursorForView('m-mode', 'plax', 16, (80 * Math.PI) / 180, 0, caseId);
      assert.ok(Math.abs(mvCur.cursorThetaRad - 0.12) < 1e-6, `${caseId}: expected mitral-level +0.12 rad`);
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const plax = canonicalControl(getViewTarget('plax'), heart, thorax);
      const bf = beamFrameFromPose(poseFromControl(thorax, plax));
      const dir = add(scale(bf.forward, Math.cos(mvCur.cursorThetaRad)), scale(bf.lateral, Math.sin(mvCur.cursorThetaRad)));
      const hitsAt = (ph: number) => {
        const hp = computeHeartPose(heart, cycleStateAt(tables, ph));
        const s = makeSample();
        let mv = 0;
        for (let r = 3; r <= 13; r += 0.025) {
          const pt = torsoToHeart(heart.frame, add(bf.origin, scale(dir, r)));
          classifyHeart(heart, hp, pt.x, pt.y, pt.z, s);
          if (s.structure === Structure.MitralAnterior || s.structure === Structure.MitralPosterior) mv++;
        }
        return mv;
      };
      assert.ok(hitsAt(0.24) > 0 && hitsAt(0.58) > 0, `${caseId}: +0.12 rad must cross mitral leaflets in systole and diastole`);
    }
  });

  it('R95 PR #101: view-aware spectral defaults prevent LVOT aliasing & CW clipping, and on-demand PW/AR alignment achieves <20° ASE with clean roundtrips', async () => {
    // 1) Pure spectral defaults cover PW outflow/inflow and CW MS/MR/TR/AR/AS framing
    const lvotPw = spectralDefaultForView('pw', 'a5c', 'normal-excellent-window');
    assert.ok(lvotPw.scaleMps - lvotPw.baselineShiftMps >= 1.3, 'Normal A5C PW must fit -1.13 m/s LVOT unaliased');
    const rvotPw = spectralDefaultForView('pw', 'psax-av', 'pulmonary-hypertension-rv');
    assert.ok(rvotPw.scaleMps - rvotPw.baselineShiftMps >= 0.9, 'PSAX-AV PW must fit RVOT flow unaliased');
    const msCw = spectralDefaultForView('cw', 'a4c', 'mitral-stenosis-severe', 'mitral');
    assert.equal(msCw.scaleMps, 2.0);
    assert.ok(msCw.scaleMps + msCw.baselineShiftMps >= 2.6, 'Severe MS CW VM must frame 2.0 m/s E wave at ~70% strip');
    const mrCw = spectralDefaultForView('cw', 'a4c', 'hfref-severe-mr', 'mitral');
    assert.ok(mrCw.scaleMps - mrCw.baselineShiftMps >= 5.8, 'HFrEF MR CW must fit -4.8 m/s without clipping');
    const trCw = spectralDefaultForView('cw', 'a4c', 'pulmonary-hypertension-rv', 'tricuspid');
    assert.ok(trCw.scaleMps - trCw.baselineShiftMps >= 4.8, 'PH TR CW must fit -3.77 m/s cleanly');
    const arCw = spectralDefaultForView('cw', 'a5c', 'aortic-regurgitation-severe');
    assert.ok(arCw.scaleMps + arCw.baselineShiftMps >= 5.2, 'Severe AR A5C CW must fit +4.5 m/s diastolic jet');

    // 2) Worker focusLvotPw (A5C PW), focusRvotPw (PH PSAX-AV PW), and shadow-guarded focusArCw (Severe AR A5C CW)
    {
      const norm = loadCaseById('normal-excellent-window');
      const initBase = {
        probe: { u: 3.4, v: 0.4, rotationDeg: 25, tiltDeg: 6, rockDeg: -4, pressure: 0.55 },
        patient: REST_PATIENT,
        settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
        modality: '2d' as const,
        frozen: false,
        cineOffset: 0,
        color: { ...DEFAULT_COLOR },
        spectral: { ...spectralDefaultsFor('pw'), ...lvotPw },
        cursorThetaRad: -0.06,
        gateDepthCm: 10.7,
        quality: 'low' as const,
        display: { width: 640, height: 480 },
        rendererBackend: 'procedural' as const,
        anatomy: 'analytic' as const,
        imageFormation: 'lattice' as const,
        artifactOverrides: null,
        needSegments: false,
        needStructure: true,
        sessionEpoch: 0,
        hintViewId: null,
        paused: false,
      };
      const core = new SimulatorCore(norm, initBase);
      try {
        const { heart, thorax } = core.models;
        const init = { ...initBase, probe: canonicalControl(getViewTarget('a5c'), heart, thorax) };
        core.setInput(init);
        core.step(0.05, false);
        const aligned = core.request({ kind: 'canonicalControl', viewId: 'a5c', focus: 'lvot-pw-intercostal' });
        assert.ok(aligned?.kind === 'canonicalControl' && typeof aligned.cursorThetaRad === 'number' && typeof aligned.gateDepthCm === 'number');
        core.setInput({
          ...init,
          probe: aligned.control,
          modality: 'pw',
          cursorThetaRad: aligned.cursorThetaRad,
          gateDepthCm: aligned.gateDepthCm,
        });
        for (let i = 0; i < 11; i++) core.step(0.10, false, { render2d: false });
        const hud = core.step(0.05, true);
        assert.ok((hud?.gate?.flowAngleDeg ?? 90) <= 15, `Normal A5C PW angle ${hud?.gate?.flowAngleDeg} must be <= 15°`);
        const tr = core.request({ kind: 'autoTraceBeat', outflow: 'lvot' });
        assert.ok(tr?.kind === 'autoTraceBeat' && tr.result.ok, 'Unaliased A5C LVOT PW trace must succeed');
        assert.ok(Math.abs(tr.result.vtiCm - core.truth.lvot.vtiCm) / core.truth.lvot.vtiCm <= 0.08, `LVOT VTI ${tr.result.vtiCm.toFixed(1)} vs ${core.truth.lvot.vtiCm.toFixed(1)}`);
      } finally {
        core.dispose();
      }
    }
    {
      const ph = loadCaseById('pulmonary-hypertension-rv');
      const initBase = {
        probe: { u: 3.4, v: 0.4, rotationDeg: 25, tiltDeg: 6, rockDeg: -4, pressure: 0.55 },
        patient: REST_PATIENT,
        settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
        modality: '2d' as const,
        frozen: false,
        cineOffset: 0,
        color: { ...DEFAULT_COLOR },
        spectral: { ...spectralDefaultsFor('pw'), ...rvotPw },
        ...spectralCursorForView('pw', 'psax-av', 16, (80 * Math.PI) / 180, 0, ph.id),
        quality: 'low' as const,
        display: { width: 640, height: 480 },
        rendererBackend: 'procedural' as const,
        anatomy: 'analytic' as const,
        imageFormation: 'lattice' as const,
        artifactOverrides: null,
        needSegments: false,
        needStructure: true,
        sessionEpoch: 0,
        hintViewId: null,
        paused: false,
      };
      const core = new SimulatorCore(ph, initBase);
      try {
        const { heart, thorax } = core.models;
        const init = { ...initBase, probe: canonicalControl(getViewTarget('psax-av'), heart, thorax) };
        core.setInput(init);
        core.step(0.05, false);
        const aligned = core.request({ kind: 'canonicalControl', viewId: 'psax-av', focus: 'rvot-pw' });
        assert.ok(aligned?.kind === 'canonicalControl' && typeof aligned.cursorThetaRad === 'number' && typeof aligned.gateDepthCm === 'number');
        core.setInput({
          ...init,
          probe: aligned.control,
          modality: 'pw',
          cursorThetaRad: aligned.cursorThetaRad,
          gateDepthCm: aligned.gateDepthCm,
        });
        for (let i = 0; i < 9; i++) core.step(0.10, false, { render2d: false });
        core.step(0.075, false, { render2d: false });
        const hud = core.step(0.05, true);
        assert.ok((hud?.gate?.flowAngleDeg ?? 90) < 20, `PH PSAX-AV RVOT PW angle ${hud?.gate?.flowAngleDeg} must be < 20°`);
      } finally {
        core.dispose();
      }
    }
    {
      const ar = loadCaseById('aortic-regurgitation-severe');
      const initBase = {
        probe: { u: 3.4, v: 0.4, rotationDeg: 25, tiltDeg: 6, rockDeg: -4, pressure: 0.55 },
        patient: REST_PATIENT,
        settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
        modality: '2d' as const,
        frozen: false,
        cineOffset: 0,
        color: { ...DEFAULT_COLOR },
        spectral: { ...spectralDefaultsFor('cw'), ...arCw },
        cursorThetaRad: -0.06,
        gateDepthCm: 12.5,
        quality: 'low' as const,
        display: { width: 640, height: 480 },
        rendererBackend: 'procedural' as const,
        anatomy: 'analytic' as const,
        imageFormation: 'lattice' as const,
        artifactOverrides: null,
        needSegments: false,
        needStructure: true,
        sessionEpoch: 0,
        hintViewId: null,
        paused: false,
      };
      const core = new SimulatorCore(ar, initBase);
      try {
        const { heart, thorax } = core.models;
        const init = { ...initBase, probe: canonicalControl(getViewTarget('a5c'), heart, thorax) };
        core.setInput(init);
        core.step(0.05, false);
        const aligned = core.request({ kind: 'canonicalControl', viewId: 'a5c', focus: 'ar-cw' });
        assert.ok(aligned?.kind === 'canonicalControl');
        core.setInput({ ...init, probe: aligned.control, modality: 'cw' });
        for (let i = 0; i < 9; i++) core.step(0.10, false, { render2d: false });
        core.step(0.075, false, { render2d: false });
        const hud = core.step(0.05, true);
        assert.ok((hud?.gate?.flowAngleDeg ?? 90) <= 20, `Severe AR A5C CW angle ${hud?.gate?.flowAngleDeg} must be <= 20°`);
      } finally {
        core.dispose();
      }
    }

    // 3) Store pwAlignPreset async 2D -> PW -> 2D roundtrip & Severe MS VM -> VT scale auto-expansion
    const savedReq = frameBus.request;
    const savedSim = useSimStore.getState();
    try {
      const ph = loadCaseById('pulmonary-hypertension-rv');
      const { heart, thorax } = buildCaseModels(ph, REST_PATIENT);
      const canonPsax = canonicalControl(getViewTarget('psax-av'), heart, thorax);
      const alignedRvot = nudgedControl(canonPsax, -4.0, 2.0);
      frameBus.request = async (req) => {
        if (req.kind === 'canonicalControl' && req.viewId === 'psax-av') {
          if (req.focus === 'rvot-pw') {
            return { kind: 'canonicalControl', control: alignedRvot, cursorThetaRad: 0.45, gateDepthCm: 8.4 };
          }
          return { kind: 'canonicalControl', control: canonPsax };
        }
        return null;
      };
      useSimStore.setState({
        mode: 'sandbox',
        caseId: 'pulmonary-hypertension-rv',
        anatomy: 'analytic',
        modality: '2d',
        frozen: false,
        presetAnim: null,
        pwAlignPreset: null,
        spectralByMode: {},
        cursorCustom: false,
        cursorByMode: {},
      });
      await useSimStore.getState().startPresetView('psax-av', { byLearner: true });
      const anim = useSimStore.getState().presetAnim!;
      useSimStore.getState().tickPresetAnimation(anim.startMs + anim.durationMs + 50);
      assert.ok(useSimStore.getState().pwAlignPreset?.viewId === 'psax-av' && !useSimStore.getState().pwAlignPreset?.active);

      useSimStore.getState().setModality('pw');
      await new Promise((r) => setTimeout(r, 10));
      assert.ok(isUntouchedPresetPose(alignedRvot, useSimStore.getState().probe), 'PSAX-AV 2D -> PW aligns asynchronously to RVOT');
      assert.equal(useSimStore.getState().pwAlignPreset?.active, true);
      assert.equal(useSimStore.getState().spectral.baselineShiftMps, -0.3);

      useSimStore.getState().setModality('2d');
      assert.ok(isUntouchedPresetPose(canonPsax, useSimStore.getState().probe), 'Exiting PW restores clean 2D PSAX-AV');
      assert.equal(useSimStore.getState().pwAlignPreset?.active, false);

      // Severe MS VM (2.0/+0.8) -> VT automatically widens to 3.5/-1.5 so TR never clips
      useSimStore.setState({
        caseId: 'mitral-stenosis-severe',
        modality: 'cw',
        targetViewId: 'a4c',
        spectral: { ...spectralDefaultsFor('cw'), ...msCw },
      });
      useSimStore.getState().selectA4cCwValve('tricuspid');
      assert.ok(
        useSimStore.getState().spectral.scaleMps - useSimStore.getState().spectral.baselineShiftMps >= 4.8,
        'Switching Severe MS CW VM -> VT must expand negative velocity range so TR does not clip',
      );
    } finally {
      frameBus.request = savedReq;
      useSimStore.setState(savedSim);
    }
  });
});
