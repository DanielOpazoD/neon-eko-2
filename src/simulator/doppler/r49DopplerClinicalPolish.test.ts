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
  a4cCwValveCursor,
  activeA4cCwValve,
  defaultA4cCwValveForCase,
  isUntouchedPresetPose,
  pwCursorForView,
  spectralCursorForView,
} from '@/app/store/acquisitionSlice';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample } from '@/simulator/anatomy/tissue';
import { probeAngleDifferences } from '@/simulator/probe/poseComparison';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore } from '@/app/store';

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
        cursorThetaRad: 0.41,
        gateDepthCm: 7.2,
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
        cursorThetaRad: 0.08,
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
      const peakAlongCwRay = (
        caseId: 'hocm-sam' | 'aortic-stenosis-severe',
        phase: number,
        probe: ReturnType<typeof canonicalControl>,
        thetaRad: number,
      ) => {
        const c = loadCaseById(caseId);
        const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
        const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
        const flow = buildFlowParams(c, heart, tables, thorax);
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
        const c = loadCaseById(cid);
        const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
        const canon = canonicalControl(getViewTarget('a5c'), heart, thorax);
        const framed = nudgedControl(canon, -4.25, 0);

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
      const { heart: hH, thorax: tH } = buildCaseModels(loadCaseById('hocm-sam'), REST_PATIENT);
      const canonH = canonicalControl(getViewTarget('a5c'), hH, tH);
      const framedH = nudgedControl(canonH, -4.25, 0);
      assert.ok(isUntouchedPresetPose(framedH, useSimStore.getState().probe), 'settled 2D A5C preset sits on -4.25° framing pose');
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
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const canon = canonicalControl(getViewTarget('a5c'), heart, thorax);
      const cur = spectralCursorForView('cw', 'a5c', 16, (80 * Math.PI) / 180, 0);
      const base = {
        probe: canon,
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
      const core = new SimulatorCore(c, base);
      try {
        for (let i = 0; i < 4; i++) core.step(0.05);
        const avCw = core.request({ kind: 'canonicalControl', viewId: 'a5c', focus: 'av-cw' });
        assert.ok(avCw?.kind === 'canonicalControl', `${id}: focus av-cw must resolve`);

        const measureVmax = (probe: typeof canon) => {
          core.setInput({ ...base, probe, modality: '2d' });
          core.step(0.05, false);
          core.setInput({
            ...base,
            probe,
            modality: 'cw',
            cursorThetaRad: cur.cursorThetaRad,
            gateDepthCm: cur.gateDepthCm,
          });
          for (let i = 0; i < 48; i++) core.step(0.05, false);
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
      const framed = nudgedControl(canon, -4.25, 0);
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
      assert.ok(anim2d && isUntouchedPresetPose(framed, anim2d.to), '2D A5C targets -4.25° framed pose');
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
    const { heart, thorax } = buildCaseModels(msCase, REST_PATIENT);
    const a4cOverview = steerSectorInPlane(canonicalControl(getViewTarget('a4c'), heart, thorax), -6);
    const msBase = {
      probe: a4cOverview,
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
    const core = new SimulatorCore(msCase, msBase);
    try {
      for (let i = 0; i < 64; i++) core.step(0.04, false);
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
      core.step(0.05, false);
      core.setInput({ ...msBase, modality: 'cw', cursorThetaRad: vtCur.cursorThetaRad, gateDepthCm: vtCur.gateDepthCm });
      for (let i = 0; i < 64; i++) core.step(0.04, false);
      const tr = core.request({ kind: 'autoTraceBeat' });
      assert.ok(
        tr?.kind === 'autoTraceBeat' && tr.result.ok && tr.result.vmaxMps >= 2.6,
        `MS A4C CW VT must capture TR jet >= 2.6 m/s (got ${tr?.kind === 'autoTraceBeat' && tr.result.ok ? tr.result.vmaxMps.toFixed(2) : 'FAIL'})`,
      );
    } finally {
      core.dispose();
    }
  });
});
