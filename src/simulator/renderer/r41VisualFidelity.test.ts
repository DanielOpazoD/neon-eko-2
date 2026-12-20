import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { superiorMediastinumDistance } from '@/simulator/anatomy/thoraxModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { ColorFieldDriver } from '@/simulator/core/colorFieldDriver';
import { mmodeLineSamples } from '@/simulator/core/mmodeStrip';
import { writeCmmColumn, type CmmLine } from '@/simulator/core/strip/cmmColumn';
import {
  colorBoxForView,
  DEFAULT_COLOR,
  VALVE_CLUTTER_RATIO_POW,
} from '@/simulator/doppler/color/colorDoppler';
import {
  CLUTTER_BLOOD_RATIO_POW,
  colorWallFilterRangeMps,
} from '@/simulator/doppler/color/kasaiEstimator';
import { buildFlowParams } from '@/simulator/doppler/flow-primitives/flowField';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import {
  lungBoundaryEchoWeight,
  SUP_MED_ECHO_MIN,
  SUP_MED_EDGE_BLEND,
  SUP_MED_Y_HI_CM,
  SUP_MED_Y_LO_CM,
} from '@/simulator/renderer/acoustic/pleuralBoundary';
import { glslFloat } from '@/simulator/renderer/acoustic/acoustics';
import { dopplerDefinesGlsl, GLSL_DOPPLER_AUTOCORR_FRAG } from '@/simulator/renderer/gpu/glslDoppler';
import { GLSL_PASS_A_MAIN } from '@/simulator/renderer/gpu/glslPasses';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  computeStructureStats,
  cutMapLabelFloor,
  cutMapLabelRank,
  frozenCutMapLabel,
  frozenLabelIds,
  labelObstacles,
  labelsOnCurrentSection,
  nearestSampleLut,
  placeLabels,
  sectionStructures,
} from '@/ui/cutMap';

const renderer = new ProceduralSliceRenderer();

describe('R41 Ola Visual 1 · V1: SSN superior mediastinum lateral seam softening (CPU + WebGL2)', () => {
  it('softens the synthetic cranial superior-mediastinum cylinder seam above y=8 cm while keeping y<=8 cm bit-identical and preserving GLSL parity', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);

    // 1. Strictly untouched below SUP_MED_Y_LO_CM (all non-SSN TTE views)
    assert.equal(lungBoundaryEchoWeight(thorax, 2.55, 7.5, -12.0, 0), 1);
    assert.equal(lungBoundaryEchoWeight(thorax, 2.55, SUP_MED_Y_LO_CM, -12.0, 0), 1);

    // 2. Along the cranial lateral cylinder seam (y > 9.2 cm, |supMd| ~ 0), coherent echo drops to SUP_MED_ECHO_MIN
    const seamW = lungBoundaryEchoWeight(thorax, 2.54, 11.15, -12.10, 0);
    assert.ok(
      Math.abs(superiorMediastinumDistance(2.54, 11.15, -12.10 - thorax.columnShiftCm)) < 0.05,
      'test point should lie on the cranial superior-mediastinum boundary',
    );
    assert.ok(
      seamW <= SUP_MED_ECHO_MIN + 0.03,
      `expected cranial SSN lateral seam echoWeight near ${SUP_MED_ECHO_MIN}, got ${seamW.toFixed(3)}`,
    );

    // 3. Far from the cylinder boundary, echoWeight stays 1 even for y > 10 cm
    assert.equal(lungBoundaryEchoWeight(thorax, 4.5, 11.5, -12.0, 0), 1);

    // 4. Actual suprasternal-arch HIGH render: right-side lung entry amplitude stays subdued (< 2e-3)
    //    while Lung tissue classification and transmission shadowing behind the entry stay intact.
    const ctrl = canonicalControl(getViewTarget('suprasternal-arch')!, heart, thorax);
    const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
    const acq = { ...DEFAULT_ACQUISITION, depthCm: 16, sectorDeg: 80 };
    const spec = polarSpecFor(acq, 'high');
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.35));
    const scene = { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) };
    const frame = allocPolarFrame(spec);
    renderer.render(scene, bm, spec, 0.35, frame);

    let maxSeamAmp = 0;
    let lungEntries = 0;
    let shadowedSamples = 0;
    for (let li = Math.floor(spec.lines * 0.8); li < spec.lines; li++) {
      for (let si = 1; si < spec.samples - 2; si++) {
        const idx = li * spec.samples + si;
        if (frame.tissue[idx] === Tissue.Lung && frame.tissue[idx - 1] !== Tissue.Lung) {
          lungEntries++;
          maxSeamAmp = Math.max(maxSeamAmp, frame.amplitude[idx]!);
          if (frame.transmission[idx + 2]! === 0) shadowedSamples++;
          break;
        }
      }
    }
    assert.ok(lungEntries >= 20, `expected >= 20 right-sector lung entries in SSN, got ${lungEntries}`);
    assert.equal(shadowedSamples, lungEntries, 'lung acoustic shadowing behind softened seam must stay 100% intact');
    assert.ok(
      maxSeamAmp < 2.2e-3,
      `SSN right-sector laser seam peak amplitude ${maxSeamAmp.toExponential(2)} must stay < 2.2e-3 (was 7.05e-3)`,
    );

    // 5. WebGL2 Pass A GLSL mirror contract (using glslFloat for exact float formatting)
    assert.ok(GLSL_PASS_A_MAIN.includes('float superiorMediastinumEchoWeight(vec3 p)'));
    assert.ok(GLSL_PASS_A_MAIN.includes(`p.y <= ${glslFloat(SUP_MED_Y_LO_CM)}`));
    assert.ok(GLSL_PASS_A_MAIN.includes('superiorMediastinumDistance(p.x, p.y, p.z - TH_COL_SHIFT)'));
    assert.ok(
      GLSL_PASS_A_MAIN.includes(`smoothstep(${glslFloat(SUP_MED_Y_LO_CM)}, ${glslFloat(SUP_MED_Y_HI_CM)}, p.y)`),
    );
    assert.ok(GLSL_PASS_A_MAIN.includes(`smoothstep(0.0, ${glslFloat(SUP_MED_EDGE_BLEND)}, edge)`));
    assert.ok(GLSL_PASS_A_MAIN.includes(`1.0 - (1.0 - ${glslFloat(SUP_MED_ECHO_MIN)}) * seam`));
    assert.ok(GLSL_PASS_A_MAIN.includes(`min(aorticCuffEchoWeight(p), superiorMediastinumEchoWeight(p))`));
  });
});

describe('R41 Ola Visual 1 · V2: Partial-volume valve clutter gating in Color Doppler & CMM (CPU + WebGL2)', () => {
  it('suppresses spurious neon leaflet stripes at default clinical WF across closing/opening phases while preserving GLSL & CMM parity', () => {
    assert.ok(
      VALVE_CLUTTER_RATIO_POW > 0 && VALVE_CLUTTER_RATIO_POW < CLUTTER_BLOOD_RATIO_POW * 0.1,
      `VALVE_CLUTTER_RATIO_POW (${VALVE_CLUTTER_RATIO_POW}) must represent thin-leaflet partial-volume power << myocardium`,
    );

    // 1. GLSL mirror lock
    const defs = dopplerDefinesGlsl();
    assert.ok(
      defs.includes(`#define VALVE_CLUTTER_RATIO_POW ${glslFloat(VALVE_CLUTTER_RATIO_POW)}`),
      'dopplerDefinesGlsl must export VALVE_CLUTTER_RATIO_POW',
    );
    assert.ok(
      GLSL_DOPPLER_AUTOCORR_FRAG.includes('(tId == T_VALVE) ? VALVE_CLUTTER_RATIO_POW : CLUTTER_BLOOD_RATIO_POW'),
      'GLSL Pass D1 must apply VALVE_CLUTTER_RATIO_POW on T_VALVE',
    );

    // 2. Real HIGH canonical Color views at peak leaflet closure & opening snaps produce 0 valve clutter pixels at default WF
    const checks: Array<[string, 'a3c' | 'a4c', number]> = [
      ['hocm-sam', 'a3c', 0.992],
      ['hfref-severe-mr', 'a4c', 0.006],
      ['mvp-primary-mr', 'a4c', 0.60],
      ['normal-excellent-window', 'a4c', 0.56],
    ];
    for (const [cid, vid, ph] of checks) {
      const c = loadCaseById(cid);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const flow = buildFlowParams(c, heart, tables, thorax);
      const ctrl = canonicalControl(getViewTarget(vid)!, heart, thorax);
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      const acq = { ...DEFAULT_ACQUISITION, depthCm: 16, sectorDeg: 80 };
      const spec = polarSpecFor(acq, 'high');
      const hp = computeHeartPose(heart, cycleStateAt(tables, ph, flow.flowPeaks));
      const scene = { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) };
      const frame = allocPolarFrame(spec);
      renderer.render(scene, bm, spec, ph, frame);
      const color = { ...DEFAULT_COLOR, ...colorBoxForView(vid, acq.depthCm, spec.sectorRad), persistence: 0 };
      const driver = new ColorFieldDriver();
      driver.resize(spec.lines * spec.samples);
      const stepped = driver.step({
        frame,
        scene,
        heart,
        flow,
        tables,
        beam: bm,
        spec,
        phase: ph,
        probe: ctrl,
        color,
        frequencyMHz: acq.frequencyMHz,
        harmonics: acq.harmonics,
        modelVersion: 1,
        timeS: 0,
        frameIntervalS: 1 / 30,
        seed: c.seed,
      });
      let valvePx = 0;
      for (let i = 0; i < stepped.vel!.length; i++) {
        if (frame.tissue[i] === Tissue.Valve && Number.isFinite(stepped.vel![i]!)) valvePx++;
      }
      assert.equal(valvePx, 0, `${cid} ${vid} ph=${ph}: expected 0 valve clutter pixels at default WF, got ${valvePx}`);
    }

    // 2b. Preservation of low-WF myocardial clutter flash and +12 dB overgain valve flash on Normal A4C ph=0.56
    {
      const c = loadCaseById('normal-excellent-window');
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const flow = buildFlowParams(c, heart, tables, thorax);
      const ctrl = canonicalControl(getViewTarget('a4c')!, heart, thorax);
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      const acq = { ...DEFAULT_ACQUISITION, depthCm: 16, sectorDeg: 80 };
      const spec = polarSpecFor(acq, 'high');
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.56, flow.flowPeaks));
      const scene = { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) };
      const frame = allocPolarFrame(spec);
      renderer.render(scene, bm, spec, 0.56, frame);
      const baseColor = { ...DEFAULT_COLOR, ...colorBoxForView('a4c', acq.depthCm, spec.sectorRad), persistence: 0 };
      const driver = new ColorFieldDriver();
      driver.resize(spec.lines * spec.samples);
      const wfMin = colorWallFilterRangeMps(baseColor.scaleMps).min;
      const lowWf = driver.step({
        frame, scene, heart, flow, tables, beam: bm, spec, phase: 0.56, probe: ctrl,
        color: { ...baseColor, wallFilterMps: wfMin },
        frequencyMHz: acq.frequencyMHz, harmonics: acq.harmonics, modelVersion: 1, timeS: 0, frameIntervalS: 1 / 30, seed: c.seed,
      });
      let myoLowWf = 0;
      for (let i = 0; i < lowWf.vel!.length; i++) {
        if (frame.tissue[i] === Tissue.Myocardium && Number.isFinite(lowWf.vel![i]!)) myoLowWf++;
      }
      assert.ok(myoLowWf >= 500, `expected strong low-WF myocardial clutter flash (>= 500 px), got ${myoLowWf}`);

      const overgain = driver.step({
        frame, scene, heart, flow, tables, beam: bm, spec, phase: 0.56, probe: ctrl,
        color: { ...baseColor, gainDb: 12 },
        frequencyMHz: acq.frequencyMHz, harmonics: acq.harmonics, modelVersion: 1, timeS: 0, frameIntervalS: 1 / 30, seed: c.seed,
      });
      let valveOvergain = 0;
      for (let i = 0; i < overgain.vel!.length; i++) {
        if (frame.tissue[i] === Tissue.Valve && Number.isFinite(overgain.vel![i]!)) valveOvergain++;
      }
      assert.ok(valveOvergain >= 10, `expected +12 dB overgain to recover valve flash (>= 10 px), got ${valveOvergain}`);
    }

    // 3. CMM column parity: a realistic 2-sample thin leaflet at 0.24 m/s & default WF stays clean (0 px),
    //    valve slab drops far below compact myocardium, and tissue=null fallback still handles clutter cleanly.
    const S = 32;
    const makeLine = (tissueId: Tissue | null, onlyMid = false): CmmLine => {
      const ti = tissueId === null ? null : new Uint8Array(S).fill(onlyMid ? Tissue.Blood : tissueId);
      const wv = new Float32Array(S).fill(onlyMid ? 0 : 0.24);
      if (onlyMid && ti && tissueId !== null) {
        ti[15] = tissueId;
        ti[16] = tissueId;
        wv[15] = 0.24;
        wv[16] = 0.24;
      }
      return {
        amp: new Float32Array(S),
        velocity: new Float32Array(S).fill(NaN),
        sigmaV: new Float32Array(S),
        relTrans: new Float32Array(S).fill(0.85),
        wallVelocity: wv,
        tissue: ti,
        shadowGated: true,
      };
    };
    const outThinLeaflet = new Float32Array(S).fill(NaN);
    const outValveSlab = new Float32Array(S).fill(NaN);
    const outMyo = new Float32Array(S).fill(NaN);
    const outNoTissue = new Float32Array(S).fill(NaN);
    writeCmmColumn(makeLine(Tissue.Valve, true), S, DEFAULT_COLOR, 1, { realization: 1, seed: 42 }, 0, 1, outThinLeaflet, null, null);
    writeCmmColumn(makeLine(Tissue.Valve, false), S, DEFAULT_COLOR, 1, { realization: 1, seed: 42 }, 0, 1, outValveSlab, null, null);
    writeCmmColumn(makeLine(Tissue.Myocardium, false), S, DEFAULT_COLOR, 1, { realization: 1, seed: 42 }, 0, 1, outMyo, null, null);
    writeCmmColumn(makeLine(null, false), S, DEFAULT_COLOR, 1, { realization: 1, seed: 42 }, 0, 1, outNoTissue, null, null);
    let thinValvePx = 0;
    let slabValvePx = 0;
    let myoCmmPx = 0;
    let noTissuePx = 0;
    for (let i = 0; i < S; i++) {
      if (Number.isFinite(outThinLeaflet[i]!)) thinValvePx++;
      if (Number.isFinite(outValveSlab[i]!)) slabValvePx++;
      if (Number.isFinite(outMyo[i]!)) myoCmmPx++;
      if (Number.isFinite(outNoTissue[i]!)) noTissuePx++;
    }
    assert.equal(thinValvePx, 0, `expected CMM 2-sample thin leaflet at 0.24 m/s & default WF = 0 px, got ${thinValvePx}`);
    assert.ok(myoCmmPx >= 16, `expected CMM compact myocardium at 0.24 m/s to flash (>= 16 px), got ${myoCmmPx}`);
    assert.equal(noTissuePx, myoCmmPx, 'CMM fallback without tissue map must match myocardial clutter behavior');
    assert.ok(
      slabValvePx < myoCmmPx * 0.4,
      `expected CMM valve slab (${slabValvePx}) far below compact myocardium (${myoCmmPx})`,
    );
  });
});

describe('R41 Ola Visual 1 · V3: Deep myocardial M-mode speckle evolution (PLAX posterior wall)', () => {
  it('evolves posterior-wall myocardial speckle across diastasis pulses while keeping pulse=0 bit-identical and pericardial edge sharp', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('plax')!, heart, thorax);
    const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
    const acq = { ...DEFAULT_ACQUISITION, depthCm: 16, sectorDeg: 80 };
    const spec = polarSpecFor(acq, 'high');
    const S = mmodeLineSamples(acq.depthCm);
    const physics = { ...scenePhysicsFor(c, acq), clutterLevel: 0 };
    // Static diastasis pose (ph = 0.80): purely tests cross-beam speckle evolution at r >= 9.5 cm
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.8));
    const scene = { heart, heartPose: hp, thorax, physics };

    const trace = (pulse: number) => {
      const amp = new Float32Array(S);
      const st = new Uint8Array(S);
      const tr = new Float32Array(S);
      const ti = new Uint8Array(S);
      renderer.renderMmodeLine(scene, bm, spec, S, 0, pulse, amp, st, tr, ti);
      return { amp, st, ti };
    };

    const p0 = trace(0);
    const p16 = trace(16);
    const p128 = trace(128);

    // Collect posterior LV wall indices (r >= 9.5 cm)
    const pwIdx: number[] = [];
    for (let s = 0; s < S; s++) {
      const r = ((s + 0.5) / S) * acq.depthCm;
      if (r >= 9.5 && p0.st[s] === Structure.LvWallInferior && p0.ti[s] === Tissue.Myocardium) {
        pwIdx.push(s);
      }
    }
    assert.ok(pwIdx.length >= 25, `expected >= 25 posterior wall samples at r>=9.5 cm, got ${pwIdx.length}`);

    // Correlation between pulse=0 and pulse=16 in posterior wall must drop well below frozen 1.0;
    // period-128 wrap is exact on samples outside the axial PSF support (±30 samples) of flowing LvCavity blood.
    let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, maxWrap = 0, wrapChecked = 0;
    for (const s of pwIdx) {
      const a = p0.amp[s]!;
      const b = p16.amp[s]!;
      sx += a; sy += b; sxx += a * a; syy += b * b; sxy += a * b;
      let nearBlood = false;
      for (let k = Math.max(0, s - 30); k <= Math.min(S - 1, s + 30); k++) {
        if (p0.ti[k] === Tissue.Blood) {
          nearBlood = true;
          break;
        }
      }
      if (!nearBlood) {
        maxWrap = Math.max(maxWrap, Math.abs(p128.amp[s]! - a));
        wrapChecked++;
      }
    }
    const n = pwIdx.length;
    const corr = (sxy / n - (sx / n) * (sy / n)) / Math.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2));
    assert.ok(corr < 0.8, `posterior wall at r>=9.5 cm must decorrelate across pulses (corr=${corr.toFixed(3)})`);
    assert.ok(wrapChecked >= 10, `expected >= 10 posterior wall samples outside blood PSF support, got ${wrapChecked}`);
    assert.ok(maxWrap < 1e-6, `period-128 wrap must remain exact on posterior wall (maxWrap=${maxWrap})`);

    // Pericardium leading-edge stays strong across pulses (protected from direct cross-beam drift; small
    // ±25% ripple is only the axial PSF sidelobe from adjacent evolving LV myocardium 0.1 cm above it).
    let periPeak0 = 0;
    let periPeak16 = 0;
    for (let s = 0; s < S; s++) {
      if (p0.ti[s] === Tissue.Pericardium && ((s + 0.5) / S) * acq.depthCm > 9.0) {
        periPeak0 = Math.max(periPeak0, p0.amp[s]!);
        periPeak16 = Math.max(periPeak16, p16.amp[s]!);
      }
    }
    // R67 calibrated posterior pericardium blood-pool enhancement balance (~9.8e-3 linear vs old blazing 1.5e-2).
    assert.ok(periPeak0 > 7e-3 && periPeak16 > 7e-3, `expected strong posterior pericardium peak > 7e-3, got p0=${periPeak0}, p16=${periPeak16}`);
    assert.ok(
      Math.abs(periPeak16 - periPeak0) / periPeak0 < 0.3,
      `pericardium leading-edge peak should remain steady across pulses (p0=${periPeak0.toExponential(2)}, p16=${periPeak16.toExponential(2)})`,
    );
  });
});

describe('R41 Ola Visual 1 · V4: CutMap curved-sector containment', () => {
  it('pulls edge-hugging labels (Ao desc in SSN, Pared VD in HOCM A3C, Septo in A4C) inside the curved sector with padding', () => {
    const W = 295;
    const H = 215;
    const measure11 = (text: string) => ({ w: text.length * 6.4, h: 11 });
    const boxInsideSector = (lut: Int32Array, x: number, y: number, text: string) => {
      const { w, h } = measure11(text);
      const x0 = Math.floor(x - w / 2 - 2);
      const x1 = Math.ceil(x + w / 2 + 2);
      const y0 = Math.floor(y - h / 2 - 1);
      const y1 = Math.ceil(y + h / 2 + 1);
      if (x0 < 0 || x1 >= W || y0 < 0 || y1 >= H) return false;
      return (
        lut[y0 * W + x0]! >= 0 &&
        lut[y0 * W + x1]! >= 0 &&
        lut[y1 * W + x0]! >= 0 &&
        lut[y1 * W + x1]! >= 0
      );
    };

    const cases: Array<[string, 'suprasternal-arch' | 'a3c' | 'a4c' | 'plax' | 'psax-av', Structure]> = [
      ['normal-excellent-window', 'suprasternal-arch', Structure.DescendingAorta],
      ['hocm-sam', 'a3c', Structure.RvWall],
      ['normal-excellent-window', 'a4c', Structure.LvWallSeptal],
      ['normal-excellent-window', 'plax', Structure.AorticRoot],
      ['normal-excellent-window', 'psax-av', Structure.AorticValve],
    ];
    for (const [cid, vid, expectedStruct] of cases) {
      const c = loadCaseById(cid);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const ctrl = canonicalControl(getViewTarget(vid)!, heart, thorax);
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      const acq = { ...DEFAULT_ACQUISITION, depthCm: 16, sectorDeg: 80 };
      const spec = polarSpecFor(acq, 'low');
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.25));
      const scene = { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) };
      const frame = allocPolarFrame(spec);
      renderer.render(scene, bm, spec, 0.25, frame);
      const map = computeSectorMapping(spec, W, H, false, 1);
      const lut = nearestSampleLut(spec, map);
      const section = frozenLabelIds(sectionStructures(frame.structure, spec.samples));
      const stats = computeStructureStats(lut, section, W);
      const obs = labelObstacles(map, spec.depthCm, false);
      const labels = placeLabels(
        stats,
        lut,
        section,
        W,
        cutMapLabelFloor(W, H, true),
        measure11,
        undefined,
        frozenCutMapLabel,
        cutMapLabelRank,
        obs,
      );
      const hit = labels.find((l) => l.id === expectedStruct);
      assert.ok(hit, `${cid} ${vid}: expected structure #${expectedStruct} to stay labelled`);
      assert.ok(
        boxInsideSector(lut, hit.x, hit.y, hit.text),
        `${cid} ${vid}: «${hit.text}» at (${hit.x.toFixed(0)},${hit.y.toFixed(0)}) must fit inside curved sector`,
      );
    }

    // Synthetic live labelsOnCurrentSection test: edgeLabel sits comfortably inside canvas bounds (x=112 <= right=134)
    // so fastOk is true, yet overhangs the curved sector mask (lut >= 0 only for x in [20, 120]; 112 + 24.4 > 120).
    // boxInSector must nudge it inward so all four padded corners sit strictly inside lut >= 0 (x <= 95).
    const sw = 160;
    const sh = 80;
    const lut = new Int32Array(sw * sh).fill(-1);
    const ids = new Uint8Array(sw * sh);
    for (let y = 10; y <= 70; y++) {
      for (let x = 20; x <= 120; x++) {
        const k = y * sw + x;
        lut[k] = k;
        ids[k] = Structure.DescendingAorta;
      }
    }
    const edgeLabel = { id: Structure.DescendingAorta, text: 'Ao desc', x: 112, y: 40 };
    const placed = labelsOnCurrentSection([edgeLabel], lut, ids, sw, 40, measure11);
    assert.equal(placed.length, 1);
    const pl = placed[0]!;
    const { w, h } = measure11(pl.text);
    const x0 = Math.floor(pl.x - w / 2 - 2);
    const x1 = Math.ceil(pl.x + w / 2 + 2);
    const y0 = Math.floor(pl.y - h / 2 - 1);
    const y1 = Math.ceil(pl.y + h / 2 + 1);
    assert.ok(pl.x <= 95, `expected labelsOnCurrentSection to nudge rim-clipped label into sector (x=${pl.x})`);
    assert.ok(
      lut[y0 * sw + x0]! >= 0 &&
        lut[y0 * sw + x1]! >= 0 &&
        lut[y1 * sw + x0]! >= 0 &&
        lut[y1 * sw + x1]! >= 0,
      `all 4 padded corners of nudged label at (${pl.x},${pl.y}) must lie inside lut >= 0`,
    );
  });
});
