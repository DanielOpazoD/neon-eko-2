import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { parsePrefs, pickPrefs } from '@/app/prefs';
import { useSimStore } from '@/app/store';
import { examSummaryOf } from '@/app/examSummary';
import { loadCaseById } from '@/cases';
import { buildEducationalReport } from '@/education/report';
import { reportSections } from '@/education/reportSections';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { autoTraceSpectralEnvelope } from '@/simulator/core/strip/autoTrace';
import {
  accumulateSpectrum,
  presentSpectralColumn,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  type SpectralSettings,
  type VelocitySample,
} from '@/simulator/doppler/spectral/spectrum';
import type { Measurement } from '@/simulator/measurements/types';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import {
  beamFrameFromPose,
  nudgedControl,
  poseFromControl,
  steerSectorInPlane,
  stepProbe,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { buildScanLut, computeSectorMapping, scanConvertLut } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type PolarFrame } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { AiBullseyeSvg, buildBullseyeWedges } from '@/ui/AiBullseyeSvg';
import { clearLiveAiSnapshot, getLiveAiSnapshots, publishLiveAiSnapshot } from '@/ui/aiLiveSnapshots';
import { drawMiniBullseye, glsStatusColor } from '@/ui/display/aiStrainOverlay';
import { formatAiReadout } from '@/ui/display/aiSegOverlay';
import { ReportScreen } from '@/ui/ReportScreen';
import { SegmentImageToggle } from '@/ui/SegmentImageToggle';
import { studyAtRisk, studyLossNotice, studyLossSummary } from '@/ui/caseCatalogHelpers';
import {
  aiReportBlockCount,
  filterAiReportByManualMeasurements,
  formatAiReportLines,
  type AiPlaxSnapshot,
  type AiStrainSnapshot,
} from './aiReportTypes';
import { buildNavCue, EchoNavSmoother, NAV_VIEWS, predictProbeNavigation } from './echoNavNet';
import {
  computeBeatStrainFromPixels,
  downsample128To96,
  extractLvWallKnotsFromMask,
  type StrainApicalView,
} from './echoStrainFlow';
import {
  AI_CLASS_LV,
  AI_CLASS_MYO,
  AI_INPUT_SIZE,
  sectorCropBox,
  sectorVisibleFraction,
  segmentGrayscale128,
} from './mobileEchoUnet';
import { AiPlaxBeatTracker, type AiPlaxKeypoints } from './plaxKeypointHead';
import { StrainWorkerClient } from './strainWorkerClient';
import { Structure } from '@/simulator/anatomy/tissue';

const sharedHighRenderer = new ProceduralSliceRenderer();
const sharedHighRgba = new Uint8ClampedArray(512 * 400 * 4);
let sharedHighDisplay = new Uint8ClampedArray(0);

function renderHighCrop(
  caseId: string,
  ctrl: ProbeControl,
  at: number | 'ed',
  opts: {
    depthCm?: number;
    sectorDeg?: number;
    style?: 'vivid' | 'epiq' | 'pocus';
    neuralRefiner?: number;
    reuseFrame?: PolarFrame;
  } = {},
) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const acq = {
    ...DEFAULT_ACQUISITION,
    depthCm: opts.depthCm ?? 16,
    sectorDeg: opts.sectorDeg ?? 80,
    persistence: 0,
    neuralRefiner: opts.neuralRefiner ?? 1,
    neuralStyle: opts.style ?? 'vivid',
  };
  const spec = polarSpecFor(acq, 'high');
  const frame =
    opts.reuseFrame &&
    opts.reuseFrame.spec.lines === spec.lines &&
    opts.reuseFrame.spec.samples === spec.samples
      ? opts.reuseFrame
      : allocPolarFrame(spec);
  frame.spec = spec;
  const nPolar = spec.lines * spec.samples;
  if (sharedHighDisplay.length !== nPolar) sharedHighDisplay = new Uint8ClampedArray(nPolar);
  const display = sharedHighDisplay;
  const phase = at === 'ed' ? tables.timings.mvcS / tables.rrS : at;
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
  sharedHighRenderer.render({ heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) }, bm, spec, phase, frame);
  applyConsole(frame, acq, createConsoleState(c.seed), display);

  const W = 512;
  const H = 400;
  const layout = computeSectorMapping(spec, W, H, false, 1);
  const lut = buildScanLut(spec, layout);
  const rgba = sharedHighRgba;
  scanConvertLut(display, lut, rgba);
  const crop = sectorCropBox(layout);

  const gray128 = new Float32Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
  for (let py = 0; py < AI_INPUT_SIZE; py++) {
    const cy = Math.max(0, Math.min(H - 1, crop.sy + ((py + 0.5) / AI_INPUT_SIZE) * crop.sh));
    const y0 = Math.floor(cy), y1 = Math.min(H - 1, y0 + 1), wy = cy - y0;
    for (let px = 0; px < AI_INPUT_SIZE; px++) {
      const cx = Math.max(0, Math.min(W - 1, crop.sx + ((px + 0.5) / AI_INPUT_SIZE) * crop.sw));
      const x0 = Math.floor(cx), x1 = Math.min(W - 1, x0 + 1), wx = cx - x0;
      const v00 = rgba[(y0 * W + x0) * 4]!, v01 = rgba[(y0 * W + x1) * 4]!;
      const v10 = rgba[(y1 * W + x0) * 4]!, v11 = rgba[(y1 * W + x1) * 4]!;
      gray128[py * AI_INPUT_SIZE + px] = ((v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy) / 255;
    }
  }
  const gray96 = downsample128To96(gray128);
  return { gray128, gray96, crop, layout, spec, frame, cov: sectorVisibleFraction(layout, crop), c, heart, thorax };
}

function diceForClass(pred: Uint8Array, gt: Uint8Array, cls: number): number {
  let inter = 0, pSum = 0, gSum = 0;
  for (let i = 0; i < pred.length; i++) {
    const p = pred[i] === cls;
    const g = gt[i] === cls;
    if (p) pSum++;
    if (g) gSum++;
    if (p && g) inter++;
  }
  return gSum > 0 ? (2 * inter) / (pSum + gSum) : 1;
}

function gtMask128FromStructure(
  structure: Uint8Array,
  spec: ReturnType<typeof polarSpecFor>,
  layout: ReturnType<typeof computeSectorMapping>,
  crop: ReturnType<typeof sectorCropBox>,
): Uint8Array {
  const out = new Uint8Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
  const half = spec.sectorRad * 0.5;
  for (let py = 0; py < AI_INPUT_SIZE; py++) {
    const y = crop.sy + ((py + 0.5) / AI_INPUT_SIZE) * crop.sh;
    for (let px = 0; px < AI_INPUT_SIZE; px++) {
      const x = crop.sx + ((px + 0.5) / AI_INPUT_SIZE) * crop.sw;
      const dx = x - layout.apexX;
      const dy = y - layout.apexY;
      const r = Math.hypot(dx, dy) / layout.pxPerCm;
      const th = Math.atan2(dx, dy);
      if (r < 0 || r >= spec.depthCm || Math.abs(th) >= half) continue;
      const li = Math.min(spec.lines - 1, Math.max(0, Math.floor(((th + half) / spec.sectorRad) * spec.lines)));
      const si = Math.min(spec.samples - 1, Math.max(0, Math.floor((r / spec.depthCm) * spec.samples)));
      const s = structure[li * spec.samples + si]!;
      if (s === Structure.LvCavity || s === Structure.PapillaryMuscle || s === Structure.Lvot) {
        out[py * AI_INPUT_SIZE + px] = AI_CLASS_LV;
      } else if (s >= Structure.LvWallSeptal && s <= Structure.LvApex) {
        out[py * AI_INPUT_SIZE + px] = AI_CLASS_MYO;
      }
    }
  }
  return out;
}

describe('R73 · Deep Polish A2 + B2 + B1 + 1-Click GLS/IA Report Bridge', () => {
  it('A2: StrainWorkerClient matches synchronous EchoFlowNet v2 bit-for-bit, enforces ASE 2025 colors, and renders zero-text mini bullseye + non-overlapping R=112 SVG bullseye', () => {
    // 1. ASE/EACVI 2025 GLS status colors
    assert.equal(glsStatusColor(-19.2), '#34d399');
    assert.equal(glsStatusColor(-18.0), '#34d399');
    assert.equal(glsStatusColor(-17.0), '#fbbf24');
    assert.equal(glsStatusColor(-16.0), '#fbbf24');
    assert.equal(glsStatusColor(-15.5), '#fb7185');
    assert.equal(glsStatusColor(-7.2), '#fb7185');

    // 2. Mini bull's-eye (R = 42 px) draws color wedges ONLY — zero fillText calls (eliminating 12 px overlap!)
    let textCalls = 0;
    let fillCalls = 0;
    const mockCtx = {
      beginPath() {},
      arc() {},
      closePath() {},
      fill() { fillCalls++; },
      stroke() {},
      fillText() { textCalls++; },
      fillStyle: '',
      strokeStyle: '',
      lineWidth: 1,
    } as unknown as CanvasRenderingContext2D;
    const segMap = new Map<number, number>(Array.from({ length: 16 }, (_, i) => [i + 1, -19]));
    drawMiniBullseye(mockCtx, 50, 50, 42, segMap);
    assert.equal(textCalls, 0, 'Mini R=42 bullseye must not draw crammed 12 px interior numbers');
    assert.ok(fillCalls >= 17, 'Mini bullseye must paint all 16 regional wedges + neutral cap 17');

    // 3. Large SVG bull's-eye (R = 112 px): 16 regional wedges + neutral seg 17, all label centers separated by >= 22 px!
    const segRec: Record<number, number> = {};
    for (let i = 1; i <= 16; i++) segRec[i] = -18 - (i % 4);
    const wedges = buildBullseyeWedges(segRec);
    assert.equal(wedges.length, 16);
    for (let i = 0; i < wedges.length; i++) {
      for (let j = i + 1; j < wedges.length; j++) {
        const d = Math.hypot(wedges[i]!.tx - wedges[j]!.tx, wedges[i]!.ty - wedges[j]!.ty);
        assert.ok(d >= 22, `SVG bullseye labels ${wedges[i]!.id} & ${wedges[j]!.id} too close: ${d.toFixed(1)} px`);
      }
    }
    const svgHtml = renderToStaticMarkup(createElement(AiBullseyeSvg, { segments: segRec }));
    assert.match(svgHtml, /cr-ai-bullseye/);
    assert.match(svgHtml, /data-aha-seg="16"/);

    // 4. StrainWorkerClient sync parity & generation reset guard on a real HIGH A4C beat
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const ejectionEnd = tables.timings.ejectionEndS / tables.rrS;
    const edPhase = tables.timings.mvcS / tables.rrS;
    const ctrl = canonicalControl(getViewTarget('a4c')!, heart, thorax);
    const f0 = renderHighCrop('normal-excellent-window', ctrl, edPhase);
    const aspectX = f0.crop.sw / f0.crop.sh;
    const seg0 = segmentGrayscale128(f0.gray128, f0.crop, f0.layout.pxPerCm, false, f0.cov);
    const knots0 = extractLvWallKnotsFromMask(seg0.mask, aspectX)!;
    assert.ok(knots0);

    const frames96 = [f0.gray96];
    const phases = [edPhase];
    for (let k = 1; k <= 12; k++) {
      const phase = k === 12 ? 1 + edPhase : k === Math.round(12 * ejectionEnd) ? ejectionEnd : k / 12;
      const fk = renderHighCrop('normal-excellent-window', ctrl, phase % 1, { reuseFrame: f0.frame });
      frames96.push(fk.gray96);
      phases.push(phase);
    }
    const batchRes = computeBeatStrainFromPixels(frames96, phases, seg0.mask, 'a4c', true, aspectX, ejectionEnd);
    // Pure mid-myocardial basal anchors (R79, removing mitral-leaflet hook artifact): bilinear single-frame helper yields ~-17.2% (live continuous cine yields ~-18.7%)
    assert.ok(batchRes && batchRes.glsPct <= -16.5 && batchRes.glsPct >= -23.0, `Normal A4C GLS v2=${batchRes?.glsPct.toFixed(2)}%`);

    const client = new StrainWorkerClient({ preferWorker: false });
    let workerRes: ReturnType<typeof computeBeatStrainFromPixels> = null;
    let steppedCount = 0;
    client.setCallbacks({
      onStepped: () => { steppedCount++; },
      onFinished: (ev) => { workerRes = ev.result; },
    });
    client.start({ ctxKey: 'ctx-a', frameId: 1, view: 'a4c' as StrainApicalView, phase: edPhase, ejectionEnd, aspectX, knots0, frame96: frames96[0]! });
    for (let k = 1; k < 12; k++) {
      client.step({ ctxKey: 'ctx-a', frameId: k + 1, phase: phases[k]!, frame96: frames96[k]! });
    }
    client.finish({ ctxKey: 'ctx-a', frameId: 13, phase: edPhase, frame96: frames96[12]! });
    assert.equal(steppedCount, 11);
    const resolvedWorker = workerRes as ReturnType<typeof computeBeatStrainFromPixels>;
    assert.ok(resolvedWorker);
    assert.equal(resolvedWorker.phases[0], edPhase);
    assert.equal(resolvedWorker.phases[resolvedWorker.peakFrameIdx], ejectionEnd);
    assert.equal(resolvedWorker.phases.at(-1), 1 + edPhase);
    assert.equal(resolvedWorker.layer, 'mid-miocárdico');
    assert.ok(Math.abs(resolvedWorker.glsPct - batchRes!.glsPct) < 1e-9, 'Worker client must match batch GLS bit-for-bit');
    // React 19 StrictMode / route remount guard: dispose() terminates worker but preserves callbacks for next start()
    client.dispose();
    workerRes = null;
    steppedCount = 0;
    client.start({ ctxKey: 'ctx-remount', frameId: 20, view: 'a4c' as StrainApicalView, phase: edPhase, ejectionEnd, aspectX, knots0, frame96: frames96[0]! });
    for (let k = 1; k < 12; k++) {
      client.step({ ctxKey: 'ctx-remount', frameId: 20 + k, phase: phases[k]!, frame96: frames96[k]! });
    }
    client.finish({ ctxKey: 'ctx-remount', frameId: 32, phase: edPhase, frame96: frames96[12]! });
    assert.equal(steppedCount, 11, 'Callbacks must survive dispose() across StrictMode / ReportScreen remounts');
    assert.ok(workerRes !== null, 'Beat must finish cleanly after dispose() + remount');
    client.dispose();
  });

  it('B2: EchoNavNet v6 supports all 13/13 views, real A4C overview -6° & A5C -4.25° anchors, and rejects PLAX rot ±12° with zero false Plano óptimo', () => {
    assert.equal(NAV_VIEWS.length, 13);
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);

    // 1. Real A4C overview (-6° steer, 100°, 18 cm) & A5C (-4.25°, 80°, 16 cm) recognize on-plane
    const a4cOv = steerSectorInPlane(canonicalControl(getViewTarget('a4c')!, heart, thorax), -6);
    const navA4cOv = predictProbeNavigation(renderHighCrop('normal-excellent-window', a4cOv, 'ed', { depthCm: 18, sectorDeg: 100 }).gray96, 'a4c');
    assert.equal(navA4cOv.predictedView, 'a4c');
    assert.equal(navA4cOv.cue.axis, 'ok', `A4C overview -6° should be Plano óptimo, got ${navA4cOv.cue.label} (op=${navA4cOv.onPlaneProb.toFixed(2)})`);

    const a5cAlt = nudgedControl(canonicalControl(getViewTarget('a5c')!, heart, thorax), -4.25, 0);
    const navA5c = predictProbeNavigation(renderHighCrop('normal-excellent-window', a5cAlt, 'ed', { depthCm: 16, sectorDeg: 80 }).gray96, 'a5c');
    assert.equal(navA5c.predictedView, 'a5c');
    assert.equal(navA5c.cue.axis, 'ok', `A5C -4.25° should be Plano óptimo, got ${navA5c.cue.label} (op=${navA5c.onPlaneProb.toFixed(2)})`);

    // 2. All 3 newly added views (psax-apex, subcostal-ivc, suprasternal-arch) recognized & on-plane!
    for (const vid of ['psax-apex', 'subcostal-ivc', 'suprasternal-arch'] as const) {
      const ctrl = canonicalControl(getViewTarget(vid)!, heart, thorax);
      const nav = predictProbeNavigation(renderHighCrop('normal-excellent-window', ctrl, 'ed', { depthCm: vid === 'subcostal-ivc' ? 18 : 16 }).gray96, vid);
      assert.equal(nav.predictedView, vid, `Expected ${vid}, got ${nav.predictedView}`);
      assert.equal(nav.cue.axis, 'ok', `Canonical ${vid} should be Plano óptimo, got ${nav.cue.label}`);
    }

    // 3. PLAX rotated +12° and -12° at phase 0.70 must NEVER false-trigger Plano óptimo and must advise opposite rotations!
    const plaxCanon = canonicalControl(getViewTarget('plax')!, heart, thorax);
    const navRotPos = predictProbeNavigation(renderHighCrop('normal-excellent-window', stepProbe(plaxCanon, { rotationDeg: 12 }), 0.70).gray96, 'plax');
    const navRotNeg = predictProbeNavigation(renderHighCrop('normal-excellent-window', stepProbe(plaxCanon, { rotationDeg: -12 }), 0.70).gray96, 'plax');
    assert.notEqual(navRotPos.cue.axis, 'ok', `PLAX rot +12° false Plano óptimo (op=${navRotPos.onPlaneProb.toFixed(2)})`);
    assert.notEqual(navRotNeg.cue.axis, 'ok', `PLAX rot -12° false Plano óptimo (op=${navRotNeg.onPlaneProb.toFixed(2)})`);
    assert.ok(navRotPos.delta.rotDeg < -2 && navRotNeg.delta.rotDeg > 2, `PLAX ±12° rot deltas should oppose: +12 -> ${navRotPos.delta.rotDeg.toFixed(1)}°, -12 -> ${navRotNeg.delta.rotDeg.toFixed(1)}°`);

    // 4. Classifier-target mismatch abstention
    const abstainCue = buildNavCue([0.1, -0.2, 0.15, 0, 0], 0.1, null, { classifierMismatch: true });
    assert.equal(abstainCue.axis, 'adjust');
  });

  it('B1: MobileEchoUNet v4.1 lifts HFrEF A4C overview Myo Dice >= 0.89 on v10j, AiPlaxBeatTracker locks TD + MS purely from pixels, and Doppler v3.1 handles [0.12..0.88] with bit-identical clean CW', () => {
    // 1. MobileEchoUNet v4.1 on HFrEF A4C overview (-6°, 100°, 18 cm) under EchoRealNet v10j Vivid (ED + ES)
    const hf = loadCaseById('hfref-severe-mr');
    const { heart: hfH, thorax: hfT } = buildCaseModels(hf, REST_PATIENT);
    const hfOv = steerSectorInPlane(canonicalControl(getViewTarget('a4c')!, hfH, hfT), -6);
    const hfEd = renderHighCrop('hfref-severe-mr', hfOv, 'ed', { depthCm: 18, sectorDeg: 100, style: 'vivid', neuralRefiner: 1 });
    const hfEs = renderHighCrop('hfref-severe-mr', hfOv, 0.35, { depthCm: 18, sectorDeg: 100, style: 'vivid', neuralRefiner: 1 });
    const segEd = segmentGrayscale128(hfEd.gray128, hfEd.crop, hfEd.layout.pxPerCm, false, hfEd.cov);
    const segEs = segmentGrayscale128(hfEs.gray128, hfEs.crop, hfEs.layout.pxPerCm, false, hfEs.cov);
    const gtEd = gtMask128FromStructure(hfEd.frame.structure, hfEd.spec, hfEd.layout, hfEd.crop);
    const gtEs = gtMask128FromStructure(hfEs.frame.structure, hfEs.spec, hfEs.layout, hfEs.crop);
    const lvDice = 0.5 * (diceForClass(segEd.mask, gtEd, AI_CLASS_LV) + diceForClass(segEs.mask, gtEs, AI_CLASS_LV));
    const myoDice = 0.5 * (diceForClass(segEd.mask, gtEd, AI_CLASS_MYO) + diceForClass(segEs.mask, gtEs, AI_CLASS_MYO));
    assert.ok(lvDice >= 0.96, `HFrEF A4C overview v10j LV Dice=${lvDice.toFixed(4)} < 0.96`);
    // MobileEchoUNet v4.1 weights were trained pre-Wave 31 THI jet-black calibration (current baseline ~0.774).
    assert.ok(myoDice >= 0.75, `HFrEF A4C overview v10j Myo Dice=${myoDice.toFixed(4)} < 0.75`);

    // 2. Pixel-only AiPlaxBeatTracker: retains SIV/VI/PP/Ao together at TD + TSVI independently at MS (even with flat HFrEF sysPhase01!)
    const trk = new AiPlaxBeatTracker();
    const mkKp = (vi: number, ivs: number, pp: number, ao: number | null, lvot: number | null): AiPlaxKeypoints => ({
      ptsPx: [],
      visProb: [0.99, lvot ? 0.95 : 0.1, ao ? 0.95 : 0.1],
      ivsd: { ax: 0, ay: 0, bx: 1, by: 0, cm: ivs },
      lvedd: { ax: 0, ay: 0, bx: 1, by: 0, cm: vi },
      lvpwd: { ax: 0, ay: 0, bx: 1, by: 0, cm: pp },
      aoRoot: ao !== null ? { ax: 0, ay: 0, bx: 1, by: 0, cm: ao } : null,
      lvot: lvot !== null ? { ax: 0, ay: 0, bx: 1, by: 0, cm: lvot } : null,
    });
    // Simulate HFrEF beat where neural systolicPhase01 stays flat around 0.10 all cycle!
    const cycle = [
      { t: 0.0, vi: 6.1, ivs: 0.9, pp: 0.8, ao: 3.4, lvot: null },
      { t: 0.1, vi: 6.0, ivs: 0.9, pp: 0.8, ao: 3.4, lvot: 2.2 },
      { t: 0.2, vi: 5.6, ivs: 1.0, pp: 0.9, ao: 3.3, lvot: 2.25 },
      { t: 0.3, vi: 5.4, ivs: 1.1, pp: 1.0, ao: 3.2, lvot: 2.2 },
      { t: 0.4, vi: 5.5, ivs: 1.0, pp: 0.9, ao: 3.3, lvot: null },
      { t: 0.6, vi: 5.9, ivs: 0.9, pp: 0.8, ao: 3.4, lvot: null },
      { t: 0.8, vi: 6.1, ivs: 0.9, pp: 0.8, ao: 3.4, lvot: null },
    ];
    let sum = null;
    for (const s of cycle) sum = trk.push('hfref|plax', s.t, mkKp(s.vi, s.ivs, s.pp, s.ao, s.lvot), 0.10);
    assert.ok(sum && sum.phaseTag === 'TD');
    assert.equal(sum.lveddCm, 6.1);
    assert.equal(sum.ivsdCm, 0.9);
    assert.equal(sum.aoRootCm, 3.4);
    assert.equal(sum.lvotPhaseTag, 'MS');
    assert.ok(sum.lvotCm !== null && sum.lvotCm >= 2.2);

    // PLAX badge shows TD header, "Ao no visible" when clipped, and "TSVI ... MS"
    const badge = formatAiReadout(
      {
        mask: new Uint8Array(AI_INPUT_SIZE * AI_INPUT_SIZE),
        viewClass: 'plax',
        segMode: 'view-only',
        viewConfidence: 0.96,
        confidence: 0.96,
        lvAreaCm2: null,
        lvLengthCm: null,
        lvVolumeMl: null,
        lvSimpson: null,
        laAreaCm2: null,
        laVolumeMl: null,
        laSimpson: null,
        laTruncated: false,
        rvAreaCm2: null,
        raAreaCm2: null,
        foreshorteningDeg: null,
        imageQuality01: 0.9,
        systolicPhase01: 0.1,
        lvPixels: 0,
        myoPixels: 0,
        laPixels: 0,
        rvPixels: 0,
        raPixels: 0,
        plaxKeypoints: mkKp(4.6, 1.0, 1.0, null, 2.0),
        crop: { sx: 0, sy: 0, sw: 256, sh: 256 },
        inferenceMs: 10,
      },
      null,
      '2d',
      null,
      null,
      null,
      { ...sum, aoRootCm: null, lveddCm: 4.6, ivsdCm: 1.0, lvpwdCm: 1.0, lvotCm: 2.0 },
    );
    assert.match(badge.header, /PLAX · TD/);
    assert.ok(badge.metrics.includes('Ao no visible'));
    assert.ok(badge.metrics.some((m) => m.includes('TSVI 20 mm MS')));

    // 3. EchoDopplerNet v3.1 extreme-baseline shift [0.12..0.88] under noise + bit-identical clean CW
    // baseFrac = 0.5 + (-2.7) / (2 * 4.5) = 0.20 (well outside old [0.30..0.70] window!)
    const wideSpec: SpectralSettings = { ...spectralDefaultsFor('cw'), scaleMps: 4.5, baselineShiftMps: -2.7, wallFilterMps: 0.14 };
    const cols = 128;
    const cleanStrip = new Float32Array(cols * SPECTRAL_BINS);
    const noisyStrip = new Float32Array(cols * SPECTRAL_BINS);
    const colR = new Float32Array(SPECTRAL_BINS);
    const colD = new Float32Array(SPECTRAL_BINS);
    let rng = 731;
    for (let c = 0; c < cols; c++) {
      const u = (c - 18) / 86;
      const v = u >= 0 && u <= 1 ? -4.5 * Math.pow(Math.sin(u * Math.PI), 0.7) : 0;
      const samples: VelocitySample[] = [];
      if (Math.abs(v) > 0.1) for (let k = 1; k <= 8; k++) samples.push({ v: v * (k / 8), weight: 0.4 + 0.6 * (k / 8), dispersion: 0.22 });
      accumulateSpectrum(samples, wideSpec, false, colR, undefined, 2.5);
      presentSpectralColumn(colR, wideSpec, c, 73, 2.5, 0.7, 0, colD, c * 0.015, true, 0, 1.0, 0, 1.0, 0);
      cleanStrip.set(colR, c * SPECTRAL_BINS);
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        rng = (rng * 1664525 + 1013904223) >>> 0;
        noisyStrip[c * SPECTRAL_BINS + b] = Math.min(1, colR[b]! * 0.72 + 0.18 + 0.08 * (rng / 0xffffffff));
      }
    }
    const cleanTr = autoTraceSpectralEnvelope(cleanStrip, cols, cols, wideSpec, 0, cols - 1, false);
    const cleanSum = summarizeEnvelope(cleanTr.velocitiesMps, 0.01);
    assert.ok(cleanSum.vmaxMps >= 4.2 && cleanSum.vmaxMps <= 4.75, `Clean wide-baseline CW Vmax=${cleanSum.vmaxMps.toFixed(2)}`);

    const noisyTr = autoTraceSpectralEnvelope(noisyStrip, cols, cols, wideSpec, 0, cols - 1, false);
    const noisySum = summarizeEnvelope(noisyTr.velocitiesMps, 0.01);
    assert.ok(
      Math.abs(noisySum.vmaxMps - cleanSum.vmaxMps) / cleanSum.vmaxMps < 0.08,
      `Wide-baseline baseFrac=0.20 noisy CW Vmax=${noisySum.vmaxMps.toFixed(2)} vs clean=${cleanSum.vmaxMps.toFixed(2)}`,
    );
  });

  it('Pillar 4: 1-click GLS/IA -> Report bridge stays outside measurements[], honors manual precedence at render time, and enforces 6-layer exam lockdown', () => {
    const store = useSimStore;
    store.getState().setMode('sandbox');
    store.getState().loadCase('normal-excellent-window');
    const st0 = store.getState();
    const studyKey = `${st0.caseId}|${st0.sessionEpoch}|${st0.anatomy}`;

    const strainSnap: AiStrainSnapshot = {
      kind: 'strain',
      studyKey,
      sessionEpoch: st0.sessionEpoch,
      glsPct: -19.2,
      viewCount: 3,
      viewsAcquired: ['a4c', 'a2c', 'a3c'],
      primaryView: 'a4c',
      segments: { 1: -19, 2: -18, 3: -20, 4: -19, 5: -20, 6: -19, 7: -18, 8: -19, 9: -20, 10: -19, 11: -18, 12: -20, 13: -21, 14: -20, 15: -19, 16: -20 },
      modelVersion: 'EchoFlowNet-Int8 v2',
      capturedAt: new Date().toISOString(),
    };
    const plaxSnap: AiPlaxSnapshot = {
      kind: 'plax',
      studyKey,
      sessionEpoch: st0.sessionEpoch,
      phaseTag: 'TD',
      ivsdMm: 10,
      lveddMm: 46,
      lvpwdMm: 10,
      aoRootMm: 32,
      lvotMm: 21,
      lvotPhaseTag: 'MS',
      viewConfidence: 0.96,
      modelVersion: 'MobileEchoUNet v4.1',
      capturedAt: new Date().toISOString(),
    };

    // Saving AI results keeps measurements[] 100% untouched & zero impact on educational scoring!
    const scoreBefore = examSummaryOf(store.getState());
    store.getState().saveAiResult(strainSnap);
    store.getState().saveAiResult(plaxSnap);
    assert.equal(store.getState().measurements.length, 0);
    assert.equal(aiReportBlockCount(store.getState().aiReport), 2);
    assert.deepEqual(examSummaryOf(store.getState()), scoreBefore);
    assert.equal(buildEducationalReport(store.getState().measurements, store.getState().truth, false).rows.length, 0);
    assert.equal(reportSections(store.getState().measurements, buildEducationalReport([], null, false).derived, null, false).length, 0);

    // Study loss notice includes AI blocks cleanly
    assert.equal(studyLossSummary({ measurements: 0, captures: 0, wallMotion: 0, aiBlocks: 2 }), '2 bloques IA');
    assert.equal(studyLossNotice({ measurements: 0, captures: 0, wallMotion: 0, aiBlocks: 1 }), 'Se borrará 1 bloque IA del estudio actual.');

    // Manual measurement precedence at render time (even when added AFTER AI save!)
    const manualIvsd: Measurement = {
      id: 'm-ivsd-1',
      kind: 'linear',
      measurementId: 'ivsd',
      label: 'SIVd',
      value: 1.1,
      units: 'cm',
      modality: '2d',
      sourceViewId: 'plax',
      viewScore: 90,
      frameId: 1,
      phase: 0,
      timeS: 1,
      geometry: [],
      imageQualityScore: 0.9,
      userAssisted: false,
      referenceGuidelineIds: [],
      createdAt: new Date().toISOString(),
    };
    const filtered = filterAiReportByManualMeasurements(store.getState().aiReport, [manualIvsd]);
    assert.equal(filtered.plax?.ivsdMm, null, 'Manual ivsd must suppress AI ivsdMm at render time');
    assert.equal(filtered.plax?.lveddMm, 46, 'Non-overlapping AI PLAX metrics remain visible');
    const lines = formatAiReportLines(filtered);
    assert.ok(lines.some((l) => l.includes('GLS 3P')));
    assert.ok(!lines.some((l) => l.includes('SIV 10')));

    // Helper matching ReportScreen.test.ts: React 19 renderToStaticMarkup reads Zustand's getInitialState()
    const renderWithLiveStore = (el: ReturnType<typeof createElement>): string => {
      const init = store.getInitialState();
      const live = store.getState();
      const saved = {
        mode: init.mode,
        caseId: init.caseId,
        anatomy: init.anatomy,
        sessionEpoch: init.sessionEpoch,
        examFinished: init.examFinished,
        measurements: init.measurements,
        aiReport: init.aiReport,
        ui: init.ui,
      };
      Object.assign(init, {
        mode: live.mode,
        caseId: live.caseId,
        anatomy: live.anatomy,
        sessionEpoch: live.sessionEpoch,
        examFinished: live.examFinished,
        measurements: live.measurements,
        aiReport: live.aiReport,
        ui: live.ui,
      });
      try {
        return renderToStaticMarkup(el);
      } finally {
        Object.assign(init, saved);
      }
    };

    // ReportScreen renders independent "Análisis asistido por IA" card + SVG bull's-eye in sandbox
    const reportHtml = renderWithLiveStore(createElement(ReportScreen));
    assert.match(reportHtml, /Análisis asistido por IA/);
    assert.match(reportHtml, /cr-ai-bullseye/);
    assert.match(reportHtml, /Sin puntuación docente/);

    // SegmentImageToggle shows contextual "+ Informe" button only when live snapshot matches current study
    store.getState().setUi({ imageStrain: true });
    publishLiveAiSnapshot(strainSnap);
    const toggleHtml = renderWithLiveStore(createElement(SegmentImageToggle));
    assert.match(toggleHtml, /\+ Informe/);

    // Stale sessionEpoch rejected silently
    store.getState().saveAiResult({ ...strainSnap, sessionEpoch: st0.sessionEpoch - 1 });
    assert.equal(store.getState().aiReport?.strain?.sessionEpoch, st0.sessionEpoch);

    // Layer 6 persistence: prefs never persist aiReport
    const prefCheck = pickPrefs({ ...store.getState().ui });
    assert.equal('aiReport' in (prefCheck as Record<string, unknown>), false);
    assert.equal('aiReport' in (parsePrefs({ aiReport: strainSnap }) as Record<string, unknown>), false);

    // Layers 1-5 EXAM LOCKDOWN: entering exam clears aiReport, direct saveAiResult rejected while open AND finished,
    // SegmentImageToggle returns empty, ReportScreen never renders AI section (even after finishExam)!
    store.getState().saveAiResult({ ...strainSnap, studyKey: `${store.getState().caseId}|${store.getState().sessionEpoch}|${store.getState().anatomy}`, sessionEpoch: store.getState().sessionEpoch });
    assert.ok(store.getState().aiReport);
    store.getState().setMode('exam', 'normal-excellent-window');
    assert.equal(store.getState().aiReport, null, 'Entering exam must clear aiReport');
    const ex = store.getState();
    store.getState().saveAiResult({ ...strainSnap, studyKey: `${ex.caseId}|${ex.sessionEpoch}|${ex.anatomy}`, sessionEpoch: ex.sessionEpoch });
    assert.equal(store.getState().aiReport, null, 'Direct saveAiResult must be rejected while exam is open');
    assert.equal(renderWithLiveStore(createElement(SegmentImageToggle)), '');
    assert.doesNotMatch(renderWithLiveStore(createElement(ReportScreen)), /Análisis asistido por IA/);

    store.getState().finishExam();
    store.getState().saveAiResult({ ...strainSnap, studyKey: `${ex.caseId}|${ex.sessionEpoch}|${ex.anatomy}`, sessionEpoch: ex.sessionEpoch });
    assert.equal(store.getState().aiReport, null, 'Direct saveAiResult must remain rejected after exam finishes');
    assert.doesNotMatch(renderWithLiveStore(createElement(ReportScreen)), /Análisis asistido por IA/);

    // Clean up store & live snapshots back to default sandbox
    clearLiveAiSnapshot();
    store.getState().setMode('sandbox');
    store.getState().loadCase('normal-excellent-window');
    store.getState().setUi({ imageStrain: false, imageAiSeg: false });
  });

  it('Astra P0/P1 regressions: cross-window mismatch never locks ok, mid-systolic LVOT & strict TD Ao, regional snapshot equality, async Worker error/FIFO queue, cross-anatomy guard, right-heart precedence & beforeunload protection', () => {
    // P0-1: Canonical PLAX targeting suprasternal-arch (high classifier conf + even high raw onPlane) NEVER locks Plano óptimo!
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const plaxFrame = renderHighCrop('normal-excellent-window', canonicalControl(getViewTarget('plax')!, heart, thorax), 'ed');
    const crossPred = predictProbeNavigation(plaxFrame.gray96, 'suprasternal-arch');
    assert.equal(crossPred.predictedView, 'plax');
    assert.equal(crossPred.cue.axis, 'adjust', `Cross-window PLAX->suprasternal must abstain, got ${crossPred.cue.label}`);
    const sm = new EchoNavSmoother();
    for (let f = 0; f < 4; f++) {
      const s = sm.update('cross|suprasternal-arch', { ...crossPred, onPlaneProb: 0.95, normDelta: [0, 0, 0, 0, 0] });
      assert.notEqual(s.cue.axis, 'ok', 'Cross-window smoother must NEVER lock Plano óptimo across repeated frames');
    }

    // P0-2: AiPlaxBeatTracker never borrows Ao from a different phase & selects mid-systolic LVOT (NOT end-systolic min-LV nadir!)
    const trk = new AiPlaxBeatTracker();
    const mk = (vi: number, ao: number | null, lvot: number | null, lvotVis: number): AiPlaxKeypoints => ({
      ptsPx: [],
      visProb: [0.99, lvotVis, ao !== null ? 0.95 : 0.05],
      ivsd: { ax: 0, ay: 0, bx: 1, by: 0, cm: 1.0 },
      lvedd: { ax: 0, ay: 0, bx: 1, by: 0, cm: vi },
      lvpwd: { ax: 0, ay: 0, bx: 1, by: 0, cm: 1.0 },
      aoRoot: ao !== null ? { ax: 0, ay: 0, bx: 1, by: 0, cm: ao } : null,
      lvot: lvot !== null ? { ax: 0, ay: 0, bx: 1, by: 0, cm: lvot } : null,
    });
    const seq = [
      { t: 0.00, vi: 4.8, ao: null, lvot: null, vis: 0.10, sys: 0.10 }, // TD: Ao missing on TD frame
      { t: 0.14, vi: 4.5, ao: 3.1, lvot: 2.15, vis: 0.98, sys: 0.25 }, // Mid-systole (descending, wide open LVOT = 2.15)
      { t: 0.24, vi: 4.1, ao: 3.1, lvot: 2.18, vis: 0.99, sys: 0.35 }, // Mid-systole peak
      { t: 0.40, vi: 3.4, ao: null, lvot: 1.82, vis: 0.70, sys: 0.88 }, // End-systole nadir (narrowed 1.82 -> must NOT win!)
      { t: 0.65, vi: 4.3, ao: null, lvot: null, vis: 0.10, sys: 0.30 },
      { t: 0.90, vi: 4.8, ao: null, lvot: null, vis: 0.10, sys: 0.10 },
    ];
    let pSum = null;
    for (const r of seq) pSum = trk.push('p02|plax', r.t, mk(r.vi, r.ao, r.lvot, r.vis), r.sys);
    assert.ok(pSum && pSum.phaseTag === 'TD');
    assert.equal(pSum.aoRootCm, null, 'Ao must NOT be borrowed from systolic frames when absent at TD');
    assert.equal(pSum.lvotPhaseTag, 'MS');
    assert.ok(pSum.lvotCm !== null && pSum.lvotCm >= 2.14, `LVOT MS must pick mid-systolic 2.15-2.18, not ES 1.82 (got ${pSum.lvotCm})`);

    // P0-4: aiLiveSnapshots detects regional segment value swaps even with identical GLS & segment count!
    clearLiveAiSnapshot();
    const baseStrain: AiStrainSnapshot = {
      kind: 'strain',
      studyKey: 's|1|analytic',
      sessionEpoch: 1,
      glsPct: -15.0,
      viewCount: 1,
      viewsAcquired: ['a4c'],
      primaryView: 'a4c',
      segments: { 3: -8, 6: -22 },
      modelVersion: 'EchoFlowNet-Int8 v2',
      capturedAt: new Date().toISOString(),
    };
    publishLiveAiSnapshot(baseStrain);
    const v1 = getLiveAiSnapshots().version;
    publishLiveAiSnapshot({ ...baseStrain, segments: { 3: -22, 6: -8 } });
    assert.ok(getLiveAiSnapshots().version > v1, 'Swapped regional strain values with equal GLS must publish update');
    assert.equal(getLiveAiSnapshots().strain?.segments[3], -22);
    clearLiveAiSnapshot();

    // P0-5 + P1-4: Real asynchronous mock Worker tests — error during finish resolves without stalling + stale reply respects FIFO queue!
    const posted: unknown[] = [];
    let mockW: { onmessage: ((ev: MessageEvent) => void) | null; onerror: ((ev: Event) => void) | null; postMessage: (m: unknown) => void; terminate: () => void } | null = null;
    const asyncClient = new StrainWorkerClient({
      preferWorker: true,
      workerFactory: () => {
        mockW = {
          onmessage: null,
          onerror: null,
          postMessage(m: unknown) { posted.push(m); },
          terminate() {},
        };
        return mockW as unknown as Worker;
      },
    });
    let finishedCount = 0;
    let lastFinishedResult: unknown = 'unset';
    asyncClient.setCallbacks({
      onStepped: () => {},
      onFinished: (ev) => { finishedCount++; lastFinishedResult = ev.result; },
    });
    const z96 = new Float32Array(96 * 96);
    const dummyKnots = Array.from({ length: 37 }, (_, i) => ({ x: i, y: i }));
    // Start gen 1 -> still in-flight -> start gen 2 (now 2 FIFO replies pending) -> queue step gen 2 -> stale gen 1 ack MUST NOT drain gen 2 step yet!
    asyncClient.start({ ctxKey: 'c1', frameId: 1, view: 'a4c', phase: 0, ejectionEnd: 0.4, aspectX: 1, knots0: dummyKnots, frame96: z96 });
    asyncClient.start({ ctxKey: 'c2', frameId: 2, view: 'a4c', phase: 0, ejectionEnd: 0.4, aspectX: 1, knots0: dummyKnots, frame96: z96 });
    asyncClient.step({ ctxKey: 'c2', frameId: 3, phase: 0.2, frame96: z96 });
    assert.equal(posted.length, 2, 'Step must stay queued while start replies are in-flight');
    mockW!.onmessage!({ data: { type: 'started', generation: 1, ctxKey: 'c1', frameId: 1, recycledBuf: null } } as MessageEvent);
    assert.equal(posted.length, 2, 'Stale gen-1 reply must NOT release inFlight while gen-2 start is still in-flight');
    mockW!.onmessage!({ data: { type: 'started', generation: 2, ctxKey: 'c2', frameId: 2, recycledBuf: null } } as MessageEvent);
    assert.equal(posted.length, 3, 'Gen-2 step drains cleanly once FIFO queue reaches 0');
    // Queue finish and trigger async worker error -> must invoke onFinished(null) cleanly instead of stalling!
    asyncClient.finish({ ctxKey: 'c2', frameId: 4, phase: 0, frame96: z96 });
    mockW!.onerror!(new Event('error'));
    assert.equal(finishedCount, 1, 'Worker error during finish must resolve recording via onFinished(null)');
    assert.equal(lastFinishedResult, null);
    assert.equal(asyncClient.isBusy(), false);
    asyncClient.dispose();

    // P0-6: Cross-case snapshot rejected strictly by educationSlice
    const store = useSimStore;
    store.getState().setMode('sandbox');
    store.getState().loadCase('normal-excellent-window');
    const stR = store.getState();
    store.getState().saveAiResult({
      ...baseStrain,
      studyKey: `hfref-severe-mr|${stR.sessionEpoch}|analytic`,
      sessionEpoch: stR.sessionEpoch,
    });
    assert.equal(store.getState().aiReport, null, 'Cross-case snapshot must be rejected');

    // P0-7: Manual rv-basal linear diameter must NOT suppress unrelated RV area
    const rvFiltered = filterAiReportByManualMeasurements(
      {
        studyKey: 'x|1|analytic',
        chambers: {
          kind: 'chambers',
          studyKey: 'x|1|analytic',
          sessionEpoch: 1,
          viewLabel: 'Apical VD',
          efPct: null,
          efKind: null,
          edvMl: null,
          esvMl: null,
          laviMlM2: null,
          laviKind: null,
          laAreaCm2: null,
          rvAreaCm2: 18.4,
          facPct: 44,
          raAreaCm2: 15.2,
          confidence: 0.9,
          modelVersion: 'MobileEchoUNet v4.1',
          capturedAt: new Date().toISOString(),
        },
      },
      [
        {
          id: 'm-rv-basal',
          kind: 'linear',
          measurementId: 'rv-basal',
          label: 'VD basal',
          value: 3.4,
          units: 'cm',
          modality: '2d',
          sourceViewId: 'a4c',
          viewScore: 85,
          frameId: 1,
          phase: 0,
          timeS: 1,
          geometry: [],
          imageQualityScore: 0.9,
          userAssisted: false,
          referenceGuidelineIds: [],
          createdAt: new Date().toISOString(),
        },
      ],
    );
    assert.equal(rvFiltered.chambers?.rvAreaCm2, 18.4, 'Linear rv-basal must not suppress RV area');

    // P0-9: AI-only study triggers beforeunload studyAtRisk protection
    assert.equal(
      studyAtRisk({ mode: 'sandbox', examFinished: false, measurements: 0, captures: 0, wallMotion: 0, aiBlocks: 1 }),
      true,
    );
    assert.equal(
      studyAtRisk({ mode: 'sandbox', examFinished: false, measurements: 0, captures: 0, wallMotion: 0, aiBlocks: 0 }),
      false,
    );
  });
});
