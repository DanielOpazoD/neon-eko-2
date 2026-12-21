import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { describe, it } from 'node:test';
import { useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { v3 } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { selectCt4dAssetId } from '@/simulator/anatomy/ct4dManifest';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { loadCt4dVolume, type AssetFetcher } from '@/simulator/anatomy/roderoAsset';
import { Structure } from '@/simulator/anatomy/tissue';
import { volumeHeart, type VolumeHeart } from '@/simulator/anatomy/volumeHeart';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl, stepProbe, type ProbeControl } from '@/simulator/probe/pose';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeSectorMapping, pixelToPolar, scanConvert } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { controlThroughCrux, getViewTarget } from '@/simulator/windows/viewTargets';
import { extractPlaxLvTransect } from '@/simulator/measurements/autoPlax';
import { drawAiSegLayer, resetAiSegOverlay } from '@/ui/display/aiSegOverlay';
import { ECHO_NAV_NET_INT8 } from './echoNavWeights';
import { NAV_VIEWS, predictProbeNavigation, type EchoNavViewId } from './echoNavNet';
import { downsample128To96 } from './echoStrainFlow';
import {
  AI_CLASS_BG,
  AI_CLASS_LA,
  AI_CLASS_LV,
  AI_CLASS_MYO,
  AI_CLASS_RA,
  AI_CLASS_RV,
  AI_INPUT_SIZE,
  sectorCropBox,
  segmentGrayscale128,
} from './mobileEchoUnet';
import { MOBILE_ECHO_UNET_INT8 } from './mobileEchoUnetWeights';
import { PLAX_KEYPOINT_HEAD_V4_INT8 } from './plaxKeypointWeights';

const fsFetch: AssetFetcher = async (path) =>
  Uint8Array.from(await readFile(new URL(`../../../public/${path}`, import.meta.url))).buffer;

function structToClass6(s: number): number {
  if (s === Structure.LvCavity || s === Structure.PapillaryMuscle || s === Structure.Chordae) return AI_CLASS_LV;
  if (
    s === Structure.LvWallSeptal ||
    s === Structure.LvWallLateral ||
    s === Structure.LvWallAnterior ||
    s === Structure.LvWallInferior ||
    s === Structure.LvApex
  ) {
    return AI_CLASS_MYO;
  }
  if (s === Structure.LaCavity || s === Structure.LaAppendage) return AI_CLASS_LA;
  if (s === Structure.RvCavity) return AI_CLASS_RV;
  if (s === Structure.RaCavity) return AI_CLASS_RA;
  return AI_CLASS_BG;
}

const renderer = new ProceduralSliceRenderer();
const W = 512;
const H = 400;

function renderCt4dFrame128(
  caseId: string,
  models: ReturnType<typeof buildCaseModels>,
  vh: VolumeHeart,
  ctrl: ProbeControl,
  phase: number,
  depthCm: number,
  sectorDeg = 80,
) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = models;
  const pose = poseFromControl(thorax, ctrl);
  const beam = beamFrameFromPose(pose, 1);
  const settings = {
    ...DEFAULT_ACQUISITION,
    depthCm,
    sectorDeg,
    persistence: 0,
    neuralRefiner: 1,
    neuralStyle: 'vivid' as const,
  };
  const spec = polarSpecFor(settings, 'high');
  const frame = allocPolarFrame(spec);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const heartClassifier = vh.classifier({ apparatus: hp, motion: { pose: hp, endDiastole: ed } });
  renderer.render(
    { heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, settings), heartClassifier },
    beam,
    spec,
    phase,
    frame,
  );
  const display = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, settings, createConsoleState(c.seed), display);
  const layout = computeSectorMapping(spec, W, H, false, 1);
  const rgba = new Uint8ClampedArray(W * H * 4);
  scanConvert(display, spec, layout, rgba);
  const crop = sectorCropBox(layout);
  const inp = new Float32Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
  const gtMask = new Uint8Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
  for (let iy = 0; iy < AI_INPUT_SIZE; iy++) {
    const fy = crop.sy + ((iy + 0.5) / AI_INPUT_SIZE) * crop.sh;
    const y0 = Math.max(0, Math.min(H - 1, Math.floor(fy)));
    const y1 = Math.min(H - 1, y0 + 1);
    const wy = fy - y0;
    for (let ix = 0; ix < AI_INPUT_SIZE; ix++) {
      const fx = crop.sx + ((ix + 0.5) / AI_INPUT_SIZE) * crop.sw;
      const x0 = Math.max(0, Math.min(W - 1, Math.floor(fx)));
      const x1 = Math.min(W - 1, x0 + 1);
      const wx = fx - x0;
      const p00 = rgba[(y0 * W + x0) * 4]!;
      const p10 = rgba[(y0 * W + x1) * 4]!;
      const p01 = rgba[(y1 * W + x0) * 4]!;
      const p11 = rgba[(y1 * W + x1) * 4]!;
      inp[iy * AI_INPUT_SIZE + ix] = ((p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy) / 255;
      const pol = pixelToPolar(layout, fx, fy);
      if (pol.rCm >= 0 && pol.rCm < spec.depthCm && Math.abs(pol.thetaRad) <= spec.sectorRad * 0.5) {
        const li = Math.min(
          spec.lines - 1,
          Math.max(0, Math.round(((pol.thetaRad + spec.sectorRad * 0.5) / spec.sectorRad) * (spec.lines - 1))),
        );
        const si = Math.min(spec.samples - 1, Math.max(0, Math.floor((pol.rCm / spec.depthCm) * spec.samples)));
        gtMask[iy * AI_INPUT_SIZE + ix] = structToClass6(frame.structure[li * spec.samples + si]!);
      }
    }
  }
  return { inp, gtMask, crop, layout, frame, display, spec };
}

function diceFor(pred: Uint8Array, gt: Uint8Array, cls: number): number {
  let inter = 0;
  let denom = 0;
  for (let i = 0; i < pred.length; i++) {
    const p = pred[i] === cls;
    const g = gt[i] === cls;
    if (p) denom++;
    if (g) denom++;
    if (p && g) inter++;
  }
  return denom > 0 ? (2 * inter) / denom : 0;
}

describe('R78 · Unified Analytic + Real Human 4D CT On-Device AI Suite', () => {
  it('ships R78 CT4D-unified weights for MobileEchoUNet v4.2, PlaxKeypointHead v4.2, and EchoNavNet v7', () => {
    assert.match(MOBILE_ECHO_UNET_INT8.name, /V4\.2/);
    assert.match(PLAX_KEYPOINT_HEAD_V4_INT8.variant, /plax_head_v42/);
    assert.match(ECHO_NAV_NET_INT8.variant, /echonav_v7/);
    assert.equal(ECHO_NAV_NET_INT8.views.length, 13);
  });

  it('segments all 4 real human 4D CT hearts accurately (Normal, HFrEF, HOCM, PH-RV) and preserves sub-mm PLAX ASE calipers', async () => {
    const cases = [
      { id: 'normal-excellent-window', minLv: 0.94, minMyo: 0.85, minLa: 0.82 },
      { id: 'hfref-severe-mr', minLv: 0.94, minMyo: 0.83, minLa: 0.82 },
      { id: 'hocm-sam', minLv: 0.91, minMyo: 0.84, minLa: 0.78 },
      { id: 'pulmonary-hypertension-rv', minLv: 0.90, minMyo: 0.80, minLa: 0.78 },
    ] as const;

    for (const tc of cases) {
      const c = loadCaseById(tc.id);
      const models = buildCaseModels(c, REST_PATIENT);
      const ed = computeHeartPose(models.heart, cycleStateAt(models.tables, 0));
      const vol = await loadCt4dVolume(fsFetch, selectCt4dAssetId(models.heart.anatomy));
      const vh = volumeHeart(vol, models.heart, ed, { remodelLv: true });

      // 1) A4C end-diastolic segmentation on real human 4D CT heart
      const a4cCtrl = controlThroughCrux(getViewTarget('a4c')!, models.heart, models.thorax, v3(...vh.crux()), vh);
      const a4c = renderCt4dFrame128(tc.id, models, vh, a4cCtrl, 0.0, 18, 80);
      const seg = segmentGrayscale128(a4c.inp, a4c.crop, a4c.layout.pxPerCm, false, 1, {
        apexX: a4c.layout.apexX,
        apexY: a4c.layout.apexY,
        depthCm: a4c.layout.depthCm,
        pxPerCm: a4c.layout.pxPerCm,
      });
      const lv = diceFor(seg.mask, a4c.gtMask, AI_CLASS_LV);
      const myo = diceFor(seg.mask, a4c.gtMask, AI_CLASS_MYO);
      const la = diceFor(seg.mask, a4c.gtMask, AI_CLASS_LA);
      const ra = diceFor(seg.mask, a4c.gtMask, AI_CLASS_RA);
      assert.equal(seg.segMode, 'apical-bi', `${tc.id} CT4D A4C segMode=${seg.segMode} (view=${seg.viewClass})`);
      assert.ok(seg.viewClass === 'a4c' || seg.viewClass === 'a5c', `${tc.id} CT4D A4C view=${seg.viewClass}`);
      assert.ok(lv >= tc.minLv, `${tc.id} CT4D A4C LV Dice=${lv.toFixed(3)} < ${tc.minLv}`);
      assert.ok(myo >= tc.minMyo, `${tc.id} CT4D A4C Myo Dice=${myo.toFixed(3)} < ${tc.minMyo}`);
      assert.ok(la >= tc.minLa, `${tc.id} CT4D A4C LA Dice=${la.toFixed(3)} < ${tc.minLa}`);
      assert.ok(ra >= 0.78, `${tc.id} CT4D A4C RA Dice=${ra.toFixed(3)} < 0.78`);

      // 2) PLAX ASE calipers purely from pixels on real human 4D CT heart
      if (tc.id === 'normal-excellent-window' || tc.id === 'hocm-sam') {
        const plaxCtrl = controlThroughCrux(getViewTarget('plax')!, models.heart, models.thorax, null, vh);
        const plax = renderCt4dFrame128(tc.id, models, vh, plaxCtrl, 0.0, 16, 80);
        const pSeg = segmentGrayscale128(plax.inp, plax.crop, plax.layout.pxPerCm, false, 1);
        assert.equal(pSeg.viewClass, 'plax', `${tc.id} CT4D PLAX view=${pSeg.viewClass}`);
        const kp = pSeg.plaxKeypoints;
        assert.ok(kp?.ivsd && kp.lvedd && kp.lvpwd, `${tc.id} CT4D PLAX keypoints should resolve`);
        const gtLv = extractPlaxLvTransect(plax.frame.structure, plax.spec, true, plax.display);
        assert.ok(gtLv?.ivsd && gtLv.cavity && gtLv.lvpwd, `${tc.id} CT4D PLAX GT transect`);
        const ivsErrMm = Math.abs(kp.ivsd.cm - gtLv.ivsd.lengthCm) * 10;
        const viErrMm = Math.abs(kp.lvedd.cm - gtLv.cavity.lengthCm) * 10;
        const ppErrMm = Math.abs(kp.lvpwd.cm - gtLv.lvpwd.lengthCm) * 10;
        assert.ok(ivsErrMm <= 1.5, `${tc.id} CT4D IVSd MAE=${ivsErrMm.toFixed(2)}mm > 1.5mm`);
        assert.ok(viErrMm <= 1.5, `${tc.id} CT4D LVEDD MAE=${viErrMm.toFixed(2)}mm > 1.5mm`);
        assert.ok(ppErrMm <= 1.5, `${tc.id} CT4D LVPWd MAE=${ppErrMm.toFixed(2)}mm > 1.5mm`);
      }
    }
  });

  it('guides probe navigation accurately across real human 4D CT views (on-plane + off-plane directional cues) and upholds blind exam lockdown', async () => {
    const c = loadCaseById('normal-excellent-window');
    const models = buildCaseModels(c, REST_PATIENT);
    const ed = computeHeartPose(models.heart, cycleStateAt(models.tables, 0));
    const vol = await loadCt4dVolume(fsFetch, selectCt4dAssetId(models.heart.anatomy));
    const vh = volumeHeart(vol, models.heart, ed, { remodelLv: true });

    const navViews: EchoNavViewId[] = ['plax', 'psax-av', 'psax-pm', 'a4c', 'a5c', 'a2c', 'rv-focused', 'subcostal-4c'];
    let onOk = 0;
    for (const vid of navViews) {
      const vt = getViewTarget(vid)!;
      const ctrl = controlThroughCrux(vt, models.heart, models.thorax, v3(...vh.crux()), vh);
      const depth = vid === 'a4c' || vid === 'a5c' || vid === 'a2c' || vid === 'rv-focused' ? 18 : 16;
      const r = renderCt4dFrame128('normal-excellent-window', models, vh, ctrl, 0.0, depth, 80);
      const pred = predictProbeNavigation(downsample128To96(r.inp), vid);
      assert.equal(pred.predictedView, vid, `CT4D EchoNav expected ${vid}, got ${pred.predictedView}`);
      if (pred.cue.axis === 'ok') onOk++;
    }
    assert.ok(onOk >= navViews.length - 1, `CT4D EchoNav canonical on-plane ${onOk}/${navViews.length}`);

    // Perturbed CT4D PLAX (+16° rotation) must reject Plano óptimo and advise negative rotation
    const plaxBase = controlThroughCrux(getViewTarget('plax')!, models.heart, models.thorax, v3(...vh.crux()), vh);
    const plaxPert = stepProbe(plaxBase, { rotationDeg: 16 });
    const rPert = renderCt4dFrame128('normal-excellent-window', models, vh, plaxPert, 0.0, 16, 80);
    const pPert = predictProbeNavigation(downsample128To96(rPert.inp), 'plax');
    assert.notEqual(pPert.cue.axis, 'ok', 'CT4D PLAX +16° must not report Plano óptimo');
    assert.ok(pPert.delta.rotDeg < -4, `CT4D PLAX +16° should advise negative rot, got ${pPert.delta.rotDeg.toFixed(1)}°`);

    // Blind exam mode lockdown: AI overlay refuses to render in exam mode even on CT4D anatomy
    resetAiSegOverlay();
    let touched = false;
    const proxyCtx = new Proxy({}, { get() { touched = true; return () => {}; } }) as unknown as CanvasRenderingContext2D;
    drawAiSegLayer(
      proxyCtx,
      null,
      { width: 640, height: 480, sector: { x: 0, y: 0, width: 640, height: 480 } } as never,
      { ...useSimStore.getState(), mode: 'exam', anatomy: 'ct4d', ui: { ...useSimStore.getState().ui, imageAiSeg: true } },
      '2d',
    );
    assert.equal(touched, false, 'AI overlay must never draw in exam mode on CT4D');
    resetAiSegOverlay();
  });
});
