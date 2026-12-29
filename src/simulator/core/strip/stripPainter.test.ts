import assert from 'node:assert/strict';
import test from 'node:test';
import { useSimStore } from '@/app/store';
import { Tissue } from '@/simulator/anatomy/tissue';
import type { SimOutput } from '@/simulator/core/protocol';
import {
  DEFAULT_SPECTRAL,
  SPECTRAL_BINS,
  SPECTRAL_DISPLAY_FLOOR,
  spectralDisplayLevel,
  spectralRange,
  type SpectralSettings,
} from '@/simulator/doppler/spectral/spectrum';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import type { Measurement } from '@/simulator/measurements/types';
import type { TintMapId } from '@/simulator/renderer/types';
import { resolveStripTint } from '@/simulator/renderer/postprocess/tintMap';
import {
  alignSpectralBaselineY,
  computeMonotoneVtiSpline,
  drawOverlay,
} from '@/ui/display/overlayDraw';
import { baseInput } from '../baseInput';
import { simInputKey, stripAcquisitionKey } from '../acquisitionKeys';
import { buildRowMap } from '../mmodeStrip';
import {
  buildSpectralRowMap,
  paintMmodeStripColumn,
  paintSpectralStripColumn,
  renderSpectralStripRgba,
  shadeCwScale,
  shadeStripScale,
} from './stripPainter';

function makeStripDisplay(cols: number, seed = 1): Float32Array {
  const buf = new Float32Array(cols * SPECTRAL_BINS);
  let s = seed | 0;
  for (let i = 0; i < buf.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) | 0;
    const u = ((s >>> 8) & 0xffffff) / 0x1000000;
    buf[i] = u;
  }
  return buf;
}

test('paintSpectralStripColumn matches renderSpectralStripRgba bit-for-bit across tint maps, reject, and baseline shifts', () => {
  const W = 96;
  const H = 220;
  const y0 = 60;
  const h = 156;
  const cols = W;
  const stripDisplay = makeStripDisplay(cols, 42);
  const map = buildSpectralRowMap(h);

  const configs: Array<{
    spectral: SpectralSettings;
    tint?: TintMapId;
    reject: number;
    headCol: number;
  }> = [
    { spectral: { ...DEFAULT_SPECTRAL, scaleMps: 1.2, baselineShiftMps: 0 }, tint: 'gray', reject: 0, headCol: 17 },
    { spectral: { ...DEFAULT_SPECTRAL, scaleMps: 4.0, baselineShiftMps: -1.2 }, tint: 'sepia', reject: 0.24, headCol: 0 },
    { spectral: { ...DEFAULT_SPECTRAL, scaleMps: 0.2, baselineShiftMps: 0.1 }, tint: 'cool-blue', reject: 0.15, headCol: W - 1 },
  ];

  for (const cfg of configs) {
    const refRgba = new Uint8ClampedArray(W * H * 4);
    const { vMin, vMax } = renderSpectralStripRgba(
      refRgba,
      W,
      H,
      y0,
      h,
      stripDisplay,
      cols,
      cfg.spectral,
      cfg.tint,
      cfg.headCol,
      cfg.reject,
    );

    const incBuf = new Uint8ClampedArray(cols * h * 4);
    const ybAbs = y0 + Math.round((vMax / (vMax - vMin)) * h);
    const ybRel = ybAbs >= y0 && ybAbs < Math.min(H, y0 + h) ? ybAbs - y0 : -1;
    for (let c = 0; c < cols; c++) {
      paintSpectralStripColumn(c, incBuf, map, stripDisplay, cols, cfg.reject, ybRel, cfg.tint);
    }

    const incRgba = new Uint8ClampedArray(W * H * 4);
    incRgba.set(incBuf, y0 * W * 4);

    let maxDiff = 0;
    for (let i = 0; i < refRgba.length; i++) {
      const d = Math.abs(refRgba[i]! - incRgba[i]!);
      if (d > maxDiff) maxDiff = d;
    }
    assert.equal(
      maxDiff,
      0,
      `Expected 0 RGBA diff for tint=${cfg.tint ?? 'gray'} reject=${cfg.reject}, got ${maxDiff}`,
    );
  }
});

test('incremental column updates on wrap-around match full renderSpectralStripRgba bit-for-bit', () => {
  const W = 64;
  const H = 180;
  const y0 = 40;
  const h = 136;
  const spectral: SpectralSettings = { ...DEFAULT_SPECTRAL, scaleMps: 1.5, baselineShiftMps: 0.3 };
  const { vMin, vMax } = spectralRange(spectral);
  const reject = 0.18;
  const tint: TintMapId = 'sepia';
  const ybAbs = y0 + Math.round((vMax / (vMax - vMin)) * h);
  const ybRel = ybAbs >= y0 && ybAbs < Math.min(H, y0 + h) ? ybAbs - y0 : -1;

  const stripDisplay = makeStripDisplay(W, 99);
  const map = buildSpectralRowMap(h);
  const incBuf = new Uint8ClampedArray(W * h * 4);
  for (let c = 0; c < W; c++) {
    paintSpectralStripColumn(c, incBuf, map, stripDisplay, W, reject, ybRel, tint);
  }

  // Overwrite 5 columns wrapping across the right edge -> col 0, 1, 2
  const updatedCols = [W - 2, W - 1, 0, 1, 2];
  for (const col of updatedCols) {
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      stripDisplay[col * SPECTRAL_BINS + b] = ((b * 17 + col * 31) % 100) / 100;
    }
    paintSpectralStripColumn(col, incBuf, map, stripDisplay, W, reject, ybRel, tint);
  }

  const refRgba = new Uint8ClampedArray(W * H * 4);
  renderSpectralStripRgba(refRgba, W, H, y0, h, stripDisplay, W, spectral, tint, 3, reject);

  const incRgba = new Uint8ClampedArray(W * H * 4);
  incRgba.set(incBuf, y0 * W * 4);

  for (let i = 0; i < refRgba.length; i++) {
    assert.equal(incRgba[i], refRgba[i], `Byte mismatch at index ${i}`);
  }
});

test('the gain applied when painting draws the pixels of the gain baked into the column, and both painters agree', () => {
  // stored levels as displaySpectrum keeps them now: at 0 dB, below black and above white included
  const W = 48;
  const H = 150;
  const stored = makeStripDisplay(W, 7).map((u) => 3 * u - 1.5);
  const map = buildSpectralRowMap(H);
  const spectral: SpectralSettings = { ...DEFAULT_SPECTRAL, scaleMps: 1.2 };
  for (const gainDb of [-12, -6, 0, 6, 12, 20]) {
    // the column as it was stored with the gain baked in and clamped (before the gain became post-processing)
    const baked = Float32Array.from(stored, (u) => spectralDisplayLevel(u, gainDb));
    for (const reject of [0, 0.2]) {
      const painted = new Uint8ClampedArray(W * H * 4);
      const reference = new Uint8ClampedArray(W * H * 4);
      for (let c = 0; c < W; c++) {
        paintSpectralStripColumn(c, painted, map, stored, W, reject, -1, 'sepia', gainDb);
        paintSpectralStripColumn(c, reference, map, baked, W, reject, -1, 'sepia');
      }
      assert.deepEqual(painted, reference, `gain ${gainDb} dB, reject ${reject}`);
      const rendered = new Uint8ClampedArray(W * H * 4);
      renderSpectralStripRgba(rendered, W, H, 0, H, stored, W, spectral, 'sepia', undefined, reject, gainDb);
      const renderedBaked = new Uint8ClampedArray(W * H * 4);
      renderSpectralStripRgba(renderedBaked, W, H, 0, H, baked, W, spectral, 'sepia', undefined, reject, 0);
      assert.deepEqual(rendered, renderedBaked, `resampled painter, gain ${gainDb} dB, reject ${reject}`);
    }
  }
  // an unwritten column stays black at the highest gain
  const empty = new Float32Array(SPECTRAL_BINS).fill(SPECTRAL_DISPLAY_FLOOR);
  const img = new Uint8ClampedArray(H * 4);
  paintSpectralStripColumn(0, img, map, empty, 1, 0, -1, 'gray', 20);
  for (let y = 0; y < H; y++) assert.equal(img[y * 4], 0, `row ${y}`);
});

test('independent stripTintMap resolves independently of 2D tint and never resets strip acquisition history', () => {
  assert.equal(resolveStripTint('inherit', 'gray'), 'gray');
  assert.equal(resolveStripTint('inherit', 'cool-blue'), 'cool-blue');
  assert.equal(resolveStripTint('amber', 'gray'), 'amber');
  assert.equal(resolveStripTint('gray', 'amber'), 'neutral-gray');

  // Neutral-gray explicit override renders pure achromatic pixels (R === G === B)
  const W = 16;
  const H = 64;
  const stripDisplay = new Float32Array(W * SPECTRAL_BINS).fill(0.75);
  const rgbaNeutral = new Uint8ClampedArray(W * H * 4);
  const rgbaAmber = new Uint8ClampedArray(W * H * 4);
  const sp = { ...DEFAULT_SPECTRAL, scaleMps: 1.0, baselineShiftMps: 0 };
  renderSpectralStripRgba(rgbaNeutral, W, H, 0, H, stripDisplay, W, sp, 'neutral-gray');
  renderSpectralStripRgba(rgbaAmber, W, H, 0, H, stripDisplay, W, sp, 'amber');
  // Sample non-baseline row y = 10
  const o = (10 * W + 4) * 4;
  assert.equal(rgbaNeutral[o], rgbaNeutral[o + 1], 'neutral-gray strip must keep R === G');
  assert.equal(rgbaNeutral[o + 1], rgbaNeutral[o + 2], 'neutral-gray strip must keep G === B');
  assert.ok(
    rgbaAmber[o]! > rgbaAmber[o + 2]! + 40,
    `amber strip should tint warm gold (R=${rgbaAmber[o]} > B=${rgbaAmber[o + 2]})`,
  );

  // Changing stripTintMap changes simInputKey (re-presents frozen/live frame) without resetting stripAcquisitionKey
  const a = baseInput();
  a.modality = 'pw';
  a.spectral = { ...a.spectral, stripTintMap: 'inherit' };
  const b = { ...a, spectral: { ...a.spectral, stripTintMap: 'amber' as const } };
  assert.equal(stripAcquisitionKey(a), stripAcquisitionKey(b));
  assert.notEqual(simInputKey(a), simInputKey(b));
});

test('a frozen colour M-mode strip inverted live paints its stored velocities negated', () => {
  const cols = 4;
  const samples = 32;
  const rows = 48;
  const grey = new Uint8ClampedArray(cols * samples).fill(20);
  const cmm = new Float32Array(cols * samples);
  for (let i = 0; i < cmm.length; i++) cmm[i] = 0.4 * Math.sin(i * 0.37);
  const negated = cmm.map((v) => -v);
  const color = { ...DEFAULT_COLOR, scaleMps: 0.68, baselineShiftMps: 0.1 };
  const map = buildRowMap(rows, samples);
  const paint = (vel: Float32Array, flipSign: boolean) => {
    const img = new Uint8ClampedArray(cols * rows * 4);
    for (let c = 0; c < cols; c++)
      paintMmodeStripColumn(c, img, map, grey, cols, samples, undefined, vel, { ...color, flipSign });
    return img;
  };
  assert.deepEqual(paint(cmm, true), paint(negated, false));
  assert.notDeepEqual(paint(cmm, true), paint(cmm, false));
});

test('CMM tissue mask suppresses color bleed on dark myocardium/valves while preserving lumen, PSF halo, and real breakthrough', () => {
  const cols = 2;
  const samples = 20;
  const rows = 40;
  const map = buildRowMap(rows, samples);
  const strip = new Uint8ClampedArray(samples * cols).fill(20);
  // Bright specular PSF halo on blood-side edge right next to valve (sample 10)
  for (let c = 0; c < cols; c++) strip[10 * cols + c] = 170;

  const cmm = new Float32Array(samples * cols).fill(NaN);
  const cmmVar = new Float32Array(samples * cols).fill(0);
  const cmmPow = new Float32Array(samples * cols).fill(0);
  const tissueFull = new Uint8Array(samples * cols);
  const tissueSingle = new Uint8Array(samples);

  for (let s = 0; s < samples; s++) {
    const tId = s < 8 ? Tissue.Myocardium : s < 10 ? Tissue.Valve : Tissue.Blood;
    tissueSingle[s] = tId;
    for (let c = 0; c < cols; c++) {
      const idx = s * cols + c;
      tissueFull[idx] = tId;
      if (s >= 8 && s <= 17) {
        cmm[idx] = 0.55;
        cmmPow[idx] = 0.9;
      }
    }
  }
  // Independent wall-clutter / overgain breakthrough on myocardium sample 3
  cmm[3 * cols + 1] = 0.45;
  cmmPow[3 * cols + 1] = 1.65;

  const color = { ...DEFAULT_COLOR, scaleMps: 0.68, baselineShiftMps: 0, showVariance: true };
  const imgNoTissue = new Uint8ClampedArray(cols * rows * 4);
  const imgFullTissue = new Uint8ClampedArray(cols * rows * 4);
  const imgSingleTissue = new Uint8ClampedArray(cols * rows * 4);

  paintMmodeStripColumn(1, imgNoTissue, map, strip, cols, samples, undefined, cmm, color, cmmVar, cmmPow);
  paintMmodeStripColumn(1, imgFullTissue, map, strip, cols, samples, undefined, cmm, color, cmmVar, cmmPow, null, tissueFull);
  paintMmodeStripColumn(1, imgSingleTissue, map, strip, cols, samples, undefined, cmm, color, cmmVar, cmmPow, null, tissueSingle);

  // Full-strip (F * cols) and single-column (F) tissue layouts produce bit-identical pixels
  assert.deepEqual(imgFullTissue, imgSingleTissue);

  // Dark valve pixel (sample 8 -> rows 16..17): without tissue mask, red bleeds onto dark wall;
  // with tissue mask and normal cmmPow <= 1, bleed is completely suppressed
  const valveO = (17 * cols + 1) * 4;
  assert.ok(imgNoTissue[valveO]! > 100, `unmasked dark valve expected bleed, got R=${imgNoTissue[valveO]}`);
  assert.equal(imgFullTissue[valveO], 20, 'masked dark valve must not bleed color');
  assert.equal(imgFullTissue[valveO + 1], 20);
  assert.equal(imgFullTissue[valveO + 2], 20);

  // Independent breakthrough (sample 3 -> row 6, cmmPow = 1.65 > 1) still flashes on myocardium
  const flashO = (6 * cols + 1) * 4;
  assert.ok(imgFullTissue[flashO]! > imgFullTissue[flashO + 2]! + 30, 'clutter/overgain breakthrough must penetrate wall');

  // Deep blood lumen (sample 14 -> row 28) stays richly colored
  const lumenO = (28 * cols + 1) * 4;
  assert.ok(imgFullTissue[lumenO]! > 140 && imgFullTissue[lumenO]! > imgFullTissue[lumenO + 2]! + 100);

  // Blood-side PSF halo (sample 10 -> row 21, lum = 170): tissue-registered blood recovers chroma over halo
  const haloO = (21 * cols + 1) * 4;
  assert.ok(
    imgFullTissue[haloO]! - imgFullTissue[haloO + 2]! > imgNoTissue[haloO]! - imgNoTissue[haloO + 2]! + 40,
    'blood-side PSF halo should retain chroma when registered as Tissue.Blood',
  );
});

test('CMM mirrors 2D Vivid Vel-Var broadband chroma boost and COLOR_WRAP_EPS_RAD Nyquist tie-breaking', () => {
  const cols = 1;
  const samples = 4;
  const rows = 4;
  const map = buildRowMap(rows, samples);
  const strip = new Uint8ClampedArray(samples).fill(18);
  const tissue = new Uint8Array(samples).fill(Tissue.Blood);

  // 1) Vivid Vel-Var broadband chroma boost: turbulent mosaic (vari = 0.55) lifts blend vs non-vivid / variance-off
  const cmmTurb = new Float32Array(samples).fill(0.16);
  const cmmVarHigh = new Float32Array(samples).fill(0.55);
  const cmmVarZero = new Float32Array(samples).fill(0);
  const cmmPow = new Float32Array(samples).fill(1.0);
  const baseColor = { ...DEFAULT_COLOR, scaleMps: 0.68, baselineShiftMps: 0 };

  const paintOne = (color: typeof baseColor, vari: Float32Array) => {
    const img = new Uint8ClampedArray(rows * 4);
    paintMmodeStripColumn(0, img, map, strip, cols, samples, undefined, cmmTurb, color, vari, cmmPow, null, tissue);
    return img;
  };
  const vividBoosted = paintOne({ ...baseColor, palette: 'vivid', showVariance: true }, cmmVarHigh);
  const vividLaminar = paintOne({ ...baseColor, palette: 'vivid', showVariance: true }, cmmVarZero);
  const vividNoVar = paintOne({ ...baseColor, palette: 'vivid', showVariance: false }, cmmVarHigh);
  const midO = 2 * 4;
  const chromaVividBoost = Math.max(vividBoosted[midO]!, vividBoosted[midO + 1]!, vividBoosted[midO + 2]!) - 18;
  const chromaVividLaminar = Math.max(vividLaminar[midO]!, vividLaminar[midO + 1]!, vividLaminar[midO + 2]!) - 18;
  const chromaVividNoVar = Math.max(vividNoVar[midO]!, vividNoVar[midO + 1]!, vividNoVar[midO + 2]!) - 18;
  assert.ok(
    chromaVividBoost > chromaVividLaminar + 30 && chromaVividBoost > chromaVividNoVar + 30,
    `Vivid Vel-Var broadband chroma boost expected stronger turbulent return (${chromaVividBoost} vs ${chromaVividLaminar}/${chromaVividNoVar})`,
  );

  // 2) COLOR_WRAP_EPS_RAD Nyquist tie-breaking: two wrapped samples at +0.9*scale and -0.9*scale
  //    interpolated halfway (row 1 of 2-sample -> 3-row map) must deterministically resolve to baseline - scale (blue)
  //    regardless of tiny ±1e-9 perturbation, whereas a uniform return very close to +scale stays warm (red/yellow).
  const wrapSamples = 2;
  const wrapRows = 3;
  const wrapMap = buildRowMap(wrapRows, wrapSamples);
  const wrapStrip = new Uint8ClampedArray(wrapSamples).fill(12);
  const scale = 0.68;
  const paintPair = (v0: number, v1: number) => {
    const img = new Uint8ClampedArray(wrapRows * 4);
    paintMmodeStripColumn(
      0,
      img,
      wrapMap,
      wrapStrip,
      1,
      wrapSamples,
      undefined,
      new Float32Array([v0, v1]),
      { ...baseColor, scaleMps: scale, showVariance: false },
    );
    return img;
  };
  const tiePos = paintPair(0.9 * scale + 1e-9, -0.9 * scale);
  const tieNeg = paintPair(0.9 * scale - 1e-9, -0.9 * scale);
  const midRowO = 1 * 4;
  // Both resolve identically to the cool/negative Nyquist side (B > R)
  assert.deepEqual(tiePos.slice(midRowO, midRowO + 4), tieNeg.slice(midRowO, midRowO + 4));
  assert.ok(
    tiePos[midRowO + 2]! > tiePos[midRowO]! + 80,
    `Nyquist wrap tie must resolve to baseline - scale (cool), got rgb=(${tiePos[midRowO]},${tiePos[midRowO + 1]},${tiePos[midRowO + 2]})`,
  );
  // Uniform near-+Nyquist return stays on the warm side (R > B)
  const nearPos = paintPair(0.99999 * scale, 0.99999 * scale);
  assert.ok(
    nearPos[midRowO]! > nearPos[midRowO + 2]! + 80,
    `Uniform near-+Nyquist return must remain warm, got rgb=(${nearPos[midRowO]},${nearPos[midRowO + 1]},${nearPos[midRowO + 2]})`,
  );
});

test('shadeStripScale smoothly feathers right ruler contrast and keeps shadeCwScale bit-identical', () => {
  for (const width of [200, 540, 868, 1440]) {
    const height = 24;
    const y0 = 6;
    const h = 12;
    const cwBuf = new Uint8ClampedArray(width * height * 4).fill(220);
    const stripBuf = new Uint8ClampedArray(width * height * 4).fill(220);
    for (let i = 3; i < cwBuf.length; i += 4) {
      cwBuf[i] = 255;
      stripBuf[i] = 255;
    }
    shadeCwScale(cwBuf, width, y0, h);
    shadeStripScale(stripBuf, width, h, 72, 0.92, y0);
    assert.deepEqual(stripBuf, cwBuf, `shadeCwScale and shadeStripScale(..., 72, 0.92, y0) must be bit-identical at W=${width}`);
  }

  // Standalone subtle PW / M-mode right-edge ruler shading (y0 = 0 default, custom scaleWidthPx = 46)
  const W = 400;
  const H = 10;
  const rgba = new Uint8ClampedArray(W * H * 4).fill(240);
  for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255;
  shadeStripScale(rgba, W, H, 46);

  // Left of the 46 px band stays completely untouched
  assert.equal(rgba[(W - 47) * 4], 240);
  // Alpha channel stays 255 everywhere
  assert.equal(rgba[(W - 1) * 4 + 3], 255);
  // Monotonically darkens across the feathered half and settles gently (brighter than CW's 0.92 darken)
  let prev = 255;
  for (let x = W - 46; x < W; x++) {
    const val = rgba[x * 4]!;
    assert.ok(val <= prev, `shadeStripScale must darken monotonically at x=${x} (${val} > ${prev})`);
    prev = val;
  }
  const edgeVal = rgba[(W - 2) * 4]!;
  assert.ok(edgeVal > 45 && edgeVal < 90, `subtle default maxDarken should settle near ~67 over lum=240, got ${edgeVal}`);

  // y0 offset leaves rows outside [y0, y0 + height) untouched
  const full = new Uint8ClampedArray(W * 20 * 4).fill(200);
  shadeStripScale(full, W, 8, 46, 0.7, 5);
  assert.equal(full[(4 * W + W - 2) * 4], 200, 'row above y0 must remain untouched');
  assert.ok(full[(5 * W + W - 2) * 4]! < 80, 'row inside [y0, y0 + height) must be shaded');
  assert.equal(full[(13 * W + W - 2) * 4], 200, 'row at y0 + height must remain untouched');
});

test('HiDPI vector spectral zero baseline tracks sub-pixel fractional shifts and spans the right ruler', () => {
  // 1) Pure DPR sub-pixel alignment math
  const dpr1 = alignSpectralBaselineY(300.2, 200, 200, 1);
  assert.equal(dpr1.lineWidth, 1);
  assert.equal(dpr1.y, 300.5);

  const dpr2a = alignSpectralBaselineY(300.1, 200, 200, 2);
  const dpr2b = alignSpectralBaselineY(300.6, 200, 200, 2);
  assert.equal(dpr2a.lineWidth, 0.5);
  assert.equal(dpr2a.y, 300.25);
  assert.equal(dpr2b.y, 300.75);
  assert.notEqual(dpr2a.y, dpr2b.y, '2× DPR must preserve 0.5 CSS px sub-pixel baseline shifts');

  const dpr3 = alignSpectralBaselineY(300.4, 200, 200, 3);
  assert.ok(Math.abs(dpr3.lineWidth - 2 / 3) < 1e-9);
  assert.ok(Math.abs(dpr3.y - Math.round(300.4 * 3) / 3) < 1e-9);

  // Clamping at extreme strip bottom (CW top=5, bottom=0)
  const clamped = alignSpectralBaselineY(400, 200, 200, 2);
  assert.equal(clamped.y, 399.75);

  // 2) End-to-end drawOverlay emits solid HiDPI baseline spanning [0, W] before right-edge '0' pill
  const W = 640;
  const H = 480;
  const sectorH = 200;
  const stripY = sectorH + 2;
  const stripH = H - stripY - 4;
  const baseSt = useSimStore.getInitialState();
  const strokes: Array<{ x0: number; y0: number; x1: number; y1: number; style: string; lw: number; dash: number[]; idx: number }> = [];
  let zeroTextIdx = -1;
  let opSeq = 0;
  let strokeStyle = '#000';
  let lineWidth = 1;
  let dash: number[] = [];
  const dashStack: number[][] = [];
  let p0: { x: number; y: number } | null = null;
  let p1: { x: number; y: number } | null = null;
  const ctx = {
    fillStyle: '#000',
    get strokeStyle() { return strokeStyle; },
    set strokeStyle(v: string) { strokeStyle = v; },
    get lineWidth() { return lineWidth; },
    set lineWidth(v: number) { lineWidth = v; },
    lineCap: 'butt',
    lineJoin: 'miter',
    font: '12px monospace',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1,
    save() { dashStack.push([...dash]); },
    restore() { dash = dashStack.pop() ?? []; },
    setTransform() {},
    clearRect() {},
    fillRect() {},
    strokeRect() {},
    rect() {},
    clip() {},
    fill() {},
    arc() {},
    roundRect() {},
    closePath() {},
    strokeText() {},
    bezierCurveTo() {},
    quadraticCurveTo() {},
    measureText(t: string) { return { width: t.length * 7.2 }; },
    setLineDash(d: number[]) { dash = [...d]; },
    beginPath() { p0 = null; p1 = null; },
    moveTo(x: number, y: number) { p0 = { x, y }; },
    lineTo(x: number, y: number) { p1 = { x, y }; },
    stroke() {
      if (p0 && p1) {
        strokes.push({ x0: p0.x, y0: p0.y, x1: p1.x, y1: p1.y, style: strokeStyle, lw: lineWidth, dash: [...dash], idx: opSeq++ });
      }
    },
    fillText(t: string) {
      const idx = opSeq++;
      if (t === '0') zeroTextIdx = idx;
    },
  } as unknown as CanvasRenderingContext2D;
  const canvas = { width: W * 2, height: H * 2, parentElement: null, getContext: () => ctx } as unknown as HTMLCanvasElement;
  (ctx as unknown as { canvas: HTMLCanvasElement }).canvas = canvas;

  const hud = {
    frameId: 1,
    width: W,
    height: H,
    phase: 0.2,
    timeS: 1.0,
    beatIndex: 1,
    heartRateBpm: 68,
    simulatedFps: 60,
    frozen: false,
    sector: { apexX: W / 2, apexY: 16, pxPerCm: 12, depthCm: 16, sectorRad: 1.4, invertLR: false, width: W, height: sectorH },
    strip: {
      kind: 'spectral' as const,
      x: 0,
      y: stripY,
      width: W,
      height: stripH,
      columns: W,
      headColumn: 300,
      headTimeS: 1.0,
      topValue: 1.35,
      bottomValue: -0.65,
      aliasing: true,
      secondsPerColumn: 0.004,
      sweepSpeedMmPerS: 50,
      prfHz: 6500,
      wallFilterMps: 0.08,
    },
    ecg: new Float64Array(0),
    ecgHead: 1.0,
    cineWindow: { startS: 0, endS: 1.0, frameS: 1.0 },
    stats: {},
    acquisition: {
      modality: 'pw' as const,
      settings: baseSt.settings,
      color: baseSt.color,
      spectral: baseSt.spectral,
      cursorThetaRad: 0,
      gateDepthCm: 8,
      patient: baseSt.patient,
    },
  } as unknown as SimOutput;
  const st = {
    ...baseSt,
    mode: 'sandbox' as const,
    modality: 'pw' as const,
    measurements: [],
    reviewMarkers: [],
    teachingArrows: [],
    ui: { ...baseSt.ui, showEcg: false, showSegments: false, showAnatomyLabels: false, showPhysics: false, reviewMode: false },
  };
  const prevWindow = (globalThis as { window?: unknown }).window;
  (globalThis as { window?: unknown }).window = { devicePixelRatio: 2 };
  try {
    drawOverlay(canvas, hud, st, []);
  } finally {
    if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
    else (globalThis as { window?: unknown }).window = prevWindow;
  }

  const expectedZeroY = stripY + (1.35 / 2.0) * stripH;
  const expectedAligned = alignSpectralBaselineY(expectedZeroY, stripY, stripH, 2);
  const baselineStroke = strokes.find(
    (s) => s.x0 === 0 && s.x1 === W && s.dash.length === 0 && Math.abs(s.y0 - expectedAligned.y) < 1e-6 && s.y0 === s.y1,
  );
  assert.ok(baselineStroke, 'expected full-width HiDPI vector spectral zero baseline');
  assert.equal(baselineStroke.lw, 0.5, '2× DPR vector baseline should be 1 device px (0.5 CSS px)');
  assert.ok(zeroTextIdx > baselineStroke.idx, 'vector baseline must draw underneath right-edge "0" velocity pill');
});

test('smooth C¹ monotone VTI cubic splines prevent overshoot/baseline crossing and keep 2-3 pt manual traces straight', () => {
  // 1) Pure spline contract: exact C¹ continuity, zero peak overshoot, strict baseline preservation
  const baselineY = 400;
  const archPts = [
    { x: 100, y: 400 },
    { x: 112, y: 400 },
    { x: 124, y: 345 },
    { x: 136, y: 300 }, // peak apex
    { x: 148, y: 335 },
    { x: 160, y: 400 },
  ];
  const segs = computeMonotoneVtiSpline(archPts, baselineY);
  assert.ok(segs && segs.length === archPts.length - 1);

  // Horizontal tangent at peak apex (index 3 -> seg[2].cp2.y === 300 and seg[3].cp1.y === 300)
  assert.equal(segs[2]!.cp2.y, 300);
  assert.equal(segs[3]!.cp1.y, 300);

  // Exact C¹ slope equality across every interior knot
  for (let i = 1; i < archPts.length - 1; i++) {
    const prev = segs[i - 1]!;
    const next = segs[i]!;
    const p = archPts[i]!;
    const slopeIn = (p.y - prev.cp2.y) / (p.x - prev.cp2.x);
    const slopeOut = (next.cp1.y - p.y) / (next.cp1.x - p.x);
    assert.ok(Math.abs(slopeIn - slopeOut) < 1e-9, `C¹ slope mismatch at knot ${i}: ${slopeIn} vs ${slopeOut}`);
  }

  // Dense cubic evaluation: strictly within [min(y0,y1), max(y0,y1)] and never crosses baselineY
  for (let i = 0; i < segs.length; i++) {
    const p0 = archPts[i]!;
    const { cp1, cp2, end: p1 } = segs[i]!;
    const yLo = Math.min(p0.y, p1.y);
    const yHi = Math.max(p0.y, p1.y);
    for (let k = 0; k <= 20; k++) {
      const t = k / 20;
      const mt = 1 - t;
      const y =
        mt * mt * mt * p0.y +
        3 * mt * mt * t * cp1.y +
        3 * mt * t * t * cp2.y +
        t * t * t * p1.y;
      assert.ok(y >= yLo - 1e-9 && y <= yHi + 1e-9, `segment ${i} t=${t} overshot [${yLo}, ${yHi}]: y=${y}`);
      assert.ok(y <= baselineY + 1e-9, `upward VTI spline crossed baselineY=${baselineY}: y=${y}`);
    }
  }

  // < 3 points or non-monotonic x returns null
  assert.equal(computeMonotoneVtiSpline([{ x: 0, y: 10 }, { x: 10, y: 20 }]), null);
  assert.equal(computeMonotoneVtiSpline([{ x: 0, y: 10 }, { x: 10, y: 20 }, { x: 10, y: 30 }]), null);

  // 2) End-to-end drawOverlay: >=4-pt VTI emits bezierCurveTo on fill & strokes; 3-pt manual VTI stays pure lineTo
  const runVtiOverlay = (geometry: Array<{ x: number; y: number }>) => {
    const W = 640;
    const H = 460;
    const sectorH = 220;
    const stripY = sectorH + 2;
    const stripH = H - stripY - 4;
    const baseSt = useSimStore.getInitialState();
    const strip = {
      kind: 'spectral' as const,
      acquisitionId: 7,
      x: 0,
      y: stripY,
      width: W,
      height: stripH,
      columns: W,
      headColumn: 500,
      headTimeS: 2.0,
      topValue: 1.0,
      bottomValue: -1.0,
      aliasing: true,
      secondsPerColumn: 0.004,
      sweepSpeedMmPerS: 50,
    };
    const hud = {
      frameId: 10,
      width: W,
      height: H,
      phase: 0.3,
      timeS: 2.0,
      beatIndex: 2,
      heartRateBpm: 65,
      simulatedFps: 60,
      frozen: true,
      sector: { apexX: W / 2, apexY: 16, pxPerCm: 12, depthCm: 16, sectorRad: 1.4, invertLR: false, width: W, height: sectorH },
      strip,
      ecg: new Float64Array(0),
      ecgHead: 2.0,
      cineWindow: { startS: 0, endS: 2.0, frameS: 2.0 },
      stats: {},
      acquisition: {
        modality: 'pw' as const,
        settings: baseSt.settings,
        color: baseSt.color,
        spectral: baseSt.spectral,
        cursorThetaRad: 0,
        gateDepthCm: 8,
        patient: baseSt.patient,
        stripAcquisitionId: 7,
      },
    } as unknown as SimOutput;
    const ms: Measurement = {
      id: 'vti-spline-test',
      kind: 'vti',
      measurementId: 'lvot-vti',
      label: 'VTI TSVI',
      value: 21.4,
      units: 'cm',
      modality: 'pw',
      sourceViewId: 'a5c',
      viewScore: 95,
      imageQualityScore: 95,
      userAssisted: true,
      referenceGuidelineIds: [],
      frameId: 10,
      phase: 0.3,
      timeS: 2.0,
      geometry,
      captureStrip: strip,
      createdAt: '2026-01-01T00:00:00Z',
    };
    const st = {
      ...baseSt,
      mode: 'sandbox' as const,
      modality: 'pw' as const,
      frozen: true,
      measurements: [ms],
      reviewMarkers: [],
      teachingArrows: [],
      ui: { ...baseSt.ui, showEcg: false, showSegments: false, showAnatomyLabels: false, showPhysics: false, reviewMode: false },
    };
    let bezierCount = 0;
    const ctx = {
      fillStyle: '#000',
      strokeStyle: '#000',
      lineWidth: 1,
      lineCap: 'butt',
      lineJoin: 'miter',
      font: '12px monospace',
      textAlign: 'left',
      textBaseline: 'alphabetic',
      globalAlpha: 1,
      save() {},
      restore() {},
      setTransform() {},
      clearRect() {},
      fillRect() {},
      strokeRect() {},
      rect() {},
      clip() {},
      beginPath() {},
      closePath() {},
      moveTo() {},
      lineTo() {},
      bezierCurveTo() { bezierCount++; },
      quadraticCurveTo() {},
      arc() {},
      roundRect() {},
      setLineDash() {},
      fill() {},
      stroke() {},
      fillText() {},
      strokeText() {},
      measureText(t: string) { return { width: t.length * 7.2 }; },
    } as unknown as CanvasRenderingContext2D;
    const canvas = { width: W, height: H, parentElement: null, getContext: () => ctx } as unknown as HTMLCanvasElement;
    (ctx as unknown as { canvas: HTMLCanvasElement }).canvas = canvas;
    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    try {
      drawOverlay(canvas, hud, st, []);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }
    return bezierCount;
  };

  // Dense 30-pt auto-traced VTI: fill + dark halo stroke + gold stroke = 3 * 29 = 87 bezierCurveTo calls
  const denseVti = Array.from({ length: 30 }, (_, i) => ({
    x: 120 + i * 4,
    y: 339 - Math.sin((Math.PI * i) / 29) * 85,
  }));
  assert.equal(runVtiOverlay(denseVti), 3 * 29, 'dense auto-traced VTI must render smooth cubic Bezier fill and strokes');

  // Manual 3-pt VTI trace: crisp straight segments (zero bezierCurveTo calls)
  const manual3 = [
    { x: 120, y: 339 },
    { x: 165, y: 260 },
    { x: 210, y: 339 },
  ];
  assert.equal(runVtiOverlay(manual3), 0, 'manual 3-point VTI must keep crisp straight segments');

  // Non-finite coordinates must safely return null instead of emitting NaN control points
  assert.equal(
    computeMonotoneVtiSpline([
      { x: 100, y: 300 },
      { x: Number.NaN, y: 250 },
      { x: 140, y: 300 },
    ]),
    null,
    'NaN x coordinate must return null',
  );
  assert.equal(
    computeMonotoneVtiSpline([
      { x: 100, y: 300 },
      { x: 120, y: Number.POSITIVE_INFINITY },
      { x: 140, y: 300 },
    ]),
    null,
    'non-finite y coordinate must return null',
  );
});
