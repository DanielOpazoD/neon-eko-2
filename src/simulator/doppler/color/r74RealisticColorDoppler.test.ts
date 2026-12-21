import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import {
  COLOR_BLEND,
  COLOR_DARK_CHROMA_BOOST,
  COLOR_DARK_LUM_HI,
  COLOR_DARK_LUM_LO,
  COLOR_PALETTE_IDS,
  colorMap,
  colorMapDefinesGlsl,
} from '@/simulator/renderer/postprocess/colorMap';
import {
  tintGrayByte,
  untintGreenLuminance,
  type TintMapId,
} from '@/simulator/renderer/postprocess/tintMap';
import {
  COLOR_PSF_GRID_FLOOR,
  COLOR_PSF_SIGMA_L0_CM,
  COLOR_PSF_SIGMA_L_SLOPE,
  COLOR_PSF_SIGMA_R_CM,
  COLOR_PSF_STEER_BROADEN,
  kasaiEstimate,
} from './kasaiEstimator';
import {
  DEFAULT_COLOR,
  overlayColorField,
  type ColorSettings,
} from './colorDoppler';
import { dopplerDefinesGlsl, GLSL_DOPPLER_SHADE_FRAG } from '@/simulator/renderer/gpu/glslDoppler';
import { GLSL_PRESENT_FRAG } from '@/simulator/renderer/gpu/glslImage';
import { buildFlowParams, sampleFlow, sampleTrFlow, type FlowSample } from '../flow-primitives/flowField';
import { mitralRegurgitantOrigin, mrJetInitialDirection, sampleRegurgitantJets } from '../flow-primitives/regurgitantJets';
import { sampleRvDiastolicVortex } from '../flow-primitives/jetProfiles';
import { paintMmodeStripColumn } from '@/simulator/core/strip/stripPainter';
import type { RowMap } from '@/simulator/core/mmodeStrip';
import type { ScanLut } from '@/simulator/renderer/scanConvert';

test('R74.1: perceptual C2 colorMap eliminates the GREEN_KNEE Mach-band kink across all 4 clinical palettes', () => {
  const scale = 0.68;
  const N = 200;
  for (const palette of COLOR_PALETTE_IDS) {
    const greens: number[] = [];
    const doms: number[] = [];
    const rgb: [number, number, number] = [0, 0, 0];
    for (let i = 0; i <= N; i++) {
      const v = (i / N) * scale;
      colorMap(v, scale, 0, false, rgb, 0, palette);
      doms.push(rgb[0]);
      greens.push(rgb[1]);
    }
    // Check C1 continuity: no sharp second-difference Mach-band spike anywhere in (0, 1)
    let maxD2Green = 0;
    for (let i = 1; i < N; i++) {
      const d2 = Math.abs(greens[i + 1]! - 2 * greens[i]! + greens[i - 1]!);
      if (d2 > maxD2Green) maxD2Green = d2;
    }
    // Old piecewise max(0, a - 0.66) * 2.8 * 230 had a discrete slope jump of ~3.22/step at a=0.66
    assert.ok(
      maxD2Green < 0.8,
      `palette ${palette} still shows sharp Mach-band kink in green channel: maxD2=${maxD2Green.toFixed(3)}`,
    );
    // Monotonically non-decreasing dominant and green channels toward Nyquist
    for (let i = 1; i <= N; i++) {
      assert.ok(doms[i]! >= doms[i - 1]! - 1e-6, `palette ${palette} dominant dropped at i=${i}`);
      assert.ok(greens[i]! >= greens[i - 1]! - 1e-6, `palette ${palette} green dropped at i=${i}`);
    }
  }
  const defs = colorMapDefinesGlsl();
  assert.ok(defs.includes(`#define COLOR_DARK_CHROMA_BOOST ${COLOR_DARK_CHROMA_BOOST}`));
  assert.ok(GLSL_PRESENT_FRAG.includes('float lum = g;'), 'GLSL_PRESENT_FRAG must evaluate TWP from pre-tint grayscale g');
  assert.ok(
    GLSL_PRESENT_FRAG.includes('COLOR_BLEND + COLOR_DARK_CHROMA_BOOST * darkT'),
    'GLSL_PRESENT_FRAG must mirror dark-cavity chroma compositing',
  );
});

test('R74.1: pre-tint TWP stays invariant across gray/cool-blue/sepia/amber tints and dark cavities gain Vivid chroma', () => {
  const tints: TintMapId[] = ['gray', 'cool-blue', 'sepia', 'amber'];
  const rgb: [number, number, number] = [0, 0, 0];
  for (const tint of tints) {
    let maxErr = 0;
    for (let g = 0; g <= 255; g++) {
      tintGrayByte(g, tint, rgb);
      const recovered = untintGreenLuminance(rgb[1], tint);
      maxErr = Math.max(maxErr, Math.abs(recovered - g));
    }
    assert.ok(maxErr <= 0.75, `untintGreenLuminance(${tint}) max error ${maxErr.toFixed(3)} > 0.75`);
  }

  // Build tiny 2-pixel LUT: pixel 0 = pitch-dark blood (g=10), pixel 1 = bright valve/endocardium (g=185)
  const lut: ScanLut = {
    key: 'r74-test',
    lines: 2,
    samples: 2,
    idx: new Int32Array([0, 0]),
    inPix: new Int32Array([0, 1]),
    inIdx: new Int32Array([0, 0]),
    inWl: new Uint16Array([0, 0]),
    inWs: new Uint16Array([0, 0]),
    inDl: new Uint8Array([0, 0]),
    inDs: new Uint8Array([0, 0]),
    wl: new Float32Array([0, 0]),
    ws: new Float32Array([0, 0]),
    li: new Int16Array([0, 0]),
    si: new Int16Array([0, 0]),
    rCm: new Float32Array([6, 6]),
    theta: new Float32Array([0, 0]),
    edgeCov: new Uint8Array([31, 31]),
  };
  const vel = new Float32Array(4).fill(0.45);
  const vari = new Float32Array(4).fill(0);
  const pow = new Float32Array(4).fill(0.95);
  const cfg: ColorSettings = {
    ...DEFAULT_COLOR,
    boxRMinCm: 1,
    boxRMaxCm: 15,
    boxThetaMinRad: -0.5,
    boxThetaMaxRad: 0.5,
    palette: 'vivid',
  };

  // Bright pixel (g=185 > COLOR_TISSUE_PRIO_HI) must keep exact tissue write priority (zero color bleed) under ALL tints
  for (const tint of tints) {
    const rgba = new Uint8ClampedArray(8);
    const darkRgb: [number, number, number] = [0, 0, 0];
    const brightRgb: [number, number, number] = [0, 0, 0];
    tintGrayByte(10, tint, darkRgb);
    tintGrayByte(185, tint, brightRgb);
    rgba.set([darkRgb[0], darkRgb[1], darkRgb[2], 255, brightRgb[0], brightRgb[1], brightRgb[2], 255]);
    overlayColorField(rgba, lut, vel, vari, cfg, pow, tint);
    assert.equal(rgba[4], brightRgb[0], `bright tissue R bled under tint=${tint}`);
    assert.equal(rgba[5], brightRgb[1], `bright tissue G bled under tint=${tint}`);
    assert.equal(rgba[6], brightRgb[2], `bright tissue B bled under tint=${tint}`);
    // Dark blood pool must receive higher chroma than baseline COLOR_BLEND=0.78
    const pureCol: [number, number, number] = [0, 0, 0];
    colorMap(0.45, cfg.scaleMps, 0, true, pureCol, 0, 'vivid');
    const oldBlendR = Math.round(pureCol[0] * COLOR_BLEND + darkRgb[0] * (1 - COLOR_BLEND));
    assert.ok(
      rgba[0]! > oldBlendR + 10,
      `dark cavity red under tint=${tint} (${rgba[0]}) should exceed old 0.78 blend (${oldBlendR})`,
    );
  }
  assert.ok(COLOR_DARK_LUM_LO < COLOR_DARK_LUM_HI && COLOR_DARK_CHROMA_BOOST > 0);
});

test('R74.2: physical polar PSF constants stay synchronized in GLSL Pass D2 and keep spatial resolution tier-consistent', () => {
  const defs = dopplerDefinesGlsl();
  for (const [name, val] of [
    ['COLOR_PSF_SIGMA_R_CM', COLOR_PSF_SIGMA_R_CM],
    ['COLOR_PSF_SIGMA_L0_CM', COLOR_PSF_SIGMA_L0_CM],
    ['COLOR_PSF_SIGMA_L_SLOPE', COLOR_PSF_SIGMA_L_SLOPE],
    ['COLOR_PSF_STEER_BROADEN', COLOR_PSF_STEER_BROADEN],
    ['COLOR_PSF_GRID_FLOOR', COLOR_PSF_GRID_FLOOR],
  ] as const) {
    assert.ok(defs.includes(`#define ${name} ${val}`), `missing GLSL define ${name}`);
  }
  assert.ok(GLSL_DOPPLER_SHADE_FRAG.includes('uniform float uDepthCm;'));
  assert.ok(GLSL_DOPPLER_SHADE_FRAG.includes('uniform float uSectorRad;'));

  // Compare effective radial correlation length (mm) between LOW (160 samples) and HIGH (320 samples) grids
  // on a noisy laminar flow block: physical PSF should keep physical correlation length consistent across tiers!
  const measureAxialCorrAt1mm = (samples: number, lines: number) => {
    const nL = Math.min(24, lines);
    const nS = Math.min(64, samples);
    const n = nL * nS;
    const v = new Float32Array(n).fill(0.35);
    const sig = new Float32Array(n).fill(0.18); // moderate dispersion so spatial speckle has structure
    const rel = new Float32Array(n).fill(1);
    const cls = new Float32Array(n).fill(1);
    const k = kasaiEstimate(
      v,
      sig,
      rel,
      Math.floor(lines / 2 - nL / 2),
      Math.floor(samples * 0.45),
      nL,
      nS,
      0.68,
      0.2,
      { realization: 4, seed: 91 },
      cls,
      { samples, lines, depthCm: 16, sectorRad: (80 * Math.PI) / 180 },
    );
    const drMm = (160) / samples;
    const lag = Math.max(1, Math.round(1.5 / drMm)); // ~1.5 mm physical separation!
    let dot = 0;
    let cnt = 0;
    for (let l = 0; l < nL; l++) {
      for (let s = 0; s + lag < nS; s++) {
        const v0 = k.velocity[l * nS + s]!;
        const v1 = k.velocity[l * nS + s + lag]!;
        if (!Number.isFinite(v0) || !Number.isFinite(v1)) continue;
        const p0 = (Math.PI * v0) / 0.68;
        const p1 = (Math.PI * v1) / 0.68;
        dot += Math.cos(p0 - p1);
        cnt++;
      }
    }
    return dot / Math.max(1, cnt);
  };
  const corrLow = measureAxialCorrAt1mm(160, 96);
  const corrHigh = measureAxialCorrAt1mm(320, 192);
  assert.ok(
    corrHigh > 0.85 && Math.abs(corrHigh - corrLow) < 0.08,
    `Physical polar PSF must keep ~1.5 mm correlation tier-consistent: low=${corrLow.toFixed(4)} high=${corrHigh.toFixed(4)}`,
  );
});

test('R74.4: central MR LA-roof fanning, TR downstream shear eddies, and RV diastolic vortex preserve all clinical measurement cores', () => {
  // 1. Central MR roof impingement fanning in hfref-severe-mr: zero lateral tilt in VC neck (along=0.25), radial fanning near LA roof (along=3.2)
  {
    const c = loadCaseById('hfref-severe-mr');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.22;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const orig = mitralRegurgitantOrigin(flow, hp);
    const dir = mrJetInitialDirection(flow.mrJetDirRad);
    const fsVc: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    const fsRoof: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    sampleRegurgitantJets(
      flow,
      m.tables,
      hp,
      phase,
      orig.x + dir.x * 0.25,
      orig.y + dir.y * 0.25,
      orig.z + dir.z * 0.25,
      fsVc,
    );
    sampleRegurgitantJets(
      flow,
      m.tables,
      hp,
      phase,
      orig.x + dir.x * 3.1 + 0.55,
      orig.y + dir.y * 3.1,
      orig.z + dir.z * 3.1,
      fsRoof,
    );
    assert.ok(fsVc.present === 1 && Math.abs(fsVc.vx) < 1e-4, `Central MR VC neck must stay straight, got vx=${fsVc.vx}`);
    assert.ok(fsRoof.present === 1 && fsRoof.vx > 0.05, `Central MR outer roof flank should fan radially (+x), got vx=${fsRoof.vx}`);
  }

  // 2. Significant TR shear eddies + developing mixingWidthMps in pulmonary-hypertension-rv, strictly capped by vmax
  {
    const c = loadCaseById('pulmonary-hypertension-rv');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.22;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const trV = sampleTable(m.tables.trVelocityMps, phase);
    const ox = flow.tvCenter.x;
    const oy = flow.tvCenter.y;
    const oz = flow.tvCenter.z + hp.tvZ + 0.3;
    let maxSpeed = 0;
    let maxMix = 0;
    const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    for (let dzj = 0.6; dzj <= 3.0; dzj += 0.4) {
      for (let off = -0.8; off <= 0.8; off += 0.2) {
        fs.vx = fs.vy = fs.vz = fs.dispersion = fs.present = 0;
        fs.mixingWidthMps = 0;
        sampleTrFlow(flow, m.tables, hp, phase, ox + off, oy + 0.25, oz - dzj, fs, undefined, Structure.RaCavity);
        if (fs.present) {
          maxSpeed = Math.max(maxSpeed, Math.hypot(fs.vx, fs.vy, fs.vz));
          maxMix = Math.max(maxMix, fs.mixingWidthMps ?? 0);
        }
      }
    }
    assert.ok(maxSpeed > 0.5 && maxSpeed <= trV + 1e-6, `TR speed ${maxSpeed.toFixed(3)} exceeded Bernoulli vmax ${trV.toFixed(3)}`);
    assert.ok(maxMix > 0.15, `Significant TR RA shear layer should develop mixingWidthMps > 0.15, got ${maxMix.toFixed(3)}`);
  }

  // 3. RV diastolic vortex adds gentle recirculation on RV flank while adding EXACT 0 at tricuspid leaflet-tip centerline
  {
    const c = loadCaseById('normal-excellent-window');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.65; // mid-diastole (E-wave deceleration / diastasis vortex peak)
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const tvAnnZ = flow.tvCenter.z + hp.tvZ;
    const fsTip: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    sampleRvDiastolicVortex(m.tables, phase, flow.tvCenter.x, flow.tvCenter.y, tvAnnZ + 1.0, tvAnnZ, 6.5, flow.tvCenter, flow.tvAreaCm2, fsTip);
    assert.equal(fsTip.present, 0, 'RV diastolic vortex must add zero flow at tricuspid centerline (preserves TV PW E/A)');

    let maxVortex = 0;
    const fsFlank: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    for (let dx = -2.2; dx <= 2.2; dx += 0.35) {
      for (let dz = 0.8; dz <= 3.2; dz += 0.4) {
        fsFlank.vx = fsFlank.vy = fsFlank.vz = fsFlank.dispersion = fsFlank.present = 0;
        sampleRvDiastolicVortex(m.tables, phase, flow.tvCenter.x + dx, flow.tvCenter.y + 0.5, tvAnnZ + dz, tvAnnZ, 6.5, flow.tvCenter, flow.tvAreaCm2, fsFlank);
        if (fsFlank.present) maxVortex = Math.max(maxVortex, Math.hypot(fsFlank.vx, fsFlank.vy, fsFlank.vz));
      }
    }
    assert.ok(maxVortex >= 0.05 && maxVortex <= 0.30, `RV diastolic vortex speed should sit gently in 0.05..0.30 m/s, got ${maxVortex.toFixed(3)}`);

    // Also verify sampleFlow runs cleanly in RvCavity during diastole
    const fsRv: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    sampleFlow(flow, m.tables, hp, phase, flow.tvCenter.x, flow.tvCenter.y, tvAnnZ + 1.2, fsRv, Structure.RvCavity);
    assert.equal(fsRv.present, 1);
  }
});

test('R74 adversarial regressions: cross-valve line-of-sight isolation at 2x zoom, zero phantom distal TR dispersion, and CMM amber pre-tint TWP', () => {
  // 1. Cross-valve isolation: opposing flows (+0.45 vs -0.38 m/s) separated by a 1-texel valve/tissue barrier
  //    at high axial sampling (2x zoom: dr = 0.025 cm) MUST NEVER bleed across the barrier!
  {
    const nL = 5;
    const nS = 11;
    const n = nL * nS;
    const v = new Float32Array(n).fill(NaN);
    const sig = new Float32Array(n).fill(0.02);
    const rel = new Float32Array(n).fill(0);
    const cls = new Float32Array(n).fill(0);
    for (let l = 0; l < nL; l++) {
      for (let s = 0; s < nS; s++) {
        const g = l * nS + s;
        if (s < 5) {
          v[g] = -0.38;
          rel[g] = 1;
          cls[g] = 1;
        } else if (s > 5) {
          v[g] = 0.45;
          rel[g] = 1;
          cls[g] = 1;
        }
        // s === 5 is a 1-texel valve leaflet gap (cls = 0, v = NaN)
      }
    }
    const k = kasaiEstimate(
      v,
      sig,
      rel,
      40,
      100,
      nL,
      nS,
      0.68,
      0.2,
      { realization: 1, seed: 7 },
      cls,
      { samples: 320, lines: 160, depthCm: 8, sectorRad: (80 * Math.PI) / 180 },
    );
    const vBeforeBarrier = k.velocity[2 * nS + 4]!;
    const vAfterBarrier = k.velocity[2 * nS + 6]!;
    assert.ok(
      vBeforeBarrier < -0.25 && vAfterBarrier > 0.3,
      `Opposing flows bled across 1-texel valve barrier at 2x zoom: before=${vBeforeBarrier.toFixed(3)} after=${vAfterBarrier.toFixed(3)}`,
    );
  }

  // 2. Physical impulse-response spread on HIGH grid exceeds legacy 3x3 [1 2 1] (ds=+-2 receives non-zero energy!)
  {
    const nL = 3;
    const nS = 9;
    const n = nL * nS;
    const v = new Float32Array(n).fill(0.42);
    const sig = new Float32Array(n).fill(0.01);
    const rel = new Float32Array(n).fill(0);
    const cls = new Float32Array(n).fill(1);
    // Single energized blood impulse at (l=1, s=4) surrounded by quiet blood (rel=0 -> noise only)
    rel[1 * nS + 4] = 8.0;
    const kPhys = kasaiEstimate(
      v,
      sig,
      rel,
      50,
      120,
      nL,
      nS,
      0.68,
      0.2,
      { realization: 0, seed: 11 },
      cls,
      { samples: 320, lines: 160, depthCm: 16, sectorRad: (80 * Math.PI) / 180 },
    );
    // Copy before the second call because kasaiEstimate reuses scratch buffers.
    const physPower = kPhys.power[1 * nS + 6]!;
    const kLegacy = kasaiEstimate(v, sig, rel, 50, 120, nL, nS, 0.68, 0.2, { realization: 0, seed: 11 }, cls);
    const legacyPower = kLegacy.power[1 * nS + 6]!;
    // At ds=+2 from the impulse (s=6), physical PSF delivers measurable power whereas 3x3 legacy delivers ~0
    assert.ok(
      physPower > legacyPower + 0.04,
      `Physical 3x5 polar PSF should propagate impulse to ds=+2 on HIGH (phys=${physPower.toFixed(4)} vs legacy=${legacyPower.toFixed(4)})`,
    );
  }

  // 3. Distal tapered TR samples where velocity fades to 0 must NOT set present=1 or phantom dispersion
  {
    const c = loadCaseById('pulmonary-hypertension-rv');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.24;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const ox = flow.tvCenter.x;
    const oy = flow.tvCenter.y;
    const oz = flow.tvCenter.z + hp.tvZ + 0.3;
    const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    for (let dzj = 3.8; dzj <= 4.55; dzj += 0.1) {
      for (let off = -1.6; off <= 1.6; off += 0.2) {
        fs.vx = fs.vy = fs.vz = fs.dispersion = fs.present = 0;
        sampleTrFlow(flow, m.tables, hp, phase, ox + off, oy, oz - dzj, fs, undefined, Structure.RaCavity);
        if (fs.present) {
          assert.ok(
            Math.hypot(fs.vx, fs.vy, fs.vz) > 1e-4,
            `Distal TR set present=1 with zero velocity and dispersion=${fs.dispersion}`,
          );
        }
      }
    }
  }

  // 4. CMM paintMmodeStripColumn keeps identical TWP on bright leaflet (g=185) under amber tint
  {
    const rows = 2;
    const cols = 1;
    const map: RowMap = {
      rows,
      samples: 2,
      taps: 1,
      first: new Int32Array([0, 1]),
      weights: new Float32Array([1, 1]),
    };
    const strip = new Uint8ClampedArray([12, 185]);
    const cmm = new Float32Array([0.45, 0.45]);
    const cmmVar = new Float32Array([0, 0]);
    const cmmPow = new Float32Array([0.95, 0.95]);
    const imgAmber = new Uint8ClampedArray(rows * cols * 4);
    paintMmodeStripColumn(0, imgAmber, map, strip, cols, 2, 'amber', cmm, DEFAULT_COLOR, cmmVar, cmmPow);
    const expectedBright: [number, number, number] = [0, 0, 0];
    tintGrayByte(185, 'amber', expectedBright);
    assert.equal(imgAmber[4], expectedBright[0], 'CMM amber bright leaflet R must preserve exact pre-tint TWP');
    assert.equal(imgAmber[5], expectedBright[1], 'CMM amber bright leaflet G must preserve exact pre-tint TWP');
    assert.equal(imgAmber[6], expectedBright[2], 'CMM amber bright leaflet B must preserve exact pre-tint TWP');
  }
});
