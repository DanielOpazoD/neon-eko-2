import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { applySpectralRejectCurve } from '@/simulator/core/strip/stripPainter';
import { DEFAULT_COLOR, overlayColorField } from '@/simulator/doppler/color/colorDoppler';
import { GLSL_PRESENT_FRAG } from './gpu/glslImage';
import {
  COLOR_EDGE_W_HI,
  COLOR_EDGE_W_LO,
  COLOR_VEL_ALPHA_BASE,
  COLOR_VEL_ALPHA_HI,
  COLOR_VEL_ALPHA_LO,
  colorMapDefinesGlsl,
} from './postprocess/colorMap';
import {
  buildScanLut,
  computeSectorMapping,
  LUT_EDGE_COV_MAX,
  LUT_EDGE_COV_SHIFT,
  packScanLutTexels,
  scanConvertLut,
  scanConvertLutReference,
  SECTOR_EDGE_AA_PX,
} from './scanConvert';
import type { PolarFrameSpec, TintMapId } from './types';

const SPEC: PolarFrameSpec = {
  lines: 96,
  samples: 144,
  sectorRad: (90 * Math.PI) / 180,
  depthCm: 16,
  focusCm: 8,
  elevationSamples: 1,
};

describe('R63 · Subpixel Sector-Edge AA, Color Feathering Parity & Spectral Dark-Room Clarity', () => {
  it('computes symmetric 5-bit analytical edge coverage along flanks and far arc, packs cleanly into uLut.a, and matches reference across all 4 tint maps', () => {
    const m = computeSectorMapping(SPEC, 320, 260, false, 1);
    const mInv = computeSectorMapping(SPEC, 320, 260, true, 1);
    const lut = buildScanLut(SPEC, m);
    const lutInv = buildScanLut(SPEC, mInv);
    const inCov = lut.inCov;
    const edgeCov = lut.edgeCov;
    const edgeCovInv = lutInv.edgeCov;
    assert.ok(inCov && edgeCov && edgeCovInv);
    assert.equal(SECTOR_EDGE_AA_PX, 1.25);

    // Every inside pixel has coverage in [1..31]; outside pixels stay 0; left/right symmetry holds under invertLR
    let interior = 0;
    let rim = 0;
    for (let y = 0; y < m.height; y++) {
      for (let x = 0; x < m.width; x++) {
        const p = y * m.width + x;
        const c: number = edgeCov[p]!;
        if (lut.idx[p]! < 0) {
          assert.equal(c, 0);
        } else {
          assert.ok(c >= 1 && c <= LUT_EDGE_COV_MAX, `coverage out of range: ${c}`);
          if (c === LUT_EDGE_COV_MAX) interior++;
          else rim++;
        }
        assert.equal(c, edgeCovInv[p]!, `invertLR must keep symmetric edge coverage at (${x},${y})`);
      }
    }
    assert.ok(interior > 20000 && rim > 250 && rim / (interior + rim) < 0.04, `rim=${rim}, interior=${interior}`);

    // GPU packed texels keep ws (0..1023), ds (bit 10), and covQ (bits 11..15) strictly disjoint
    const texels = packScanLutTexels(lut);
    for (let k = 0; k < lut.inPix.length; k++) {
      const p = lut.inPix[k]!;
      const a = texels[p * 4 + 3]!;
      assert.equal(a & 1023, lut.inWs[k]!);
      assert.equal((a >>> 10) & 1, lut.inDs[k]!);
      assert.equal((a >>> LUT_EDGE_COV_SHIFT) & LUT_EDGE_COV_MAX, inCov[k]!);
    }

    // Fast path and float reference agree to <= 1 gray level on all 4 tint maps, including rim pixels
    const polar = new Uint8ClampedArray(SPEC.lines * SPEC.samples);
    for (let li = 0; li < SPEC.lines; li++) {
      for (let si = 0; si < SPEC.samples; si++) {
        polar[li * SPEC.samples + si] = Math.min(255, 60 + ((li * 5 + si * 3) % 180));
      }
    }
    const rgbaFast = new Uint8ClampedArray(m.width * m.height * 4);
    const rgbaRef = new Uint8ClampedArray(m.width * m.height * 4);
    for (const tint of ['gray', 'cool-blue', 'sepia', 'amber'] as readonly TintMapId[]) {
      scanConvertLut(polar, lut, rgbaFast, tint);
      scanConvertLutReference(polar, lut, rgbaRef, tint);
      let maxDiff = 0;
      for (let i = 0; i < rgbaFast.length; i++) {
        const d = Math.abs(rgbaFast[i]! - rgbaRef[i]!);
        if (d > maxDiff) maxDiff = d;
      }
      assert.ok(maxDiff <= 1, `${tint}: fast vs reference maxDiff=${maxDiff}`);
    }
  });

  it('single-sources Color feathering constants in GLSL_PRESENT_FRAG and attenuates Color cleanly on AA sector rim pixels', () => {
    const defs = colorMapDefinesGlsl();
    for (const macro of [
      `COLOR_EDGE_W_LO ${COLOR_EDGE_W_LO}`,
      `COLOR_EDGE_W_HI ${COLOR_EDGE_W_HI}`,
      `COLOR_VEL_ALPHA_BASE ${COLOR_VEL_ALPHA_BASE}`,
      `COLOR_VEL_ALPHA_LO ${COLOR_VEL_ALPHA_LO}`,
      `COLOR_VEL_ALPHA_HI ${COLOR_VEL_ALPHA_HI}`,
    ]) {
      assert.ok(defs.includes(macro), `missing ${macro} in colorMapDefinesGlsl()`);
    }
    assert.match(GLSL_PRESENT_FRAG, /uint covQ = \(L\.a >> 11u\) & 31u;/);
    assert.match(GLSL_PRESENT_FRAG, /COLOR_EDGE_W_LO/);
    assert.match(GLSL_PRESENT_FRAG, /COLOR_VEL_ALPHA_BASE/);

    // Color box extended to full sector edge still tapers smoothly on low-coverage rim pixels
    const m = computeSectorMapping(SPEC, 240, 200, false, 1);
    const lut = buildScanLut(SPEC, m);
    const polar = new Uint8ClampedArray(SPEC.lines * SPEC.samples).fill(20);
    const rgba = new Uint8ClampedArray(m.width * m.height * 4);
    scanConvertLut(polar, lut, rgba);
    const vel = new Float32Array(SPEC.lines * SPEC.samples).fill(0.55);
    const vari = new Float32Array(SPEC.lines * SPEC.samples).fill(0.02);
    overlayColorField(rgba, lut, vel, vari, {
      ...DEFAULT_COLOR,
      boxRMinCm: 0.5,
      boxRMaxCm: 16.0,
      boxThetaMinRad: -SPEC.sectorRad / 2,
      boxThetaMaxRad: SPEC.sectorRad / 2,
    });
    let rimLowSum = 0,
      rimLowN = 0,
      intSum = 0,
      intN = 0;
    for (let p = 0; p < lut.idx.length; p++) {
      if (lut.idx[p]! < 0) continue;
      const rVal = rgba[p * 4]!;
      const c = lut.edgeCov![p]!;
      if (c <= 6) {
        rimLowSum += rVal;
        rimLowN++;
      } else if (c === LUT_EDGE_COV_MAX && lut.rCm[p]! > 4 && lut.rCm[p]! < 12) {
        intSum += rVal;
        intN++;
      }
    }
    assert.ok(rimLowN > 10 && intN > 500);
    assert.ok(
      rimLowSum / rimLowN < (intSum / intN) * 0.35,
      `Color rim brightness (${(rimLowSum / rimLowN).toFixed(1)}) should feather cleanly vs interior (${(intSum / intN).toFixed(1)})`,
    );

    // Bright edge wall (210 > COLOR_TISSUE_PRIO_HI) preserves zero chromatic bleed across all AA rim coverages (covQ=1..30)
    const brightPolar = new Uint8ClampedArray(SPEC.lines * SPEC.samples).fill(210);
    const brightRgba = new Uint8ClampedArray(m.width * m.height * 4);
    scanConvertLut(brightPolar, lut, brightRgba);
    overlayColorField(brightRgba, lut, vel, vari, {
      ...DEFAULT_COLOR,
      boxRMinCm: 0.5,
      boxRMaxCm: 16.0,
      boxThetaMinRad: -SPEC.sectorRad / 2,
      boxThetaMaxRad: SPEC.sectorRad / 2,
    });
    let maxWallRimChroma = 0;
    for (let p = 0; p < lut.idx.length; p++) {
      if (lut.idx[p]! < 0) continue;
      const o = p * 4;
      const ch = Math.max(brightRgba[o]!, brightRgba[o + 1]!, brightRgba[o + 2]!) -
        Math.min(brightRgba[o]!, brightRgba[o + 1]!, brightRgba[o + 2]!);
      if (ch > maxWallRimChroma) maxWallRimChroma = ch;
    }
    assert.equal(maxWallRimChroma, 0, `bright edge wall must keep zero Color halo on AA rim, got chroma=${maxWallRimChroma}`);
  });

  it('keeps applySpectralRejectCurve strictly C1-monotone with quieter low-level snow floor and crisp modal peaks', () => {
    assert.equal(applySpectralRejectCurve(0, 0), 0);
    assert.equal(applySpectralRejectCurve(1, 0), 1);
    assert.equal(applySpectralRejectCurve(0.2, 0.2), 0);
    let prev = -1;
    for (let i = 0; i <= 100; i++) {
      const y = applySpectralRejectCurve(i / 100, 0);
      assert.ok(y >= prev && y >= 0 && y <= 1, `non-monotone at ${i}: ${y} < ${prev}`);
      prev = y;
    }
    // Thermal snow toe (0.10..0.15) stays noticeably compressed while modal peak (0.75) rises gently
    assert.ok(applySpectralRejectCurve(0.1, 0) < 0.072, 'low snow toe should stay below 0.072');
    assert.ok(applySpectralRejectCurve(0.75, 0) > 0.79, 'dense modal ridge should stay crisp > 0.79');
  });
});
