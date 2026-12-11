import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import type { ImagingModality } from '@/simulator/renderer/types';
import {
  computeSectorMapping,
  orientationMarker,
  polarToPixel,
  type SectorMapping,
} from '@/simulator/renderer/scanConvert';
import { beamMarks, GATE_BAR_HALF_PX, nearestSampleLut, type BeamAcquisition } from './cutMap';
import { colorBoxCornerPixels } from './display/colorBoxHandles';
import { sampleIndexAt } from './segmentMap';

// coarse enough that a pixel never straddles two samples at the points tested
const polar = { lines: 32, samples: 64, sectorRad: Math.PI / 2, depthCm: 16 };
const spec = { ...polar, elevationSamples: 1, focusCm: 9 };
const lineCentre = (li: number) => -polar.sectorRad / 2 + ((li + 0.5) / polar.lines) * polar.sectorRad;
const sampleCentre = (si: number) => ((si + 0.5) / polar.samples) * polar.depthCm;
const THETA = lineCentre(20);
const GATE = sampleCentre(36);

const acq = (modality: ImagingModality, over: Partial<BeamAcquisition> = {}): BeamAcquisition => ({
  modality,
  cursorThetaRad: THETA,
  gateDepthCm: GATE,
  spectral: { ...spectralDefaultsFor('pw'), gateLengthCm: 0.4 },
  color: { ...DEFAULT_COLOR },
  ...over,
});
/** The cut map in the navigator split, and the image beside it. */
const mapOf = (invertLR = false): SectorMapping => computeSectorMapping(spec, 295, 215, invertLR);
const near = (a: { x: number; y: number }, b: { x: number; y: number }, msg?: string) =>
  assert.ok(Math.hypot(a.x - b.x, a.y - b.y) < 1e-9, msg ?? `${JSON.stringify(a)} ≠ ${JSON.stringify(b)}`);
const mid = (s: { x0: number; y0: number; x1: number; y1: number }) => ({ x: (s.x0 + s.x1) / 2, y: (s.y0 + s.y1) / 2 });

describe('beam marks on the cut map', () => {
  it('draws the PW cursor and the two ends of the sample volume where the image draws them', () => {
    const m = mapOf();
    const k = beamMarks(m, acq('pw'));
    assert.ok(k.line);
    assert.equal(k.line.kind, 'spectral');
    near({ x: k.line.x0, y: k.line.y0 }, polarToPixel(m, 0.3, THETA));
    near({ x: k.line.x1, y: k.line.y1 }, polarToPixel(m, polar.depthCm, THETA));
    assert.equal(k.gate.length, 2);
    near(mid(k.gate[0]!), polarToPixel(m, GATE - 0.2, THETA));
    near(mid(k.gate[1]!), polarToPixel(m, GATE + 0.2, THETA));
    const bx = k.line.x1 - k.line.x0,
      by = k.line.y1 - k.line.y0;
    for (const g of k.gate) {
      const gx = g.x1 - g.x0,
        gy = g.y1 - g.y0;
      assert.ok(Math.abs(gx * bx + gy * by) < 1e-6 * Math.hypot(bx, by), 'each bar crosses the beam');
      assert.ok(Math.abs(Math.hypot(gx, gy) - 2 * GATE_BAR_HALF_PX) < 1e-9);
    }
    assert.ok(2 * GATE_BAR_HALF_PX >= 5, 'bars at least 5 px wide');
    assert.ok(2 * GATE_BAR_HALF_PX > 0.4 * m.pxPerCm, 'wider than the 0.4 cm gate is long on the map');
    assert.equal(k.box, null);
    assert.deepEqual(k.dot, orientationMarker(m));
  });

  it('puts the gate on the same polar sample as the gate on the image', () => {
    const image = computeSectorMapping(spec, 791, 600, false);
    const g = polarToPixel(image, GATE, THETA);
    const onImage = sampleIndexAt(polar, image, g.x, g.y);
    assert.equal(onImage, 20 * polar.samples + 36);
    const m = mapOf();
    const k = beamMarks(m, acq('tdi'));
    const a = mid(k.gate[0]!),
      b = mid(k.gate[1]!);
    const x = Math.floor((a.x + b.x) / 2),
      y = Math.floor((a.y + b.y) / 2);
    assert.equal(nearestSampleLut(polar, m)[y * m.width + x], onImage);
  });

  it('mirrors the cursor, the gate and the index dot with «Invertir izq/der»', () => {
    const plain = beamMarks(mapOf(false), acq('pw'));
    const m = mapOf(true);
    const mirrored = beamMarks(m, acq('pw'));
    const flip = (p: { x: number; y: number }) => ({ x: 2 * m.apexX - p.x, y: p.y });
    near({ x: mirrored.line!.x1, y: mirrored.line!.y1 }, flip({ x: plain.line!.x1, y: plain.line!.y1 }));
    near(mid(mirrored.gate[1]!), flip(mid(plain.gate[1]!)));
    near(mirrored.dot, flip(plain.dot));
    assert.ok(Math.sign(mirrored.dot.x - m.apexX) === Math.sign(mirrored.line!.x1 - m.apexX), 'dot on the +θ side');
  });

  it('draws the M-mode cursor without a gate, and CW as a line only', () => {
    for (const modality of ['m-mode', 'cmm'] as const) {
      const k = beamMarks(mapOf(), acq(modality));
      assert.equal(k.line?.kind, 'm-mode', modality);
      assert.deepEqual(k.gate, []);
      assert.equal(k.box, null, 'the image draws no box in colour M-mode either');
    }
    const cw = beamMarks(mapOf(), acq('cw'));
    assert.equal(cw.line?.kind, 'spectral');
    assert.deepEqual(cw.gate, []);
  });

  it('outlines the colour box through its corners, closed, without a cursor', () => {
    const m = mapOf();
    const color = { ...DEFAULT_COLOR, boxThetaMinRad: -0.2, boxThetaMaxRad: 0.3, boxRMinCm: 4, boxRMaxCm: 11 };
    const k = beamMarks(m, acq('color', { color }));
    assert.equal(k.line, null);
    assert.deepEqual(k.gate, []);
    assert.ok(k.box);
    assert.deepEqual(k.box.at(-1), k.box[0], 'closed');
    for (const c of colorBoxCornerPixels(m, { t0: -0.2, t1: 0.3, r0: 4, r1: 11 }))
      assert.ok(k.box.some((p) => Math.hypot(p.x - c.x, p.y - c.y) < 1e-9), `corner ${c.id} on the outline`);
  });

  it('draws nothing but the index dot in 2D or without an acquisition', () => {
    const m = mapOf();
    for (const k of [beamMarks(m, acq('2d')), beamMarks(m, undefined)])
      assert.deepEqual(k, { dot: orientationMarker(m), line: null, gate: [], box: null });
  });
});
