import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Structure } from '@/simulator/anatomy/tissue';
import type { GateInfo } from '@/simulator/core/protocol';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import type { ImagingModality } from '@/simulator/renderer/types';
import {
  computeSectorMapping,
  orientationMarker,
  polarToPixel,
  type SectorMapping,
} from '@/simulator/renderer/scanConvert';
import {
  beamMarks,
  GATE_BAR_HALF_PX,
  gateStructure,
  labelsClearOf,
  nearestSampleLut,
  type BeamAcquisition,
} from './cutMap';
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
      assert.deepEqual(k, { dot: orientationMarker(m), line: null, gate: [], box: null, tag: null });
  });
});

const gateAt = (structure: number, over: Partial<GateInfo> = {}): GateInfo => ({
  thetaRad: THETA,
  depthCm: GATE,
  structure,
  tissue: 0,
  flowPresent: true,
  flowAngleDeg: 10,
  lineStructures: [],
  ...over,
});
/** The skin positions of the apical and parasternal windows (`windowFromSkin`). */
const APICAL = { u: 8, v: -3 };
const PARASTERNAL = { u: 2.5, v: 0.5 };
const measure = (t: string) => ({ w: t.length * 6.2 + 5, h: 17 });

describe('the name of the PW/TDI sample volume beside the gate', () => {
  it('names the LVOT beside the gate, across the beam, inside the map and off the cursor line', () => {
    for (const invertLR of [false, true]) {
      const m = mapOf(invertLR);
      const k = beamMarks(m, acq('pw'), gateAt(Structure.Lvot), measure);
      assert.ok(k.tag, 'a tag');
      assert.equal(k.tag.text, 'TSVI');
      const c = polarToPixel(m, GATE, THETA);
      const d = Math.hypot(k.tag.x - c.x, k.tag.y - c.y);
      assert.ok(d <= 30, `within 30 px of the gate centre (${d.toFixed(1)})`);
      const { w, h } = measure('TSVI');
      assert.ok(k.tag.x - w / 2 >= 0 && k.tag.x + w / 2 <= m.width, 'inside the map horizontally');
      assert.ok(k.tag.y - h / 2 >= 0 && k.tag.y + h / 2 <= m.height, 'inside the map vertically');
      // every corner of the tag's box on the same side of the cursor line, and clear of the bar's end
      const l = k.line!;
      const len = Math.hypot(l.x1 - l.x0, l.y1 - l.y0);
      const side = (x: number, y: number) => ((l.x1 - l.x0) * (y - l.y0) - (l.y1 - l.y0) * (x - l.x0)) / len;
      const corners = [-1, 1].flatMap((sx) => [-1, 1].map((sy) => side(k.tag!.x + (sx * w) / 2, k.tag!.y + (sy * h) / 2)));
      assert.ok(
        corners.every((s) => s > GATE_BAR_HALF_PX) || corners.every((s) => s < -GATE_BAR_HALF_PX),
        `the box clears the line and the bars (${corners.map((s) => s.toFixed(1)).join(', ')})`,
      );
    }
  });

  it('goes to the side of the map with more room', () => {
    const m = mapOf();
    // a beam on the right of the sector: the room is on its left, toward the middle of the map
    const right = beamMarks(m, acq('pw', { cursorThetaRad: lineCentre(28) }), gateAt(Structure.Lvot), measure);
    const c = polarToPixel(m, GATE, lineCentre(28));
    assert.ok(right.tag!.x < c.x, 'left of a gate on the right');
    const left = beamMarks(m, acq('pw', { cursorThetaRad: lineCentre(3) }), gateAt(Structure.Lvot), measure);
    assert.ok(left.tag!.x > polarToPixel(m, GATE, lineCentre(3)).x, 'right of a gate on the left');
  });

  it('reads the structure as the technique check does: the ejection peak in PW, else the peak-flow site', () => {
    // the annulus carries the valve past an LVOT gate at peak flow: the check reads the subannular ejection blood
    const lvot = gateAt(Structure.AorticRoot, {
      peakFlowStructure: Structure.AorticRoot,
      pwEjection: { structure: Structure.Lvot, flowAngleDeg: 12 },
    });
    assert.equal(gateStructure('pw', lvot), Structure.Lvot);
    assert.equal(beamMarks(mapOf(), acq('pw'), lvot, measure).tag?.text, 'TSVI');
    // a gate past the valve reads «Ao», as the verdict «fuera de posición (Ao)»
    const past = gateAt(Structure.AorticRoot, {
      peakFlowStructure: Structure.AorticRoot,
      pwEjection: { structure: Structure.AorticRoot, flowAngleDeg: 12 },
    });
    assert.equal(beamMarks(mapOf(), acq('pw'), past, measure).tag?.text, 'Ao');
    // mitral inflow: no forward systolic flow at the tips; the peak-flow site (leaflet tips in the LV), not the
    // atrium the annulus brings to the displayed frame
    const mitral = gateAt(Structure.LaCavity, {
      peakFlowStructure: Structure.LvCavity,
      pwEjection: { structure: Structure.None, flowAngleDeg: null },
    });
    assert.equal(beamMarks(mapOf(), acq('pw'), mitral, measure).tag?.text, 'VI');
    // TDI has no ejection reading: the wall the gate holds over the cycle
    const rv = gateAt(Structure.RvCavity, { peakFlowStructure: Structure.RvWall });
    assert.equal(beamMarks(mapOf(), acq('tdi', { probe: APICAL }), rv, measure).tag?.text, 'Pared VD');
    // no flow found: the displayed frame's structure
    assert.equal(beamMarks(mapOf(), acq('pw'), gateAt(Structure.Lvot), measure).tag?.text, 'TSVI');
  });

  it('names an LV wall subdivision only from an apical window', () => {
    const lateral = gateAt(Structure.LvWallLateral, { peakFlowStructure: Structure.LvWallLateral });
    assert.equal(beamMarks(mapOf(), acq('tdi', { probe: APICAL }), lateral, measure).tag?.text, 'P. lat');
    assert.equal(beamMarks(mapOf(), acq('tdi', { probe: PARASTERNAL }), lateral, measure).tag, null);
    assert.equal(beamMarks(mapOf(), acq('tdi'), lateral, measure).tag, null, 'no probe: not known to be apical');
    const septum = gateAt(Structure.LvWallSeptal, { peakFlowStructure: Structure.LvWallSeptal });
    assert.equal(beamMarks(mapOf(), acq('tdi', { probe: PARASTERNAL }), septum, measure).tag?.text, 'Septo');
  });

  it('names the inferolateral wall from the frame segment channel, as the image pill does', () => {
    const inferior = gateAt(Structure.LvWallInferior, { peakFlowStructure: Structure.LvWallInferior });
    const tdi = acq('tdi', { probe: APICAL });
    /** A segment channel with `code` on the gate's line around its depth, and `other` elsewhere. */
    const channel = (code: number, other = 0) => {
      const segment = new Uint8Array(polar.lines * polar.samples).fill(other);
      for (let si = 33; si <= 39; si++) segment[20 * polar.samples + si] = code;
      return { segment, polar };
    };
    const tag = (segments?: { segment: Uint8Array; polar: typeof polar }) =>
      beamMarks(mapOf(), tdi, inferior, measure, segments).tag?.text;
    assert.equal(tag(channel(11)), 'P. inferolat', 'A3C basal inferolateral');
    assert.equal(tag(channel(5)), 'P. inferolat', 'A3C mid inferolateral');
    assert.equal(tag(channel(10)), 'P. inf', 'A2C mid inferior');
    assert.equal(tag(channel(0, 11)), 'P. inf', 'segment 11 elsewhere on the frame, not at the gate');
    assert.equal(tag({ segment: new Uint8Array(0), polar }), 'P. inf', 'empty channel (live, no pills)');
    assert.equal(tag(), 'P. inf', 'no channel');
    // the segment channel never renames another structure
    const lateral = gateAt(Structure.LvWallLateral, { peakFlowStructure: Structure.LvWallLateral });
    assert.equal(beamMarks(mapOf(), tdi, lateral, measure, channel(11)).tag?.text, 'P. lat');
    assert.equal(beamMarks(mapOf(), acq('tdi', { probe: PARASTERNAL }), inferior, measure, channel(11)).tag, null);
  });

  it('has no tag in CW, M-mode, colour or 2D, without a gate, or for a structure without a short name', () => {
    const g = gateAt(Structure.Lvot);
    for (const modality of ['cw', 'm-mode', 'cmm', 'color', '2d'] as const)
      assert.equal(beamMarks(mapOf(), acq(modality), g, measure).tag, null, modality);
    assert.equal(beamMarks(mapOf(), acq('pw'), null, measure).tag, null);
    assert.equal(beamMarks(mapOf(), acq('pw'), gateAt(Structure.ChestWall), measure).tag, null);
    assert.equal(beamMarks(mapOf(), acq('pw'), gateAt(Structure.None), measure).tag, null);
  });

  it('drops a structure name the tag would cover, and keeps the others', () => {
    const tag = { text: 'TSVI', x: 100, y: 100 };
    const labels = [
      { id: Structure.LvCavity, text: 'VI', x: 108, y: 104 },
      { id: Structure.RvCavity, text: 'VD', x: 40, y: 40 },
    ];
    assert.deepEqual(labelsClearOf(labels, tag, measure), [labels[1]]);
    assert.deepEqual(labelsClearOf(labels, null, measure), labels);
  });
});
