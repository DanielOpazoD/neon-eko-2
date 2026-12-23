import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Structure } from '@/simulator/anatomy/tissue';
import type { Rgb } from '@/simulator/anatomy/structurePalette';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import {
  ACCENT_RGB,
  AIR_SHADOW_LABEL,
  boneShadow,
  boneShadowAt,
  CUT_AIR_SHADOW,
  CUT_AIR_SHADOW_RGB,
  CUT_MAP_CONTEXT,
  CUT_MAP_FILL,
  CUT_MAP_RGB,
  CUT_MAP_SHADOW_FILL,
  CUT_MAP_SILENT_HOVER,
  cutMapHoverText,
  CutMapPainter,
  despeckleCutMapSection,
  imageHoverAt,
  isCutMapHoverable,
  nearestSampleLut,
  paintStructureOutline,
  relativeLuminance,
  sectionStructureAt,
  sectionStructures,
} from './cutMap';
import { paintSegmentMap, SEGMENT_RGB } from './segmentMap';

const polar = { lines: 8, samples: 4, sectorRad: Math.PI / 2, depthCm: 4 };
const mapping = { ...polar, width: 3, height: 4, apexX: 1.5, apexY: 0, pxPerCm: 1, invertLR: false };

test('a subpixel leaflet adds colour to the section even when the central sample is blood', () => {
  const labels = new Uint8Array(polar.lines * polar.samples).fill(Structure.RvCavity);
  const painter = new CutMapPainter(polar, mapping);
  const pixels = new Uint8ClampedArray(mapping.width * mapping.height * 4);
  const i = 1 * mapping.width + 1;
  painter.paint(pixels, labels, null);
  const bloodGreen = pixels[i * 4 + 1]!;
  // The central sample is on the next beam; one corner of the pixel intersects this one.
  labels[3 * polar.samples + 1] = Structure.TricuspidValve;
  assert.equal(labels[nearestSampleLut(polar, mapping)[i]!], Structure.RvCavity);
  painter.paint(pixels, labels, null);
  assert.ok(pixels[i * 4 + 1]! > bloodGreen + 20);
  assert.equal(pixels[i * 4 + 3], 255);
});

test('a change of named LV wall remains a continuous myocardial fill', () => {
  const labels = new Uint8Array(polar.lines * polar.samples).fill(Structure.LvWallSeptal);
  const painter = new CutMapPainter(polar, mapping);
  const pixels = new Uint8ClampedArray(mapping.width * mapping.height * 4);
  painter.paint(pixels, labels, null);
  const intact = pixels.slice();
  labels.fill(Structure.LvWallLateral, 4 * polar.samples);
  painter.paint(pixels, labels, null);
  assert.deepEqual(pixels, intact);
  painter.paint(pixels, labels, Structure.LvWallLateral);
  assert.notDeepEqual(pixels, intact, 'the separate structure remains inspectable');
});

test('the cut drawing keeps the air interface and marks only the samples blocked behind it', () => {
  const LaCavity = Structure.LaCavity;
  const Lung = Structure.Lung;
  const Stomach = Structure.Stomach;
  const Spine = Structure.Spine;
  const ChestWall = Structure.ChestWall;
  const acquired = Uint8Array.of(
    ChestWall, Lung, Lung, Lung,
    ChestWall, Stomach, Lung, Lung,
    ChestWall, LaCavity, Spine, Spine,
    ChestWall, ChestWall, Spine, Lung,
  );
  const copy = acquired.slice();
  const shadow = CUT_AIR_SHADOW;
  const drawing = sectionStructures(acquired, 4);
  assert.deepEqual(drawing, Uint8Array.of(
    ChestWall, Lung, shadow, shadow,
    ChestWall, Stomach, shadow, shadow,
    ChestWall, LaCavity, Spine, Spine,
    ChestWall, ChestWall, Spine, Lung,
  ));
  assert.deepEqual(acquired, copy);
  // the image's pointer reads the same drawing one sample at a time
  for (let k = 0; k < acquired.length; k++)
    assert.equal(sectionStructureAt(acquired, 4, k), drawing[k], `sample ${k}`);
});

const rgbDistance = (a: Rgb, b: Rgb) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const colour = (id: Structure) => CUT_MAP_RGB[id]!;

test('the heart reads first: the context is dimmed below every heart wall, the pericardium stays bright', () => {
  const ids = new Set<number>(CUT_MAP_CONTEXT);
  for (const id of [
    Structure.ChestWall, Structure.Rib, Structure.Sternum, Structure.Spine, Structure.Lung, Structure.Liver,
    Structure.Stomach, Structure.Diaphragm, Structure.PericardialFat, Structure.EpicardialFat,
    Structure.PosteriorMediastinum, Structure.SuperiorMediastinum, Structure.Esophagus,
  ])
    assert.ok(ids.has(id), `context includes ${id}`);
  const context = CUT_MAP_CONTEXT.map((id) => relativeLuminance(colour(id)));
  for (const y of context) assert.ok(y <= 0.1, `context luminance ${y.toFixed(3)}`);
  // the map fills every LV wall with the septal colour
  const walls = [Structure.LvWallSeptal, Structure.RvWall, Structure.LaWall, Structure.RaWall].map((id) =>
    relativeLuminance(colour(id)),
  );
  assert.ok(Math.min(...walls) > Math.max(...context), 'every heart wall is brighter than all the context');
  assert.ok(relativeLuminance(colour(Structure.Pericardium)) > Math.min(...walls), 'the pericardium keeps its bright line');
  // the fat pad still reads apart from an effusion
  assert.ok(rgbDistance(colour(Structure.PericardialFat), colour(Structure.PericardialEffusion)) > 40);
});

test('air shadow is a neutral grey apart from blood and from unnamed tissue', () => {
  const air = CUT_AIR_SHADOW_RGB;
  assert.ok(Math.max(...air) - Math.min(...air) <= 2, 'no colour cast');
  // metric: Euclidean RGB distance ≥ 25 from every blood pool (the old blue-slate was 13 from the RV cavity)
  for (const id of [
    Structure.LvCavity, Structure.LaCavity, Structure.Lvot, Structure.PulmonaryVein, Structure.RvCavity,
    Structure.RaCavity, Structure.Rvot, Structure.LaAppendage, Structure.RaAppendage, Structure.CoronarySinus,
    Structure.PulmonaryArtery, Structure.Svc, Structure.Ivc, Structure.PericardialEffusion,
  ])
    assert.ok(rgbDistance(air, colour(id)) >= 25, `air vs ${id}: ${rgbDistance(air, colour(id)).toFixed(0)}`);
  for (const id of [Structure.RvCavity, Structure.RaCavity])
    assert.ok(rgbDistance(air, colour(id)) >= 40, `air vs right-heart blood ${id}`);
  // painted: the blocked tail in the air colour, unnamed tissue in its own, lighter one
  const painter = new CutMapPainter(polar, mapping);
  const pixels = new Uint8ClampedArray(mapping.width * mapping.height * 4);
  const i = (1 * mapping.width + 1) * 4;
  painter.paint(pixels, new Uint8Array(polar.lines * polar.samples).fill(CUT_AIR_SHADOW), null);
  assert.deepEqual([...pixels.slice(i, i + 3)], [...air]);
  painter.paint(pixels, new Uint8Array(polar.lines * polar.samples), null);
  const none: Rgb = [pixels[i]!, pixels[i + 1]!, pixels[i + 2]!];
  assert.ok(rgbDistance(air, none) >= 25);
  assert.ok(relativeLuminance(air) < relativeLuminance(none));
});

test('the samples behind two or more bone samples of their ray are marked with the first bone crossed', () => {
  const ChestWall = Structure.ChestWall,
    Rib = Structure.Rib,
    Sternum = Structure.Sternum,
    Spine = Structure.Spine,
    LvCavity = Structure.LvCavity,
    RvCavity = Structure.RvCavity,
    Lung = Structure.Lung;
  const A = CUT_AIR_SHADOW;
  const samples = 6;
  const section = Uint8Array.of(
    ChestWall, Rib, Rib, LvCavity, LvCavity, 0, // behind a rib
    ChestWall, Rib, LvCavity, LvCavity, LvCavity, LvCavity, // a graze: one bone sample
    ChestWall, ChestWall, RvCavity, LvCavity, LvCavity, LvCavity, // no bone
    ChestWall, Sternum, Sternum, Sternum, RvCavity, RvCavity, // behind the sternum
    ChestWall, Rib, Rib, Lung, A, A, // into air: the blocked tail stays air
    ChestWall, Rib, Sternum, Spine, RvCavity, Rib, // the first bone names the shadow; bone itself is not marked
  );
  assert.deepEqual(
    boneShadow(section, samples),
    Uint8Array.of(
      0, 0, 0, Rib, Rib, Rib,
      0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, Sternum, Sternum,
      0, 0, 0, Rib, 0, 0,
      0, 0, 0, 0, Rib, 0,
    ),
  );
  // the image's pointer reads the same marks one sample at a time
  const mask = boneShadow(section, samples);
  for (let k = 0; k < section.length; k++) assert.equal(boneShadowAt(section, samples, k), mask[k], `sample ${k}`);
  // reused output is cleared
  const out = new Uint8Array(section.length).fill(7);
  assert.deepEqual(boneShadow(section, samples, out), mask);
});

test('the hover line says which bone shadows the structure', () => {
  assert.equal(cutMapHoverText('cavidad del VD', Structure.Rib), 'cavidad del VD · sombra costal');
  assert.equal(cutMapHoverText('cavidad del VD', Structure.Sternum), 'cavidad del VD · sombra esternal');
  assert.equal(cutMapHoverText('cavidad del VD', 0), 'cavidad del VD');
  assert.equal(cutMapHoverText('', Structure.Rib), '');
  // the grey behind air on the image is named as an artifact: a rib crossed before the lung is not said to shadow it
  const ray = Uint8Array.of(Structure.ChestWall, Structure.Rib, Structure.Rib, Structure.LvCavity, Structure.Lung, Structure.Lung);
  assert.deepEqual(imageHoverAt(ray, 6, 3), { id: Structure.LvCavity, bone: Structure.Rib });
  const air = imageHoverAt(ray, 6, 5);
  assert.deepEqual(air, { id: CUT_AIR_SHADOW, bone: 0 });
  assert.equal(cutMapHoverText(air.id === CUT_AIR_SHADOW ? AIR_SHADOW_LABEL : '', air.bone), 'Aire · reverberación');
  // chest wall, pericardial/epicardial fat, and mediastinum fat fillers stay silent on hover (never named or outlined)
  const silentRay = Uint8Array.of(
    Structure.ChestWall,
    Structure.PericardialFat,
    Structure.EpicardialFat,
    Structure.SuperiorMediastinum,
    Structure.PosteriorMediastinum,
    Structure.Rib,
    Structure.Rib,
    Structure.PericardialFat,
  );
  for (const id of [
    Structure.ChestWall,
    Structure.PericardialFat,
    Structure.EpicardialFat,
    Structure.SuperiorMediastinum,
    Structure.PosteriorMediastinum,
  ]) {
    assert.ok(CUT_MAP_SILENT_HOVER.has(id));
    assert.equal(isCutMapHoverable(id), false);
  }
  for (const id of [
    Structure.LaWall,
    Structure.RaWall,
    Structure.InteratrialSeptum,
    Structure.Lung,
    Structure.Rib,
    Structure.Sternum,
    Structure.Liver,
    Structure.Diaphragm,
    CUT_AIR_SHADOW,
  ]) {
    assert.equal(isCutMapHoverable(id), true, `structure ${id} must remain hoverable`);
  }
  assert.deepEqual(imageHoverAt(silentRay, 8, 0), { id: 0, bone: 0 });
  assert.deepEqual(imageHoverAt(silentRay, 8, 1), { id: 0, bone: 0 });
  assert.deepEqual(imageHoverAt(silentRay, 8, 2), { id: 0, bone: 0 });
  assert.deepEqual(imageHoverAt(silentRay, 8, 3), { id: 0, bone: 0 });
  assert.deepEqual(imageHoverAt(silentRay, 8, 4), { id: 0, bone: 0 });
  assert.deepEqual(imageHoverAt(silentRay, 8, 7), { id: 0, bone: 0 });
});

test('despeckleCutMapSection absorbs 1-3 sample wall specks while keeping >=4-sample regions and valves intact', () => {
  const L = 8,
    S = 8;
  const grid = new Uint8Array(L * S).fill(Structure.RvCavity);
  // 2-sample isolated RvWall trabecular dot -> absorbed into RvCavity
  grid[2 * S + 2] = Structure.RvWall;
  grid[2 * S + 3] = Structure.RvWall;
  // 4-sample real RvWall block -> preserved
  grid[5 * S + 1] = Structure.RvWall;
  grid[5 * S + 2] = Structure.RvWall;
  grid[6 * S + 1] = Structure.RvWall;
  grid[6 * S + 2] = Structure.RvWall;
  // 2-sample protected valve leaflet -> preserved
  grid[1 * S + 6] = Structure.MitralAnterior;
  grid[2 * S + 6] = Structure.MitralAnterior;
  // 1-sample protected rib -> preserved
  grid[0 * S + 0] = Structure.Rib;

  const clean = despeckleCutMapSection(grid, L, S);
  assert.equal(clean[2 * S + 2], Structure.RvCavity);
  assert.equal(clean[2 * S + 3], Structure.RvCavity);
  assert.equal(clean[5 * S + 1], Structure.RvWall);
  assert.equal(clean[6 * S + 2], Structure.RvWall);
  assert.equal(clean[1 * S + 6], Structure.MitralAnterior);
  assert.equal(clean[0 * S + 0], Structure.Rib);
  // Single-sample image hover with `lines` resolves identically to despeckleCutMapSection
  assert.deepEqual(imageHoverAt(grid, S, 2 * S + 2, L), { id: Structure.RvCavity, bone: 0 });
  assert.deepEqual(imageHoverAt(grid, S, 5 * S + 1, L), { id: Structure.RvWall, bone: 0 });
  assert.deepEqual(imageHoverAt(grid, S, 1 * S + 6, L), { id: Structure.MitralAnterior, bone: 0 });

  // Exact neighbor-count tie on a 2-sample speck must assign BOTH cells identically (deterministic smallest id)
  const tie = new Uint8Array(L * S);
  for (let li = 0; li < L; li++) {
    for (let si = 0; si < S; si++) tie[li * S + si] = si < 4 ? Structure.RaCavity : Structure.EpicardialFat;
  }
  // Place a 2-sample horizontal RaWall speck spanning si=3 and si=4 -> 3 RaCavity + 3 EpicardialFat 4-neighbors
  tie[3 * S + 3] = Structure.RaWall;
  tie[3 * S + 4] = Structure.RaWall;
  const tieClean = despeckleCutMapSection(tie, L, S);
  const expectedTie = Math.min(Structure.RaCavity, Structure.EpicardialFat);
  assert.equal(tieClean[3 * S + 3], expectedTie);
  assert.equal(tieClean[3 * S + 4], expectedTie);
  assert.equal(imageHoverAt(tie, S, 3 * S + 3, L).id, expectedTie);
  assert.equal(imageHoverAt(tie, S, 3 * S + 4, L).id, expectedTie);
});

test('paintStructureOutline renders smooth anti-aliased contours on large regions, preserves thin necks, and keeps thin ribbons visible', () => {
  const w = 64,
    h = 64;
  const lut = Int32Array.from({ length: w * h }, (_, i) => i);
  const structure = new Uint8Array(w * h);
  // Diagonal circle/ellipse (staircased in binary) -> smooth AA contour with intermediate alpha
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if ((x - 32) ** 2 / 225 + (y - 32) ** 2 / 144 <= 1) structure[y * w + x] = Structure.LaWall;
    }
  }
  const rgba = new Uint8ClampedArray(w * h * 4);
  const drawn = paintStructureOutline(rgba, lut, structure, w, Structure.LaWall);
  assert.ok(drawn > 60, `expected smooth contour pixels, got ${drawn}`);
  let aaPixels = 0;
  let corePixels = 0;
  for (let i = 0; i < w * h; i++) {
    const a = rgba[i * 4 + 3]!;
    if (a > 0 && a < 235) aaPixels++;
    if (a >= 200) corePixels++;
  }
  assert.ok(aaPixels > 20, `expected anti-aliased edge pixels, got ${aaPixels}`);
  assert.ok(corePixels > 40, `expected crisp contour core pixels, got ${corePixels}`);

  // Thick barbell (interior/count >= 0.45 -> radius-2 thick path) joined by a 1-px bridge:
  // thin-neck fallback must outline every pixel of the 1-px neck without breaking open.
  const barbell = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if ((x - 14) ** 2 + (y - 32) ** 2 <= 81 || (x - 50) ** 2 + (y - 32) ** 2 <= 81)
        barbell[y * w + x] = Structure.RaWall;
    }
  }
  for (let x = 22; x <= 42; x++) barbell[32 * w + x] = Structure.RaWall;
  const bbRgba = new Uint8ClampedArray(w * h * 4);
  paintStructureOutline(bbRgba, lut, barbell, w, Structure.RaWall);
  for (let x = 24; x <= 40; x++) {
    const a = bbRgba[(32 * w + x) * 4 + 3]!;
    assert.ok(a >= 200, `1-px neck at x=${x} dropped out (alpha=${a})`);
  }

  // Thin 1-px diagonal ribbon (like a valve leaflet) must never drop out
  const thin = new Uint8Array(w * h);
  for (let i = 12; i < 40; i++) thin[i * w + i] = Structure.MitralAnterior;
  const thinRgba = new Uint8ClampedArray(w * h * 4);
  const thinDrawn = paintStructureOutline(thinRgba, lut, thin, w, Structure.MitralAnterior);
  assert.ok(thinDrawn >= 28, `thin leaflet outline must remain intact, got ${thinDrawn}`);
});

const luminanceAt = (px: Uint8ClampedArray, o: number) => relativeLuminance([px[o]!, px[o + 1]!, px[o + 2]!]);
const dominant = (px: Uint8ClampedArray, o: number) => [0, 1, 2].reduce((a, c) => (px[o + c]! > px[o + a]! ? c : a), 0);

test('the painter dims the samples behind bone, keeps their hue, and leaves the air shadow alone', () => {
  const painter = new CutMapPainter(polar, mapping);
  const plain = new Uint8ClampedArray(mapping.width * mapping.height * 4);
  const dim = new Uint8ClampedArray(plain.length);
  const all = new Uint8Array(polar.lines * polar.samples).fill(1);
  const o = (1 * mapping.width + 1) * 4;
  // the LV and RV cavities are already close to the shadow grey: they darken less, the walls across them carry the band
  const darkPools = new Set<number>([Structure.LvCavity, Structure.RvCavity]);
  for (const id of [
    Structure.LvWallSeptal, Structure.RvWall, Structure.LaWall, Structure.RaWall, Structure.MitralAnterior,
    Structure.LaCavity, Structure.AorticRoot, Structure.Lvot, Structure.Pericardium, Structure.PericardialEffusion,
    Structure.Liver, Structure.ChestWall, Structure.None, Structure.LvCavity, Structure.RvCavity,
  ]) {
    const labels = new Uint8Array(polar.lines * polar.samples).fill(id);
    painter.paint(plain, labels, null);
    painter.paint(dim, labels, null, all);
    const bound = darkPools.has(id) ? 0.75 : 0.65;
    assert.ok(
      luminanceAt(dim, o) <= bound * luminanceAt(plain, o),
      `structure ${id}: ${luminanceAt(dim, o).toFixed(4)} vs ${luminanceAt(plain, o).toFixed(4)}`,
    );
    // hue kept: the same dominant channel (near-neutral greys such as the pericardium have none to keep)
    const spread = Math.max(...plain.slice(o, o + 3)) - Math.min(...plain.slice(o, o + 3));
    if (spread >= 10) assert.equal(dominant(dim, o), dominant(plain, o), `structure ${id} keeps its dominant channel`);
    assert.equal(dim[o + 3], plain[o + 3]);
    // without a mark, the same as without a mask
    painter.paint(dim, labels, null, new Uint8Array(labels.length));
    assert.deepEqual(dim, plain);
  }
  const air = new Uint8Array(polar.lines * polar.samples).fill(CUT_AIR_SHADOW);
  painter.paint(plain, air, null);
  painter.paint(dim, air, null, all);
  assert.deepEqual(dim, plain, 'air shadow pixels identical');
  // pointed at on the image, the haze behind air lights up on the map like any structure
  painter.paint(dim, air, CUT_AIR_SHADOW);
  assert.ok(luminanceAt(dim, o) > 2 * luminanceAt(plain, o), 'the hovered air shadow is lit');
});

test('the segment map dims the samples behind bone the same way', () => {
  const n = 4;
  const lut = Int32Array.from({ length: n }, (_, i) => i);
  const structure = Uint8Array.of(Structure.LvWallSeptal, Structure.LvWallSeptal, Structure.RvCavity, CUT_AIR_SHADOW);
  const ids = Uint8Array.of(7, 7, 0, 0);
  const plain = new Uint8ClampedArray(n * 4);
  const dim = new Uint8ClampedArray(n * 4);
  paintSegmentMap(plain, lut, structure, ids, n, null);
  paintSegmentMap(dim, lut, structure, ids, n, null, null, Uint8Array.of(0, Structure.Rib, Structure.Rib, Structure.Rib));
  assert.deepEqual([...dim.slice(0, 4)], [...plain.slice(0, 4)], 'unmarked segment unchanged');
  for (const i of [1, 2]) assert.ok(luminanceAt(dim, i * 4) <= 0.65 * luminanceAt(plain, i * 4), `pixel ${i} dimmed`);
  assert.deepEqual([...dim.slice(12, 16)], [...plain.slice(12, 16)], 'air shadow unchanged');
});

/** CIE L*a*b* (D65) of an sRGB colour seen with a dichromacy (Machado, Oliveira & Fernandes 2009, severity 1). */
const MACHADO: Record<'normal' | 'protan' | 'deutan', number[][]> = {
  normal: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  protan: [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
  deutan: [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.01182, 0.04294, 0.968881]],
};
function labSeen(c: Rgb, vision: keyof typeof MACHADO): [number, number, number] {
  const lin = c.map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
  const [r, g, b] = MACHADO[vision].map((m) => Math.min(1, Math.max(0, m[0]! * lin[0]! + m[1]! * lin[1]! + m[2]! * lin[2]!)));
  const f = (t: number) => (t > 216 / 24389 ? Math.cbrt(t) : ((24389 / 27) * t + 16) / 116);
  const X = f((0.4124 * r! + 0.3576 * g! + 0.1805 * b!) / 0.95047);
  const Y = f(0.2126 * r! + 0.7152 * g! + 0.0722 * b!);
  const Z = f((0.0193 * r! + 0.1192 * g! + 0.9505 * b!) / 1.08883);
  return [116 * Y - 16, 500 * (X - Y), 200 * (Y - Z)];
}
/** CIEDE2000 colour difference (Sharma, Wu & Dalal 2005). */
function deltaE00([L1, a1, b1]: number[], [L2, a2, b2]: number[]): number {
  const rad = Math.PI / 180;
  const Cb = (Math.hypot(a1!, b1!) + Math.hypot(a2!, b2!)) / 2;
  const G = 0.5 * (1 - Math.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)));
  const C1 = Math.hypot((1 + G) * a1!, b1!), C2 = Math.hypot((1 + G) * a2!, b2!);
  const hue = (a: number, b: number) => ((Math.atan2(b, (1 + G) * a) / rad) + 360) % 360;
  const h1 = hue(a1!, b1!), h2 = hue(a2!, b2!);
  let dh = C1 * C2 === 0 ? 0 : h2 - h1;
  if (dh > 180) dh -= 360;
  else if (dh < -180) dh += 360;
  const dH = 2 * Math.sqrt(C1 * C2) * Math.sin((dh / 2) * rad);
  const Lb = (L1! + L2!) / 2, Cpb = (C1 + C2) / 2;
  let hb = h1 + h2;
  if (C1 * C2 !== 0) hb = (Math.abs(h1 - h2) > 180 ? hb + (hb < 360 ? 360 : -360) : hb) / 2;
  const T = 1 - 0.17 * Math.cos((hb - 30) * rad) + 0.24 * Math.cos(2 * hb * rad) + 0.32 * Math.cos((3 * hb + 6) * rad) - 0.2 * Math.cos((4 * hb - 63) * rad);
  const RT = -Math.sin(60 * Math.exp(-(((hb - 275) / 25) ** 2)) * rad) * 2 * Math.sqrt(Cpb ** 7 / (Cpb ** 7 + 25 ** 7));
  const SL = 1 + (0.015 * (Lb - 50) ** 2) / Math.sqrt(20 + (Lb - 50) ** 2), SC = 1 + 0.045 * Cpb, SH = 1 + 0.015 * Cpb * T;
  const l = (L2! - L1!) / SL, c = (C2 - C1) / SC, h = dH / SH;
  return Math.sqrt(l * l + c * c + h * h + RT * c * h);
}

test('neighbouring segments stay apart for red-green deficient viewers, and the levels apart for everyone', () => {
  const de = (a: number, b: number, v: keyof typeof MACHADO) => deltaE00(labSeen(SEGMENT_RGB[a]!, v), labSeen(SEGMENT_RGB[b]!, v));
  // neighbours around the basal, mid and apical rings: 3|4 and 9|10 are the inferior RV insertion (ΔE00 3.3 deutan before)
  const ring = [[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 1], [7, 8], [8, 9], [9, 10], [10, 11], [11, 12], [12, 7], [13, 14], [14, 15], [15, 16], [16, 13]];
  for (const [a, b] of ring) {
    assert.ok(de(a!, b!, 'normal') >= 15, `${a}|${b} normal ${de(a!, b!, 'normal').toFixed(1)}`);
    for (const v of ['protan', 'deutan'] as const) assert.ok(de(a!, b!, v) >= 8, `${a}|${b} ${v} ${de(a!, b!, v).toFixed(1)}`);
  }
  // one wall, consecutive levels (lightness carries it)
  for (const [a, b] of [[1, 7], [2, 8], [3, 9], [4, 10], [5, 11], [6, 12], [7, 13], [10, 15]])
    for (const v of ['normal', 'protan', 'deutan'] as const) assert.ok(de(a!, b!, v) >= 10, `${a}|${b} ${v} ${de(a!, b!, v).toFixed(1)}`);
});

test('in segment mode the context paints below every segment and the rest of the heart keeps its brightness', () => {
  const painted = (id: number): Rgb => {
    const px = new Uint8ClampedArray(4);
    paintSegmentMap(px, Int32Array.of(0), Uint8Array.of(id), Uint8Array.of(0), 1, null);
    return [px[0]!, px[1]!, px[2]!];
  };
  const dimmestSegment = Math.min(...SEGMENT_RGB.slice(1, 17).map((c) => relativeLuminance(c)));
  for (const id of CUT_MAP_CONTEXT)
    assert.ok(relativeLuminance(painted(id)) < dimmestSegment, `context ${id} ${relativeLuminance(painted(id)).toFixed(3)}`);
  // the other heart structures (not context, not LV wall): mean Y 0.095 with the full colours faded 0.6
  const lvWall = [Structure.LvWallSeptal, Structure.LvWallLateral, Structure.LvWallAnterior, Structure.LvWallInferior, Structure.LvApex];
  const heart = Object.keys(CUT_MAP_RGB)
    .map(Number)
    .filter((id) => !(CUT_MAP_CONTEXT as number[]).includes(id) && !(lvWall as number[]).includes(id))
    .map((id) => relativeLuminance(painted(id)));
  const mean = heart.reduce((a, b) => a + b, 0) / heart.length;
  assert.ok(mean > 0.085 && mean < 0.105, `heart mean Y ${mean.toFixed(3)}`);
});

/** The painter's loop before its flat colour tables (round 11): a reference for byte equality. */
function paintReference(
  lut: Int32Array,
  width: number,
  height: number,
  rgba: Uint8ClampedArray,
  structure: Uint8Array,
  hovered: number | null,
  shadow: Uint8Array | null,
) {
  const stride = width * 2;
  const fill = (k: number) => (shadow && k >= 0 && shadow[k] ? CUT_MAP_SHADOW_FILL : CUT_MAP_FILL);
  for (let y = 0; y < height; y++) {
    let top = y * stride * 2;
    let o = y * width * 4;
    for (let x = 0; x < width; x++, top += 2, o += 4) {
      const a = lut[top]!,
        b = lut[top + 1]!,
        c = lut[top + stride]!,
        d = lut[top + stride + 1]!;
      const alpha = Number(a >= 0) + Number(b >= 0) + Number(c >= 0) + Number(d >= 0);
      rgba[o + 3] = alpha * 63.75;
      if (!alpha) continue;
      const ia = a < 0 ? -1 : structure[a] ?? 0,
        ib = b < 0 ? -1 : structure[b] ?? 0,
        ic = c < 0 ? -1 : structure[c] ?? 0,
        id = d < 0 ? -1 : structure[d] ?? 0;
      const mixed = ia !== ib || ia !== ic || ia !== id;
      if (hovered !== null && mixed && (ia === hovered || ib === hovered || ic === hovered || id === hovered)) {
        rgba.set(ACCENT_RGB, o);
        continue;
      }
      const fa = fill(a),
        fb = fill(b),
        fc = fill(c),
        fd = fill(d);
      const ca = fa[ia],
        cb = fb[ib],
        cc = fc[ic],
        cd = fd[id];
      const blend = mixed || fa !== fb || fa !== fc || fa !== fd;
      const lit = hovered !== null && ia === hovered;
      for (let channel = 0; channel < 3; channel++) {
        const v = blend
          ? ((ca?.[channel] ?? 0) + (cb?.[channel] ?? 0) + (cc?.[channel] ?? 0) + (cd?.[channel] ?? 0)) / alpha
          : ca![channel]!;
        rgba[o + channel] = lit ? v + (255 - v) * 0.28 : v;
      }
    }
  }
}

test('the painter draws byte for byte what its per-corner loop drew, over random sections, bone, hover and sizes', () => {
  let seed = 7;
  const rnd = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32;
  let paints = 0;
  for (const [lines, samples, deg, depthCm] of [
    [64, 128, 90, 16],
    [161, 320, 75, 18],
    [33, 57, 100, 24],
  ] as const) {
    const geometry = { lines, samples, sectorRad: (deg * Math.PI) / 180, depthCm };
    for (const [w, h] of [
      [17, 13],
      [245, 176],
      [301, 233],
    ] as const)
      for (const invertLR of [false, true]) {
        const m = computeSectorMapping({ ...geometry, elevationSamples: 1, focusCm: 0 }, w, h, invertLR);
        const painter = new CutMapPainter(geometry, m);
        const lut = nearestSampleLut(geometry, { ...m, width: w * 2, height: h * 2, apexX: m.apexX * 2, apexY: m.apexY * 2, pxPerCm: m.pxPerCm * 2 });
        for (let trial = 0; trial < 4; trial++) {
          // trial 3: section and bone arrays shorter than the polar frame (missing samples read as id 0, unshadowed)
          const n = trial === 3 ? Math.floor((lines * samples) / 2) : lines * samples;
          const section = new Uint8Array(n),
            bone = new Uint8Array(n);
          const palette = trial === 0 ? [0, CUT_AIR_SHADOW] : Array.from({ length: 6 }, () => Math.floor(rnd() * 256));
          let id = palette[0]!;
          for (let i = 0; i < n; i++) {
            if (rnd() < 0.05) id = palette[Math.floor(rnd() * palette.length)]!;
            section[i] = id;
            bone[i] = rnd() < (trial % 2 ? 0.5 : 0.02) ? 1 : 0;
          }
          for (const hovered of [null, ...palette, 999])
            for (const shadow of [bone, null]) {
              const want = new Uint8ClampedArray(w * h * 4).fill(3),
                got = new Uint8ClampedArray(w * h * 4).fill(3);
              paintReference(lut, w, h, want, section, hovered, shadow);
              painter.paint(got, section, hovered, shadow);
              assert.deepEqual(got, want, `${lines}x${samples} ${w}x${h} invertLR ${invertLR} trial ${trial} hovered ${hovered}`);
              paints++;
            }
        }
      }
  }
  assert.ok(paints > 700);
});
