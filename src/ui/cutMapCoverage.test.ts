import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Structure } from '@/simulator/anatomy/tissue';
import type { Rgb } from '@/simulator/anatomy/structurePalette';
import {
  boneShadow,
  boneShadowAt,
  CUT_AIR_SHADOW,
  CUT_AIR_SHADOW_RGB,
  CUT_MAP_CONTEXT,
  CUT_MAP_RGB,
  cutMapHoverText,
  CutMapPainter,
  nearestSampleLut,
  relativeLuminance,
  sectionStructureAt,
  sectionStructures,
} from './cutMap';
import { paintSegmentMap } from './segmentMap';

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
