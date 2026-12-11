import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Structure } from '@/simulator/anatomy/tissue';
import type { Rgb } from '@/simulator/anatomy/structurePalette';
import {
  CUT_AIR_SHADOW,
  CUT_AIR_SHADOW_RGB,
  CUT_MAP_CONTEXT,
  CUT_MAP_RGB,
  CutMapPainter,
  nearestSampleLut,
  relativeLuminance,
  sectionStructureAt,
  sectionStructures,
} from './cutMap';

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
