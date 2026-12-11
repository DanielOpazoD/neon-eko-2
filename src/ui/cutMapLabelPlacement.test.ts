import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { IMAGE_ANATOMY_LABELS } from '@/simulator/anatomy/structurePalette';
import { Structure } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import {
  computeStructureStats,
  cutMapLabel,
  labelsOnCurrentSection,
  nearestSampleLut,
  placeLabels,
  sectionStructures,
} from './cutMap';

test('stabilized labels stay on the actual structure in each frame', () => {
  const width = 41;
  const height = 40;
  const lut = Int32Array.from({ length: width * height }, (_, i) => i);
  const ids = new Uint8Array(lut.length).fill(Structure.LaCavity);
  const fixed = { id: Structure.MitralAnterior, text: 'VM ant', x: 20, y: 19 };
  const measure = () => ({ w: 12, h: 10 });
  const place = () => labelsOnCurrentSection([fixed], lut, ids, width, 9, measure);
  assert.deepEqual(place(), [], 'a leaflet outside the plane should not be named in the atrium');

  ids[fixed.y * width + fixed.x + 4] = fixed.id;
  assert.deepEqual(place(), [{ ...fixed, x: fixed.x + 4 }]);

  ids[fixed.y * width + fixed.x] = fixed.id;
  assert.deepEqual(place(), [fixed], 'a valid stable location remains fixed');

  ids.fill(Structure.LaCavity);
  ids[3 * width + fixed.x] = fixed.id;
  assert.deepEqual(place(), [], 'the label cannot be displaced outside its own structure');
});

/** Context around the heart the map draws but never names: fat, mediastinum, bone, air, wall and branch vessels. */
const CONTEXT = [
  Structure.PericardialFat,
  Structure.EpicardialFat,
  Structure.PosteriorMediastinum,
  Structure.SuperiorMediastinum,
  Structure.Esophagus,
  Structure.Rib,
  Structure.Sternum,
  Structure.Spine,
  Structure.Lung,
  Structure.Stomach,
  Structure.ChestWall,
  Structure.RaAppendage,
  Structure.BrachiocephalicArtery,
  Structure.LeftCommonCarotid,
  Structure.LeftSubclavian,
];
/** Named on the image pills but not on the map, which fills the LV walls as one myocardium. */
const UNNAMED_ON_MAP = [
  Structure.LvWallLateral,
  Structure.LvWallAnterior,
  Structure.LvWallInferior,
  Structure.Diaphragm,
  Structure.LaAppendage,
];

test('the cut map writes the image pills\' short names and leaves the wall subdivisions and context unnamed', () => {
  for (const id of [...CONTEXT, ...UNNAMED_ON_MAP])
    assert.equal(cutMapLabel(id), undefined, `structure ${id} is not named on the map`);
  for (let id = 1; id < 256; id++) {
    const text = cutMapLabel(id as Structure);
    if (text === undefined) continue;
    assert.equal(text, IMAGE_ANATOMY_LABELS[id as Structure], 'one name per structure, as on the image');
    assert.ok(text.length <= 10, `«${text}» is a console abbreviation`);
  }
  assert.equal(cutMapLabel(Structure.DescendingAorta), 'Ao desc');
  assert.equal(cutMapLabel(Structure.MitralAnterior), 'VM ant');
  assert.equal(cutMapLabel(Structure.MitralPosterior), 'VM post');
  assert.equal(cutMapLabel(Structure.PapillaryMuscle), 'MP');
  assert.equal(cutMapLabel(Structure.InteratrialSeptum), 'TIA');
});

test('no canonical view names a wall subdivision or the context around the heart on the cut map', () => {
  const views = [
    'plax', 'psax-av', 'psax-mv', 'psax-pm', 'a4c', 'a5c', 'a2c', 'a3c',
    'subcostal-4c', 'subcostal-ivc', 'suprasternal-arch', 'rv-focused',
  ];
  // the map's size in the navigator split, and 11 px labels measured at ~6.2 px a character
  const W = 295;
  const H = 215;
  const measure = (t: string) => ({ w: t.length * 6.2 + 5, h: 17 });
  const noise = new Set<number>([...CONTEXT, ...UNNAMED_ON_MAP]);
  const live = baseInput();
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), live);
  try {
    for (const viewId of views) {
      const preset = core.request({ kind: 'canonicalControl', viewId });
      assert.ok(preset?.kind === 'canonicalControl');
      core.setInput({ ...live, probe: preset.control });
      let out: SimOutput | null = null;
      for (let i = 0; i < 12 && !out?.structure.length; i++) {
        const o = core.step(1 / 30);
        if (o) {
          out = o;
          core.recycle(o.rgba);
        }
      }
      assert.ok(out?.structure.length, `${viewId}: a frame with its structure map`);
      const p = out.polar;
      const section = sectionStructures(out.structure, p.samples);
      const m = computeSectorMapping({ ...p, elevationSamples: 1, focusCm: 9 }, W, H, false, 1);
      const lut = nearestSampleLut(p, m);
      const labels = placeLabels(
        computeStructureStats(lut, section, W), lut, section, W, Math.max(60, 0.004 * W * H), measure,
      );
      assert.ok(labels.length >= 3, `${viewId}: the chambers are named (${labels.map((l) => l.text).join(', ')})`);
      for (const l of labels) {
        assert.ok(!noise.has(l.id), `${viewId}: «${l.text}» is context, not a landmark`);
        assert.equal(l.text, IMAGE_ANATOMY_LABELS[l.id]);
      }
    }
  } finally {
    core.dispose();
  }
});
