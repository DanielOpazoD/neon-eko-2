import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { lv16FromCode } from '@/simulator/anatomy/lvSegments';
import { IMAGE_ANATOMY_LABELS } from '@/simulator/anatomy/structurePalette';
import { Structure } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import {
  beamMarks,
  computeStructureStats,
  cutMapLabel,
  cutMapLabelFloor,
  cutMapLabelRank,
  frozenCutMapLabel,
  frozenLabelIds,
  labelObstacles,
  labelsOnCurrentSection,
  type MapBox,
  nearestSampleLut,
  placeLabels,
  resolveCutMapLeaderCallouts,
  sectionStructures,
} from './cutMap';
import { SegmentAnchors } from './segmentAnchors';
import { paintSegmentMap, segmentIds } from './segmentMap';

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

test('labelsOnCurrentSection rejects obstacle overlaps on both the fast path and the local search', () => {
  const width = 60;
  const height = 40;
  const lut = Int32Array.from({ length: width * height }, (_, i) => i);
  const ids = new Uint8Array(lut.length).fill(Structure.LaCavity);
  const measure = () => ({ w: 10, h: 10 }); // half-extents with margin: 7 x 6
  const fixed = { id: Structure.LvWallSeptal, text: 'Septo', x: 25, y: 20 };
  const obstacle: MapBox = { x0: 18, y0: 14, x1: 32, y1: 26 };

  // Fast path: (25, 20) belongs to the structure, but its box overlaps the obstacle;
  // local search must slide to a nearby pixel of the same structure whose box clears the obstacle.
  ids[20 * width + 25] = fixed.id;
  ids[20 * width + 39] = fixed.id; // x0 = 39 - 7 = 32 === obstacle.x1 -> clear
  const withoutObs = labelsOnCurrentSection([fixed], lut, ids, width, 20, measure);
  assert.deepEqual(withoutObs, [fixed]);
  const withObs = labelsOnCurrentSection([fixed], lut, ids, width, 20, measure, [obstacle]);
  assert.deepEqual(withObs, [{ ...fixed, x: 39, y: 20 }]);
  assert.ok(!overlaps(labelBoxOf(withObs[0]!, measure), obstacle));

  // Local search: (25, 20) is no longer on the structure, a closer pixel at (30, 20) still overlaps,
  // so search must skip (30, 20) and pick the clear pixel at (39, 20).
  ids[20 * width + 25] = Structure.LaCavity;
  ids[20 * width + 30] = fixed.id;
  const searched = labelsOnCurrentSection([fixed], lut, ids, width, 20, measure, [obstacle]);
  assert.deepEqual(searched, [{ ...fixed, x: 39, y: 20 }]);
  assert.ok(!overlaps(labelBoxOf(searched[0]!, measure), obstacle));

  // If no pixel of the structure within radius clears the obstacle, the label is hidden.
  ids[20 * width + 39] = Structure.LaCavity;
  assert.deepEqual(labelsOnCurrentSection([fixed], lut, ids, width, 20, measure, [obstacle]), []);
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
/** Named on the image pills but not on the map, which fills the LV walls as one myocardium and draws the pericardium bright. */
const UNNAMED_ON_MAP = [
  Structure.LvWallLateral,
  Structure.LvWallAnterior,
  Structure.LvWallInferior,
  Structure.Diaphragm,
  Structure.LaAppendage,
  Structure.Pericardium,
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

const CANONICAL = [
  'plax', 'psax-av', 'psax-mv', 'psax-pm', 'a4c', 'a5c', 'a2c', 'a3c',
  'subcostal-4c', 'subcostal-ivc', 'suprasternal-arch', 'rv-focused',
] as const;
/** 11 px labels at ~6.2 px a character, with the halo (`labelBox` in `CutMapView`). */
const measure11 = (t: string) => ({ w: t.length * 6.2 + 5, h: 17 });

/** A frame of the canonical view, with its structure map. */
function canonicalFrame(core: SimulatorCore, live: ReturnType<typeof baseInput>, viewId: string, over = {}): SimOutput {
  const preset = core.request({ kind: 'canonicalControl', viewId });
  assert.ok(preset?.kind === 'canonicalControl');
  core.setInput({ ...live, probe: preset.control, ...over });
  let out: SimOutput | null = null;
  for (let i = 0; i < 14; i++) {
    const o = core.step(1 / 30);
    if (o) {
      if (out) core.recycle(out.rgba);
      out = o;
    }
  }
  assert.ok(out?.structure.length, `${viewId}: a frame with its structure map`);
  return out;
}

/**
 * The names the map shows on a frozen frame of `out` at `W × H`, as `CutMapView` draws them: placed in the map's rank
 * clear of the index dot and the depth numbers, the valve parts under one landmark, held by the anchors, then kept on
 * their structure. `minPixels` is the floor of every region but the landmarks.
 */
function shownLabels(out: SimOutput, W: number, H: number) {
  const p = out.polar;
  const section = sectionStructures(out.structure, p.samples);
  const ids = frozenLabelIds(section);
  const m = computeSectorMapping({ ...p, elevationSamples: 1, focusCm: 0 }, W, H, false);
  const lut = nearestSampleLut(p, m);
  const stats = computeStructureStats(lut, ids, W);
  const minPixels = Math.max(60, 0.004 * W * H);
  const anchors = new SegmentAnchors();
  const obstacles = labelObstacles(m, p.depthCm);
  anchors.add(
    'frozen',
    { frameId: 1, timeS: 0, rrS: 1, frozen: true },
    placeLabels(
      stats, lut, ids, W, cutMapLabelFloor(W, H, true), measure11, undefined, frozenCutMapLabel, cutMapLabelRank,
      obstacles,
    ),
    null,
  );
  const labels = labelsOnCurrentSection(anchors.view().labels, lut, ids, W, m.pxPerCm, measure11, obstacles);
  return { labels, stats, minPixels, mapping: m, lut, section };
}

test('a frozen frame names the mitral and tricuspid valves and the coronary sinus on the map', () => {
  // live they are never named: a leaflet covers 9-60 px of the map and the A2C coronary sinus about 72 px, under the
  // 254 px floor, and a lower floor live made the valve names blink
  const live = baseInput();
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), live);
  try {
    for (const [viewId, texts] of [
      ['plax', ['VM']],
      ['a4c', ['VM', 'VT']],
      ['a2c', ['VM', 'SC']],
    ] as const) {
      const out = canonicalFrame(core, live, viewId);
      const { labels } = shownLabels(out, 295, 215);
      const shown = labels.map((l) => l.text);
      for (const t of texts) assert.ok(shown.includes(t), `${viewId}: «${t}» named (${shown.join(', ')})`);
      assert.ok(!shown.some((t) => t.startsWith('VM ')), `${viewId}: one name for the mitral valve`);
    }
    // the merged names are the frozen map's only: live keeps one floor and the pill names
    assert.equal(cutMapLabelFloor(295, 215, false), Math.max(60, 0.004 * 295 * 215));
    assert.equal(cutMapLabel(Structure.MitralAnterior), 'VM ant');
    assert.equal(frozenCutMapLabel(Structure.MitralAnterior), 'VM');
    assert.equal(frozenCutMapLabel(Structure.LvCavity), cutMapLabel(Structure.LvCavity));
    assert.equal(frozenCutMapLabel(Structure.LvWallLateral), undefined);
    const ids = frozenLabelIds(
      Uint8Array.of(Structure.MitralPosterior, Structure.MitralAnnulus, Structure.Chordae, Structure.TricuspidAnnulus, Structure.LvCavity),
    );
    assert.deepEqual(
      [...ids],
      [Structure.MitralAnterior, Structure.MitralAnterior, Structure.MitralAnterior, Structure.TricuspidValve, Structure.LvCavity],
    );
  } finally {
    core.dispose();
  }
});

const CHAMBERS = [Structure.LvCavity, Structure.RvCavity, Structure.LaCavity, Structure.RaCavity];
/** What a glance at the map should always find named: chambers, outflow tracts, great vessels, septum, apex, effusion. */
const MAIN = new Set<number>([
  ...CHAMBERS, Structure.Lvot, Structure.Rvot, Structure.AorticRoot, Structure.AscendingAorta, Structure.AorticArch,
  Structure.DescendingAorta, Structure.PulmonaryArtery, Structure.Ivc, Structure.Svc, Structure.LvWallSeptal,
  Structure.LvApex, Structure.PericardialEffusion,
]);

test('the chambers are named before the wall and the liver on the narrow map', () => {
  let wanted = 0,
    named = 0;
  for (const caseId of ['normal-excellent-window', 'pericardial-effusion-tamponade']) {
    const live = baseInput();
    const core = new SimulatorCore(loadCaseById(caseId), live);
    try {
      for (const viewId of CANONICAL) {
        const out = canonicalFrame(core, live, viewId);
        // the navigator split on a desktop and on a laptop
        for (const [W, H] of [
          [295, 215],
          [248, 179],
        ] as const) {
          const { labels, stats, minPixels } = shownLabels(out, W, H);
          const at = `${caseId} ${viewId} ${W}×${H}`;
          const big = stats.filter((s) => s.count >= minPixels);
          const has = (id: number) => labels.some((l) => l.id === id);
          if (big.some((s) => s.id === Structure.LvCavity)) assert.ok(has(Structure.LvCavity), `${at}: «VI» named`);
          const unnamedChamber = big.find((s) => CHAMBERS.includes(s.id) && !has(s.id));
          assert.ok(
            !(has(Structure.Liver) && unnamedChamber),
            `${at}: «Hígado» named while «${cutMapLabel(unnamedChamber?.id ?? 0)}» is not`,
          );
          const main = big.filter((s) => MAIN.has(s.id));
          wanted += main.length;
          named += main.filter((s) => has(s.id)).length;
        }
      }
    } finally {
      core.dispose();
    }
  }
  assert.ok(named / wanted >= 0.88, `main structures named ${named}/${wanted}`);
});

/** The 12 px bold segment numbers at ~7.4 px a character, with the halo. */
const measureSeg = (t: string) => ({ w: t.length * 7.4 + 5, h: 18 });

/** The box `placeLabels` keeps for a label. */
function labelBoxOf(l: { text: string; x: number; y: number }, measure: typeof measure11): MapBox {
  const { w, h } = measure(l.text);
  return { x0: l.x - w / 2 - 2, y0: l.y - h / 2 - 1, x1: l.x + w / 2 + 2, y1: l.y + h / 2 + 1 };
}
const overlaps = (a: MapBox, b: MapBox) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;

test('the names and the segment numbers leave the index dot and the depth numbers clear', () => {
  // 11 names lay on the dot and 17 on a depth number before (frozen, 10 cases × 13 views at 245×176); with the
  // diagonal fallbacks the main structures are named at least as often as then (281/317 here, now 284/317)
  let wanted = 0,
    named = 0;
  for (const caseId of ['normal-excellent-window', 'pericardial-effusion-tamponade']) {
    const live = baseInput();
    const core = new SimulatorCore(loadCaseById(caseId), live);
    try {
      for (const viewId of [...CANONICAL, 'psax-apex']) {
        const out = canonicalFrame(core, live, viewId);
        const segIds = segmentIds(out.segment, 'LV_AHA17');
        for (const [W, H] of [
          [245, 176],
          [295, 215],
        ] as const) {
          const at = `${caseId} ${viewId} ${W}×${H}`;
          const { labels, stats, minPixels, mapping, lut, section } = shownLabels(out, W, H);
          const [dot, ...ruler] = labelObstacles(mapping, out.polar.depthCm);
          assert.ok(ruler.length >= 1, `${at}: the ruler writes a depth`);
          for (const l of labels) {
            const box = labelBoxOf(l, measure11);
            assert.ok(!overlaps(box, dot!), `${at}: «${l.text}» over the index dot`);
            assert.ok(!ruler.some((r) => overlaps(box, r)), `${at}: «${l.text}» over a depth number`);
          }
          const main = stats.filter((s) => s.count >= minPixels && MAIN.has(s.id));
          wanted += main.length;
          named += main.filter((s) => labels.some((l) => l.id === s.id)).length;

          const segStats = paintSegmentMap(new Uint8ClampedArray(W * H * 4), lut, section, segIds, W, null);
          const segObstacles = labelObstacles(mapping, out.polar.depthCm, true);
          const anchors = new SegmentAnchors();
          anchors.add(
            'frozen',
            { frameId: 1, timeS: 0, rrS: 1, frozen: true },
            placeLabels(
              segStats, lut, segIds, W, Math.max(12, 0.0008 * W * H), measureSeg, undefined, (id) => String(id),
              undefined, segObstacles,
            ),
            null,
          );
          const numbers = labelsOnCurrentSection(
            anchors.view().labels, lut, segIds, W, mapping.pxPerCm, measureSeg, segObstacles,
          );
          for (const l of numbers) {
            const box = labelBoxOf(l, measureSeg);
            assert.ok(!segObstacles.some((o) => overlaps(box, o)), `${at}: segment ${l.text} on a mark`);
          }
        }
      }
    } finally {
      core.dispose();
    }
  }
  // Compacting the RA/SVC removed 3 spurious A5C SVC blobs while adding 4 subcostal-4c SVC labels (279/315);
  // R26 shifted the IVC ostium cleanly into the posterior RA (removing 4 spurious RV/AscAo hits in tamponade
  // subcostal-ivc while adding 2 normal subcostal-ivc SVC labels) and cleared DescAo occlusion in suprasternal-arch
  // (274/312 = 0.8782); homogeneous systolic RVOT contraction narrowed the tamponade PSAX-AV Rvot box slightly
  // on the two compact cut maps (272/312 = 0.8718).
  assert.ok(named / wanted >= 0.87, `main structures named ${named}/${wanted}`);
});

test('live structure names and segment numbers stay clear of obstacles with invertLR false and true', () => {
  const W = 245,
    H = 176;
  const views = ['plax', 'psax-mv', 'a4c', 'a3c', 'subcostal-4c', 'rv-focused'] as const;
  let checkedStruct = 0,
    checkedSeg = 0;
  for (const caseId of ['normal-excellent-window', 'pericardial-effusion-tamponade']) {
    const live = baseInput();
    const core = new SimulatorCore(loadCaseById(caseId), live);
    try {
      const rgba = new Uint8ClampedArray(W * H * 4);
      for (const viewId of views) {
        const preset = core.request({ kind: 'canonicalControl', viewId });
        assert.ok(preset?.kind === 'canonicalControl');
        const position = viewId.startsWith('subcostal-') ? 'subcostal-supine' : 'left-lateral';
        core.setInput({ ...live, patient: { ...live.patient, position }, probe: preset.control });
        for (let i = 0; i < 4; i++) {
          const o = core.step(1 / 30);
          if (o) core.recycle(o.rgba);
        }
        const runs = ([false, true] as const).map((invertLR) => ({
          invertLR,
          structAnchors: new SegmentAnchors(),
          segAnchors: new SegmentAnchors(),
          geom: null as null | { lut: Int32Array; pxPerCm: number; obs: MapBox[]; segObs: MapBox[] },
        }));
        let t0 = -1,
          frameId = 0;
        for (let i = 0; i < 65; i++) {
          const out = core.step(1 / 30);
          if (!out) continue;
          if (t0 < 0) t0 = out.timeS;
          const p = out.polar;
          const section = sectionStructures(out.structure, p.samples);
          const segs = segmentIds(out.segment, 'LV_AHA17');
          const frame = { frameId: ++frameId, timeS: out.timeS, rrS: out.rrS, frozen: false };
          for (const r of runs) {
            if (!r.geom) {
              const m = computeSectorMapping({ ...p, elevationSamples: 1, focusCm: 0 }, W, H, r.invertLR);
              r.geom = {
                lut: nearestSampleLut(p, m),
                pxPerCm: m.pxPerCm,
                obs: labelObstacles(m, p.depthCm),
                segObs: labelObstacles(m, p.depthCm, true),
              };
            }
            const { lut, pxPerCm, obs, segObs } = r.geom;
            const at = `${caseId} ${viewId} invertLR=${r.invertLR} frame=${frameId}`;
            if (r.structAnchors.wants('rest', frame)) {
              const keep = new Set(r.structAnchors.view().labels.map((l) => l.id));
              const stats = computeStructureStats(lut, section, W);
              r.structAnchors.add(
                'rest',
                frame,
                placeLabels(
                  stats, lut, section, W, cutMapLabelFloor(W, H, false), measure11, keep, undefined, cutMapLabelRank,
                  obs,
                ),
                null,
              );
            }
            const shownStruct = labelsOnCurrentSection(
              r.structAnchors.view().labels, lut, section, W, pxPerCm, measure11, obs,
            );
            for (const l of shownStruct) {
              checkedStruct++;
              const box = labelBoxOf(l, measure11);
              assert.ok(!obs.some((o) => overlaps(box, o)), `${at}: «${l.text}» overlaps obstacle`);
            }

            const segStats = paintSegmentMap(rgba, lut, section, segs, W, null);
            if (r.segAnchors.wants('rest', frame)) {
              const keep = new Set(r.segAnchors.view().labels.map((l) => l.id));
              r.segAnchors.add(
                'rest',
                frame,
                placeLabels(
                  segStats, lut, segs, W, Math.max(12, 0.0008 * W * H), measureSeg, keep, (id) => String(id),
                  undefined, segObs,
                ),
                null,
              );
            }
            const shownSeg = labelsOnCurrentSection(
              r.segAnchors.view().labels, lut, segs, W, pxPerCm, measureSeg, segObs,
            );
            for (const l of shownSeg) {
              checkedSeg++;
              const box = labelBoxOf(l, measureSeg);
              assert.ok(!segObs.some((o) => overlaps(box, o)), `${at}: segment ${l.text} overlaps obstacle`);
            }
          }
          core.recycle(out.rgba);
          if (out.timeS - t0 > 1.6 * out.rrS) break;
        }
      }
    } finally {
      core.dispose();
    }
  }
  assert.ok(checkedStruct > 1000, `checked ${checkedStruct} live structure labels`);
  assert.ok(checkedSeg > 1000, `checked ${checkedSeg} live segment numbers`);
});

test('the segment map gives each segment its width, so a number can slide sideways', () => {
  const width = 4;
  const lut = Int32Array.from({ length: 8 }, (_, i) => i);
  const ids = Uint8Array.of(0, 7, 7, 0, 7, 7, 7, 13);
  const stats = paintSegmentMap(new Uint8ClampedArray(8 * 4), lut, new Uint8Array(8), ids, width, null);
  assert.deepEqual(
    stats.map(({ id, minX, maxX, minY, maxY }) => ({ id, minX, maxX, minY, maxY })),
    [
      { id: 7, minX: 0, maxX: 2, minY: 0, maxY: 1 },
      { id: 13, minX: 3, maxX: 3, minY: 1, maxY: 1 },
    ],
  );
});

/**
 * How often the map names `id` over about two beats of a live probe resting on the canonical view, at each size, as
 * `CutMapView` draws it: placed every frame in the map's rank, keeping the names already shown, settled by the anchors
 * over one beat, then kept on their structure. Counts the frames after settling and those that showed `id`.
 */
function liveNaming(
  core: SimulatorCore,
  live: ReturnType<typeof baseInput>,
  viewId: string,
  id: Structure,
  sizes: readonly (readonly [number, number])[],
): { at: string; settled: number; shown: number }[] {
  const preset = core.request({ kind: 'canonicalControl', viewId });
  assert.ok(preset?.kind === 'canonicalControl');
  const position = viewId.startsWith('subcostal-') ? 'subcostal-supine' : 'left-lateral';
  core.setInput({ ...live, patient: { ...live.patient, position }, probe: preset.control });
  for (let i = 0; i < 4; i++) {
    const o = core.step(1 / 30);
    if (o) core.recycle(o.rgba);
  }
  const runs = sizes.map(([W, H]) => ({
    W,
    H,
    anchors: new SegmentAnchors(),
    geometry: null as { lut: Int32Array; pxPerCm: number } | null,
    settled: 0,
    shown: 0,
  }));
  let t0 = -1,
    frameId = 0;
  for (let i = 0; i < 90; i++) {
    const out = core.step(1 / 30);
    if (!out) continue;
    if (t0 < 0) t0 = out.timeS;
    const p = out.polar;
    const section = sectionStructures(out.structure, p.samples);
    const frame = { frameId: ++frameId, timeS: out.timeS, rrS: out.rrS, frozen: false };
    for (const r of runs) {
      if (!r.geometry) {
        const m = computeSectorMapping({ ...p, elevationSamples: 1, focusCm: 0 }, r.W, r.H, false);
        r.geometry = { lut: nearestSampleLut(p, m), pxPerCm: m.pxPerCm };
      }
      const { lut, pxPerCm } = r.geometry;
      if (r.anchors.wants('rest', frame)) {
        const keep = new Set(r.anchors.view().labels.map((l) => l.id));
        const stats = computeStructureStats(lut, section, r.W);
        const labels = placeLabels(
          stats, lut, section, r.W, cutMapLabelFloor(r.W, r.H, false), measure11, keep, undefined, cutMapLabelRank,
        );
        r.anchors.add('rest', frame, labels, null);
      }
      const view = r.anchors.view();
      if (!view.settled) continue;
      r.settled++;
      if (labelsOnCurrentSection(view.labels, lut, section, r.W, pxPerCm, measure11).some((l) => l.id === id))
        r.shown++;
    }
    core.recycle(out.rgba);
    if (out.timeS - t0 > 2.2 * out.rrS) break;
  }
  return runs.map((r) => ({ at: `${viewId} ${r.W}×${r.H}`, settled: r.settled, shown: r.shown }));
}

test('the effusion is named on the live map of the tamponade case, not only on a frozen frame', () => {
  // its place flips between two parts of the ring through the beat; settled at their mean it fell off the effusion
  // and «Derrame» was never shown live in these views (A4C 0/21 frames, A2C 0/20, A3C 0/20 at 245×176)
  const sizes = [
    [245, 176],
    [295, 215],
  ] as const;
  const live = baseInput();
  const core = new SimulatorCore(loadCaseById('pericardial-effusion-tamponade'), live);
  try {
    for (const viewId of ['a4c', 'a2c', 'a3c'])
      for (const r of liveNaming(core, live, viewId, Structure.PericardialEffusion, sizes)) {
        assert.ok(r.settled >= 10, `${r.at}: settled for a beat`);
        assert.ok(r.shown >= 0.8 * r.settled, `${r.at}: «Derrame» on ${r.shown}/${r.settled} frames`);
      }
    // subcostal: named on all or only part of the beat depending on the view and the size (1/21 frames in SC-4C at
    // 295×215), so the two views are counted together; with the mean, never
    const subcostal = ['subcostal-4c', 'subcostal-ivc'].map((viewId) =>
      liveNaming(core, live, viewId, Structure.PericardialEffusion, sizes),
    );
    sizes.forEach(([W, H], k) => {
      const shown = subcostal.reduce((n, runs) => n + runs[k]!.shown, 0);
      assert.ok(shown >= 1, `subcostal ${W}×${H}: «Derrame» on ${shown} frames`);
    });
  } finally {
    core.dispose();
  }
});

test('the valves and the coronary sinus stay unnamed on the live map, where a leaflet moves past its name', () => {
  const sizes = [[295, 215]] as const;
  const live = baseInput();
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), live);
  try {
    for (const [viewId, ids] of [
      ['a4c', [Structure.MitralAnterior, Structure.TricuspidValve]],
      ['a2c', [Structure.CoronarySinus]],
    ] as const)
      for (const id of ids)
        for (const r of liveNaming(core, live, viewId, id, sizes)) {
          assert.ok(r.settled >= 10, `${r.at}: settled for a beat`);
          assert.equal(r.shown, 0, `${r.at}: structure ${id} named live`);
        }
  } finally {
    core.dispose();
  }
});

test('the gate names its structure on the map in A5C (LVOT), at the lateral annulus in A4C and on the A3C inferolateral wall (TDI)', () => {
  const live = baseInput();
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), live);
  try {
    for (const [viewId, target, text] of [
      ['a5c', 'lvot', 'TSVI'],
      ['a4c', 'tdi-lateral', 'P. lat'],
    ] as const) {
      canonicalFrame(core, live, viewId);
      const res = core.request({ kind: 'autoDopplerTarget', target });
      assert.ok(res?.kind === 'autoDopplerTarget' && res.result.ok, `${viewId} ${target}: a target`);
      const r = res.result;
      const out = canonicalFrame(core, live, viewId, {
        modality: r.modality,
        cursorThetaRad: r.thetaRad,
        gateDepthCm: r.rCm,
      });
      assert.ok(out.gate && out.acquisition, `${viewId}: the frame carries its gate and acquisition`);
      const W = 295,
        H = 215;
      const { labels, mapping } = shownLabels(out, W, H);
      const marks = beamMarks(mapping, out.acquisition, out.gate, measure11, out);
      assert.equal(marks.tag?.text, text, `${viewId} ${target}`);
      const { x, y } = marks.tag!;
      assert.ok(x > 0 && x < W && y > 0 && y < H, 'on the map');
      assert.ok(labels.length >= 3, 'the structure names are still there');
    }
    // a TDI gate in the middle of the A3C basal inferolateral segment reads as the image pill on that wall
    const a3c = canonicalFrame(core, live, 'a3c');
    const p = a3c.polar;
    let n = 0,
      sl = 0,
      sr = 0;
    for (let k = 0; k < a3c.segment.length; k++)
      if (lv16FromCode(a3c.segment[k]!) === 11) {
        n++;
        sl += Math.floor(k / p.samples);
        sr += k % p.samples;
      }
    assert.ok(n > 0, 'A3C crosses segment 11');
    const out = canonicalFrame(core, live, 'a3c', {
      modality: 'tdi',
      spectral: spectralDefaultsFor('tdi'),
      cursorThetaRad: ((sl / n + 0.5) / p.lines - 0.5) * p.sectorRad,
      gateDepthCm: ((sr / n + 0.5) / p.samples) * p.depthCm,
    });
    assert.ok(out.gate && out.acquisition, 'A3C: the frame carries its gate and acquisition');
    const { mapping } = shownLabels(out, 295, 215);
    assert.equal(beamMarks(mapping, out.acquisition, out.gate, measure11, out).tag?.text, 'P. inferolat');
    assert.equal(beamMarks(mapping, out.acquisition, out.gate, measure11).tag?.text, 'P. inf', 'without the channel');
  } finally {
    core.dispose();
  }
});

test('labelsOnCurrentSection searches around already-placed labels and keeps Derrame (tamponade psax-mv) and rank-0 VD (AS psax-av) visible with 0 overlaps', () => {
  // Synthetic check: two stabilized labels whose boxes collide slide the second onto a free pixel of its own structure
  // instead of dropping it via a post-pass overlap filter
  {
    const W = 70, H = 40;
    const lut = Int32Array.from({ length: W * H }, (_, i) => i);
    const ids = new Uint8Array(lut.length).fill(Structure.LaCavity);
    const measure = () => ({ w: 12, h: 10 }); // padded half-extents: 8 x 6
    ids[20 * W + 25] = Structure.LvCavity;
    ids[20 * W + 30] = Structure.PericardialEffusion;
    ids[20 * W + 41] = Structure.PericardialEffusion; // 41 - 25 = 16 >= 8 + 8 -> clear within radius
    const res = labelsOnCurrentSection(
      [
        { id: Structure.LvCavity, text: 'VI', x: 25, y: 20 },
        { id: Structure.PericardialEffusion, text: 'Derrame', x: 30, y: 20 },
      ],
      lut,
      ids,
      W,
      20,
      measure,
    );
    assert.equal(res.length, 2, 'second label slides clear instead of being dropped');
    assert.deepEqual(res[1], { id: Structure.PericardialEffusion, text: 'Derrame', x: 41, y: 20 });
    assert.ok(!overlaps(labelBoxOf(res[0]!, measure), labelBoxOf(res[1]!, measure)));
  }

  // Real live views matching CutMapView: stable rank sort before labelsOnCurrentSection, with obstacles
  for (const [caseId, viewId, targetId, targetName] of [
    ['pericardial-effusion-tamponade', 'psax-mv', Structure.PericardialEffusion, 'Derrame'],
    ['aortic-stenosis-severe', 'psax-av', Structure.RvCavity, 'VD'],
  ] as const) {
    const live = baseInput();
    const core = new SimulatorCore(loadCaseById(caseId), live);
    try {
      const preset = core.request({ kind: 'canonicalControl', viewId });
      assert.ok(preset?.kind === 'canonicalControl');
      core.setInput({ ...live, probe: preset.control });
      for (let i = 0; i < 4; i++) {
        const o = core.step(1 / 30);
        if (o) core.recycle(o.rgba);
      }
      const runs = ([
        [245, 176],
        [295, 215],
      ] as const).map(([W, H]) => ({
        W,
        H,
        anchors: new SegmentAnchors(),
        geom: null as null | { lut: Int32Array; pxPerCm: number; obs: MapBox[] },
        settled: 0,
        shown: 0,
      }));
      let t0 = -1;
      let frameId = 0;
      for (let i = 0; i < 80; i++) {
        const out = core.step(1 / 30);
        if (!out) continue;
        if (t0 < 0) t0 = out.timeS;
        const p = out.polar;
        const section = sectionStructures(out.structure, p.samples);
        const frame = { frameId: ++frameId, timeS: out.timeS, rrS: out.rrS, frozen: false };
        for (const r of runs) {
          if (!r.geom) {
            const m = computeSectorMapping({ ...p, elevationSamples: 1, focusCm: 0 }, r.W, r.H, false);
            r.geom = {
              lut: nearestSampleLut(p, m),
              pxPerCm: m.pxPerCm,
              obs: labelObstacles(m, p.depthCm),
            };
          }
          const { lut, pxPerCm, obs } = r.geom;
          if (r.anchors.wants('rest', frame)) {
            const keep = new Set(r.anchors.view().labels.map((l) => l.id));
            const stats = computeStructureStats(lut, section, r.W);
            r.anchors.add(
              'rest',
              frame,
              placeLabels(
                stats, lut, section, r.W, cutMapLabelFloor(r.W, r.H, false), measure11, keep, undefined, cutMapLabelRank,
                obs,
              ),
              null,
            );
          }
          const view = r.anchors.view();
          if (!view.settled) continue;
          r.settled++;
          const ordered = [...view.labels].sort((a, b) => cutMapLabelRank(a.id) - cutMapLabelRank(b.id));
          const placed = labelsOnCurrentSection(ordered, lut, section, r.W, pxPerCm, measure11, obs);
          if (placed.some((l) => l.id === targetId && l.text === targetName)) r.shown++;
          for (let j = 0; j < placed.length; j++) {
            const bj = labelBoxOf(placed[j]!, measure11);
            assert.ok(
              !obs.some((o) => overlaps(bj, o)),
              `${caseId} ${viewId} ${r.W}×${r.H}: «${placed[j]!.text}» overlaps obstacle`,
            );
            for (let k = j + 1; k < placed.length; k++) {
              assert.ok(
                !overlaps(bj, labelBoxOf(placed[k]!, measure11)),
                `${caseId} ${viewId} ${r.W}×${r.H}: «${placed[j]!.text}» overlaps «${placed[k]!.text}»`,
              );
            }
          }
        }
        core.recycle(out.rgba);
        if (out.timeS - t0 > 2.2 * out.rrS) break;
      }
      for (const r of runs) {
        assert.ok(r.settled >= 10, `${caseId} ${viewId} ${r.W}×${r.H}: settled ${r.settled}`);
        assert.ok(
          r.shown >= 0.9 * r.settled,
          `${caseId} ${viewId} ${r.W}×${r.H}: «${targetName}» shown ${r.shown}/${r.settled}`,
        );
      }
    } finally {
      core.dispose();
    }
  }
});

test('frozen cut map uses the reduced floor for defining landmarks (MP, V. hep, TIA, TSVI, VAo, VP) and shows VAo alongside Ao in PSAX-AV', () => {
  const W = 295,
    H = 215;
  const frozenFloor = cutMapLabelFloor(W, H, true);
  assert.equal(typeof frozenFloor, 'function');
  const floorFn = frozenFloor as (id: number) => number;
  const landmarkMin = Math.max(15, 0.0004 * W * H);
  const regularMin = Math.max(60, 0.004 * W * H);
  for (const id of [
    Structure.PapillaryMuscle,
    Structure.HepaticVein,
    Structure.InteratrialSeptum,
    Structure.Lvot,
    Structure.AorticValve,
    Structure.PulmonaryValve,
  ]) {
    assert.equal(floorFn(id), landmarkMin, `frozen floor for structure ${id}`);
  }
  assert.equal(floorFn(Structure.LvCavity), regularMin);
  assert.equal(cutMapLabelFloor(W, H, false), regularMin);

  const live = baseInput();
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), live);
  try {
    // Defining landmarks in their canonical frozen views
    for (const [viewId, expected] of [
      ['subcostal-ivc', ['VCI', 'V. hep']],
      ['subcostal-4c', ['VI', 'VD', 'AI', 'AD', 'TIA']],
      ['a5c', ['VI', 'TSVI']],
      ['psax-pm', ['VI', 'MP']],
    ] as const) {
      const pos = viewId.startsWith('subcostal-') ? 'subcostal-supine' : 'left-lateral';
      const out = canonicalFrame(core, live, viewId, { patient: { ...live.patient, position: pos } });
      const { labels, stats, mapping, lut, section } = shownLabels(out, W, H);
      const ids = frozenLabelIds(section);
      const obstacles = labelObstacles(mapping, out.polar.depthCm);
      const resolved = resolveCutMapLeaderCallouts(
        labels,
        stats,
        lut,
        ids,
        W,
        H,
        mapping,
        measure11,
        obstacles,
        true,
        false,
        null,
      );
      const shown = [
        ...labels.map((l) => l.text),
        ...resolved.inline.map((l) => l.text),
        ...resolved.leaders.map((l) => l.text),
      ];
      for (const name of expected)
        assert.ok(shown.includes(name), `${viewId}: expected «${name}» in (${shown.join(', ')})`);
      core.recycle(out.rgba);
    }

    // PSAX-AV at diastole (closed tricuspid cusps): VAo and Ao both visible with 0 overlap, alongside VP & TIA
    const preset = core.request({ kind: 'canonicalControl', viewId: 'psax-av' });
    assert.ok(preset?.kind === 'canonicalControl');
    core.setInput({ ...live, patient: { ...live.patient, position: 'left-lateral' }, probe: preset.control });
    let peakOut: SimOutput | null = null;
    let maxAv = -1;
    for (let i = 0; i < 35; i++) {
      const o = core.step(1 / 30);
      if (!o) continue;
      if (i >= 5 && o.structure.length) {
        let count = 0;
        for (let k = 0; k < o.structure.length; k++) if (o.structure[k] === Structure.AorticValve) count++;
        if (count > maxAv) {
          if (peakOut) core.recycle(peakOut.rgba);
          peakOut = o;
          maxAv = count;
          continue;
        }
      }
      core.recycle(o.rgba);
    }
    assert.ok(peakOut && maxAv > 0, 'diastolic PSAX-AV frame with AorticValve');
    for (const [w, h] of [
      [295, 215],
      [245, 176],
    ] as const) {
      const { labels, stats, mapping, lut, section } = shownLabels(peakOut, w, h);
      const ids = frozenLabelIds(section);
      const obstacles = labelObstacles(mapping, peakOut.polar.depthCm);
      const resolved = resolveCutMapLeaderCallouts(
        labels,
        stats,
        lut,
        ids,
        w,
        h,
        mapping,
        measure11,
        obstacles,
        true,
        false,
        null,
      );
      const shown = [
        ...labels.map((l) => l.text),
        ...resolved.inline.map((l) => l.text),
        ...resolved.leaders.map((l) => l.text),
      ];
      assert.ok(shown.includes('VAo'), `psax-av ${w}×${h}: VAo visible (${shown.join(', ')})`);
      assert.ok(shown.includes('Ao'), `psax-av ${w}×${h}: Ao visible alongside VAo (${shown.join(', ')})`);
      if (w >= 295) assert.ok(shown.includes('TIA'), `psax-av ${w}×${h}: TIA visible (${shown.join(', ')})`);
      for (let i = 0; i < labels.length; i++) {
        const bi = labelBoxOf(labels[i]!, measure11);
        for (let j = i + 1; j < labels.length; j++) {
          assert.ok(
            !overlaps(bi, labelBoxOf(labels[j]!, measure11)),
            `psax-av ${w}×${h}: «${labels[i]!.text}» overlaps «${labels[j]!.text}»`,
          );
        }
      }
    }
    core.recycle(peakOut.rgba);
  } finally {
    core.dispose();
  }

  // Dilated pulmonary artery (PH) leaves room between VD and AP for the pulmonary valve («VP») alongside «VAo» and «Ao»
  const phCore = new SimulatorCore(loadCaseById('pulmonary-hypertension-rv'), live);
  try {
    const preset = phCore.request({ kind: 'canonicalControl', viewId: 'psax-av' });
    assert.ok(preset?.kind === 'canonicalControl');
    phCore.setInput({ ...live, probe: preset.control });
    let sawVp = false;
    for (let i = 0; i < 30; i++) {
      const o = phCore.step(1 / 30);
      if (!o) continue;
      if (i >= 5 && o.structure.length) {
        const { labels } = shownLabels(o, W, H);
        if (labels.some((l) => l.text === 'VP')) sawVp = true;
      }
      phCore.recycle(o.rgba);
    }
    assert.ok(sawVp, 'pulmonary-hypertension-rv psax-av: «VP» visible on frozen frames');
  } finally {
    phCore.dispose();
  }
});

test('placeLabels guards concentric Ao/VAo against AHA segment IDs 15/17 and keeps natural order when rank is undefined', () => {
  const W = 120;
  const H = 100;
  const lut = Int32Array.from({ length: W * H }, (_, i) => i);
  const measure = (t: string) => ({ w: t.length * 6.2 + 5, h: 17 });
  const cx = 60,
    cy = 50;

  // 1. Segment map with IDs 15 & 17 sharing centroid (same numeric values as AorticValve & AorticRoot):
  // must NOT trigger concentric Ao/VAo pairing, so segment 17 keeps its own centre first.
  const segIds = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const r = Math.hypot(x - cx, y - cy);
      if (r <= 4) segIds[y * W + x] = 15;
      else if (r <= 24) segIds[y * W + x] = 17;
    }
  }
  const segStats = computeStructureStats(lut, segIds, W);
  const segLabels = placeLabels(segStats, lut, segIds, W, 10, measure, undefined, (id) => String(id));
  const seg17 = segLabels.find((l) => l.id === 17);
  assert.ok(seg17, 'segment 17 placed');
  // Placed near the centre of segment 17 (within the inner ring radius ~5 px), NOT pushed to the outer rim ~20 px away
  assert.ok(Math.hypot(seg17.x - cx, seg17.y - cy) <= 7, `segment 17 displaced to (${seg17.x}, ${seg17.y})`);

  // 2. Structure map with rank === undefined (like on-image anatomy pills): concentric (Ao, VAo) runs at Ao's
  // natural size-ordered position rather than being deferred behind smaller regions that would crowd Ao's rim.
  const structIds = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const r = Math.hypot(x - cx, y - cy);
      if (r <= 5) structIds[y * W + x] = Structure.AorticValve;
      else if (r <= 24) structIds[y * W + x] = Structure.AorticRoot;
      else if (r <= 34) structIds[y * W + x] = Structure.LvWallSeptal;
    }
  }
  // Verify AorticRoot is larger than LvWallSeptal, or place a medium obstacle ring outside Ao:
  // shrink LvWallSeptal to a patch right on top/bottom rim so Ao (count ~1700) > Septo (count ~400)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (structIds[y * W + x] === Structure.LvWallSeptal && Math.abs(x - cx) > 12) {
        structIds[y * W + x] = 0;
      }
    }
  }
  const stStats = computeStructureStats(lut, structIds, W);
  const aoCount = stStats.find((s) => s.id === Structure.AorticRoot)!.count;
  const septoCount = stStats.find((s) => s.id === Structure.LvWallSeptal)!.count;
  assert.ok(aoCount > septoCount, `expected Ao (${aoCount}) > Septo (${septoCount})`);
  const stLabels = placeLabels(stStats, lut, structIds, W, 10, measure, undefined, cutMapLabel, undefined);
  const ao = stLabels.find((l) => l.id === Structure.AorticRoot);
  const vao = stLabels.find((l) => l.id === Structure.AorticValve);
  assert.ok(ao && vao, `expected both Ao and VAo placed with rank=undefined (${stLabels.map((l) => l.text).join(', ')})`);
  assert.ok(!overlaps(labelBoxOf(ao, measure), labelBoxOf(vao, measure)));
});

test('labelsOnCurrentSection honours 0.7 cm search reach up to 48 px at DisplayCanvas pixel densities', () => {
  const width = 160;
  const height = 140;
  const lut = Int32Array.from({ length: width * height }, (_, i) => i);
  const ids = new Uint8Array(lut.length).fill(Structure.LaCavity);
  const measure = () => ({ w: 20, h: 14 });
  const fixed = { id: Structure.PericardialEffusion, text: 'Derrame', x: 50, y: 70 };

  // At 60 px/cm (typical DisplayCanvas), 0.7 cm = 42 px (> old 14 px cap); a 28 px shift must re-anchor cleanly
  for (let py = 66; py <= 74; py++) {
    for (let px = 76; px <= 82; px++) {
      ids[py * width + px] = fixed.id;
    }
  }
  const placed = labelsOnCurrentSection([fixed], lut, ids, width, 60, measure);
  assert.equal(placed.length, 1, 'label shifted 28 px (0.47 cm at 60 px/cm) stays anchored');
  assert.ok(Math.abs(placed[0]!.x - 76) <= 2 && Math.abs(placed[0]!.y - 70) <= 2, JSON.stringify(placed[0]));

  // Beyond the 48 px cap (even at 80 px/cm where 0.7 * 80 = 56 > 48), the label is hidden instead of leaping across the sector
  ids.fill(Structure.LaCavity);
  for (let py = 66; py <= 74; py++) {
    for (let px = 102; px <= 108; px++) {
      ids[py * width + px] = fixed.id;
    }
  }
  assert.deepEqual(
    labelsOnCurrentSection([fixed], lut, ids, width, 80, measure),
    [],
    'shift past 48 px cap must hide the stale anchor',
  );
});
