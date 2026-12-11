import test from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels } from '@/simulator/anatomy/caseModels';
import { Structure } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { ColorFieldDriver } from '@/simulator/core/colorFieldDriver';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { colorBoxForView } from '@/simulator/doppler/color/colorDoppler';
import {
  colorGainNoiseAt,
  colorGainNoiseProbability,
  type ColorNoiseCell,
} from '@/simulator/doppler/color/colorGainNoise';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import { encodeTransmission } from '@/simulator/renderer/transmissionCode';
import { controlThroughCrux, getViewTarget } from '@/simulator/windows/viewTargets';
import { venaContractaPlacement, visibleMitralNeck } from './mitralVenaContracta';
test('vena contracta requires the visible systolic neck and a transverse caliper', () => {
  const n = { x: 80, y: 60, dx: 0, dy: 1 },
    a = { x: 75, y: 60 },
    b = { x: 85, y: 60 };
  assert.equal(venaContractaPlacement(n, a, b, 20), 'ok');
  assert.equal(venaContractaPlacement(null, a, b, 20), 'unseen');
  assert.equal(venaContractaPlacement(n, { x: 80, y: 55 }, { x: 80, y: 65 }, 20), 'angle');
  for (const y of [40, 84])
    assert.equal(venaContractaPlacement(n, { x: 75, y }, { x: 85, y }, 20), 'site');
});

test('the overgain colour noise leaves the mitral neck read as it is (primary MR, apical long axis, +20 dB)', () => {
  // the view whose plane holds this case's regurgitant orifice, so that the neck shows in systole
  const caseDef = loadCaseById('mvp-primary-mr');
  const models = buildCaseModels(caseDef, baseInput().patient);
  const base = baseInput();
  const box = colorBoxForView('a3c', base.settings.depthCm, (base.settings.sectorDeg * Math.PI) / 180);
  const live = baseInput({
    modality: 'color',
    probe: controlThroughCrux(getViewTarget('a3c'), models.heart, models.thorax, null),
    color: { ...base.color, ...box, gainDb: 20 },
  });
  const core = new SimulatorCore(caseDef, live);
  const cine = (core as unknown as { cine: CineBuffer }).cine;
  const share = colorGainNoiseProbability(live.color.gainDb);
  const cell: ColorNoiseCell = { phase: 0, variance: 0 };
  let frames = 0;
  let necks = 0;
  let noiseCells = 0;
  let lastId = -1;
  for (let k = 0; k < 90 && frames < 16; k++) {
    core.step(1 / 30);
    const cf = cine.newest;
    if (!cf || cf.frameId === lastId) continue;
    lastId = cf.frameId;
    frames++;
    // the frame's colour formed as a review forms it (ColorFieldDriver.reconstructCineColor): its estimate is known
    const frame = core.lastFrame!;
    const noisy: CineFrame = {
      ...cf,
      colorVel: null,
      colorVar: null,
      colorPower: null,
      colorTissue: frame.tissue.slice(),
      colorTransCode: Uint8Array.from(frame.transmission, (t) => encodeTransmission(t)),
    };
    new ColorFieldDriver().reconstructCineColor(noisy, caseDef.seed);
    const estimate = { realization: noisy.colorRealization ?? noisy.frameId, seed: caseDef.seed };
    const { scaleMps, baselineShiftMps } = cf.acquisition.color;
    // the same field without the noise: off the cells where its draw hits and that hold exactly what it draws
    const clean = noisy.colorVel!.slice();
    const { lines, samples } = cf.spec;
    for (let li = 0; li < lines; li++)
      for (let si = 0; si < samples; si++) {
        if (!colorGainNoiseAt(li, si, share, estimate, cell)) continue;
        const i = li * samples + si;
        const v = Math.fround(baselineShiftMps + (scaleMps * cell.phase) / Math.PI);
        if (noisy.colorVel![i] !== v || noisy.colorVar![i] !== Math.fround(cell.variance)) continue;
        clean[i] = NaN;
        noiseCells++;
        const st = cf.structure[i];
        assert.ok(st !== Structure.LaCavity && st !== Structure.LvCavity, `noise in a cavity at (${li}, ${si})`);
      }
    const mapping = computeSectorMapping(cf.spec, live.display.width, live.display.height, false, 1);
    const sector = { ...mapping, x: 0, y: 0 };
    const read = visibleMitralNeck(noisy, sector, live.color);
    assert.deepEqual(read, visibleMitralNeck({ ...noisy, colorVel: clean }, sector, live.color), `frame ${cf.frameId}`);
    if (read) necks++;
  }
  assert.ok(necks >= 4 && necks < frames, `the neck shows in ${necks} of ${frames} frames`);
  assert.ok(noiseCells > 1000, `${noiseCells} noise cells`);
});
