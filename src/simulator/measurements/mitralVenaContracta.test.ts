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
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { evaluateCapture } from '@/app/measurementCapture';
import { evaluateTechnique } from '@/education/technique';
import { getMeasurementSpec } from './protocol';
import { pisaPlacement, venaContractaPlacement, visibleMitralNeck } from './mitralVenaContracta';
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
    probe: canonicalControl(getViewTarget('a3c'), models.heart, models.thorax),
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

test('pisaPlacement requires a visible MR neck, an orifice endpoint within 0.45 cm, and ventricular orientation', () => {
  // Jet points downward into LA (+y); orifice sits 0.2 cm (4 px at ppc=20) above neck at (80, 56).
  const n = { x: 80, y: 60, dx: 0, dy: 1 };
  const ppc = 20;
  // Valid PISA calipers from orifice toward LV (-y), in either click order, including eccentric ~35° tilt
  assert.equal(pisaPlacement(n, { x: 80, y: 56 }, { x: 80, y: 38 }, ppc), 'ok');
  assert.equal(pisaPlacement(n, { x: 80, y: 38 }, { x: 80, y: 56 }, ppc), 'ok');
  assert.equal(pisaPlacement(n, { x: 80, y: 58 }, { x: 70, y: 40 }, ppc), 'ok');
  // No visible MR jet -> unseen
  assert.equal(pisaPlacement(null, { x: 80, y: 56 }, { x: 80, y: 38 }, ppc), 'unseen');
  // LA roof or LV apex (far from orifice, > 0.45 cm) -> site
  assert.equal(pisaPlacement(n, { x: 80, y: 120 }, { x: 80, y: 140 }, ppc), 'site');
  assert.equal(pisaPlacement(n, { x: 80, y: 10 }, { x: 80, y: 25 }, ppc), 'site');
  // Extending into LA along the jet, or strictly sideways along valve plane -> side
  assert.equal(pisaPlacement(n, { x: 80, y: 56 }, { x: 80, y: 76 }, ppc), 'side');
  assert.equal(pisaPlacement(n, { x: 80, y: 56 }, { x: 100, y: 56 }, ppc), 'side');
  // Both points inside LA even when pointing back toward orifice -> side
  assert.equal(pisaPlacement(n, { x: 80, y: 64 }, { x: 80, y: 58 }, ppc), 'side');
  // Structure guard: distal end in LaCavity or segment never touching LvCavity -> side
  assert.equal(
    pisaPlacement(n, { x: 80, y: 56 }, { x: 80, y: 38 }, ppc, {
      ends: [Structure.MitralPosterior, Structure.LaCavity],
      along: [Structure.MitralPosterior, Structure.LaCavity, Structure.LaCavity],
    }),
    'side',
  );
  assert.equal(
    pisaPlacement(n, { x: 80, y: 38 }, { x: 80, y: 56 }, ppc, {
      ends: [Structure.LvCavity, Structure.MitralPosterior],
      along: [Structure.LvCavity, Structure.LvCavity, Structure.MitralPosterior],
    }),
    'ok',
  );
});

test('the PLAX PISA exception requires a proximal beam within 30 degrees and an LV endpoint', () => {
  const neck = { x: 84, y: 80, dx: 1, dy: 0 };
  const orifice = { x: 80, y: 80 };
  const target = (degrees: number) => ({
    x: 80 + 20 * Math.sin(degrees * Math.PI / 180),
    y: 80 - 20 * Math.cos(degrees * Math.PI / 180),
  });
  const sample = {
    ends: [Structure.MitralAnterior, Structure.LvCavity],
    along: [Structure.MitralAnterior, Structure.LvCavity],
    plaxApex: { x: 80, y: 0 },
  } as const;
  assert.equal(pisaPlacement(neck, orifice, target(0), 20, sample), 'ok');
  assert.equal(pisaPlacement(neck, orifice, target(30), 20, sample), 'ok');
  assert.equal(pisaPlacement(neck, orifice, target(30.1), 20, sample), 'side');
  assert.equal(pisaPlacement(neck, orifice, target(180), 20, sample), 'side');
  assert.equal(pisaPlacement(neck, orifice, target(0), 20, { ...sample, plaxApex: undefined }), 'side');
  assert.equal(pisaPlacement(neck, orifice, target(0), 20, {
    ...sample, ends: [Structure.MitralAnterior, Structure.LaCavity],
  }), 'side');
});

test('mr-pisa-radius technique accepts valid LV-side PISA across MVP, HFrEF, and HOCM and rejects LA roof, LV apex, and normal heart', () => {
  const spec = getMeasurementSpec('mr-pisa-radius')!;
  const mrCases = ['mvp-primary-mr', 'hfref-severe-mr', 'hocm-sam'] as const;

  for (const caseId of mrCases) {
    const c = loadCaseById(caseId);
    const base = baseInput({ modality: 'color', quality: 'low', rendererBackend: 'procedural' });
    const box = colorBoxForView('a4c', base.settings.depthCm, (base.settings.sectorDeg * Math.PI) / 180);
    const core = new SimulatorCore(c, base);
    try {
      const preset = core.request({ kind: 'canonicalControl', viewId: 'a4c', focus: 'mr' });
      assert.ok(preset?.kind === 'canonicalControl');
      const inp = { ...base, probe: preset.control, color: { ...base.color, ...box, baselineShiftMps: 0.28 } };
      core.setInput(inp);
      for (let i = 0; i < 22; i++) core.step(0.04);

      let hudWithNeck = null as ReturnType<SimulatorCore['step']>;
      for (let off = 0; off > -22; off--) {
        core.setInput({ ...inp, frozen: true, cineOffset: off });
        const h = core.step(0);
        if (h?.mitralNeck && h.phase >= (h.acquisition?.phaseMarks?.ejectionStart ?? 0.08) &&
            h.phase <= (h.acquisition?.phaseMarks?.ejectionEnd ?? 0.4)) {
          hudWithNeck = h;
          break;
        }
      }
      assert.ok(hudWithNeck && hudWithNeck.mitralNeck, `${caseId}: expected systolic frame with visible mitralNeck`);
      const neck = hudWithNeck.mitralNeck;
      const ppc = hudWithNeck.sector.pxPerCm;
      const ox = neck.x - 0.2 * ppc * neck.dx;
      const oy = neck.y - 0.2 * ppc * neck.dy;
      const rPx = 0.7 * ppc;

      // Properly placed PISA caliper on the LV convergence side passes with score = 1
      const good = evaluateCapture(spec, hudWithNeck, 'color', hudWithNeck.acquisition?.phaseMarks ?? null, {
        segment: [
          { x: ox, y: oy },
          { x: ox - neck.dx * rPx, y: oy - neck.dy * rPx },
        ],
      })!;
      assert.equal(good.findings.find((f) => f.code === 'placement')?.level, 'ok', `${caseId}: valid PISA`);
      assert.equal(good.score, 1, `${caseId}: ${JSON.stringify(good.findings)}`);

      // Caliper in LA roof (3 cm downstream into LA) -> invalid placement
      const laRoof = evaluateCapture(spec, hudWithNeck, 'color', hudWithNeck.acquisition?.phaseMarks ?? null, {
        segment: [
          { x: ox + neck.dx * 2.5 * ppc, y: oy + neck.dy * 2.5 * ppc },
          { x: ox + neck.dx * 3.3 * ppc, y: oy + neck.dy * 3.3 * ppc },
        ],
      })!;
      assert.equal(laRoof.findings.find((f) => f.code === 'placement')?.level, 'invalid', `${caseId}: LA roof`);

      // Caliper in LV apex (4 cm upstream into LV) -> invalid placement
      const lvApex = evaluateCapture(spec, hudWithNeck, 'color', hudWithNeck.acquisition?.phaseMarks ?? null, {
        segment: [
          { x: ox - neck.dx * 3.5 * ppc, y: oy - neck.dy * 3.5 * ppc },
          { x: ox - neck.dx * 4.3 * ppc, y: oy - neck.dy * 4.3 * ppc },
        ],
      })!;
      assert.equal(lvApex.findings.find((f) => f.code === 'placement')?.level, 'invalid', `${caseId}: LV apex`);

      // Caliper extending from orifice into LA along jet -> invalid placement
      const intoLa = evaluateCapture(spec, hudWithNeck, 'color', hudWithNeck.acquisition?.phaseMarks ?? null, {
        segment: [
          { x: ox, y: oy },
          { x: ox + neck.dx * rPx, y: oy + neck.dy * rPx },
        ],
      })!;
      assert.equal(intoLa.findings.find((f) => f.code === 'placement')?.level, 'invalid', `${caseId}: into LA`);
    } finally {
      core.dispose();
    }
  }

  // Normal heart (no MR jet): mitralNeck is null -> invalid placement ('unseen')
  const norm = loadCaseById('normal-excellent-window');
  const base = baseInput({ modality: 'color', quality: 'low', rendererBackend: 'procedural' });
  const box = colorBoxForView('a4c', base.settings.depthCm, (base.settings.sectorDeg * Math.PI) / 180);
  const core = new SimulatorCore(norm, base);
  try {
    const preset = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
    assert.ok(preset?.kind === 'canonicalControl');
    const inp = { ...base, probe: preset.control, color: { ...base.color, ...box, baselineShiftMps: 0.28 } };
    core.setInput(inp);
    for (let i = 0; i < 12; i++) core.step(0.032);
    core.setInput({ ...inp, frozen: true, cineOffset: -4 });
    const hud = core.step(0)!;
    assert.equal(hud.mitralNeck, null);
    const ppc = hud.sector.pxPerCm;
    const res = evaluateCapture(spec, hud, 'color', hud.acquisition?.phaseMarks ?? null, {
      segment: [
        { x: hud.sector.apexX, y: hud.sector.apexY + 5 * ppc },
        { x: hud.sector.apexX, y: hud.sector.apexY + 4.3 * ppc },
      ],
    })!;
    assert.equal(res.findings.find((f) => f.code === 'placement')?.level, 'invalid', 'normal heart without MR');
  } finally {
    core.dispose();
  }
});

test('mr-pisa-radius validates PLAX/A3C, invertLR + zoom, and rejects posterior-LA calipers in eccentric MVP PLAX', () => {
  const spec = getMeasurementSpec('mr-pisa-radius')!;
  const configs: {
    caseId: 'mvp-primary-mr' | 'hfref-severe-mr' | 'hocm-sam';
    view: 'plax' | 'a3c';
    invertLR: boolean;
    zoom: number;
  }[] = [
    { caseId: 'mvp-primary-mr', view: 'plax', invertLR: false, zoom: 1 },
    { caseId: 'mvp-primary-mr', view: 'plax', invertLR: true, zoom: 1.6 },
    { caseId: 'mvp-primary-mr', view: 'a3c', invertLR: false, zoom: 1 },
    { caseId: 'hfref-severe-mr', view: 'a3c', invertLR: true, zoom: 1.6 },
    { caseId: 'hocm-sam', view: 'plax', invertLR: false, zoom: 1 },
  ];

  for (const cfg of configs) {
    const c = loadCaseById(cfg.caseId);
    const base = baseInput({ modality: 'color', quality: 'low', rendererBackend: 'procedural' });
    base.settings = { ...base.settings, invertLR: cfg.invertLR, zoom: cfg.zoom };
    const box = colorBoxForView(cfg.view, base.settings.depthCm, (base.settings.sectorDeg * Math.PI) / 180);
    const core = new SimulatorCore(c, base);
    try {
      const preset = core.request({ kind: 'canonicalControl', viewId: cfg.view, focus: 'mr' });
      assert.ok(preset?.kind === 'canonicalControl');
      const inp = { ...base, probe: preset.control, color: { ...base.color, ...box, baselineShiftMps: 0.28 } };
      core.setInput(inp);
      for (let i = 0; i < 22; i++) core.step(0.04);

      let hud: ReturnType<SimulatorCore['step']> = null;
      for (let off = 0; off > -22; off--) {
        core.setInput({ ...inp, frozen: true, cineOffset: off });
        const h = core.step(0);
        if (
          h?.mitralNeck &&
          h.phase >= (h.acquisition?.phaseMarks?.ejectionStart ?? 0.08) &&
          h.phase <= (h.acquisition?.phaseMarks?.ejectionEnd ?? 0.4)
        ) {
          hud = h;
          break;
        }
      }
      const tag = `${cfg.caseId} ${cfg.view} inv=${cfg.invertLR} z=${cfg.zoom}`;
      assert.ok(hud && hud.mitralNeck, `${tag}: expected visible mitralNeck`);
      const frameHud = hud;
      const neck = frameHud.mitralNeck!;
      const ppc = frameHud.sector.pxPerCm;
      const ox = neck.x - 0.2 * ppc * neck.dx;
      const oy = neck.y - 0.2 * ppc * neck.dy;
      const rPx = 0.8 * ppc;

      // Valid ventricular-side PISA passes in both click orders
      const validSegments: [{ x: number; y: number }, { x: number; y: number }][] = [
        [{ x: ox, y: oy }, { x: ox - neck.dx * rPx, y: oy - neck.dy * rPx }],
        [{ x: ox - neck.dx * rPx, y: oy - neck.dy * rPx }, { x: ox, y: oy }],
      ];
      for (const seg of validSegments) {
        const okRes = evaluateCapture(spec, frameHud, 'color', frameHud.acquisition?.phaseMarks ?? null, {
          segment: seg,
        })!;
        assert.equal(okRes.findings.find((f) => f.code === 'placement')?.level, 'ok', `${tag}: valid PISA`);
        assert.equal(okRes.score, 1, `${tag}: ${JSON.stringify(okRes.findings)}`);
      }

      // Adversarial check on MVP PLAX (horizontal eccentric jet): caliper angled 105°–135° downward into posterior LA
      // passes dot-product orientation alone but sits purely in LaCavity/MitralPosterior without entering LvCavity -> invalid!
      if (cfg.caseId === 'mvp-primary-mr' && cfg.view === 'plax' && !cfg.invertLR) {
        for (const deg of [105, 120, 135]) {
          const rad = (deg * Math.PI) / 180;
          const vx = neck.dx * Math.cos(rad) - neck.dy * Math.sin(rad);
          const vy = neck.dx * Math.sin(rad) + neck.dy * Math.cos(rad);
          const bad = evaluateCapture(spec, frameHud, 'color', frameHud.acquisition?.phaseMarks ?? null, {
            segment: [
              { x: ox, y: oy },
              { x: ox + vx * rPx, y: oy + vy * rPx },
            ],
          })!;
          assert.equal(
            bad.findings.find((f) => f.code === 'placement')?.level,
            'invalid',
            `${tag} deg=${deg} posterior LA must be invalid`,
          );
        }
      }
    } finally {
      core.dispose();
    }
  }

  // Defense-in-depth in evaluateTechnique: even if mitralPisaPlacement is 'ok', pure LaCavity segment is rejected
  const pureLa = evaluateTechnique(spec, {
    modality: 'color',
    viewId: 'plax',
    viewScore: 92,
    phase: 0.2,
    phaseMarks: null,
    gate: null,
    mitralPisaPlacement: 'ok',
    segmentStructures: Array<number>(12).fill(Structure.LaCavity),
  });
  assert.equal(pureLa.findings.find((f) => f.code === 'placement')?.level, 'invalid');
});
