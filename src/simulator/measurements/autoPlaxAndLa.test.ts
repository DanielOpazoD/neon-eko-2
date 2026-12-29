import { polygonAreaCm2 } from './autoVolume';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import {
  fractionalShorteningPct,
  lvMassDevereuxG,
  relativeWallThickness,
} from '@/clinical/formulas';
import { segmentStructures } from '@/app/measurementCapture';
import { biplaneVolume, deriveCalculations } from '@/education/report';
import { evaluateTechnique } from '@/education/technique';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { nudgedControl, steerSectorInPlane } from '@/simulator/probe/pose';
import { pixelToPolar } from '@/simulator/renderer/scanConvert';
import { focusLeftAtrium } from '@/simulator/windows/leftAtrialFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  computeAutoPlaxMeasurements,
  extractPlaxLvEsAtTransect,
  extractPlaxLvotDiameter,
  extractPlaxLvTransect,
} from './autoPlax';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { MEASUREMENT_SPECS } from './protocol';
import type { Measurement } from './types';

function specById(id: string) {
  const s = MEASUREMENT_SPECS.find((m) => m.id === id);
  assert.ok(s, `Missing protocol spec for ${id}`);
  return s;
}

function runCoreCine(
  caseId: string | ReturnType<typeof loadCaseById>,
  viewId: string,
  opts?: { depthCm?: number; sectorDeg?: number; steps?: number; stepS?: number; startAtQrs?: boolean; quality?: 'low' | 'high'; present?: boolean },
) {
  const c = typeof caseId === 'string' ? loadCaseById(caseId) : caseId;
  const base = baseInput();
  const init = {
    ...base,
    modality: '2d' as const,
    quality: opts?.quality ?? ('low' as const),
    rendererBackend: 'procedural' as const,
    display: { width: 640, height: 480 },
    settings: {
      ...base.settings,
      ...(opts?.depthCm !== undefined ? { depthCm: opts.depthCm } : {}),
      ...(opts?.sectorDeg !== undefined ? { sectorDeg: opts.sectorDeg } : {}),
    },
  };
  const core = new SimulatorCore(c, init);
  const { heart, thorax } = core.models;
  const ctrl = canonicalControl(getViewTarget(viewId), heart, thorax);
  const inp = { ...init, probe: ctrl };
  core.setInput(inp);
  const steps = opts?.steps ?? 42;
  const stepS = opts?.stepS ?? 0.032;
  const present = opts?.present ?? false;
  if (opts?.startAtQrs) core.step(0, present);
  for (let i = 0; i < steps; i++) core.step(stepS, present);
  return { core, inp, truth: computeGroundTruth(c) };
}

describe('Automatic 2D PLAX linear dimensions & LA volume (Paquete 1)', () => {
  it('computes Devereux LV mass, LVMI, RWT, and FS accurately and surfaces them in deriveCalculations', () => {
    // Classic ASE reference: LVEDD 4.8 cm, IVSd 0.9 cm, LVPWd 0.9 cm, LVESD 3.0 cm, BSA 1.9 m²
    // Devereux: 0.8 * (1.04 * (6.6³ - 4.8³)) + 0.6 = 147.8 g
    const mass = lvMassDevereuxG(4.8, 0.9, 0.9);
    assert.ok(Math.abs(mass - 147.8) < 0.5, `Expected Devereux mass ~147.8 g, got ${mass.toFixed(1)}`);
    assert.ok(Math.abs(relativeWallThickness(4.8, 0.9) - 0.375) < 1e-6);
    assert.ok(Math.abs(fractionalShorteningPct(4.8, 3.0) - 37.5) < 1e-6);

    const mkLin = (id: string, value: number): Measurement => ({
      id,
      measurementId: id,
      kind: 'linear',
      label: id,
      value,
      units: 'cm',
      modality: '2d',
      sourceViewId: 'plax',
      viewScore: 95,
      frameId: 1,
      phase: 0,
      timeS: 0,
      geometry: [
        { x: 100, y: 100 },
        { x: 100, y: 200 },
      ],
      imageQualityScore: 90,
      userAssisted: true,
      referenceGuidelineIds: ['ase-eacvi-chamber-2015'],
      createdAt: '2026-01-01T00:00:00Z',
    });

    const derived = deriveCalculations(
      [mkLin('ivsd', 0.9), mkLin('lv-edd', 4.8), mkLin('lvpwd', 0.9), mkLin('lv-esd', 3.0)],
      1.9,
    );
    const byId = new Map(derived.map((d) => [d.id, d]));
    assert.ok(byId.has('lv-fs'), 'expected lv-fs');
    assert.ok(byId.has('lv-rwt'), 'expected lv-rwt');
    assert.ok(byId.has('lv-mass'), 'expected lv-mass');
    assert.ok(byId.has('lv-mass-index'), 'expected lv-mass-index');
    assert.equal(byId.get('lv-fs')!.value, '38 %');
    assert.equal(byId.get('lv-rwt')!.value, '0.38');
  });

  it('extracts all 7 PLAX linear dimensions accurately with valid technique across normal, HFrEF, HCM, and severe AS', () => {
    const cases = [
      'normal-excellent-window',
      'hfref-severe-mr',
      'hocm-sam',
      'aortic-stenosis-severe',
    ] as const;

    for (const caseId of cases) {
      const { core, inp, truth } = runCoreCine(caseId, 'plax');
      try {
        let resp = core.request({ kind: 'autoPlax' });
        if (resp?.kind === 'autoPlax' && resp.result.ok && resp.result.aorticRootClipped) {
          core.setInput({ ...inp, settings: { ...inp.settings, sectorDeg: 100 } });
          for (let i = 0; i < 42; i++) core.step(0.032, false);
          resp = core.request({ kind: 'autoPlax' });
        }
        assert.ok(
          resp && resp.kind === 'autoPlax' && resp.result.ok,
          `${caseId}: autoPlax should succeed, got ${JSON.stringify(resp)}`,
        );
        const res = resp.result;
        assert.equal(new Set(res.calipers.map(c => c.beatIndex)).size, 1, caseId + ': TD y TS en latidos distintos');
        const byId = new Map(res.calipers.map((c) => [c.measurementId, c]));

        for (const expectedId of [
          'ivsd',
          'lv-edd',
          'lvpwd',
          'lv-esd',
          'lvot-diameter',
          'aortic-root',
          'la-ap',
        ] as const) {
          const cal = byId.get(expectedId);
          assert.ok(cal, `${caseId}: missing PLAX caliper ${expectedId}`);

          // Verify zero invalid technique findings for every committed caliper
          const spec = specById(expectedId);
          const tech = evaluateTechnique(spec, {
            modality: cal.acquisition.modality,
            viewId: cal.viewId,
            viewScore: cal.viewScore,
            phase: cal.phase,
            phaseMarks: cal.acquisition.phaseMarks,
            gate: null,
            segmentStructures: cal.segmentStructures,
            segmentEndsOutside: cal.segmentEndsOutside,
            userAssisted: true,
          });
          const invalids = tech.findings.filter((f) => f.level === 'invalid');
          assert.equal(
            invalids.length,
            0,
            `${caseId}/${expectedId}: invalid technique findings: ${invalids.map((f) => f.message).join('; ')}`,
          );
          // the LVOT and LA AP end on thin walls with blood behind them: correct calipers are on the border
          if (expectedId === 'lvot-diameter' || expectedId === 'la-ap')
            assert.equal(tech.findings.find((f) => f.code === 'edges')?.level, 'ok', `${caseId}/${expectedId}: edges`);
        }

        // the same calipers pulled 0.25 cm into the cavity at each end are still flagged
        for (const id of ['lvot-diameter', 'la-ap'] as const) {
          const cal = byId.get(id)!;
          core.setInput({ ...inp, frozen: true, cineOffset: cal.offset });
          const hud = core.step(0.032)!;
          const len = Math.hypot(cal.bPx.x - cal.aPx.x, cal.bPx.y - cal.aPx.y);
          const k = (0.25 * cal.sector.pxPerCm) / len;
          const at = (t: number) => ({ x: cal.aPx.x + (cal.bPx.x - cal.aPx.x) * t, y: cal.aPx.y + (cal.bPx.y - cal.aPx.y) * t });
          const s = segmentStructures(hud, at(k), at(1 - k));
          const short = evaluateTechnique(specById(id), {
            modality: '2d', viewId: cal.viewId, viewScore: cal.viewScore, phase: cal.phase,
            phaseMarks: cal.acquisition.phaseMarks, gate: null, segmentStructures: s.along, segmentEndsOutside: s.ends,
          });
          assert.equal(short.findings.find((f) => f.code === 'edges')?.level, 'warn', `${caseId}/${id}: short caliper`);
        }

        // Compare every PLAX dimension against case ground truth within clinical ASE tolerances
        const checkTol = (id: keyof typeof expectedTruth, tolPct: number) => {
          const measured = byId.get(id)!.valueCm;
          const target = expectedTruth[id];
          const errPct = (Math.abs(measured - target) / target) * 100;
          assert.ok(
            errPct <= tolPct,
            `${caseId}/${id}: measured ${measured.toFixed(2)} cm vs truth ${target.toFixed(2)} cm (err ${errPct.toFixed(1)}% > ${tolPct}%)`,
          );
        };
        const expectedTruth = {
          ivsd: truth.lv.ivsdCm,
          'lv-edd': truth.lv.eddCm,
          lvpwd: truth.lv.lvpwdCm,
          'lv-esd': truth.lv.esdCm,
          'lvot-diameter': truth.lvot.diameterCm,
          'aortic-root': truth.aorta.sinusCm,
          'la-ap': truth.la.apDiameterCm,
        } as const;

        checkTol('ivsd', 15);
        // the ED line sits PLAX_EDD_Z_CM below the mitral ring, where the truth is taken (was 0.15 cm past the
        // closed coaptation, 2-16 % short)
        checkTol('lv-edd', 6);
        checkTol('lvpwd', 15);
        checkTol('lv-esd', 12);
        checkTol('lvot-diameter', 12);
        checkTol('aortic-root', 10);
        // HFrEF's canonical 2D PLAX slice is anatomically clipped posteriorly by the descending aorta (~3.9 cm vs 4.7 cm 3D AP)
        checkTol('la-ap', caseId === 'hfref-severe-mr' ? 20 : 12);

        // Verify ASE same-orientation rule: IVSd, LVEDD, LVPWd, and LVESD share the exact same perpendicular axis (<= 1° diff)
        const angleOf = (id: 'ivsd' | 'lv-edd' | 'lvpwd' | 'lv-esd') => {
          const cal = byId.get(id)!;
          return (Math.atan2(cal.bPx.y - cal.aPx.y, cal.bPx.x - cal.aPx.x) * 180) / Math.PI;
        };
        const edAng = angleOf('lv-edd');
        for (const id of ['ivsd', 'lvpwd', 'lv-esd'] as const) {
          const diff = Math.abs(angleOf(id) - edAng);
          assert.ok(
            diff <= 1.0,
            `${caseId}: ${id} angle differs from lv-edd by ${diff.toFixed(2)}° (expected strictly parallel)`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('measures the subvalvular blood in HFrEF on the same mesosystolic frame at two sector widths', () => {
    const readings: number[] = [];
    const { core, inp, truth } = runCoreCine('hfref-severe-mr', 'plax', { sectorDeg: 80, steps: 0 });
    try {
      let sessionEpoch = 0;
      for (const sectorDeg of [80, 100]) {
        const curInp = {
          ...inp,
          sessionEpoch: sessionEpoch++,
          frozen: false,
          cineOffset: 0,
          settings: { ...inp.settings, sectorDeg },
        };
        core.setInput(curInp);
        for (let i = 0; i < 42; i++) core.step(0.032, false);
        const result = core.request({ kind: 'autoPlax' });
        assert(result?.kind === 'autoPlax' && result.result.ok);
        const cal = result.result.calipers.find(c => c.measurementId === 'lvot-diameter');
        assert(cal && Math.abs(cal.valueCm / truth.lvot.diameterCm - 1) < 0.08);
        readings.push(cal.valueCm);
        core.setInput({ ...curInp, frozen: true, cineOffset: cal.offset });
        const hud = core.step(0.04);
        assert(hud && hud.phase === cal.phase && hud.beatIndex === cal.beatIndex);
        for (const fraction of [0.08, 0.25, 0.5, 0.75, 0.92]) {
          const x = cal.aPx.x + fraction * (cal.bPx.x - cal.aPx.x);
          const y = cal.aPx.y + fraction * (cal.bPx.y - cal.aPx.y);
          const polar = pixelToPolar(cal.sector, x, y);
          const sample = core.request({ kind: 'probePoint', rCm: polar.rCm, thetaRad: polar.thetaRad });
          assert(sample?.kind === 'probePoint' && sample.point.tissue === Tissue.Blood);
          if (fraction === 0.5) assert(sample.point.rootT !== null && sample.point.rootT < -0.1);
        }
        const { structure, polar } = hud;
        const native = extractPlaxLvotDiameter(structure, polar);
        assert(native && Math.abs(native.lengthCm - cal.valueCm) < 1e-6);
        for (const [lumen, wall] of [[5, 50], [20, 125], [65, 245], [140, 255]] as const) {
          const gain = Uint8ClampedArray.from(structure, s => s === Structure.Lvot || s === Structure.LvCavity ? lumen : wall);
          assert.deepEqual(extractPlaxLvotDiameter(structure, polar, gain), native);
        }
        assert.equal(extractPlaxLvotDiameter(structure, polar, new Uint8ClampedArray(structure.length).fill(255)), null);
        const absent = Uint8Array.from(structure, s => s === Structure.AorticValve ? Structure.AorticRoot : s);
        assert.equal(extractPlaxLvotDiameter(absent, polar), null);
        const midDepth = (native.a.y + native.b.y) / 2;
        const oneCusp = Uint8Array.from(structure, (s, index) => {
          if (s !== Structure.AorticValve) return s;
          const theta = ((Math.floor(index / polar.samples) + 0.5) / polar.lines - 0.5) * polar.sectorRad;
          const radius = ((index % polar.samples) + 0.5) * polar.depthCm / polar.samples;
          return radius * Math.cos(theta) > midDepth ? s : Structure.AorticRoot;
        });
        assert(oneCusp.includes(Structure.AorticValve));
        assert.equal(extractPlaxLvotDiameter(oneCusp, polar), null);
        const anonymous = Uint8Array.from(structure, s => s === Structure.Lvot ? Structure.LvCavity : s);
        assert.equal(extractPlaxLvotDiameter(anonymous, polar), null);
      }
    } finally {
      core.dispose();
    }
    assert(Math.max(...readings) - Math.min(...readings) < 0.08);
  });

  it('withholds an eccentric TSVI chord after a measured fan and reacquires the current diameter on return', () => {
    const { core, inp } = runCoreCine('pericardial-effusion-tamponade', 'plax', {sectorDeg:100, steps:39, stepS:1/15});
    const read = () => {
      const answer = core.request({kind:'autoPlax'});
      assert(answer?.kind === 'autoPlax' && answer.result.ok);
      return answer.result;
    };
    const acquire = (tilt: number, count: number, session = 0) => {
      core.setInput({...inp, sessionEpoch:session, probe:nudgedControl(inp.probe,tilt,0)});
      for (let i = 0; i < count; i++) core.step(1 / 15, false);
    };
    try {
      const centre = read();
      assert.equal(centre.lvotSweep?.status, 'single');
      const original = centre.calipers.find(c => c.measurementId === 'lvot-diameter')!;
      acquire(3, 37);
      const chord = read();
      assert.equal(chord.lvotLimit, 'eccentric');
      assert((chord.lvotSweep?.cut.beats ?? 0) >= 2 && (chord.lvotSweep?.wider?.beats ?? 0) >= 2);
      assert(!chord.calipers.some(c => c.measurementId === 'lvot-diameter'));
      assert(chord.calipers.some(c => c.measurementId === 'lv-edd'));
      acquire(0, 37);
      const returned = read();
      assert.equal(returned.lvotSweep?.status, 'partial');
      const restored = returned.calipers.find(c => c.measurementId === 'lvot-diameter')!;
      assert(restored.frameId > original.frameId && Math.abs(restored.valueCm - original.valueCm) < 0.13);
      acquire(3, 37, 1);
      const isolated = read();
      assert.equal(isolated.lvotSweep?.status, 'single');
      assert(isolated.calipers.some(c => c.measurementId === 'lvot-diameter'));
    } finally {
      core.dispose();
    }
  });

  it('withholds the root at a cut sector edge and recovers both walls on a newly acquired wide beat', () => {
    const { core, inp, truth } = runCoreCine('normal-excellent-window', 'plax', { sectorDeg: 80 });
    try {
      const narrow = core.request({ kind: 'autoPlax' });
      assert(narrow?.kind === 'autoPlax' && narrow.result.ok);
      assert.equal(narrow.result.aorticRootClipped, true);
      assert(!narrow.result.calipers.some(c => c.measurementId === 'aortic-root'));
      assert(narrow.result.calipers.some(c => c.measurementId === 'lv-edd'));

      core.setInput({ ...inp, settings: { ...inp.settings, sectorDeg: 100 } });
      core.step(0.032, false);
      const early = core.request({ kind: 'autoPlax' });
      assert(early?.kind === 'autoPlax' && !early.result.ok);
      assert.equal(early.result.reason, 'incomplete-cycle');

      for (let i = 0; i < 42; i++) core.step(0.032, false);
      const wide = core.request({ kind: 'autoPlax' });
      assert(wide?.kind === 'autoPlax' && wide.result.ok);
      assert(!wide.result.aorticRootClipped);
      const root = wide.result.calipers.find(c => c.measurementId === 'aortic-root');
      assert(root && Math.abs(root.valueCm - truth.aorta.sinusCm) <= 0.1 * truth.aorta.sinusCm);
      assert.equal(new Set(wide.result.calipers.map(c => c.beatIndex)).size, 1);
    } finally {
      core.dispose();
    }
  });

  it('tracks annular descent, continues past a mitral hinge and withholds an unsupported ventricular chord', () => {
    const spec = { lines: 181, samples: 400, depthCm: 12, sectorRad: 1.4 };
    const transect = { ox: 0.85, oy: 6, uLv: { ux: 1, uy: 0 }, pLv: { px: 0, py: 1 } };
    function image(border: 'muscle' | 'hinge' | 'absent') {
      const data = new Uint8Array(spec.lines * spec.samples);
      for (let i = 0; i < spec.lines; i++) for (let j = 0; j < spec.samples; j++) {
        const theta = ((i + 0.5) / spec.lines - 0.5) * spec.sectorRad;
        const r = (j + 0.5) * spec.depthCm / spec.samples;
        const x = r * Math.sin(theta), y = r * Math.cos(theta);
        if (x < -3 || x > 1.7 || y < 3 || y > 9) continue;
        let tissue = y < 4 ? Structure.LvWallSeptal : y < 8 ? Structure.LvCavity : Structure.LvWallLateral;
        if (border === 'muscle' && x > 1.4 && y > 4.4 && y < 7.6) tissue = Structure.MitralAnnulus;
        if ((border === 'absent' || (border === 'hinge' && x > -0.3)) && y >= 6.5) {
          // A single check 1.2 mm beyond the short chord encounters lateral-wall tissue.
          tissue = y < 6.55 ? Structure.MitralAnnulus : y < 6.69 ? Structure.LvWallLateral : Structure.LaCavity;
        }
        data[i * spec.samples + j] = tissue;
      }
      return data;
    }
    const muscle = image('muscle');
    const fixed = extractPlaxLvEsAtTransect(muscle, spec, transect);
    const moving = extractPlaxLvEsAtTransect(muscle, spec, { ...transect, edAnnulusCm: 2.5 });
    assert(fixed && moving && fixed.a.x - moving.a.x > 0.65 && fixed.a.x - moving.a.x < 1.25);
    const measured = extractPlaxLvEsAtTransect(image('hinge'), spec, transect);
    assert(measured && measured.a.x < -0.3 && Math.abs(measured.lengthCm - 4) <= 0.08);
    assert.equal(extractPlaxLvEsAtTransect(image('absent'), spec, transect), null);
  });

  it('keeps the ventricular transect fixed when only the visible left atrium changes', () => {
    const { core, inp } = runCoreCine('aortic-regurgitation-severe', 'plax');
    try {
      const result = core.request({ kind: 'autoPlax' });
      assert(result?.kind === 'autoPlax' && result.result.ok);
      core.setInput({ ...inp, frozen: true, cineOffset: result.result.edOffset, needStructure: true });
      const frame = core.step(0);
      assert(frame?.structure);
      const { polar: spec, structure } = frame;
      const before = extractPlaxLvTransect(structure, spec, true);
      assert(before?.transect && before.cavity);
      const depths: number[] = [];
      structure.forEach((v, i) => { if (v === Structure.LaCavity) depths.push(i % spec.samples); });
      depths.sort((a, b) => a - b);
      const median = depths[Math.floor(depths.length / 2)]!;
      const smallerAtrium = structure.map((v, i) =>
        v === Structure.LaCavity && i % spec.samples > median ? Structure.LaWall : v);
      assert.notDeepEqual(smallerAtrium, structure);
      assert.deepEqual(extractPlaxLvTransect(smallerAtrium, spec, true), before);
    } finally { core.dispose(); }
  });

  it('uses the last systolic frame before mitral opening when the next, closer frame already shows filling', () => {
    const { core } = runCoreCine('hfref-severe-mr', 'plax', { steps: 0, startAtQrs: true });
    try {
      let measured = 0;
      for (let i = 1; i <= 50; i++) {
        core.step(1 / 15, false);
        if (i < 20 || i % 3) continue;
        const reply = core.request({ kind: 'autoPlax' });
        assert(reply?.kind === 'autoPlax' && reply.result.ok);
        const c = reply.result.calipers.find(cal => cal.measurementId === 'lv-esd');
        assert(c && c.phase <= c.acquisition.phaseMarks.mitralOpen);
        measured++;
      }
      assert.equal(measured, 10);
    } finally { core.dispose(); }
  });

  it('takes the PLAX diameters from one irregular RR interval and its own ejection markers', () => {
    const { core } = runCoreCine(makeAfTestCase(), 'plax', { steps: 80, stepS: 0.035 });
    try {
      const reply = core.request({ kind: 'autoPlax' });
      assert(reply?.kind === 'autoPlax' && reply.result.ok);
      const { calipers } = reply.result;
      assert.equal(new Set(calipers.map(c => c.beatIndex)).size, 1);
      assert.equal(new Set(calipers.map(c => c.rrS)).size, 1);
      assert.deepEqual(new Set(calipers.map(c => c.phaseBucket)), new Set(['ed', 'mid-systole', 'es']));
      for (const c of calipers) {
        const marks = c.acquisition.phaseMarks;
        const target = c.phaseBucket === 'ed' ? 0 : c.measurementId === 'la-ap' ? marks.mitralOpen : c.phaseBucket === 'es' ? marks.endSystole
          : marks.ejectionStart + 0.42 * (marks.ejectionEnd - marks.ejectionStart);
        assert.ok(Math.abs(c.phase - target) <= 0.1);
      }
    } finally { core.dispose(); }
  });

  it('rejects autoPlax cleanly on A4C and on non-2D Doppler modalities', () => {
    const { core, inp } = runCoreCine('normal-excellent-window', 'a4c');
    try {
      const a4cRes = core.request({ kind: 'autoPlax' });
      assert.ok(a4cRes && a4cRes.kind === 'autoPlax' && !a4cRes.result.ok);
      assert.equal(a4cRes.result.reason, 'not-plax');

      core.setInput({ ...inp, modality: 'pw' });
      core.step(0.04, false);
      const pwRes = core.request({ kind: 'autoPlax' });
      assert.ok(pwRes && pwRes.kind === 'autoPlax' && !pwRes.result.ok);
      assert.equal(pwRes.result.reason, 'wrong-modality');
    } finally {
      core.dispose();
    }
  });

  it('measures both atria at the held angle when a slightly earlier tilt has the closest valve phase', () => {
    const { core, inp } = runCoreCine('normal-excellent-window', 'a4c', { depthCm: 18, sectorDeg: 100, steps: 0 });
    const acquire = (tilt: number, frames: number) => {
      core.setInput({ ...inp, probe: nudgedControl(inp.probe, tilt, 0) });
      for (let i = 0; i < frames; i++) core.step(1 / 15, false);
    };
    try {
      acquire(0, 43);
      acquire(4, 39);
      for (let angle = 4; angle > -4; angle--) acquire(angle, 1);
      acquire(-4, 39);
      for (const kind of ['autoLaVolume', 'autoRaArea'] as const) {
        const reply = core.request({ kind });
        assert((reply?.kind === 'autoLaVolume' || reply?.kind === 'autoRaArea') && reply.result.ok);
        assert.deepEqual(reply.result.acquisition.probe, nudgedControl(inp.probe, -4, 0));
      }
    } finally {
      core.dispose();
    }
  });

  it('traces end-systolic LA volume & biplane LAVI in LA-focused A4C and A2C planes in every case', () => {
    // The one-click LA volume re-aims the LV presets at the LA (canonicalControl focus 'la'); on the presets the biplane
    // LAVI read 8–25 % low, HOCM 33.1 for 36.8 mL/m², under the 34 cut-off.
    const stepThroughMitralOpen = (core: SimulatorCore) => {
      const opening = core.phaseMarks().mitralOpen;
      const rrS = core.models.tables.rrS;
      let dPhase = (((opening - core.currentPhase) % 1) + 1) % 1;
      if (dPhase < 0.04) dPhase += 1;
      while (dPhase > 0.12) {
        const dt = Math.max(0.032, Math.min(0.1, (dPhase - 0.08) * rrS));
        core.step(dt, false);
        dPhase -= dt / rrS;
      }
      const fineDt = Math.min(0.04, 0.045 * rrS);
      while (dPhase > -0.02) {
        core.step(fineDt, false);
        dPhase -= fineDt / rrS;
      }
    };
    const cases = CASE_INPUTS.map((c) => ({ id: c.id, depthCm: c.id === 'normal-excellent-window' ? 16 : 18 }));
    assert.equal(cases.length, 11);

    for (const { id: caseId, depthCm } of cases) {
      const run = runCoreCine(caseId, 'a4c', { depthCm, steps: 0 });
      try {
        const { heart, thorax } = run.core.models;
        const acquireLaView = (viewId: 'a4c' | 'a2c') => {
          const baseProbe = canonicalControl(getViewTarget(viewId), heart, thorax);
          const aim = run.core.request({ kind: 'canonicalControl', viewId, focus: 'la' });
          assert(aim?.kind === 'canonicalControl');
          // A4C: tilt within ±6° plus at most ±4° of turn; A2C: a turn of at most ±8°.
          const tilt = aim.control.tiltDeg - baseProbe.tiltDeg;
          const turn = ((aim.control.rotationDeg - baseProbe.rotationDeg + 540) % 360) - 180;
          assert(Math.abs(tilt) <= (viewId === 'a4c' ? 6 : 0) && Math.abs(turn) <= (viewId === 'a4c' ? 4 : 8),
            `${caseId} ${viewId}: LA focus moved tilt ${tilt}°, turn ${turn}°`);
          run.core.setInput({ ...run.inp, probe: aim.control });
          stepThroughMitralOpen(run.core);
          return run.core.request({ kind: 'autoLaVolume' });
        };

        const r4 = acquireLaView('a4c');
        const r2 = acquireLaView('a2c');
        assert.ok(
          r4 && r4.kind === 'autoLaVolume' && r4.result.ok,
          `${caseId} A4C: autoLaVolume should succeed, got ${JSON.stringify(r4)}`,
        );
        assert.ok(
          r2 && r2.kind === 'autoLaVolume' && r2.result.ok,
          `${caseId} A2C: autoLaVolume should succeed, got ${JSON.stringify(r2)}`,
        );

        const spec = specById('la-volume');
        for (const [planeName, res] of [
          ['a4c', r4.result],
          ['a2c', r2.result],
        ] as const) {
          const opening = res.acquisition.phaseMarks!.mitralOpen;
          assert.ok(res.phase <= opening && opening - res.phase < 0.06,
            `${caseId}/${planeName}: selected ${res.phase}, mitral opening ${opening}`);
          assert.equal(res.viewId, planeName, `${caseId}: the LA-focused plane still reads as ${planeName}`);
          const tech = evaluateTechnique(spec, {
            modality: res.acquisition.modality,
            viewId: res.viewId,
            viewScore: res.viewScore,
            phase: res.phase,
            phaseMarks: res.acquisition.phaseMarks,
            gate: null,
            segmentStructures: res.interiorStructures,
            cutByDepth: res.cutByDepth,
            userAssisted: true,
          });
          const invalids = tech.findings.filter((f) => f.level === 'invalid');
          assert.equal(
            invalids.length,
            0,
            `${caseId}/${planeName} LA: invalid technique findings: ${invalids.map((f) => f.message).join('; ')}`,
          );
        }

        const mkLa = (view: 'a4c' | 'a2c', res: typeof r4.result): Measurement => ({
          id: `la-${view}`,
          measurementId: 'la-volume',
          kind: 'volume',
          label: 'Volumen de AI',
          value: res.volumeMl,
          units: 'mL',
          modality: '2d',
          sourceViewId: view,
          viewScore: res.viewScore ?? 95,
          frameId: res.frameId,
          phase: res.phase,
          timeS: res.timeS,
          geometry: res.contourPx,
          captureSector: res.sector,
          derived: { areaCm2: res.areaCm2, longAxisCm: res.longAxisCm },
          imageQualityScore: res.gainScore ?? 90,
          userAssisted: true,
          referenceGuidelineIds: ['ase-eacvi-chamber-2015'],
          createdAt: '2026-01-01T00:00:00Z',
        });

        const ms = [mkLa('a4c', r4.result), mkLa('a2c', r2.result)];
        const bi = biplaneVolume(ms, 'la-volume');
        assert.ok(bi, `${caseId}: biplane LA volume should compute from auto A4C + A2C contours`);

        const truth = run.truth;
        const lavi = bi.volumeMl / truth.bsaM2;
        const errPct = (100 * (lavi - truth.la.volumeIndexMlM2)) / truth.la.volumeIndexMlM2;
        const detail = `${caseId}: biplane LAVI ${lavi.toFixed(1)} mL/m² (A4C ${r4.result.volumeMl.toFixed(1)}, ` +
          `A2C ${r2.result.volumeMl.toFixed(1)} mL) vs truth ${truth.la.volumeIndexMlM2.toFixed(1)} (err ${errPct.toFixed(1)}%)`;
        assert.ok(Math.abs(errPct) <= 12, detail);
        // The 34 mL/m² cut-off decides «AI dilatada»: HOCM (truth 36.8) must reach it. AR (truth 32.2) is a regression
        // guard for the A2C turn: it stays below at +8° and crosses at +12–16°.
        assert.equal(lavi > 34, truth.la.volumeIndexMlM2 > 34, detail);

        const derived = deriveCalculations(ms, run.truth.bsaM2);
        assert.ok(derived.some((d) => d.id === 'la-volume-biplane'));
        assert.ok(derived.some((d) => d.id === 'la-volume-index'));
      } finally {
        run.core.dispose();
      }
    }
  });

  it('turns the A2C toward the LA only while the plane still reads as an A2C', () => {
    const { heart, thorax, tables } = buildCaseModels(loadCaseById('hocm-sam'), REST_PATIENT);
    const pose = computeHeartPose(heart, cycleStateAt(tables, (tables.timings.mitralOpenS - 0.004) / tables.rrS));
    const base = canonicalControl(getViewTarget('a2c'), heart, thorax);
    const turnFor = (score: (turn: number) => number, key: string) => {
      const control = focusLeftAtrium(base, heart, thorax, heart, 'a2c',
        () => (x, y, z, q) => classifyHeart(heart, pose, x, y, z, q),
        (c) => score(c.rotationDeg - base.rotationDeg), key);
      return control.rotationDeg - base.rotationDeg;
    };
    // The LA grows with the turn toward A3C: the ±8° cap, or the first turn scoring under 65, sets the plane.
    assert.equal(turnFor((turn) => 87 - 2.5 * Math.abs(turn), 'strong'), 8);
    assert.equal(turnFor((turn) => 75 - 2.5 * Math.abs(turn), 'weak'), 4);
    assert.equal(turnFor((turn) => (turn === 4 ? 60 : 80), 'dip'), 2);
    assert.equal(turnFor(() => 60, 'poor'), 0);
  });

  it('withholds a partial LA, then measures the visible polygon on the deeper acquisition', () => {
    const { core, inp } = runCoreCine('hfref-severe-mr', 'a4c', { depthCm: 16 });
    try {
      const clipped = core.request({ kind: 'autoLaVolume' });
      assert(clipped?.kind === 'autoLaVolume' && !clipped.result.ok);
      assert.equal(clipped.result.reason, 'insufficient-depth');
      core.setInput({ ...inp, settings: { ...inp.settings, depthCm: 18 } });
      for (let i = 0; i < 24; i++) core.step(0.045, false);
      const full = core.request({ kind: 'autoLaVolume' });
      assert(full?.kind === 'autoLaVolume' && full.result.ok);
      const r = full.result;
      assert.equal(r.acquisition.settings.depthCm, 18);
      assert(r.areaCm2 > 24 && r.areaCm2 < 27);
      assert(Math.abs(polygonAreaCm2(r.contourPx, r.sector.pxPerCm) - r.areaCm2) < 1e-6);
      core.setInput({ ...inp, frozen: true, settings: { ...inp.settings, depthCm: 18, zoom: 2 } });
      core.step(0.04);
      const cropped = core.request({ kind: 'autoLaVolume' });
      assert(cropped?.kind === 'autoLaVolume' && !cropped.result.ok);
      assert.equal(cropped.result.reason, 'display-clipped');

      // Return to a depth used earlier without reacquiring ES there.
      core.setInput(inp);
      let shallow = core.step(0.07);
      for (let i = 0; i < 20 && (!shallow || shallow.phase < 0.60 || shallow.phase > 0.76); i++) {
        shallow = core.step(0.07);
      }
      assert(shallow?.polar.depthCm === 16 && shallow.phase >= 0.60 && shallow.phase <= 0.76);
      core.setInput({ ...inp, settings: { ...inp.settings, depthCm: 18 } });
      const returned = core.step(0.07);
      assert(returned?.polar.depthCm === 18 && returned.phase > 0.65);
      const history = core.request({ kind: 'autoLaVolume' });
      assert(history?.kind === 'autoLaVolume' && !history.result.ok);
      assert.equal(history.result.reason, 'incomplete-cycle');
    } finally {
      core.dispose();
    }
  });

  it('rejects autoLaVolume cleanly on PLAX and CW modality', () => {
    const { core, inp } = runCoreCine('normal-excellent-window', 'plax');
    try {
      const plaxRes = core.request({ kind: 'autoLaVolume' });
      assert.ok(plaxRes && plaxRes.kind === 'autoLaVolume' && !plaxRes.result.ok);
      assert.equal(plaxRes.result.reason, 'chamber-not-visible');

      core.setInput({ ...inp, modality: 'cw' });
      core.step(0.04, false);
      const cwRes = core.request({ kind: 'autoLaVolume' });
      assert.ok(cwRes && cwRes.kind === 'autoLaVolume' && !cwRes.result.ok);
      assert.equal(cwRes.result.reason, 'wrong-modality');
    } finally {
      core.dispose();
    }
  });

  it('selects closed-mitral ED and avoids false phase warnings in tamponade at 20 Hz and 31.25 Hz', () => {
    for (const { steps, stepS, label } of [
      { steps: 42, stepS: 0.032, label: '31.25Hz' },
      { steps: 50, stepS: 0.05, label: '20Hz' },
    ]) {
      const { core } = runCoreCine('pericardial-effusion-tamponade', 'plax', {
        sectorDeg: 100,
        steps,
        stepS,
      });
      try {
        const resp = core.request({ kind: 'autoPlax' });
        assert.ok(resp?.kind === 'autoPlax' && resp.result.ok, `${label}: autoPlax should succeed`);
        assert.equal(
          new Set(resp.result.calipers.map((c) => c.beatIndex)).size,
          1,
          `${label}: unified cycle beatIndex`,
        );
        for (const cal of resp.result.calipers) {
          const tech = evaluateTechnique(specById(cal.measurementId), {
            modality: cal.acquisition.modality,
            viewId: cal.viewId,
            viewScore: cal.viewScore,
            phase: cal.phase,
            phaseMarks: cal.acquisition.phaseMarks,
            gate: null,
            segmentStructures: cal.segmentStructures,
            segmentEndsOutside: cal.segmentEndsOutside,
            userAssisted: true,
          });
          assert.equal(
            tech.findings.find((f) => f.code === 'phase')?.level,
            'ok',
            `${label} ${cal.measurementId} phase=${cal.phase.toFixed(3)}`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('re-running frozen autoPlax preserves ED and distinguishes legacy pre-QRS closure from wrapped A waves', () => {
    const { core, inp } = runCoreCine('pericardial-effusion-tamponade', 'plax', {
      sectorDeg: 100,
      steps: 42,
      stepS: 0.032,
    });
    try {
      const live = core.request({ kind: 'autoPlax' });
      assert.ok(live?.kind === 'autoPlax' && live.result.ok);
      const edCal = live.result.calipers.find((c) => c.phaseBucket === 'ed')!;
      assert.ok(edCal.phase <= 0.05, `expected QRS ED frame, got phase=${edCal.phase}`);

      // Freeze directly on the QRS ED frame (as commitAutoPlax does via jumpCinePhase('ed', edFrameId))
      core.setInput({ ...inp, frozen: true, cineOffset: live.result.edOffset });
      core.step(0);
      const rerun = core.request({ kind: 'autoPlax' });
      assert.ok(rerun?.kind === 'autoPlax' && rerun.result.ok, 'frozen rerun on QRS ED must succeed');
      assert.equal(rerun.result.edFrameId, live.result.edFrameId);
      assert.equal(rerun.result.esFrameId, live.result.esFrameId);
      assert.equal(new Set(rerun.result.calipers.map((c) => c.beatIndex)).size, 1);

      // Synthetic cine starting directly at the pre-QRS frame of beat 1 with only beat 2 complete (no beat 1 ES)
      const cine = (core as unknown as { cine: CineBuffer }).cine;
      const edFrame = cine.select(live.result.edOffset)!;
      const esCal = live.result.calipers.find((c) => c.phaseBucket === 'es')!;
      const midCal = live.result.calipers.find((c) => c.phaseBucket === 'mid-systole')!;
      const midFrame = cine.select(midCal.offset)!;
      const esFrame = cine.select(esCal.offset)!;
      // Older studies placed MVC 4 ms before QRS, so phase 0.997
      // legitimately falls in the next beat's ED window.
      const marks = edFrame.acquisition.phaseMarks;
      const legacyMarks = { ...marks, aEnd: 1 - 0.004 / edFrame.rrS, mitralClose: undefined };
      const legacyEd = { ...edFrame, acquisition: { ...edFrame.acquisition, phaseMarks: legacyMarks } };
      const onlyNext: CineFrame[] = [
        { ...legacyEd, frameId: 101, beatIndex: 1, phase: 0.997, timeS: 0.54 } as CineFrame,
        { ...midFrame, frameId: 102, beatIndex: 2, timeS: 0.68 } as CineFrame,
        { ...esFrame, frameId: 103, beatIndex: 2, timeS: 0.78 } as CineFrame,
      ];
      const mkMock = (frames: CineFrame[]) =>
        ({
          length: frames.length,
          newest: frames[frames.length - 1],
          select: (offset: number) => frames[frames.length - 1 + offset],
          findFrameOffset: (frameId: number) => {
            const idx = frames.findIndex((f) => f.frameId === frameId);
            return idx >= 0 ? { offset: idx - (frames.length - 1) } : null;
          },
        }) as unknown as CineBuffer;
      const nextRes = computeAutoPlaxMeasurements(
        mkMock(onlyNext),
        onlyNext[0]!,
        edFrame.acquisition.phaseMarks,
        { width: 640, height: 480 },
        { invertLR: false, zoom: 1 },
        true,
      );
      assert.ok(nextRes.ok, `frozen pre-QRS with only beat+1 complete must succeed: ${JSON.stringify(nextRes)}`);
      assert.equal(nextRes.calipers[0]!.beatIndex, 2);

      // On a current beat the same pre-QRS phase is still on the A
      // descent. Its MVC frame pairs with that beat's own systole.
      const current = [{ ...onlyNext[0]!, acquisition: edFrame.acquisition }, ...onlyNext.slice(1)];
      const frozen = (frames: CineFrame[]) => computeAutoPlaxMeasurements(
        mkMock(frames), frames[0]!, marks, { width: 640, height: 480 }, { invertLR: false, zoom: 1 }, true,
      );
      const before = frozen(current);
      assert.ok(!before.ok && before.reason === 'incomplete-cycle');
      assert.ok(marks.aEnd > 1 && marks.mitralClose != null);
      const closed = frozen([{ ...current[0]!, beatIndex: 2, phase: marks.mitralClose, timeS: 0.58 }, ...current.slice(1)]);
      assert.ok(closed.ok);
      assert.equal(closed.edFrameId, 101);
      assert.equal(closed.calipers[0]!.beatIndex, 2);

      const openMitral = [{ ...onlyNext[0]!, phase: 0.97 }, ...onlyNext.slice(1)];
      const invalid = computeAutoPlaxMeasurements(
        mkMock(openMitral), openMitral[0]!, edFrame.acquisition.phaseMarks,
        { width: 640, height: 480 }, { invertLR: false, zoom: 1 }, true,
      );
      assert.ok(!invalid.ok && invalid.reason === 'incomplete-cycle');

      // Fallback: when displayed is pre-QRS of beat 1 and beat 2 has no ES yet, fall back to complete beat 1
      const onlyPrev: CineFrame[] = [
        { ...edFrame, frameId: 201, beatIndex: 1, phase: 0.01, timeS: 0.01 } as CineFrame,
        { ...midFrame, frameId: 202, beatIndex: 1, timeS: 0.14 } as CineFrame,
        { ...esFrame, frameId: 203, beatIndex: 1, timeS: 0.24 } as CineFrame,
        { ...legacyEd, frameId: 204, beatIndex: 1, phase: 0.997, timeS: 0.54 } as CineFrame,
      ];
      const prevRes = computeAutoPlaxMeasurements(
        mkMock(onlyPrev),
        onlyPrev[3]!,
        edFrame.acquisition.phaseMarks,
        { width: 640, height: 480 },
        { invertLR: false, zoom: 1 },
        true,
      );
      assert.ok(prevRes.ok, `frozen pre-QRS fallback to beat 1 must succeed: ${JSON.stringify(prevRes)}`);
      assert.equal(prevRes.calipers[0]!.beatIndex, 1);
    } finally {
      core.dispose();
    }
  });

  it('extractPlaxLaAp improves Rodero, MVP, and AF without causing false-positive dilation in normal, AR, RWMA, or HIGH tamponade', async () => {
    const checkAnalytic = (
      def: ReturnType<typeof loadCaseById>,
      label: string,
      pred: (v: number) => boolean,
      opts?: { sectorDeg?: number; quality?: 'low' | 'high'; steps?: number; stepS?: number; startAtQrs?: boolean },
    ) => {
      const { core } = runCoreCine(def, 'plax', {
        sectorDeg: opts?.sectorDeg ?? 100,
        quality: opts?.quality ?? 'low',
        steps: opts?.steps,
        stepS: opts?.stepS,
        // A slow high-quality sweep can step over the entire first ED window.
        startAtQrs: opts?.startAtQrs ?? opts?.quality === 'high',
      });
      try {
        const resp = core.request({ kind: 'autoPlax' });
        assert.ok(resp?.kind === 'autoPlax' && resp.result.ok, label);
        const la = resp.result.calipers.find((c) => c.measurementId === 'la-ap');
        assert.ok(la, `${label}: missing la-ap`);
        assert.ok(pred(la.valueCm), `${label}: unexpected la-ap=${la.valueCm.toFixed(2)} cm`);
      } finally {
        core.dispose();
      }
    };
    checkAnalytic(loadCaseById('mvp-primary-mr'), 'mvp-primary-mr', (v) => v >= 3.85 && v <= 4.7, { steps: 26, stepS: 0.04, startAtQrs: true });
    checkAnalytic(makeAfTestCase(), 'fixture-af-diastolic', (v) => v > 3.85 && v <= 4.8);
    checkAnalytic(loadCaseById('normal-excellent-window'), 'normal', (v) => v <= 4.0, { steps: 26, stepS: 0.04, startAtQrs: true });
    checkAnalytic(loadCaseById('aortic-regurgitation-severe'), 'ar', (v) => v <= 4.0, { steps: 26, stepS: 0.04, startAtQrs: true });
    checkAnalytic(loadCaseById('inferior-rwma'), 'inferior-rwma', (v) => v <= 4.0, { steps: 26, stepS: 0.04, startAtQrs: true });
    // Regression guard: tamponade must remain normal (<= 4.00 cm) in HIGH quality at both 80° and 100°
    checkAnalytic(
      loadCaseById('pericardial-effusion-tamponade'),
      'tamponade-high-80',
      (v) => v <= 4.0,
      { quality: 'high', sectorDeg: 80, steps: 18, stepS: 0.035 },
    );
    checkAnalytic(
      loadCaseById('pericardial-effusion-tamponade'),
      'tamponade-high-100',
      (v) => v <= 4.0,
      { quality: 'high', sectorDeg: 100, steps: 18, stepS: 0.035 },
    );
    checkAnalytic(
      loadCaseById('pericardial-effusion-tamponade'),
      'tamponade-low-100',
      (v) => v <= 4.0,
      { quality: 'low', sectorDeg: 100, steps: 18, stepS: 0.035, startAtQrs: true },
    );
  });
});
