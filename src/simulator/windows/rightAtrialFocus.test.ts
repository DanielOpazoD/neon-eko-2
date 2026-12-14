import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { evaluateTechnique } from '@/education/technique';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { beamFrameFromPose, nudgedControl, poseFromControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { analyzeView } from '@/simulator/view-recognition/viewQuality';
import {
  apicalForeshorteningDeg,
  focusAnalyticRightVentricle,
  focusRightAtrium,
  focusRightVentricle,
  MAX_FOCUS_FORESHORTENING_DEG,
} from './rightAtrialFocus';
import { apexForeshortened, getViewTarget } from './viewDefinitions';
import { canonicalControl } from './viewTargets';

describe('Right-heart automatic apical focusing (foreshortening & rotation guards)', () => {
  it('computes apicalForeshorteningDeg identically to viewQuality.ts across canonical and nudged poses', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const base = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
    const pose = computeHeartPose(heart, cycleStateAt(tables, 0));
    const settings = { ...DEFAULT_ACQUISITION };
    const spec = polarSpecFor(settings, 'low');
    const frame = allocPolarFrame(spec);
    const physics = scenePhysicsFor(c, settings);
    const rdr = new ProceduralSliceRenderer();

    for (const [tilt, rot] of [
      [0, 0],
      [-4, 6],
      [6, -8],
      [-10, 12],
    ] as const) {
      const ctrl = nudgedControl(base, tilt, rot);
      const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
      rdr.render({ heart, thorax, heartPose: pose, physics }, beam, spec, 0, frame);
      const va = analyzeView({
        heart,
        thorax,
        control: ctrl,
        beam,
        frame,
        display: null,
        settings,
        heartPose: pose,
        windowAttenuation: physics.windowAttenuation,
      });
      const f = apicalForeshorteningDeg(heart, thorax, ctrl);
      assert.ok(
        Math.abs(f - va.foreshorteningDeg) < 1e-6,
        `tilt=${tilt} rot=${rot}: helper ${f} vs viewQuality ${va.foreshorteningDeg}`,
      );
    }
  });

  it('keeps RV and RA apical focus <= 14 deg foreshortening (0/10 > 15 deg) and bounded rotation across all 10 analytic cases', () => {
    for (const ci of CASE_INPUTS) {
      const c = loadCaseById(ci.id);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const base = canonicalControl(getViewTarget('rv-focused'), heart, thorax);

      const rv = focusAnalyticRightVentricle(base, heart, thorax, tables);
      const rvF = apicalForeshorteningDeg(heart, thorax, rv);
      assert.ok(
        rvF <= MAX_FOCUS_FORESHORTENING_DEG,
        `${ci.id}: RV focus foreshortening ${rvF.toFixed(1)}° > ${MAX_FOCUS_FORESHORTENING_DEG}°`,
      );
      assert.equal(apexForeshortened('apical', rvF), false, `${ci.id}: RV focus triggers foreshortening warning`);
      assert.ok(
        Math.abs(rv.rotationDeg - base.rotationDeg) <= 6.01,
        `${ci.id}: RV focus over-rotated by ${(rv.rotationDeg - base.rotationDeg).toFixed(1)}°`,
      );

      const ra = focusRightAtrium(
        base,
        heart,
        thorax,
        heart,
        () => {
          const phase = (tables.timings.tricuspidOpenS - 0.004) / tables.rrS;
          const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
          return (x, y, z, q) => classifyHeart(heart, pose, x, y, z, q);
        },
        'apical',
      );
      const raF = apicalForeshorteningDeg(heart, thorax, ra);
      assert.ok(
        raF <= MAX_FOCUS_FORESHORTENING_DEG,
        `${ci.id}: RA focus foreshortening ${raF.toFixed(1)}° > ${MAX_FOCUS_FORESHORTENING_DEG}°`,
      );
      assert.equal(apexForeshortened('apical', raF), false, `${ci.id}: RA focus triggers foreshortening warning`);
      assert.ok(
        Math.abs(ra.rotationDeg - base.rotationDeg) <= 8.01,
        `${ci.id}: RA focus over-rotated by ${(ra.rotationDeg - base.rotationDeg).toFixed(1)}°`,
      );
      assert.ok(
        Math.abs(ra.tiltDeg - base.tiltDeg) <= 4.01,
        `${ci.id}: RA focus over-tilted by ${(ra.tiltDeg - base.tiltDeg).toFixed(1)}°`,
      );
    }
  });

  it('eliminates the 4 warn/invalid view-quality findings in the one-click RA focus flow and improves hocm-sam RV focus', () => {
    const previouslyWarned = [
      'normal-excellent-window',
      'pulmonary-hypertension-rv',
      'pericardial-effusion-tamponade',
      'mitral-stenosis-severe',
    ] as const;
    const raSpec = getMeasurementSpec('ra-area')!;

    for (const id of previouslyWarned) {
      const c = loadCaseById(id);
      const inp = baseInput({ quality: 'low', rendererBackend: 'procedural', patient: REST_PATIENT });
      const core = new SimulatorCore(c, inp);
      try {
        core.request({ kind: 'canonicalControl', viewId: 'rv-focused' });
        const aim = core.request({ kind: 'canonicalControl', viewId: 'rv-focused', focus: 'ra' });
        assert.ok(aim?.kind === 'canonicalControl');
        core.setInput({ ...inp, probe: aim.control });
        for (let i = 0; i < 36; i++) core.step(0.035);
        const res = core.request({ kind: 'autoRaArea' });
        assert.ok(res?.kind === 'autoRaArea' && res.result.ok, `${id}: autoRaArea should succeed`);
        const tech = evaluateTechnique(raSpec, {
          modality: '2d',
          viewId: res.result.viewId,
          viewScore: res.result.viewScore,
          phase: res.result.phase,
          phaseMarks: res.result.acquisition.phaseMarks,
          gate: null,
        });
        const vq = tech.findings.find((f) => f.code === 'view-quality');
        assert.equal(
          vq,
          undefined,
          `${id}: expected no warn/invalid view-quality (score ${res.result.viewScore}), got ${vq?.level}: ${vq?.message}`,
        );
      } finally {
        core.dispose();
      }
    }

    // hocm-sam RV focus no longer over-rotates 12 deg, lifting canonical alignment score well above 55
    const hocm = loadCaseById('hocm-sam');
    const { heart, thorax, tables } = buildCaseModels(hocm, REST_PATIENT);
    const base = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
    const rv = focusAnalyticRightVentricle(base, heart, thorax, tables);
    const inp = baseInput({ quality: 'low', rendererBackend: 'procedural', patient: REST_PATIENT });
    const core = new SimulatorCore(hocm, { ...inp, probe: rv });
    try {
      core.step(0.01);
      const va = core.lastView!;
      assert.equal(va.bestViewId, 'rv-focused');
      assert.ok(va.score >= 55, `hocm-sam RV focus score expected >= 55, got ${va.score}`);
      assert.ok(va.foreshorteningDeg <= MAX_FOCUS_FORESHORTENING_DEG);
    } finally {
      core.dispose();
    }
  });

  it('keeps Rodero RV and RA apical focus <= 14 deg foreshortening', async () => {
    for (const id of ['normal-excellent-window', 'pulmonary-hypertension-rv'] as const) {
      const inp = baseInput({ anatomy: 'rodero', quality: 'low', rendererBackend: 'procedural', patient: REST_PATIENT });
      inp.settings = { ...inp.settings, depthCm: 20, sectorDeg: 80 };
      const core = new SimulatorCore(loadCaseById(id), inp, {
        fetchAsset: async (path) =>
          Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer,
      });
      try {
        await core.roderoReady();
        const rv = core.request({ kind: 'canonicalControl', viewId: 'rv-focused' });
        const ra = core.request({ kind: 'canonicalControl', viewId: 'rv-focused', focus: 'ra' });
        assert.ok(rv?.kind === 'canonicalControl' && ra?.kind === 'canonicalControl');
        const rvF = apicalForeshorteningDeg(core.models.heart, core.models.thorax, rv.control);
        const raF = apicalForeshorteningDeg(core.models.heart, core.models.thorax, ra.control);
        assert.ok(rvF <= MAX_FOCUS_FORESHORTENING_DEG, `Rodero ${id} rvF=${rvF.toFixed(1)}°`);
        assert.ok(raF <= MAX_FOCUS_FORESHORTENING_DEG, `Rodero ${id} raF=${raF.toFixed(1)}°`);
      } finally {
        core.dispose();
      }
    }
  });

  it('falls back safely to the minimum-foreshortening candidate when the entire apical search grid exceeds 14 deg', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const canonical = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
    // Shift probe superiorly + tilt so every candidate in both grids exceeds 14 deg while still cutting the heart
    const extreme = nudgedControl({ ...canonical, v: canonical.v + 3.0 }, -14, 0);

    const raGridF: number[] = [];
    for (const rot of [0, -4, 4, -8, 8]) {
      for (const tilt of [0, -2, 2, -4, 4]) {
        raGridF.push(apicalForeshorteningDeg(heart, thorax, nudgedControl(extreme, tilt, rot)));
      }
    }
    const minRaGridF = Math.min(...raGridF);
    assert.ok(
      minRaGridF > MAX_FOCUS_FORESHORTENING_DEG,
      `test precondition: expected whole RA grid > 14°, min was ${minRaGridF.toFixed(1)}°`,
    );

    const raKey = {};
    const raPhase = (tables.timings.tricuspidOpenS - 0.004) / tables.rrS;
    const raPose = computeHeartPose(heart, cycleStateAt(tables, raPhase));
    const raFallback = focusRightAtrium(
      extreme,
      heart,
      thorax,
      raKey,
      () => (x, y, z, q) => classifyHeart(heart, raPose, x, y, z, q),
      'apical',
    );
    const raFallbackF = apicalForeshorteningDeg(heart, thorax, raFallback);
    assert.ok(
      Math.abs(raFallbackF - minRaGridF) < 1e-6,
      `RA fallback chose ${raFallbackF.toFixed(2)}° instead of minimum ${minRaGridF.toFixed(2)}°`,
    );

    // Same fallback check for focusRightVentricle with a fresh anatomy cache key
    const rvKey = {};
    const edPose = computeHeartPose(heart, cycleStateAt(tables, 0));
    const esPose = computeHeartPose(heart, cycleStateAt(tables, tables.timings.ejectionEndS / tables.rrS));
    const rvFallback = focusRightVentricle(extreme, heart, thorax, rvKey, () => [
      (x, y, z, q) => classifyHeart(heart, edPose, x, y, z, q),
      (x, y, z, q) => classifyHeart(heart, esPose, x, y, z, q),
    ]);
    const rvFallbackF = apicalForeshorteningDeg(heart, thorax, rvFallback);
    assert.ok(
      rvFallbackF <= apicalForeshorteningDeg(heart, thorax, extreme) + 1e-6,
      `RV fallback ${rvFallbackF.toFixed(2)}° must not worsen extreme base ${apicalForeshorteningDeg(heart, thorax, extreme).toFixed(2)}°`,
    );
  });
});
