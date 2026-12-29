import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { biplaneVolume, deriveCalculations } from '@/education/report';
import { evaluateTechnique } from '@/education/technique';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { classifyStructurePolar } from '@/simulator/core/requestRouter';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { beamFrameFromPose, nudgedControl, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { focusAnalyticRightVentricle } from '@/simulator/windows/rightAtrialFocus';
import {
  computeAutoChamberVolume,
  extractChamberContour,
  polygonAreaCm2,
  traceChamberContour,
  type ChamberId,
} from './autoVolume';
import { getMeasurementSpec } from './protocol';
import type { Measurement } from './types';

const SPEC = {
  lines: 112,
  samples: 180,
  sectorRad: (80 * Math.PI) / 180,
  depthCm: 16,
  focusCm: 9,
  elevationSamples: 1,
};

function renderSlice(
  caseId: string,
  viewId: string,
  phase: number,
  probeOverride?: (c: ReturnType<typeof canonicalControl>) => ReturnType<typeof canonicalControl>,
) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const ctrl0 = canonicalControl(getViewTarget(viewId), heart, thorax);
  const ctrl = probeOverride ? probeOverride(ctrl0) : ctrl0;
  const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
  const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const structure = classifyStructurePolar({ heart, thorax, heartPose: pose }, beam, SPEC);
  return { c, heart, thorax, tables, frame: { structure } };
}

function measurePairOnView(caseId: string, viewId: string, chamber: ChamberId) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const ctrl = canonicalControl(getViewTarget(viewId), heart, thorax);
  const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
  const edStruct = classifyStructurePolar(
    { heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, 0)) },
    beam,
    SPEC,
  );
  const esStruct = classifyStructurePolar(
    { heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, tables.endSystoleS / tables.rrS)) },
    beam,
    SPEC,
  );
  const extEd = extractChamberContour(edStruct, SPEC, chamber);
  const extEs = extractChamberContour(esStruct, SPEC, chamber);
  return { ed: extEd, es: extEs };
}

describe('Automatic 2D LV and RV volume & ejection fraction', () => {
  it('rejects an oblique A2C and acquires fresh Simpson contours on return to the two-chamber plane', () => {
    const c = loadCaseById('normal-excellent-window');
    const input = baseInput({ quality: 'low', rendererBackend: 'procedural' });
    const core = new SimulatorCore(c, input);
    try {
      const preset = core.request({ kind: 'canonicalControl', viewId: 'a2c' });
      assert.ok(preset?.kind === 'canonicalControl');
      const acquire = (tilt: number, steps: number) => {
        core.setInput({ ...input, probe: nudgedControl(preset.control, tilt, 0) });
        for (let i = 0; i < steps; i++) core.step(1 / 15, false);
        const reply = core.request({ kind: 'autoChamberVolume', chamber: 'lv', expectedView: 'a2c' });
        assert.ok(reply?.kind === 'autoChamberVolume');
        return reply.result;
      };
      const first = acquire(0, 28);
      assert.ok(first.ok);
      const oblique = acquire(4, 28);
      assert.ok(!oblique.ok && oblique.reason === 'oblique-a2c');
      const cine = (core as unknown as { cine: CineBuffer }).cine;
      const outflowSlice = cine.newest!.structure.slice();
      const generic = core.request({ kind: 'autoChamberVolume', chamber: 'lv' });
      assert.ok(generic?.kind === 'autoChamberVolume' && !generic.result.ok && generic.result.reason === 'oblique-a2c');
      assert.ok(acquire(-4, 28).ok);
      const waiting = acquire(0, 1);
      assert.ok(!waiting.ok && waiting.reason === 'incomplete-cycle');
      const returned = acquire(0, 28);
      assert.ok(returned.ok && returned.ed.frameId > first.es.frameId);
      // Isolate a commissure that only enters the acquired slice during ejection.
      const middle = cine.findNearestPhaseOffsetMatching(0.22, f => f.beatIndex === returned.ed.beatIndex);
      assert.ok(middle);
      const frame = cine.select(middle.offset)!;
      assert.ok(frame.frameId > returned.ed.frameId && frame.frameId < returned.es.frameId);
      frame.structure.set(outflowSlice);
      const hiddenAtBothEnds = core.request({ kind: 'autoChamberVolume', chamber: 'lv', expectedView: 'a2c' });
      assert.ok(hiddenAtBothEnds?.kind === 'autoChamberVolume' && !hiddenAtBothEnds.result.ok &&
        hiddenAtBothEnds.result.reason === 'oblique-a2c');
    } finally { core.dispose(); }
  });

  it('distinguishes a small visible RV section from an adequate section without tricuspid contacts', () => {
    const labels = new Uint8Array(SPEC.lines * SPEC.samples);
    const trace = () => traceChamberContour(labels, SPEC, 'rv');
    assert.deepEqual(trace(), { ok: false, gap: 'no-cavity' });
    for (let line = 45; line < 50; line++) labels.fill(Structure.RvCavity, line * SPEC.samples + 80, line * SPEC.samples + 86);
    assert.deepEqual(trace(), { ok: false, gap: 'small-section' });
    for (let line = 35; line < 70; line++) labels.fill(Structure.RvCavity, line * SPEC.samples + 65, line * SPEC.samples + 125);
    assert.deepEqual(trace(), { ok: false, gap: 'base-contact' });
  });
  it('traces LV endocardial contours on A4C/A2C accurately across normal, HFrEF, and volume-loaded MVP (and biplane)', () => {
    for (const id of ['normal-excellent-window', 'hfref-severe-mr', 'mvp-primary-mr'] as const) {
      const truth = computeGroundTruth(loadCaseById(id));
      const a4c = measurePairOnView(id, 'a4c', 'lv');
      const a2c = measurePairOnView(id, 'a2c', 'lv');
      assert.ok(a4c.ed && a4c.es, `${id}: expected LV contour on A4C`);
      assert.ok(a2c.ed && a2c.es, `${id}: expected LV contour on A2C`);

      const ef4 = ((a4c.ed.volumeMl - a4c.es.volumeMl) / a4c.ed.volumeMl) * 100;
      assert.ok(
        Math.abs(a4c.ed.volumeMl - truth.lv.edvMl) / truth.lv.edvMl < 0.08,
        `${id}: A4C EDV ${a4c.ed.volumeMl.toFixed(0)} vs truth ${truth.lv.edvMl.toFixed(0)}`,
      );
      assert.ok(
        Math.abs(ef4 - truth.lv.efPct) <= 4,
        `${id}: A4C EF ${ef4.toFixed(1)}% vs truth ${truth.lv.efPct.toFixed(1)}%`,
      );

      // Verify contours feed the report's biplane Simpson calculation seamlessly
      const mk = (
        measurementId: string,
        view: 'a4c' | 'a2c',
        pts: { x: number; y: number }[],
        val: number,
      ): Measurement => ({
        id: `${measurementId}-${view}`,
        measurementId,
        kind: 'volume',
        label: measurementId,
        value: val,
        units: 'mL',
        modality: '2d',
        createdAt: '2026-01-01T00:00:00Z',
        frameId: 1,
        phase: 0,
        timeS: 0,
        sourceViewId: view,
        viewScore: 95,
        imageQualityScore: 90,
        userAssisted: true,
        referenceGuidelineIds: ['ase-eacvi-chamber-2015'],
        geometry: pts.map((p) => ({ x: 300 + p.x * 20, y: 20 + p.y * 20 })),
        captureSector: {
          width: 600,
          height: 480,
          apexX: 300,
          apexY: 20,
          pxPerCm: 20,
          depthCm: 16,
          sectorRad: SPEC.sectorRad,
          invertLR: false,
        },
      });
      const ms = [
        mk('lv-edv-simpson', 'a4c', a4c.ed.contourCm, a4c.ed.volumeMl),
        mk('lv-esv-simpson', 'a4c', a4c.es.contourCm, a4c.es.volumeMl),
        mk('lv-edv-simpson', 'a2c', a2c.ed.contourCm, a2c.ed.volumeMl),
        mk('lv-esv-simpson', 'a2c', a2c.es.contourCm, a2c.es.volumeMl),
      ];
      const edBi = biplaneVolume(ms, 'lv-edv-simpson');
      const esBi = biplaneVolume(ms, 'lv-esv-simpson');
      assert.ok(edBi && esBi, `${id}: biplane volume should resolve from auto A4C + A2C contours`);
      const efBi = ((edBi.volumeMl - esBi.volumeMl) / edBi.volumeMl) * 100;
      assert.ok(
        Math.abs(edBi.volumeMl - truth.lv.edvMl) / truth.lv.edvMl < 0.06,
        `${id}: biplane EDV ${edBi.volumeMl.toFixed(0)} vs truth ${truth.lv.edvMl.toFixed(0)}`,
      );
      assert.ok(
        Math.abs(efBi - truth.lv.efPct) <= 3,
        `${id}: biplane EF ${efBi.toFixed(1)}% vs truth ${truth.lv.efPct.toFixed(1)}%`,
      );
    }
  });

  it('tracks real foreshortening on off-axis apical views instead of reading ground truth', () => {
    const onAxis = renderSlice('normal-excellent-window', 'a4c', 0);
    const foreshortened = renderSlice('normal-excellent-window', 'a4c', 0, (ctrl) => ({
      ...ctrl,
      v: ctrl.v + 2.2,
      tiltDeg: ctrl.tiltDeg - 14,
    }));
    const extGood = extractChamberContour(onAxis.frame.structure, SPEC, 'lv');
    const extShort = extractChamberContour(foreshortened.frame.structure, SPEC, 'lv');
    assert.ok(extGood && extShort, 'Both on-axis and foreshortened A4C should produce contours');
    assert.ok(
      extShort.longAxisCm < extGood.longAxisCm - 0.3 && extShort.volumeMl < extGood.volumeMl * 0.95,
      `Foreshortened view must reduce traced length (${extShort.longAxisCm.toFixed(1)} vs ${extGood.longAxisCm.toFixed(1)} cm) and volume (${extShort.volumeMl.toFixed(0)} vs ${extGood.volumeMl.toFixed(0)} mL)`,
    );
  });

  it('traces RV 2D area, FAC, volume, and RVEF accurately in normal vs dilated PH right ventricle', () => {
    const norm = measurePairOnView('normal-excellent-window', 'rv-focused', 'rv');
    const ph = measurePairOnView('pulmonary-hypertension-rv', 'rv-focused', 'rv');
    assert.ok(norm.ed && norm.es, 'Expected normal RV-focused contours');
    assert.ok(ph.ed && ph.es, 'Expected PH RV-focused contours');

    const normFac = ((norm.ed.areaCm2 - norm.es.areaCm2) / norm.ed.areaCm2) * 100;
    const normEf = ((norm.ed.volumeMl - norm.es.volumeMl) / norm.ed.volumeMl) * 100;
    assert.ok(normFac >= 40 && normFac <= 60, `Normal RV FAC expected 40–60%, got ${normFac.toFixed(1)}%`);
    assert.ok(normEf >= 55 && normEf <= 75, `Normal RVEF expected 55–75%, got ${normEf.toFixed(1)}%`);

    const phFac = ((ph.ed.areaCm2 - ph.es.areaCm2) / ph.ed.areaCm2) * 100;
    const phEf = ((ph.ed.volumeMl - ph.es.volumeMl) / ph.ed.volumeMl) * 100;
    assert.ok(ph.ed.volumeMl > norm.ed.volumeMl + 45, `PH RV EDV (${ph.ed.volumeMl.toFixed(0)}) should clearly exceed normal (${norm.ed.volumeMl.toFixed(0)})`);
    assert.ok(phFac < 35, `PH RV FAC must be reduced (< 35%), got ${phFac.toFixed(1)}%`);
    assert.ok(phEf < 45, `PH RVEF must be reduced (< 45%), got ${phEf.toFixed(1)}%`);
  });

  it('keeps the LV blood pool across the systolic septum when tilting the focused RV view', () => {
    for (const id of ['hocm-sam', 'mvp-primary-mr']) {
      const c = loadCaseById(id);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const base = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
      const focused = focusAnalyticRightVentricle(base, heart, thorax, tables);
      const phase = tables.timings.ejectionEndS / tables.rrS;
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
      for (const angle of [-4, 0, 4]) {
        const beam = beamFrameFromPose(poseFromControl(thorax, nudgedControl(focused, angle, 0)));
        const structure = classifyStructurePolar({ heart, thorax, heartPose: pose }, beam, SPEC);
        const rv = extractChamberContour(structure, SPEC, 'rv');
        assert.ok(rv);
        const depths = rv.contourCm.map(p => Math.hypot(p.x, p.y));
        const apex = Math.min(...depths), base = Math.max(...depths);
        const middle = [0.35, 0.5, 0.65].map(f => Math.floor((apex + f * (base - apex)) * SPEC.samples / SPEC.depthCm));
        const delimited = middle.filter(j => {
          const row = Array.from({ length: SPEC.lines }, (_, l) => structure[l * SPEC.samples + j]);
          const rightBlood = row.lastIndexOf(Structure.RvCavity);
          const leftBlood = row.indexOf(Structure.LvCavity);
          return rightBlood >= 0 && leftBlood > rightBlood && row.slice(rightBlood + 1, leftBlood).includes(Structure.LvWallSeptal);
        });
        assert.ok(delimited.length >= 2, `${id} at ${angle}°: missing systolic LV blood behind the RV septum`);
      }
    }
  });

  it('uses the stationary RV beat even when the last approaching frame samples ED more closely', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');
    const input = baseInput({ patient: REST_PATIENT, quality: 'low', rendererBackend: 'procedural' });
    input.settings = { ...input.settings, depthCm: 20, sectorDeg: 80 };
    const core = new SimulatorCore(c,input);
    const { heart, thorax } = core.models;
    const base = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
    const dwell = Math.ceil(4 * (60/c.rhythm.heartRateBpm) * 15) + 2;
    const angles: number[] = [];
    try {
      for (const to of [0,4,-4]) {
        const from = angles.at(-1) ?? 0;
        for (let angle=from; angle!==to; angle+=Math.sign(to-from)) angles.push(angle);
        angles.push(...Array<number>(dwell).fill(to));
      }
      const firstStationary = angles.length - dwell;
      for (const angle of angles) {
        core.setInput({ ...input, probe: angle ? nudgedControl(base,angle,0) : base });
        core.step(1/15,false);
      }
      const r = core.request({kind:'autoChamberVolume',chamber:'rv'});
      assert(r?.kind==='autoChamberVolume' && r.result.ok);
      assert(r.result.ed.frameId > firstStationary && r.result.es.frameId > firstStationary);
      assert.equal(r.result.ed.beatIndex, r.result.es.beatIndex);
    } finally {
      core.dispose();
    }
  });

  it('rejects non-apical slices (PLAX, PSAX-PM) from pure 2D slice geometry and computes polygonAreaCm2 accurately', () => {
    const plax = renderSlice('normal-excellent-window', 'plax', 0);
    const psax = renderSlice('normal-excellent-window', 'psax-pm', 0);
    assert.equal(extractChamberContour(plax.frame.structure, SPEC, 'lv'), null);
    assert.equal(extractChamberContour(plax.frame.structure, SPEC, 'rv'), null);
    assert.equal(extractChamberContour(psax.frame.structure, SPEC, 'lv'), null);
    assert.equal(extractChamberContour(psax.frame.structure, SPEC, 'rv'), null);

    // 4 cm x 3 cm rectangle at 20 px/cm => exact area 12 cm²
    const rect = [
      { x: 0, y: 0 },
      { x: 80, y: 0 },
      { x: 80, y: 60 },
      { x: 0, y: 60 },
    ];
    assert.ok(Math.abs(polygonAreaCm2(rect, 20) - 12) < 1e-9);
  });

  it('takes its ED and ES frames inside the windows the technique check grades', () => {
    // at 30 Hz the largest trace fell at 0.05 (normal) and 0.08 (AR), and the smallest at 0.54 in MS: all graded «usa el cine»
    for (const id of ['normal-excellent-window', 'aortic-regurgitation-severe', 'mitral-stenosis-severe']) {
      const c = loadCaseById(id);
      const init = baseInput({ quality: 'low', rendererBackend: 'procedural' });
      const core = new SimulatorCore(c, init);
      try {
        const { heart, thorax } = core.models;
        core.setInput({ ...init, probe: canonicalControl(getViewTarget('a4c'), heart, thorax) });
        for (let i = 0; i < 50; i++) core.step(1 / 30, false);
        const res = core.request({ kind: 'autoChamberVolume', chamber: 'lv' });
        assert.ok(res?.kind === 'autoChamberVolume' && res.result.ok, id);
        for (const [snap, specId] of [[res.result.ed, 'lv-edv-simpson'], [res.result.es, 'lv-esv-simpson']] as const) {
          const t = evaluateTechnique(getMeasurementSpec(specId)!, { modality: '2d', viewId: snap.viewId,
            viewScore: snap.viewScore, phase: snap.phase, phaseMarks: snap.acquisition.phaseMarks, gate: null });
          assert.equal(t.findings.find((f) => f.code === 'phase')?.level, 'ok', `${id} ${specId} at ${snap.phase.toFixed(2)}`);
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('executes end-to-end autoChamberVolume RPC on SimulatorCore and resolves exact ED/ES cine frameIds', () => {
    const c = loadCaseById('normal-excellent-window');
    const init = {
      ...baseInput(),
      modality: '2d' as const,
      quality: 'low' as const,
      rendererBackend: 'procedural' as const,
      display: { width: 640, height: 480 },
    };
    const core = new SimulatorCore(c, init);
    try {
      const { heart, thorax } = core.models;
      const a4cCtrl = canonicalControl(getViewTarget('a4c'), heart, thorax);
      const inp = { ...init, probe: a4cCtrl };
      core.setInput(inp);
      // Before a full beat is captured: incomplete-cycle rejection
      core.step(0.05, false);
      const early = core.request({ kind: 'autoChamberVolume', chamber: 'lv' });
      assert.ok(early && early.kind === 'autoChamberVolume' && !early.result.ok);
      assert.equal(early.result.reason, 'incomplete-cycle');

      // Step ~1.2 s (> 1 full beat at 65 bpm) so cine captures both ED and ES at A4C
      for (let i = 0; i < 36; i++) core.step(0.035, false);

      const otherPlane = core.request({ kind: 'autoChamberVolume', chamber: 'lv', expectedView: 'a2c' });
      assert.ok(otherPlane?.kind === 'autoChamberVolume' && !otherPlane.result.ok);
      assert.equal(otherPlane.result.reason, 'incomplete-cycle', 'An A4C beat cannot complete guided A2C');

      const lvRes = core.request({ kind: 'autoChamberVolume', chamber: 'lv' });
      assert.ok(lvRes && lvRes.kind === 'autoChamberVolume' && lvRes.result.ok, 'Expected LV Auto-FE to succeed');
      assert.ok(lvRes.result.edvMl > 95 && lvRes.result.edvMl < 145, `LV EDV=${lvRes.result.edvMl}`);
      assert.ok(lvRes.result.efPct >= 54 && lvRes.result.efPct <= 72, `LV EF=${lvRes.result.efPct}%`);
      assert.ok(lvRes.result.ed.contourPx.length >= 20 && lvRes.result.es.contourPx.length >= 20);

      // Exact frameId cine jump locates the exact traced ED & ES frames
      const jumpEd = core.request({
        kind: 'cinePhaseJump',
        target: 'ed',
        frameId: lvRes.result.ed.frameId,
      });
      const jumpEs = core.request({
        kind: 'cinePhaseJump',
        target: 'es',
        frameId: lvRes.result.es.frameId,
      });
      assert.ok(jumpEd && jumpEd.kind === 'cinePhaseJump' && jumpEd.offset === lvRes.result.ed.offset);
      assert.ok(jumpEs && jumpEs.kind === 'cinePhaseJump' && jumpEs.offset === lvRes.result.es.offset);

      // The RV free wall in this A4C touches the outermost beam at 80°. A wider sector
      // must supply its own ED/ES frames before the paired measurement can be saved.
      const clippedRv = core.request({ kind: 'autoChamberVolume', chamber: 'rv' });
      assert(clippedRv?.kind === 'autoChamberVolume' && !clippedRv.result.ok);
      assert.equal(clippedRv.result.reason, 'sector-clipped');
      core.setInput({ ...inp, settings: { ...inp.settings, sectorDeg: 90 } });
      for (let i = 0; i < 36; i++) core.step(0.035, false);
      const rvRes = core.request({ kind: 'autoChamberVolume', chamber: 'rv' });
      assert.ok(rvRes && rvRes.kind === 'autoChamberVolume' && rvRes.result.ok, 'Expected RV Auto-FE to succeed');
      assert.ok(rvRes.result.edvMl > 70 && rvRes.result.edvMl < 170, `RV EDV=${rvRes.result.edvMl}`);
      assert.ok(rvRes.result.facPct >= 35, `RV FAC=${rvRes.result.facPct}%`);

      // Use measured areas and FAC in the report, keeping legacy volumes internal.
      const derived = deriveCalculations([
        {
          id: 'r1',
          measurementId: 'rv-edv',
          kind: 'volume',
          label: 'VTD VD',
          value: rvRes.result.edvMl,
          units: 'mL',
          modality: '2d',
          sourceViewId: 'a4c',
          viewScore: 90,
          frameId: rvRes.result.ed.frameId,
          phase: rvRes.result.ed.phase,
          timeS: rvRes.result.ed.timeS,
          geometry: rvRes.result.ed.contourPx,
          captureSector: rvRes.result.ed.sector,
          derived: { areaCm2: rvRes.result.edAreaCm2 },
          imageQualityScore: 90,
          userAssisted: true,
          referenceGuidelineIds: ['ase-right-heart-2025'],
          createdAt: '2026-01-01T00:00:00Z',
        },
        {
          id: 'r2',
          measurementId: 'rv-esv',
          kind: 'volume',
          label: 'VTS VD',
          value: rvRes.result.esvMl,
          units: 'mL',
          modality: '2d',
          sourceViewId: 'a4c',
          viewScore: 90,
          frameId: rvRes.result.es.frameId,
          phase: rvRes.result.es.phase,
          timeS: rvRes.result.es.timeS,
          geometry: rvRes.result.es.contourPx,
          captureSector: rvRes.result.es.sector,
          derived: { areaCm2: rvRes.result.esAreaCm2 },
          imageQualityScore: 90,
          userAssisted: true,
          referenceGuidelineIds: ['ase-right-heart-2025'],
          createdAt: '2026-01-01T00:00:00Z',
        },
      ]);
      assert.equal(derived.find((d) => d.id === 'rv-eda')?.num, rvRes.result.edAreaCm2);
      assert.equal(derived.find((d) => d.id === 'rv-esa')?.num, rvRes.result.esAreaCm2);
      assert.equal(derived.find((d) => d.id === 'rv-fac')?.num, rvRes.result.facPct);
      assert.ok(!derived.some((d) => d.id === 'ef-rv' || d.id === 'sv-rv'));

      // Wrong modality rejection (CW)
      core.setInput({ ...inp, modality: 'cw' });
      core.step(0.04, false);
      const cwRes = core.request({ kind: 'autoChamberVolume', chamber: 'lv' });
      assert.ok(cwRes && cwRes.kind === 'autoChamberVolume' && !cwRes.result.ok);
      assert.equal(cwRes.result.reason, 'wrong-modality');
    } finally {
      core.dispose();
    }
  });

  it('bridges intraluminal TricuspidValve, ModeratorBand, and RvPapillary across the RV basal scanline while requiring >= 10 RvCavity samples', () => {
    const { frame } = renderSlice('normal-excellent-window', 'rv-focused', 0);
    const baseline = extractChamberContour(frame.structure, SPEC, 'rv');
    assert.ok(baseline?.rvBasalCm, 'expected baseline RV basal caliper');

    // Paint an intraluminal vertical stripe of TricuspidValve / ModeratorBand / RvPapillary splitting the RV basal band
    for (const intraluminal of [Structure.TricuspidValve, Structure.ModeratorBand, Structure.RvPapillary] as const) {
      const st = frame.structure.slice();
      const midX = 0.5 * (baseline.rvBasalCm.a.x + baseline.rvBasalCm.b.x);
      const midY = 0.5 * (baseline.rvBasalCm.a.y + baseline.rvBasalCm.b.y);
      const dr = SPEC.depthCm / SPEC.samples;
      const dth = SPEC.sectorRad / SPEC.lines;
      for (let li = 0; li < SPEC.lines; li++) {
        const th = -0.5 * SPEC.sectorRad + (li + 0.5) * dth;
        for (let si = 0; si < SPEC.samples; si++) {
          const r = (si + 0.5) * dr;
          const x = r * Math.sin(th),
            y = r * Math.cos(th);
          if (
            st[li * SPEC.samples + si] === Structure.RvCavity &&
            Math.abs(x - midX) < 0.25 &&
            Math.abs(y - midY) < 1.2
          ) {
            st[li * SPEC.samples + si] = intraluminal;
          }
        }
      }
      const bridged = extractChamberContour(st, SPEC, 'rv');
      assert.ok(bridged?.rvBasalCm, `expected RV basal caliper bridged across intraluminal structure ${intraluminal}`);
      assert.ok(
        Math.abs(bridged.rvBasalCm.valueCm - baseline.rvBasalCm.valueCm) <= 0.15,
        `structure ${intraluminal}: bridged ${bridged.rvBasalCm.valueCm.toFixed(2)} cm vs baseline ${baseline.rvBasalCm.valueCm.toFixed(2)} cm`,
      );
    }

    // A degenerate RV basal band with almost no RvCavity blood (< 10 samples) must NOT emit a false rvBasal caliper
    const noBloodBasal = frame.structure.slice();
    const dr = SPEC.depthCm / SPEC.samples;
    const dth = SPEC.sectorRad / SPEC.lines;
    const midY = 0.5 * (baseline.rvBasalCm.a.y + baseline.rvBasalCm.b.y);
    for (let li = 0; li < SPEC.lines; li++) {
      const th = -0.5 * SPEC.sectorRad + (li + 0.5) * dth;
      for (let si = 0; si < SPEC.samples; si++) {
        const r = (si + 0.5) * dr;
        const y = r * Math.cos(th);
        if (noBloodBasal[li * SPEC.samples + si] === Structure.RvCavity && Math.abs(y - midY) < 2.2) {
          noBloodBasal[li * SPEC.samples + si] = Structure.ModeratorBand;
        }
      }
    }
    const degenerate = extractChamberContour(noBloodBasal, SPEC, 'rv');
    assert.ok(degenerate, 'RV contour still traces because ModeratorBand is inside RV_CAVITY_SET');
    assert.equal(degenerate.rvBasalCm, undefined, 'rvBasal must require >= 10 RvCavity samples');
  });

  it('measures rv-basal parallel to the tricuspid plane within ±10% of truth across all 10 cases, preventing HFrEF false positive and keeping PH dilated', () => {
    let evaluated = 0;

    for (const ci of CASE_INPUTS) {
      const c = loadCaseById(ci.id);
      const truth = computeGroundTruth(c);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      // The tricuspid A wave now crosses QRS. Compare the caliper
      // and the independent 3D reference at RV end diastole (TVC).
      const edPhase = tables.timings.tvcS / tables.rrS;
      const pose = computeHeartPose(heart, cycleStateAt(tables, edPhase));

      for (const viewId of ['rv-focused', 'a4c'] as const) {
        const sectorDeg = viewId === 'a4c' ? 100 : 80;
        const spec = { ...SPEC, sectorRad: (sectorDeg * Math.PI) / 180 };
        const ctrl = canonicalControl(getViewTarget(viewId), heart, thorax);
        const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
        const structure = classifyStructurePolar({ heart, thorax, heartPose: pose }, beam, spec);
        const rv = extractChamberContour(structure, spec, 'rv');
        assert.ok(rv?.rvBasalCm, `${ci.id} (${viewId}): expected rvBasalCm`);
        const measured = rv.rvBasalCm.valueCm;
        const ref = truth.rv.basalDiameterCm;
        const relErr = Math.abs(measured - ref) / ref;
        assert.ok(
          relErr <= 0.1,
          `${ci.id} (${viewId}): rvBasal ${measured.toFixed(2)} cm vs truth ${ref.toFixed(2)} cm (${(relErr * 100).toFixed(1)}%)`,
        );
        evaluated++;

        if (ci.id === 'hfref-severe-mr') {
          assert.ok(
            measured <= 4.0,
            `hfref-severe-mr (${viewId}) rv-basal must stay normal (<= 4.0 cm, no >4.1 false positive), got ${measured.toFixed(2)} cm`,
          );
        }
        if (ci.id === 'pulmonary-hypertension-rv') {
          assert.ok(
            measured > 4.1,
            `pulmonary-hypertension-rv (${viewId}) rv-basal must stay dilated (> 4.1 cm), got ${measured.toFixed(2)} cm`,
          );
          if (viewId === 'a4c') {
            const mkA4c = (measurementId: string, value: number): Measurement => ({
              id: measurementId,
              measurementId,
              kind: 'linear',
              label: measurementId,
              value,
              units: 'cm',
              modality: '2d',
              sourceViewId: 'a4c',
              viewScore: 95,
              frameId: 1,
              phase: edPhase,
              timeS: tables.timings.tvcS,
              geometry: [
                { x: 100, y: 100 },
                { x: 200, y: 100 },
              ],
              imageQualityScore: 90,
              userAssisted: true,
              referenceGuidelineIds: ['ase-right-heart-2025'],
              createdAt: '2026-01-01T00:00:00Z',
            });
            const derived = deriveCalculations([
              mkA4c('rv-basal', measured),
              mkA4c('lv-basal-a4c', truth.lv.eddCm),
            ]);
            const ratioRow = derived.find((d) => d.id === 'rv-lv-basal-ratio');
            assert.ok(
              ratioRow && ratioRow.num !== undefined && ratioRow.num > 1.0,
              `PH A4C rv-lv-basal-ratio must exceed 1.0, got ${JSON.stringify(ratioRow)}`,
            );
          }
        }
      }
    }
    assert.equal(evaluated, CASE_INPUTS.length * 2);

    // End-to-end SimulatorCore check on HFrEF RV-focused: stays <= 4.0 cm (no > 4.1 cm false positive)
    const hfref = loadCaseById('hfref-severe-mr');
    const hfInit = {
      ...baseInput(),
      modality: '2d' as const,
      quality: 'low' as const,
      rendererBackend: 'procedural' as const,
      display: { width: 640, height: 480 },
    };
    const core = new SimulatorCore(hfref, hfInit);
    try {
      const { heart, thorax } = core.models;
      core.setInput({ ...hfInit, probe: canonicalControl(getViewTarget('rv-focused'), heart, thorax) });
      for (let i = 0; i < 40; i++) core.step(0.032, false);
      const resp = core.request({ kind: 'autoChamberVolume', chamber: 'rv' });
      assert.ok(resp?.kind === 'autoChamberVolume' && resp.result.ok && resp.result.rvBasal);
      assert.ok(
        resp.result.rvBasal.valueCm <= 4.0,
        `HFrEF SimulatorCore rv-basal must stay <= 4.0 cm, got ${resp.result.rvBasal.valueCm.toFixed(2)} cm`,
      );
    } finally {
      core.dispose();
    }
  });

  it('still emits rvBasalCm on a small/shortened RV with longAxisCm ≈ 3.8 cm (below 4.41 cm)', () => {
    const st = new Uint8Array(SPEC.lines * SPEC.samples);
    const dr = SPEC.depthCm / SPEC.samples;
    const dth = SPEC.sectorRad / SPEC.lines;
    const apexY = 5.0;
    const baseY = 8.8;
    const height = baseY - apexY;
    const halfBase = 1.25;

    for (let li = 0; li < SPEC.lines; li++) {
      const th = -0.5 * SPEC.sectorRad + (li + 0.5) * dth;
      const sinTh = Math.sin(th);
      const cosTh = Math.cos(th);
      for (let si = 0; si < SPEC.samples; si++) {
        const r = (si + 0.5) * dr;
        const x = r * sinTh;
        const y = r * cosTh;
        const idx = li * SPEC.samples + si;
        if (y >= apexY && y <= baseY) {
          const w = halfBase * Math.sqrt((y - apexY) / height);
          if (Math.abs(x) <= w) {
            st[idx] = Structure.RvCavity;
          } else if (x < -w && x >= -w - 0.5) {
            st[idx] = Structure.RvWall;
          } else if (x > w && x <= w + 0.5) {
            st[idx] = Structure.LvWallSeptal;
          }
        } else if (y > baseY && y <= baseY + 1.8 && Math.abs(x) <= halfBase) {
          st[idx] = Structure.RaCavity;
        }
        if (
          Math.hypot(x + halfBase, y - baseY) <= 0.22 ||
          Math.hypot(x - halfBase, y - baseY) <= 0.22
        ) {
          st[idx] = Structure.TricuspidAnnulus;
        }
      }
    }

    const rv = extractChamberContour(st, SPEC, 'rv');
    assert.ok(rv, 'Small RV (~3.8 cm long axis) should extract a valid contour');
    assert.ok(
      rv.longAxisCm >= 3.2 && rv.longAxisCm <= 4.3,
      `Expected small RV longAxisCm ≈ 3.8 cm (< 4.41 cm), got ${rv.longAxisCm.toFixed(2)} cm`,
    );
    assert.ok(
      rv.rvBasalCm !== undefined,
      'Small RV with longAxisCm < 4.41 cm must still compute rvBasalCm (tLo <= tHi)',
    );
    assert.ok(
      rv.rvBasalCm.valueCm >= 1.7 && rv.rvBasalCm.valueCm <= 2.6,
      `Expected plausible basal chord for small RV, got ${rv.rvBasalCm.valueCm.toFixed(2)} cm`,
    );
  });

  it('rejects lung-shadowed inspiratory beats as acoustic-shadow and prefers recent clean expiratory beats in free-breathing', () => {
    for (const caseId of ['hfref-severe-mr', 'mvp-primary-mr'] as const) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c);
      const patient = { ...REST_PATIENT, respiration: 'free-breathing' as const };
      const base = {
        ...baseInput(),
        patient,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
      };
      for (const viewId of ['a4c', 'a2c'] as const) {
        const core = new SimulatorCore(c, base);
        try {
          const { heart, thorax } = core.models;
          const ctrl = canonicalControl(getViewTarget(viewId), heart, thorax);
          core.setInput({ ...base, probe: ctrl });
          // Step into a full breath (5.5 s) so the cine spans inspiration + clean expiration
          let sawClean = false;
          for (let s = 1; s <= 85; s++) {
            core.step(0.065, false);
            if (s === 31 || s === 69 || s === 85) {
              const res = core.request({ kind: 'autoChamberVolume', chamber: 'lv', expectedView: viewId });
              assert.ok(res?.kind === 'autoChamberVolume');
              if (res.result.ok) {
                sawClean = true;
                const edvErrPct = (Math.abs(res.result.edvMl - truth.lv.edvMl) / truth.lv.edvMl) * 100;
                const efDiff = Math.abs(res.result.efPct - truth.lv.efPct);
                assert.ok(
                  edvErrPct <= 18,
                  `${caseId} ${viewId} s=${s} free-breathing EDV ${res.result.edvMl.toFixed(0)} vs truth ${truth.lv.edvMl} mL (${edvErrPct.toFixed(1)}%)`,
                );
                assert.ok(
                  efDiff <= 7,
                  `${caseId} ${viewId} s=${s} free-breathing EF ${res.result.efPct.toFixed(1)}% vs truth ${truth.lv.efPct.toFixed(1)}%`,
                );
              } else {
                // Only honest rejections (acoustic-shadow or incomplete-cycle during peak inspiration)
                assert.ok(
                  res.result.reason === 'acoustic-shadow' || res.result.reason === 'incomplete-cycle',
                  `${caseId} ${viewId} s=${s} unexpected failure reason: ${res.result.reason}`,
                );
              }
            }
          }
          assert.ok(sawClean, `${caseId} ${viewId} must recover a clean shadow-free expiratory beat over a full breath`);
        } finally {
          core.dispose();
        }
      }
    }
  });

  it('prefers a completely unclipped beat over a lower-phase-error beat with a clipped neighbor frame and keys caches by CineFrame identity', () => {
    const edRender = renderSlice('normal-excellent-window', 'a4c', 0);
    const esPhase = edRender.tables.endSystoleS / edRender.tables.rrS;
    const esRender = renderSlice('normal-excellent-window', 'a4c', esPhase);

    // Build a clipped copy of the ED slice where LvCavity touches the deepest sector row (insufficient-depth)
    const clippedStruct = edRender.frame.structure.slice();
    for (let li = 40; li < 65; li++) {
      clippedStruct[li * SPEC.samples + (SPEC.samples - 1)] = Structure.LvCavity;
    }

    const probe = canonicalControl(getViewTarget('a4c'), edRender.heart, edRender.thorax);
    const phaseMarks = {
      ejectionStart: edRender.tables.timings.ejectionStartS / edRender.tables.rrS,
      ejectionEnd: edRender.tables.timings.ejectionEndS / edRender.tables.rrS,
      endSystole: esPhase,
      mitralOpen: edRender.tables.timings.mitralOpenS / edRender.tables.rrS,
      tricuspidOpen: edRender.tables.timings.tricuspidOpenS / edRender.tables.rrS,
      eEnd: (edRender.tables.timings.mitralOpenS + edRender.tables.timings.eAccelS + edRender.tables.timings.eDecelS) / edRender.tables.rrS,
      aStart: edRender.tables.timings.aStartS / edRender.tables.rrS,
      aEnd: edRender.tables.timings.aEndS / edRender.tables.rrS,
      hasAWave: true,
    };
    const acq = {
      modality: '2d' as const,
      probe,
      patient: REST_PATIENT,
      settings: { depthCm: SPEC.depthCm, sectorDeg: 80, invertLR: false, zoom: 1 },
      phaseMarks,
      anatomy: 'analytic' as const,
      caseId: 'normal-excellent-window',
      sessionEpoch: 0,
    };
    const mkFrame = (
      frameId: number,
      beatIndex: number,
      phase: number,
      timeS: number,
      structure: Uint8Array,
    ): CineFrame =>
      ({
        frameId,
        beatIndex,
        phase,
        timeS,
        rrS: edRender.tables.rrS,
        spec: SPEC,
        structure,
        acquisition: acq,
        formation: { anatomy: 'analytic' },
        analysis: { bestViewId: 'a4c', score: 95, probe, components: { gain: 0.95 } },
      }) as unknown as CineFrame;

    // Beat 1: better phase error (0.00 / esPhase), clean ED+ES, BUT has one clipped neighbor frame at ph=0.04
    // (also shares frameId=10 with a clean frame to prove Map<CineFrame, ...> avoids frameId collisions).
    // Beat 2: slightly larger phase error (0.02 / esPhase + 0.02), ZERO clipped frames.
    const frames: CineFrame[] = [
      mkFrame(10, 1, 0.0, 0.0, edRender.frame.structure),
      mkFrame(10, 1, 0.04, 0.03, clippedStruct),
      mkFrame(12, 1, esPhase, 0.35, esRender.frame.structure),
      mkFrame(20, 2, 0.02, 0.92, edRender.frame.structure),
      mkFrame(21, 2, esPhase + 0.02, 1.27, esRender.frame.structure),
    ];
    const mockCine = {
      length: frames.length,
      newest: frames[frames.length - 1],
      select: (offset: number) => frames[frames.length - 1 + offset],
      findFrameOffset: (frameId: number) => {
        const idx = frames.findIndex((f) => f.frameId === frameId);
        return idx >= 0 ? { offset: idx - (frames.length - 1) } : null;
      },
    } as unknown as CineBuffer;

    const res = computeAutoChamberVolume(
      mockCine,
      frames[frames.length - 1],
      phaseMarks,
      { width: 640, height: 480 },
      { invertLR: false, zoom: 1 },
      'lv',
      'a4c',
    );
    assert.ok(res.ok, `Expected clean Beat 2 to succeed instead of aborting on Beat 1's clipped neighbor, got ${JSON.stringify(res)}`);
    assert.equal(res.ed.beatIndex, 2);
    assert.equal(res.es.beatIndex, 2);
  });

  it('prioritizes bothInPhase and only associates a pre-QRS ED frame with the next cycle after the A wave', () => {
    const edRender = renderSlice('normal-excellent-window', 'a4c', 0);
    const esPhase = edRender.tables.endSystoleS / edRender.tables.rrS;
    const esRender = renderSlice('normal-excellent-window', 'a4c', esPhase);
    const probe = canonicalControl(getViewTarget('a4c'), edRender.heart, edRender.thorax);
    const phaseMarks = {
      ejectionStart: edRender.tables.timings.ejectionStartS / edRender.tables.rrS,
      ejectionEnd: edRender.tables.timings.ejectionEndS / edRender.tables.rrS,
      endSystole: esPhase,
      mitralOpen: edRender.tables.timings.mitralOpenS / edRender.tables.rrS,
      tricuspidOpen: edRender.tables.timings.tricuspidOpenS / edRender.tables.rrS,
      eEnd: (edRender.tables.timings.mitralOpenS + edRender.tables.timings.eAccelS + edRender.tables.timings.eDecelS) / edRender.tables.rrS,
      aStart: edRender.tables.timings.aStartS / edRender.tables.rrS,
      aEnd: edRender.tables.timings.aEndS / edRender.tables.rrS,
      hasAWave: true,
    };
    const acq = {
      modality: '2d' as const,
      probe,
      patient: REST_PATIENT,
      settings: { depthCm: SPEC.depthCm, sectorDeg: 80, invertLR: false, zoom: 1 },
      phaseMarks,
      anatomy: 'analytic' as const,
      caseId: 'normal-excellent-window',
      sessionEpoch: 0,
    };
    const mkFrame = (
      frameId: number,
      beatIndex: number,
      phase: number,
      timeS: number,
      structure: Uint8Array,
    ): CineFrame =>
      ({
        frameId,
        beatIndex,
        phase,
        timeS,
        rrS: edRender.tables.rrS,
        spec: SPEC,
        structure,
        acquisition: acq,
        formation: { anatomy: 'analytic' },
        analysis: { bestViewId: 'a4c', score: 95, probe, components: { gain: 0.95 } },
      }) as unknown as CineFrame;

    const runMock = (frames: CineFrame[], chamber: ChamberId = 'lv') => {
      const mockCine = {
        length: frames.length,
        newest: frames[frames.length - 1],
        select: (offset: number) => frames[frames.length - 1 + offset],
        findFrameOffset: (frameId: number) => {
          const idx = frames.findIndex((f) => f.frameId === frameId);
          return idx >= 0 ? { offset: idx - (frames.length - 1) } : null;
        },
      } as unknown as CineBuffer;
      return computeAutoChamberVolume(
        mockCine,
        frames[frames.length - 1],
        phaseMarks,
        { width: 640, height: 480 },
        { invertLR: false, zoom: 1 },
        chamber,
        'a4c',
      );
    };

    const ed = mkFrame(1, 1, 0, 0, edRender.frame.structure);
    const es = mkFrame(2, 1, esPhase, 0.35, esRender.frame.structure);
    for (const [chamber, valve] of [['lv', 'mitralOpen'], ['rv', 'tricuspidOpen']] as const) {
      // The only candidate coincides exactly with the chamber's own AV valve opening.
      const onOpening = { ...es, acquisition: { ...es.acquisition, phaseMarks: { ...phaseMarks, [valve]: esPhase } } };
      const late = runMock([ed, onOpening], chamber);
      assert.ok(!late.ok && late.reason === 'incomplete-cycle', chamber);
    }
    const noContraction = runMock([ed, { ...es, structure: ed.structure }]);
    assert.ok(!noContraction.ok && noContraction.reason === 'invalid-contour');

    // 1. bothInPhase beats lower raw phaseErr in non-free-breathing mode:
    // Beat 1 has a smaller total timing error (0.06) but is too late for ES.
    // Beat 2 has both frames inside their windows despite the larger error (0.08).
    const resBoth = runMock([
      mkFrame(1, 1, 0.0, 0.0, edRender.frame.structure),
      mkFrame(2, 1, esPhase + 0.06, 0.40, esRender.frame.structure),
      mkFrame(3, 2, 0.04, 0.94, edRender.frame.structure),
      mkFrame(4, 2, esPhase + 0.04, 1.30, esRender.frame.structure),
    ]);
    assert.ok(resBoth.ok);
    assert.equal(resBoth.ed.beatIndex, 2);
    assert.equal(resBoth.es.beatIndex, 2);
    assert.equal(resBoth.ed.phase, 0.04);

    // 2. Neither a mid-A-wave frame nor a late post-QRS frame can substitute for ED.
    const outside = [
      mkFrame(12, 2, 0.085, 0.98, edRender.frame.structure),
      mkFrame(13, 2, esPhase, 1.27, esRender.frame.structure),
    ];
    const midA = runMock([mkFrame(9, 1, 0.97, 0.87, edRender.frame.structure), ...outside]);
    assert.ok(!midA.ok && midA.reason === 'incomplete-cycle');
    // Studies saved before the wrapped A wave used a 4 ms pre-QRS
    // closure. The same phase is still atrial filling in current studies.
    const legacyMarks = { ...phaseMarks, aEnd: 1 - 0.004 / edRender.tables.rrS };
    const postA = (1 + Math.max(0.99, legacyMarks.aEnd)) / 2;
    assert.ok(postA < 1);
    const pre = mkFrame(10, 1, postA, 0.89, edRender.frame.structure);
    const before = runMock([pre, ...outside]);
    assert.ok(phaseMarks.aEnd > 1 && !before.ok && before.reason === 'incomplete-cycle');
    const mvc = phaseMarks.aEnd - 1;
    const current = runMock([pre, mkFrame(11, 2, mvc, 0.93, edRender.frame.structure), ...outside]);
    assert.ok(current.ok);
    assert.equal(current.ed.frameId, 11);
    assert.equal(current.ed.phase, mvc);
    assert.equal(current.ed.beatIndex, 2);
    assert.equal(current.es.beatIndex, 2);
    const resPre = runMock([{ ...pre, acquisition: { ...pre.acquisition, phaseMarks: legacyMarks } }, ...outside]);
    assert.ok(resPre.ok);
    assert.equal(resPre.ed.frameId, 10);
    assert.equal(resPre.ed.phase, postA);
    assert.equal(resPre.ed.beatIndex, 2);
    assert.equal(resPre.es.beatIndex, 2);
    const edTech = evaluateTechnique(getMeasurementSpec('lv-edv-simpson')!, {
      modality: '2d',
      viewId: 'a4c',
      viewScore: 95,
      phase: resPre.ed.phase,
      phaseMarks: legacyMarks,
      gate: null,
    });
    assert.equal(edTech.findings.find((f) => f.code === 'phase')?.level, 'ok');

    // 3. End-to-end tamponade at 31.25 Hz (previously warned at ED phase 0.043)
    const tamp = loadCaseById('pericardial-effusion-tamponade');
    const tampBase = {
      ...baseInput({ quality: 'low', rendererBackend: 'procedural' }),
      settings: { ...baseInput().settings, depthCm: 18 },
    };
    const core = new SimulatorCore(tamp, tampBase);
    try {
      const { heart, thorax } = core.models;
      let sessionEpoch = 0;
      for (const [view, chamber, edSpec] of [
        ['a4c', 'lv', 'lv-edv-simpson'],
        ['rv-focused', 'rv', 'rv-edv'],
      ] as const) {
        core.setInput({
          ...tampBase,
          sessionEpoch: sessionEpoch++,
          probe: canonicalControl(getViewTarget(view), heart, thorax),
        });
        for (let i = 0; i < 42; i++) core.step(0.032, false);
        const r = core.request({ kind: 'autoChamberVolume', chamber });
        assert.ok(r?.kind === 'autoChamberVolume' && r.result.ok, view);
        assert.equal(r.result.ed.beatIndex, r.result.es.beatIndex, view);
        const tech = evaluateTechnique(getMeasurementSpec(edSpec)!, {
          modality: '2d',
          viewId: r.result.ed.viewId,
          viewScore: r.result.ed.viewScore,
          phase: r.result.ed.phase,
          phaseMarks: r.result.ed.acquisition.phaseMarks,
          gate: null,
        });
        assert.equal(
          tech.findings.find((f) => f.code === 'phase')?.level,
          'ok',
          `${view} ED phase=${r.result.ed.phase.toFixed(3)}`,
        );
      }
    } finally {
      core.dispose();
    }
  });
});
