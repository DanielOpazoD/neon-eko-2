import assert from 'node:assert/strict';
import { test } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { classifyHeart } from './classify';
import { torsoToHeart } from './heartFrame';
import { anchors, createHeartModel } from './heartModel';
import { computeHeartPose } from './heartPose';
import { makeSample, Structure, Tissue } from './tissue';
import {
  classifyThorax,
  createThoraxModel,
  diaphragmY,
  leftPosteriorPleuralRecess,
  skinZ,
} from './thoraxModel';

test('gastric gas has a bounded curved front behind the liver in apical two chambers', () => {
  const { thorax } = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
  const sample = makeSample();
  function structureAt(x: number, y: number, z: number): Structure {
    assert.ok(classifyThorax(thorax, x, y, z, sample));
    return sample.structure;
  }

  // Points along the bright ruler reproduced in the apical cine, either side of
  // the old skin-depth cutoff. Both now lie in the same continuous liver tissue.
  for (const [x, y] of [[3.559, -7.386], [3.72, -6.57], [3.877, -5.876]] as const) {
    const oldFront = skinZ(thorax, x, y) - 7;
    assert.equal(structureAt(x, y, oldFront + 0.06), Structure.Liver);
    assert.equal(structureAt(x, y, oldFront - 0.06), Structure.Liver);
  }

  assert.equal(structureAt(5.3, -8.7, -7.6), Structure.Stomach);
  assert.equal(sample.tissue, Tissue.Lung, 'the gastric pocket still reflects and shadows as air');
  assert.equal(structureAt(5.3, -7, -7.6), Structure.Liver, 'the anterior front curves back cranially');
  assert.equal(structureAt(8, -8.7, -7.8), Structure.Liver, 'the anterior front curves back laterally');
  assert.equal(structureAt(5.3, -8.7, -13.2), Structure.Liver, 'the gas pocket ends posteriorly');
  assert.equal(structureAt(5.3, diaphragmY(thorax, 5.3, -8) - 0.1, -8), Structure.Diaphragm);
});

test('PLAX shows lung reflection without liver or diaphragm behind the LV, while subcostal IVC keeps the liver window', () => {
  for (const caseId of ['normal', 'hfref-severe-mr', 'aortic-stenosis-severe'] as const) {
    const { heart, thorax, tables } = buildCaseModels(loadCaseById(caseId), REST_PATIENT);
    const hPose = computeHeartPose(heart, cycleStateAt(tables, 0));
    const plaxFrame = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)));
    const s = makeSample();
    let plaxLiver = 0;
    let plaxDiaph = 0;
    let plaxLung = 0;
    for (let i = 0; i < 64; i++) {
      const th = -0.7 + (1.4 * i) / 63;
      for (let j = 0; j < 128; j++) {
        const r = (16 * j) / 127;
        const dx = Math.cos(th) * plaxFrame.forward.x + Math.sin(th) * plaxFrame.lateral.x;
        const dy = Math.cos(th) * plaxFrame.forward.y + Math.sin(th) * plaxFrame.lateral.y;
        const dz = Math.cos(th) * plaxFrame.forward.z + Math.sin(th) * plaxFrame.lateral.z;
        const x = plaxFrame.origin.x + r * dx;
        const y = plaxFrame.origin.y + r * dy;
        const z = plaxFrame.origin.z + r * dz;
        const h = torsoToHeart(heart.frame, { x, y, z });
        if (!classifyHeart(heart, hPose, h.x + hPose.swingX, h.y, h.z, s)) {
          const recess = leftPosteriorPleuralRecess(h.x + hPose.swingX, h.y, h.z, heart.lv.lengthCm);
          classifyThorax(thorax, x, y, z, s, Math.max(0, s.sdf), 1, recess);
          if (s.structure === Structure.Liver) plaxLiver++;
          else if (s.structure === Structure.Diaphragm) plaxDiaph++;
          else if (s.structure === Structure.Lung) plaxLung++;
        }
      }
    }
    assert.equal(plaxLiver, 0, `${caseId} PLAX must not classify liver`);
    assert.equal(plaxDiaph, 0, `${caseId} PLAX must not classify diaphragm`);
    assert.ok(plaxLung > 500, `${caseId} PLAX must show posterior lung reflection (got ${plaxLung})`);
  }

  // Subcostal IVC still images cleanly through the hepatic window.
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('normal'), {
    ...REST_PATIENT,
    position: 'subcostal-supine',
  });
  const hPose = computeHeartPose(heart, cycleStateAt(tables, 0));
  const ivcFrame = beamFrameFromPose(
    poseFromControl(thorax, canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax)),
  );
  const s = makeSample();
  let ivcLiver = 0;
  for (let i = 0; i < 40; i++) {
    const th = -0.6 + (1.2 * i) / 39;
    for (let j = 0; j < 80; j++) {
      const r = (16 * j) / 79;
      const dx = Math.cos(th) * ivcFrame.forward.x + Math.sin(th) * ivcFrame.lateral.x;
      const dy = Math.cos(th) * ivcFrame.forward.y + Math.sin(th) * ivcFrame.lateral.y;
      const dz = Math.cos(th) * ivcFrame.forward.z + Math.sin(th) * ivcFrame.lateral.z;
      const x = ivcFrame.origin.x + r * dx;
      const y = ivcFrame.origin.y + r * dy;
      const z = ivcFrame.origin.z + r * dz;
      const h = torsoToHeart(heart.frame, { x, y, z });
      if (!classifyHeart(heart, hPose, h.x + hPose.swingX, h.y, h.z, s)) {
        const recess = leftPosteriorPleuralRecess(h.x + hPose.swingX, h.y, h.z, heart.lv.lengthCm);
        classifyThorax(thorax, x, y, z, s, Math.max(0, s.sdf), 1, recess);
        if (s.structure === Structure.Liver) ivcLiver++;
      }
    }
  }
  assert.ok(ivcLiver > 500, `subcostal-ivc must keep liver window (got ${ivcLiver})`);
});

test('far-field rays behind LA and Ao in PLAX, A4C, A2C, and A3C are occluded by lung air without vertical mediastinum, esophagus, or spine stripes', () => {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('normal'), REST_PATIENT);
  const hPose = computeHeartPose(heart, cycleStateAt(tables, 0.3));
  const s = makeSample();

  for (const viewId of ['plax', 'a4c', 'a2c', 'a3c'] as const) {
    const frame = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget(viewId), heart, thorax)),
    );
    let supMed = 0;
    let esoph = 0;
    let spine = 0;
    let postMed = 0;
    let descAo = 0;
    let farFieldPost = 0;
    for (let i = 0; i < 64; i++) {
      const th = -0.785 + (1.57 * i) / 63;
      const dx = Math.cos(th) * frame.forward.x + Math.sin(th) * frame.lateral.x;
      const dy = Math.cos(th) * frame.forward.y + Math.sin(th) * frame.lateral.y;
      const dz = Math.cos(th) * frame.forward.z + Math.sin(th) * frame.lateral.z;
      for (let j = 1; j <= 100; j++) {
        const r = (18 * j) / 100;
        const x = frame.origin.x + r * dx;
        const y = frame.origin.y + r * dy;
        const z = frame.origin.z + r * dz;
        const h = torsoToHeart(heart.frame, { x, y, z });
        if (!classifyHeart(heart, hPose, h.x + hPose.swingX, h.y, h.z, s)) {
          const recess = leftPosteriorPleuralRecess(h.x + hPose.swingX, h.y, h.z, heart.lv.lengthCm);
          classifyThorax(thorax, x, y, z, s, Math.max(0, s.sdf), 1, recess);
        }
        if (s.tissue === Tissue.Lung) break;
        if (s.structure === Structure.SuperiorMediastinum) supMed++;
        else if (s.structure === Structure.Esophagus) esoph++;
        else if (s.structure === Structure.Spine) spine++;
        else if (s.structure === Structure.PosteriorMediastinum) {
          postMed++;
          if (r > 15.5) farFieldPost++;
        } else if (s.structure === Structure.DescendingAorta) descAo++;
      }
    }
    assert.equal(supMed, 0, `${viewId} must not show superior mediastinum stripes (got ${supMed})`);
    assert.equal(esoph, 0, `${viewId} must not show esophagus stripes (got ${esoph})`);
    assert.equal(spine, 0, `${viewId} must not show spine stripes (got ${spine})`);
    assert.equal(farFieldPost, 0, `${viewId} must not project posterior mediastinum to bottom of sector`);
    if (viewId === 'plax') {
      assert.ok(descAo > 50, `PLAX must keep DescendingAorta visible behind AV groove (got ${descAo})`);
    } else if (viewId === 'a4c' || viewId === 'a2c') {
      assert.equal(postMed, 0, `${viewId} must occlude all posterior mediastinum with lung air (got ${postMed})`);
    }
  }
});

test('columnShiftCm tracks posterior heart shift in supine, subcostal-supine, and inspiration without altering REST_PATIENT', () => {
  const mkPair = (c: ReturnType<typeof loadCaseById>, patient: typeof REST_PATIENT) => {
    const thorax = createThoraxModel(
      c.bodyHabitus,
      c.acousticWindow,
      patient,
      c.anatomy.ivc.collapsePct,
      c.anatomy.pericardium.effusionCm,
      c.anatomy.la.apDiameterCm,
    );
    const heart = createHeartModel(
      c.anatomy,
      c.physiology,
      thorax.heartOffset,
      c.seed,
      thorax.ivcCollapse,
      thorax.columnShiftCm,
      thorax.posturalColumnShiftCm,
      thorax.laDilationColumnShiftCm,
    );
    return { thorax, heart };
  };

  for (const { id } of CASE_INPUTS) {
    const c = loadCaseById(id);
    const rest = mkPair(c, REST_PATIENT);
    assert.equal(rest.thorax.posturalColumnShiftCm, 0, `${id} REST_PATIENT must have zero postural shift`);
    assert.equal(rest.heart.posturalColumnShiftCm, 0);
    const baseLaPostD = anchors(rest.heart).laPostD;

    for (const respiration of ['breath-hold', 'free-breathing'] as const) {
      const same = mkPair(c, { ...REST_PATIENT, respiration });
      assert.equal(same.thorax.posturalColumnShiftCm, 0);
      assert.equal(same.thorax.columnShiftCm, rest.thorax.columnShiftCm);
    }

    for (const patient of [
      { ...REST_PATIENT, position: 'supine' as const },
      { ...REST_PATIENT, position: 'subcostal-supine' as const },
      { ...REST_PATIENT, respiration: 'inspiration' as const },
      { ...REST_PATIENT, position: 'supine' as const, respiration: 'inspiration' as const },
    ]) {
      const m = mkPair(c, patient);
      const expectedDelta = m.thorax.heartOffset.z - rest.thorax.heartOffset.z;
      assert.ok(
        Math.abs(m.thorax.posturalColumnShiftCm - expectedDelta) < 1e-12,
        `${id} (${patient.position}/${patient.respiration}) posturalColumnShiftCm ${m.thorax.posturalColumnShiftCm} vs ${expectedDelta}`,
      );
      assert.ok(
        Math.abs(anchors(m.heart).laPostD - baseLaPostD) < 1e-9,
        `${id} (${patient.position}/${patient.respiration}) collapsed laPostD: ${anchors(m.heart).laPostD} vs ${baseLaPostD}`,
      );
    }
  }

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

  // Verify supine autoLaVolume and PLAX la-ap stay faithful to REST_PATIENT (no postural LA collapse)
  for (const id of ['normal-excellent-window', 'hfref-severe-mr', 'hocm-sam', 'mitral-stenosis-severe'] as const) {
    const c = loadCaseById(id);
    const supine = { ...REST_PATIENT, position: 'supine' as const };
    const base = baseInput();
    const core = new SimulatorCore(c, {
      ...base,
      patient: REST_PATIENT,
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
    });
    try {
      const measurePair = (patient: typeof REST_PATIENT) => {
        core.setInput({
          ...base,
          patient,
          modality: '2d',
          quality: 'low',
          rendererBackend: 'procedural',
        });
        const { heart, thorax } = core.models;
        core.setInput({
          ...base,
          patient,
          probe: canonicalControl(getViewTarget('plax'), heart, thorax),
          modality: '2d',
          quality: 'low',
          rendererBackend: 'procedural',
        });
        for (let i = 0; i < 24; i++) core.step(0.05, false);
        const plax = core.request({ kind: 'autoPlax' });
        assert.ok(plax?.kind === 'autoPlax' && plax.result.ok, `${id} ${patient.position} autoPlax failed`);
        const laAp = plax.result.calipers.find((cal) => cal.measurementId === 'la-ap');
        assert.ok(laAp, `${id} ${patient.position} autoPlax missing la-ap`);

        core.setInput({
          ...base,
          patient,
          probe: canonicalControl(getViewTarget('a4c'), heart, thorax),
          settings: { ...base.settings, depthCm: 20 },
          modality: '2d',
          quality: 'low',
          rendererBackend: 'procedural',
        });
        stepThroughMitralOpen(core);
        const la = core.request({ kind: 'autoLaVolume' });
        assert.ok(la?.kind === 'autoLaVolume' && la.result.ok, `${id} ${patient.position} autoLaVolume failed: ${JSON.stringify(la)}`);
        return { ap: laAp.valueCm, vol: la.result.volumeMl };
      };

      const rest = measurePair(REST_PATIENT);
      const sup = measurePair(supine);
      const apDeltaPct = (Math.abs(sup.ap - rest.ap) / rest.ap) * 100;
      assert.ok(
        apDeltaPct <= 6,
        `${id} supine la-ap ${sup.ap.toFixed(2)} cm drifted from DLI ${rest.ap.toFixed(2)} cm (${apDeltaPct.toFixed(1)}%)`,
      );
      const volDeltaPct = (Math.abs(sup.vol - rest.vol) / rest.vol) * 100;
      assert.ok(
        volDeltaPct <= 20,
        `${id} supine LA vol ${sup.vol.toFixed(1)} mL drifted from DLI ${rest.vol.toFixed(1)} mL (${volDeltaPct.toFixed(1)}%)`,
      );
    } finally {
      core.dispose();
    }
  }
});
