import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import {
  AORTIC_ARCH_SEGMENTS_END,
  AORTIC_BRANCH_WALL_CM,
  AORTIC_EXTENSION_WALL_CM,
} from '@/simulator/anatomy/aorticExtension';
import { computeHeartPose } from '@/simulator/anatomy/heartPose';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  ARCH_BRANCH_DIFFUSE_SCALE,
  ARCH_BRANCH_SPECULAR_SCALE,
  GREAT_VESSEL_DIFFUSE_SCALE,
  GREAT_VESSEL_SPECULAR_SCALE,
  PERI_APEX_GAIN,
  PERI_ATRIAL_GAIN,
  PLEURA_FAR_FLOOR,
  PLEURA_FAR_START_CM,
  RA_WALL_NORMAL_GAIN,
  RA_WALL_OBLIQUE,
  SUP_MEDIAST_FASCIA_SCALE,
  pericardiumRegionalGain,
  pleuraFarAberration,
} from '@/simulator/renderer/acoustic/acoustics';
import { GLSL_GENERATED } from '@/simulator/renderer/gpu/glslGenerated';
import { GLSL_HEART_CHAMBERS } from '@/simulator/renderer/gpu/glslHeartChambers';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

describe('R98 Wave 2 · Apical/Subcostal/Suprasternal Realism & Posture Cine Hygiene (PR #108)', () => {
  it('softens apical cap & retro-atrial pericardium and deep retro-cardiac pleura while keeping PLAX/PSAX and effusions exact 1.0', () => {
    // Transverse views (PLAX/PSAX, |dhz| <= 0.60): exact 1.0 everywhere (zero effect on PLAX posterior pericardium / CVIB)
    assert.equal(pericardiumRegionalGain(8.2, 8.2, 0, 0.2), 1);
    assert.equal(pericardiumRegionalGain(-3.0, 8.2, 0, 0.55), 1);
    assert.equal(pericardiumRegionalGain(8.2, 8.2, 0, Number.NaN), 1);
    // Longitudinal/apical mid-ventricle & shadowed lateral LA wall (mz in [-2.4, 0.62*L]): exact 1.0
    assert.equal(pericardiumRegionalGain(2.5, 8.2, 0, 0.95), 1);
    assert.equal(pericardiumRegionalGain(-2.0, 8.2, 0, -0.95), 1);
    // Longitudinal/apical LV apex cap (mz >= 0.86*L) softens to PERI_APEX_GAIN
    assert.ok(Math.abs(pericardiumRegionalGain(8.2, 8.2, 0, 0.95) - PERI_APEX_GAIN) < 1e-12);
    // Longitudinal/apical deep retro-atrial roof (mz <= -3.4) softens to PERI_ATRIAL_GAIN
    assert.ok(Math.abs(pericardiumRegionalGain(-3.5, 8.2, 0, -0.95) - PERI_ATRIAL_GAIN) < 1e-12);
    // Effusion restores crisp parietal boundary to exact 1.0 everywhere even on apical beams
    assert.equal(pericardiumRegionalGain(8.2, 8.2, 2.2, 0.95), 1);
    assert.equal(pericardiumRegionalGain(-3.5, 8.2, 2.2, 0.95), 1);

    // Superficial & PLAX posterior pleura (r <= 13.4 cm): exact 1.0; deep retro-LA pleura (15.4+ cm): flat PLEURA_FAR_FLOOR
    assert.equal(pleuraFarAberration(4.0), 1);
    assert.equal(pleuraFarAberration(PLEURA_FAR_START_CM), 1);
    assert.equal(pleuraFarAberration(Number.NaN), 1);
    assert.ok(Math.abs(pleuraFarAberration(15.6) - PLEURA_FAR_FLOOR) < 1e-12);
    assert.ok(pleuraFarAberration(14.4) < 1 && pleuraFarAberration(14.4) > PLEURA_FAR_FLOOR);

    // Branch wall thinner than thoracic aortic arch and mirrored in GLSL
    assert.ok(AORTIC_BRANCH_WALL_CM < AORTIC_EXTENSION_WALL_CM && AORTIC_BRANCH_WALL_CM >= 0.1);
    assert.equal(AORTIC_ARCH_SEGMENTS_END, 48);
    assert.match(GLSL_HEART_CHAMBERS, /const float AO_BRANCH_WALL =/);
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: pericardiumRegionalGain/);
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: pleuraFarAberration/);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.RA_WALL_NORMAL_GAIN, RA_WALL_NORMAL_GAIN);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.RA_WALL_OBLIQUE, RA_WALL_OBLIQUE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.GREAT_VESSEL_DIFFUSE_SCALE, GREAT_VESSEL_DIFFUSE_SCALE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.GREAT_VESSEL_SPECULAR_SCALE, GREAT_VESSEL_SPECULAR_SCALE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.ARCH_BRANCH_DIFFUSE_SCALE, ARCH_BRANCH_DIFFUSE_SCALE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.ARCH_BRANCH_SPECULAR_SCALE, ARCH_BRANCH_SPECULAR_SCALE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.SUP_MEDIAST_FASCIA_SCALE, SUP_MEDIAST_FASCIA_SCALE);
  });

  it('clears stale prior-posture cine frames on posture change while preserving IVC sniff cine on respiration change', () => {
    const c = loadCaseById('normal-excellent-window');
    const a3cInput = baseInput({ anatomy: 'analytic', rendererBackend: 'procedural', quality: 'low' });
    const core = new SimulatorCore(c, a3cInput);
    try {
      const a3cTarget = core.request({ kind: 'canonicalControl', viewId: 'a3c' });
      assert.ok(a3cTarget?.kind === 'canonicalControl');
      core.setInput({ ...a3cInput, probe: a3cTarget.control });
      for (let i = 0; i < 6; i++) core.step(0.05);
      const before = core.step(0.05);
      assert.ok(before && before.cineLength >= 4, `expected buffered A3C frames, got ${before?.cineLength}`);

      // Switch physical posture to subcostal-supine: stale left-lateral frames must be cleared
      const subPat = { ...REST_PATIENT, position: 'subcostal-supine' as const };
      core.setInput({ ...a3cInput, patient: subPat, probe: a3cTarget.control });
      const ivcTarget = core.request({ kind: 'canonicalControl', viewId: 'subcostal-ivc' });
      assert.ok(ivcTarget?.kind === 'canonicalControl');
      core.setInput({ ...a3cInput, patient: subPat, probe: ivcTarget.control });
      const firstSub = core.step(0.05);
      assert.ok(firstSub && firstSub.cineLength === 1, `expected fresh cineLength=1 after posture switch, got ${firstSub?.cineLength}`);

      // Step 3 more expiration frames, then trigger inspiratory sniff (same posture): cine MUST be preserved
      for (let i = 0; i < 3; i++) core.step(0.05);
      core.setInput({
        ...a3cInput,
        patient: { ...subPat, respiration: 'inspiration' },
        probe: ivcTarget.control,
      });
      const afterSniff = core.step(0.05);
      assert.ok(
        afterSniff && afterSniff.cineLength >= 5,
        `respiratory sniff inside subcostal-supine must preserve cine buffer, got ${afterSniff?.cineLength}`,
      );
    } finally {
      core.dispose();
    }
  });

  it('calms apical outer pericardium, subcostal RA/SVC glare, and suprasternal arch branch intensity', () => {
    const c = loadCaseById('normal-excellent-window');
    const renderer = new ProceduralSliceRenderer();

    // 1. A4C ED: apical pericardium (r < 4.5 cm) avoids bright white wireframe (>170)
    const mRest = buildCaseModels(c, REST_PATIENT);
    const acqA4 = { ...DEFAULT_ACQUISITION, depthCm: 18, sectorDeg: 100 };
    const specA4 = polarSpecFor(acqA4, 'high');
    const fA4 = allocPolarFrame(specA4);
    const bmA4 = beamFrameFromPose(poseFromControl(mRest.thorax, canonicalControl(getViewTarget('a4c'), mRest.heart, mRest.thorax)), 1);
    renderer.render(
      { heart: mRest.heart, thorax: mRest.thorax, heartPose: computeHeartPose(mRest.heart, cycleStateAt(mRest.tables, 0.03)), physics: scenePhysicsFor(c, acqA4) },
      bmA4,
      specA4,
      0.03,
      fA4,
    );
    const uA4 = new Uint8ClampedArray(specA4.lines * specA4.samples);
    applyConsole(fA4, acqA4, createConsoleState(0), uA4);
    const apexPeri: number[] = [];
    for (let li = 0; li < specA4.lines; li++) {
      for (let si = 0; si < specA4.samples; si++) {
        const rCm = ((si + 0.5) * acqA4.depthCm) / specA4.samples;
        const idx = li * specA4.samples + si;
        if (rCm < 4.2 && fA4.tissue[idx] === Tissue.Pericardium) apexPeri.push(uA4[idx]!);
      }
    }
    apexPeri.sort((a, b) => a - b);
    assert.ok(apexPeri.length > 20, 'expected apical pericardium samples');
    const apexPeriP90 = apexPeri[Math.floor(apexPeri.length * 0.9)]!;
    assert.ok(apexPeriP90 <= 155, `A4C apical pericardium p90=${apexPeriP90} should blend organically (<= 155)`);

    // 2. Suprasternal Arch: branch walls remain calmer than aortic arch and avoid bright CAD rails
    const specSsn = polarSpecFor(DEFAULT_ACQUISITION, 'high');
    const fSsn = allocPolarFrame(specSsn);
    const bmSsn = beamFrameFromPose(
      poseFromControl(mRest.thorax, canonicalControl(getViewTarget('suprasternal-arch'), mRest.heart, mRest.thorax)),
      1,
    );
    renderer.render(
      { heart: mRest.heart, thorax: mRest.thorax, heartPose: computeHeartPose(mRest.heart, cycleStateAt(mRest.tables, 0.21)), physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) },
      bmSsn,
      specSsn,
      0.21,
      fSsn,
    );
    const uSsn = new Uint8ClampedArray(specSsn.lines * specSsn.samples);
    applyConsole(fSsn, DEFAULT_ACQUISITION, createConsoleState(0), uSsn);
    const branchWall: number[] = [];
    const rpaWall: number[] = [];
    for (let i = 0; i < uSsn.length; i++) {
      if (fSsn.tissue[i] !== Tissue.VesselWall) continue;
      const st = fSsn.structure[i];
      if (st === Structure.BrachiocephalicArtery || st === Structure.LeftCommonCarotid || st === Structure.LeftSubclavian) {
        branchWall.push(uSsn[i]!);
      } else if (st === Structure.PulmonaryArtery) {
        rpaWall.push(uSsn[i]!);
      }
    }
    branchWall.sort((a, b) => a - b);
    rpaWall.sort((a, b) => a - b);
    assert.ok(branchWall.length > 30 && rpaWall.length > 30);
    assert.ok(branchWall[Math.floor(branchWall.length * 0.9)]! <= 105, 'SSN arch branches should stay soft');
    assert.ok(rpaWall[Math.floor(rpaWall.length * 0.9)]! <= 125, 'SSN RPA wall should avoid bright CAD bullseye glare');
  });
});
