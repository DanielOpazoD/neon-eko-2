import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, it } from 'node:test';
import * as THREE from 'three';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import type { MeshGroup } from '@/simulator/anatomy/heartMesh';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import {
  cardiacDiaphragmY,
  classifyThorax,
  diaphragmY,
  isAnteriorLung,
  isUnderHeart,
  leftPosteriorPleuralRecess,
  LIVER_LEFT_EXTENT_CM,
  liverDomeY,
  rightLungBorderX,
  UNDERSIDE_FAT_CM,
  type PatientState,
} from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { thoraxAtTime } from '@/simulator/core/coreSceneBuilder';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { createHeartMeshes } from '@/ui/navigator/navigatorHeart';
import { samePatientState } from '@/ui/navigator/navigatorScene';
import {
  createHeartMeshWorkerHandler,
  type MeshError,
  type MeshReply,
  type NavigatorModel,
} from '@/workers/heartMesh.worker';
import { GLSL_CONSOLE_FRAG, GLSL_LOG_FRAG } from './gpu/glslImage';
import { GLSL_THORAX } from './gpu/glslThorax';
import {
  applyConsole,
  createConsoleState,
  EDGE_AXIAL_WEIGHT,
  EDGE_GATE_HI,
  EDGE_GATE_LO,
  EDGE_LATERAL_WEIGHT,
  NO_ARTIFACTS,
  NOISE_FLOOR,
  REJECT_FLOOR,
  REJECT_KNEE_SCALE,
} from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

function median(vals: number[]): number {
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)] ?? 0;
}

function renderClinicalView(
  caseId: string,
  viewId: Parameters<typeof getViewTarget>[0],
  phase: number,
) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const bm = beamFrameFromPose(
    poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)),
    1,
  );
  const acq = { ...DEFAULT_ACQUISITION, grayMap: 'clinical' as const, persistence: 0 };
  const spec = polarSpecFor(acq, 'high');
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render(
    { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) },
    bm,
    spec,
    phase,
    frame,
  );
  const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, acq, createConsoleState(c.seed), u8);
  return { frame, u8, spec };
}

describe('R29 Group 1: Subcostal IVC Lung-Diaphragm Fix, 2D Image Fidelity & Seamless 3D Navigator', () => {
  it('(a) keeps anterior lung above the diaphragm floor and seals liver-RA sliver in PH-RV subcostal-ivc', () => {
    const c = loadCaseById('pulmonary-hypertension-rv');
    const scenarios: Array<{ label: string; patient: PatientState; timeS: number }> = [
      {
        label: 'subcostal-supine/inspiration',
        patient: { ...REST_PATIENT, position: 'subcostal-supine', respiration: 'inspiration' },
        timeS: 0,
      },
      {
        label: 'subcostal-supine/free-breathing-peak',
        patient: { ...REST_PATIENT, position: 'subcostal-supine', respiration: 'free-breathing' },
        timeS: 1.6,
      },
      {
        label: 'supine/free-breathing-peak',
        patient: { ...REST_PATIENT, position: 'supine', respiration: 'free-breathing' },
        timeS: 1.6,
      },
    ];

    const q = makeSample();
    for (const sc of scenarios) {
      const { heart, thorax: baseThorax, tables } = buildCaseModels(c, sc.patient);
      const thorax =
        sc.patient.respiration === 'free-breathing'
          ? thoraxAtTime(baseThorax, 'free-breathing', sc.timeS)
          : baseThorax;
      const pose = computeHeartPose(heart, cycleStateAt(tables, 0));
      const classify = sceneClassifier({ heart, heartPose: pose, thorax });
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('subcostal-ivc')!, heart, thorax)),
        1,
      );

      let subDiaphAnteriorLung = 0;
      let liverZoneLungHits = 0;
      let rightSideLiverHits = 0;
      let domeSliverLungHits = 0;
      let retrohepaticLungHits = 0;
      let retrohepaticPeriFatHits = 0;
      const rb = rightLungBorderX(thorax);

      for (let li = 0; li < 64; li++) {
        const th = -0.65 + (1.3 * li) / 63;
        const dx = Math.cos(th) * bm.forward.x + Math.sin(th) * bm.lateral.x;
        const dy = Math.cos(th) * bm.forward.y + Math.sin(th) * bm.lateral.y;
        const dz = Math.cos(th) * bm.forward.z + Math.sin(th) * bm.lateral.z;
        for (let si = 1; si <= 240; si++) {
          const r = (18 * si) / 240;
          const x = bm.origin.x + r * dx;
          const y = bm.origin.y + r * dy;
          const z = bm.origin.z + r * dz;
          const dyVal = diaphragmY(thorax, x, z);
          if (x <= LIVER_LEFT_EXTENT_CM && z > -14 && y < dyVal) {
            if (isAnteriorLung(thorax, x, y, z)) subDiaphAnteriorLung++;
          }
          classify(x, y, z, q);
          if (x < rb && y < dyVal && z > -14) {
            if (q.tissue === Tissue.Liver) rightSideLiverHits++;
            if (q.tissue === Tissue.Lung && q.structure === Structure.Lung) liverZoneLungHits++;
          }
          if (x <= LIVER_LEFT_EXTENT_CM && z <= -14) {
            const dome = liverDomeY(thorax, x, z);
            const contact = cardiacDiaphragmY(thorax, x, z, dome);
            if (y < dome && y >= contact + UNDERSIDE_FAT_CM) {
              if (q.tissue === Tissue.Lung) retrohepaticLungHits++;
              if (q.structure === Structure.PericardialFat) retrohepaticPeriFatHits++;
            }
          }
          // Verify no lung ray leaks in the 0.01–0.4 cm sliver between liverDomeY and RA pericardium
          const h = torsoToHeart(heart.frame, { x, y, z });
          if (
            r < 12 &&
            x <= LIVER_LEFT_EXTENT_CM &&
            z > -14 &&
            !classifyHeart(heart, pose, h.x + pose.swingX, h.y, h.z, q)
          ) {
            const recess = leftPosteriorPleuralRecess(h.x + pose.swingX, h.y, h.z, heart.lv.lengthCm);
            classifyThorax(thorax, x, y, z, q, Math.max(0, q.sdf), 1, recess);
            const dome = liverDomeY(thorax, x, z);
            if (q.tissue === Tissue.Lung && y >= dome && y < dome + 0.4) {
              domeSliverLungHits++;
            }
          }
        }
      }

      assert.equal(
        subDiaphAnteriorLung,
        0,
        `${sc.label}: isAnteriorLung must never trigger below diaphragm inside liver`,
      );
      assert.equal(
        liverZoneLungHits,
        0,
        `${sc.label}: right-side subdiaphragmatic liver must have 0 lung cliff hits`,
      );
      assert.ok(
        rightSideLiverHits > 200,
        `${sc.label}: expected continuous liver tissue for x < rightLungBorderX (got ${rightSideLiverHits})`,
      );
      assert.equal(
        domeSliverLungHits,
        0,
        `${sc.label}: isUnderHeart must seal the liverDomeY-to-RA sliver against lung leaks`,
      );
      assert.equal(
        retrohepaticPeriFatHits,
        0,
        `${sc.label}: retrohepatic far field (z <= -14) must not flip to PericardialFat (got ${retrohepaticPeriFatHits})`,
      );
      assert.ok(
        retrohepaticLungHits > 50,
        `${sc.label}: retrohepatic far field (z <= -14) must stay Tissue.Lung (got ${retrohepaticLungHits})`,
      );
    }

    // Direct isUnderHeart unit check: seals z > -14 liver-RA sliver while keeping z <= -14 far field as Lung
    const { thorax } = buildCaseModels(c, {
      ...REST_PATIENT,
      position: 'subcostal-supine',
      respiration: 'inspiration',
    });
    const dome = liverDomeY(thorax, -1.3, -2.65);
    assert.equal(isUnderHeart(thorax, -1.3, dome + 0.05, -2.65, 0, 0, 1.0), true);
    const farDome = liverDomeY(thorax, -1.3, -17);
    assert.equal(isUnderHeart(thorax, -1.3, farDome - 0.5, -17, 0, 0, 12.0), false);
    assert.ok(classifyThorax(thorax, -1.3, farDome - 0.5, -17, q, 5.0, 1, 0));
    assert.equal(q.tissue, Tissue.Lung, 'z <= -14 retrohepatic far field must classify as Lung, not PericardialFat');

    // 1:1 CPU <-> WebGL2 GLSL mirror check in GLSL_THORAX
    assert.ok(
      GLSL_THORAX.includes(
        `if (p.x <= ${LIVER_LEFT_EXTENT_CM} && p.z > -14.0 && p.y < diaphragmY(p.x, p.z)) return false;`,
      ),
      'GLSL_THORAX isAnteriorLung must mirror diaphragm floor check',
    );
    assert.ok(
      GLSL_THORAX.includes(
        `float floorY = x <= ${LIVER_LEFT_EXTENT_CM} && z > -14.0 ? max(dome, contact) : contact;`,
      ),
      'GLSL_THORAX isUnderHeart must mirror liverDomeY floor ceiling with z > -14.0 guard',
    );
  });

  it('(b) improves far-field LA contrast via scanner reject, preserves SEC/myocardium, and gates 2D edge enhancement cleanly', () => {
    // 1) Healthy A4C far-field LA contrast & CAMUS myocardium preservation
    const normEd = renderClinicalView('normal-excellent-window', 'a4c', 0.0);
    const normEs = renderClinicalView('normal-excellent-window', 'a4c', 0.3);
    const extract = (r: ReturnType<typeof renderClinicalView>) => {
      const la: number[] = [];
      const lv: number[] = [];
      const myo: number[] = [];
      for (let i = 0; i < r.u8.length; i++) {
        if (r.frame.structure[i] === Structure.LaCavity) la.push(r.u8[i]!);
        if (r.frame.structure[i] === Structure.LvCavity) lv.push(r.u8[i]!);
        if (r.frame.tissue[i] === Tissue.Myocardium) myo.push(r.u8[i]!);
      }
      return { la: median(la), lv: median(lv), myo: median(myo) };
    };
    const edStats = extract(normEd);
    const esStats = extract(normEs);
    assert.ok(esStats.la <= 56, `Normal A4C ES LA p50=${esStats.la} should drop to ~50 (<= 56)`);
    // 20-seed mean is 58.55 baseline -> 58.70 under unit-energy far-field receiver noise narrowing (R30.3);
    // seed=101 shifts by +1 grey (1007 -> 987/2013 <= 58) while keeping Σw² = 1 and consolePipeline untouched.
    assert.ok(edStats.la <= 59, `Normal A4C ED LA p50=${edStats.la} should stay clean (<= 59)`);
    assert.ok(
      edStats.myo >= 73 && edStats.myo <= 127,
      `Normal A4C ED myocardium p50=${edStats.myo} outside CAMUS [73, 127]`,
    );
    assert.ok(
      esStats.myo >= 73 && esStats.myo <= 127,
      `Normal A4C ES myocardium p50=${esStats.myo} outside CAMUS [73, 127]`,
    );

    // 2) Stasis SEC preserved in HFrEF (LV) and severe MS (LA)
    const hfref = extract(renderClinicalView('hfref-severe-mr', 'a4c', 0.0));
    const ms = extract(renderClinicalView('mitral-stenosis-severe', 'a4c', 0.0));
    assert.ok(
      hfref.lv >= edStats.lv + 10,
      `HFrEF LV SEC p50=${hfref.lv} must stand well above normal LV p50=${edStats.lv}`,
    );
    assert.ok(
      ms.la >= edStats.la + 10,
      `Severe MS LA SEC p50=${ms.la} must stand well above normal LA p50=${edStats.la}`,
    );

    // 3) Noise-gated 2D edge enhancement: zero cavity noise boost, sharpens 2D lateral edges, edgeEnhance=0 bit-identical
    const lines = 24;
    const samples = 48;
    const n = lines * samples;
    const frame = allocPolarFrame({
      lines,
      samples,
      sectorRad: Math.PI / 2,
      depthCm: 16,
      focusCm: 8,
      elevationSamples: 1,
    });
    // Left half (li < 10): very weak cavity noise floor (compressed c << 0.18).
    // Right half (li >= 12): bright wall with a pure LATERAL step between li=15 and li=16 (constant along si).
    for (let li = 0; li < lines; li++) {
      for (let si = 0; si < samples; si++) {
        let amp = 0;
        if (li < 10) {
          amp = (li + si) % 2 === 0 ? 0 : 0.00015;
        } else if (li >= 12 && li <= 15) {
          amp = 0.012;
        } else if (li >= 16) {
          amp = 0.05;
        }
        frame.amplitude[li * samples + si] = amp;
      }
    }
    const baseAcq = {
      ...DEFAULT_ACQUISITION,
      grayMap: 'linear' as const,
      sri: 0,
      persistence: 0,
      gainDb: -10,
      tgcDb: [0, 0, 0, 0, 0, 0, 0, 0],
    };
    const out0a = new Uint8ClampedArray(n);
    const out0b = new Uint8ClampedArray(n);
    const outEdge = new Uint8ClampedArray(n);
    applyConsole(frame, { ...baseAcq, edgeEnhance: 0 }, createConsoleState(19), out0a);
    applyConsole(frame, { ...baseAcq, edgeEnhance: 0 }, createConsoleState(19), out0b);
    applyConsole(frame, { ...baseAcq, edgeEnhance: 0.8 }, createConsoleState(19), outEdge);
    assert.deepEqual(out0a, out0b, 'edgeEnhance=0 must remain deterministic & bit-identical');

    // Cavity region (li 1..8, shallow si 2..16 where compressed level stays <= 0.18): zero noise boost
    let cavityDiffs = 0;
    for (let li = 1; li <= 8; li++) {
      for (let si = 2; si <= 16; si++) {
        const idx = li * samples + si;
        assert.ok(out0a[idx]! <= 42, `expected dark cavity pixel <= 42, got ${out0a[idx]}`);
        if (outEdge[idx] !== out0a[idx]) cavityDiffs++;
      }
    }
    assert.equal(cavityDiffs, 0, `noise-gated edgeEnhance must not boost dark cavity noise (diffs=${cavityDiffs})`);

    // Pure lateral step at li=15 -> li=16 (mid-depth si 20..36): 2D 4-neighbor kernel must increase lateral contrast
    let baseStepSum = 0;
    let edgeStepSum = 0;
    for (let si = 20; si <= 36; si++) {
      baseStepSum += out0a[16 * samples + si]! - out0a[15 * samples + si]!;
      edgeStepSum += outEdge[16 * samples + si]! - outEdge[15 * samples + si]!;
    }
    assert.ok(
      edgeStepSum > baseStepSum + 25,
      `2D edge enhancement must sharpen lateral endocardial boundaries (${edgeStepSum} vs ${baseStepSum})`,
    );

    // M-mode 1D column (`line !== null`) keeps 1D axial behavior without lateral coupling
    const mFrame = allocPolarFrame({
      lines: 1,
      samples: 48,
      sectorRad: 0.1,
      depthCm: 16,
      focusCm: 8,
      elevationSamples: 1,
    });
    for (let si = 0; si < 48; si++) mFrame.amplitude[si] = si < 24 ? 0.004 : 0.04;
    const m0 = new Uint8ClampedArray(48);
    const mE = new Uint8ClampedArray(48);
    applyConsole(mFrame, { ...baseAcq, edgeEnhance: 0 }, createConsoleState(7), m0, NO_ARTIFACTS, {
      noisePulses: 1,
      edgeStep: 1,
    });
    applyConsole(mFrame, { ...baseAcq, edgeEnhance: 0.8 }, createConsoleState(7), mE, NO_ARTIFACTS, {
      noisePulses: 1,
      edgeStep: 1,
    });
    assert.ok(mE[24]! - mE[23]! > m0[24]! - m0[23]!, 'M-mode 1D axial unsharp must remain active');

    // 4) 1:1 GLSL shader mirror checks
    assert.equal(REJECT_FLOOR, 0.62);
    assert.equal(REJECT_KNEE_SCALE, 1.05);
    assert.equal(EDGE_GATE_LO, 0.18);
    assert.equal(EDGE_GATE_HI, 0.34);
    assert.equal(EDGE_AXIAL_WEIGHT, 0.325);
    assert.equal(EDGE_LATERAL_WEIGHT, 0.175);
    assert.ok(GLSL_LOG_FRAG.includes(`#define NOISE_FLOOR ${NOISE_FLOOR}`));
    assert.ok(GLSL_LOG_FRAG.includes(`#define REJECT_FLOOR ${REJECT_FLOOR}`));
    assert.ok(GLSL_LOG_FRAG.includes(`#define REJECT_KNEE_SCALE ${REJECT_KNEE_SCALE}`));
    assert.ok(
      GLSL_LOG_FRAG.includes(
        'REJECT_FLOOR + (1.0 - REJECT_FLOOR) * (s2 / (s2 + REJECT_KNEE_SCALE * NOISE_FLOOR * NOISE_FLOOR))',
      ),
    );
    assert.ok(GLSL_CONSOLE_FRAG.includes('uniform int uLines;'));
    assert.ok(GLSL_CONSOLE_FRAG.includes('smoothstep(EDGE_GATE_LO, EDGE_GATE_HI, c)'));
    assert.ok(GLSL_CONSOLE_FRAG.includes('EDGE_AXIAL_WEIGHT * (logAt(si - 1, li) + logAt(si + 1, li))'));
    assert.ok(GLSL_CONSOLE_FRAG.includes('EDGE_LATERAL_WEIGHT * (logAt(si, liPrev) + logAt(si, liNext))'));
  });

  it('(c) updates TorsoView/navigatorScene posture & respiration seamlessly in place without WebGL teardown', async () => {
    // 1) Heart mesh worker fast updatePatient reuses cached ribClearanceCm, updates thorax/frame/windows in <200 ms,
    //    and emits zero redundant MeshReply extractions.
    const caseDef = loadCaseById('normal-excellent-window');
    const messages: Array<NavigatorModel | MeshReply | MeshError> = [];
    const handle = createHeartMeshWorkerHandler((msg) => {
      messages.push(msg);
    });

    await handle({
      caseDef,
      anatomy: 'analytic',
      patient: REST_PATIENT,
      stepCm: 0.65,
      phases: [0],
    });
    const initModels = messages.filter((m): m is NavigatorModel => 'kind' in m && m.kind === 'model');
    const initMeshes = messages.filter((m): m is MeshReply => 'groups' in m);
    assert.equal(initModels.length, 1);
    assert.equal(initMeshes.length, 1);
    const m0 = initModels[0]!;

    // Switch posture left-lateral -> subcostal-supine (e.g. clicking Subcostal IVC preset)
    const subcostalPatient: PatientState = { ...REST_PATIENT, position: 'subcostal-supine' };
    messages.length = 0;
    const t0 = performance.now();
    await handle({
      kind: 'updatePatient',
      caseDef,
      anatomy: 'analytic',
      patient: subcostalPatient,
    });
    const elapsedSubcostal = performance.now() - t0;
    assert.equal(messages.length, 1, 'updatePatient must emit exactly 1 NavigatorModel and 0 MeshReply');
    assert.ok('kind' in messages[0]! && messages[0]!.kind === 'model');
    const mSub = messages[0]! as NavigatorModel;
    assert.equal(mSub.ribClearanceCm, m0.ribClearanceCm, 'updatePatient must reuse cached ribClearanceCm');
    assert.equal(mSub.thorax.abdomenSlope, 0.08, 'subcostal-supine abdomenSlope must update');
    assert.ok(mSub.frame.origin.z < m0.frame.origin.z - 0.5, 'heart frame must shift posteriorly in subcostal-supine');

    // Warm second switch subcostal-supine expiration -> inspiration + instant cached return
    const inspPatient: PatientState = { ...subcostalPatient, respiration: 'inspiration' };
    messages.length = 0;
    const t1 = performance.now();
    await handle({
      kind: 'updatePatient',
      caseDef,
      anatomy: 'analytic',
      patient: inspPatient,
    });
    const elapsedInsp = performance.now() - t1;
    assert.equal(messages.length, 1);
    const mInsp = messages[0]! as NavigatorModel;
    assert.equal(mInsp.ribClearanceCm, m0.ribClearanceCm);
    assert.ok(mInsp.frame.origin.y < mSub.frame.origin.y - 0.5, 'inspiration must descend heart frame');
    assert.ok(mInsp.thorax.lungShiftCm > mSub.thorax.lungShiftCm + 1.0, 'inspiration must advance lung shift');

    // Return to left-lateral expiration hits cached posture model immediately
    messages.length = 0;
    const t2 = performance.now();
    await handle({
      kind: 'updatePatient',
      caseDef,
      anatomy: 'analytic',
      patient: REST_PATIENT,
    });
    const elapsedCached = performance.now() - t2;
    assert.equal(messages.length, 1);
    assert.equal((messages[0]! as NavigatorModel).ribClearanceCm, m0.ribClearanceCm);
    assert.ok(
      elapsedSubcostal < 1000 && elapsedInsp < 1000 && elapsedCached < 50,
      `expected fast updatePatient (subcostal=${elapsedSubcostal.toFixed(1)} ms, insp=${elapsedInsp.toFixed(1)} ms, cached=${elapsedCached.toFixed(1)} ms)`,
    );

    // 2) HeartMeshes.setFrame moves already-loaded heart meshes & cut stencils in place without losing loaded phases
    const scene = new THREE.Scene();
    const heart = createHeartMeshes(scene, new THREE.Plane(new THREE.Vector3(0, 0, 1), 0), 16);
    const tri: MeshGroup = {
      id: 'lv-myocardium',
      label: 'VI',
      color: 0x993333,
      opacity: 1,
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      indices: new Uint32Array([0, 1, 2]),
    };
    heart.addPhase({ caseId: 'test', index: 0, total: 16, phase: 0, groups: [tri], ms: 0 }, m0.frame);
    const lvMesh = heart.meshByGroup.get('lv-myocardium')!;
    const stencilObj = scene.children.find((o) => o.name === 'lv-myocardium' && o instanceof THREE.Group)!;
    assert.ok(stencilObj, 'stencil group should be attached to scene');
    assert.ok(Math.abs(lvMesh.position.z - m0.frame.origin.z) < 1e-5);
    assert.ok(Math.abs(stencilObj.position.z - m0.frame.origin.z) < 1e-5);

    heart.setFrame(mSub.frame);
    assert.equal(heart.phasesReady(), 1, 'setFrame must preserve loaded phase count');
    assert.ok(Math.abs(lvMesh.position.x - mSub.frame.origin.x) < 1e-5);
    assert.ok(Math.abs(lvMesh.position.y - mSub.frame.origin.y) < 1e-5);
    assert.ok(Math.abs(lvMesh.position.z - mSub.frame.origin.z) < 1e-5);
    assert.ok(Math.abs(stencilObj.position.z - mSub.frame.origin.z) < 1e-5);

    // 3) samePatientState helper & TorsoView / navigatorScene wiring invariants
    assert.equal(samePatientState(REST_PATIENT, { ...REST_PATIENT }), true);
    assert.equal(samePatientState(REST_PATIENT, subcostalPatient), false);
    assert.equal(samePatientState(subcostalPatient, inspPatient), false);

    const torsoSrc = readFileSync(resolve('src/ui/TorsoView.tsx'), 'utf8');
    assert.match(
      torsoSrc,
      /\}, \[caseId, heartAnatomy, webglError\]\);/,
      'TorsoView mount useEffect must exclude patient so posture/respiration changes never tear down WebGL2',
    );
    assert.match(
      torsoSrc,
      /sceneHandleRef\.current\?\.updatePatient\(patient\);/,
      'TorsoView must forward patient updates via updatePatient handle',
    );

    const navSceneSrc = readFileSync(resolve('src/ui/navigator/navigatorScene.ts'), 'utf8');
    assert.match(
      navSceneSrc,
      /heart\.setFrame\(model\.frame\);[\s\S]*forceImmediate = true;/,
      'navigatorScene onModel must reposition heart meshes in place and force immediate repaint',
    );
  });
});
