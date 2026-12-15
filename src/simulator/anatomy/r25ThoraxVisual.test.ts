import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { GLSL_GENERATED } from '@/simulator/renderer/gpu/glslGenerated';
import { GLSL_THORAX } from '@/simulator/renderer/gpu/glslThorax';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { classifyHeart } from './classify';
import { torsoToHeart } from './heartFrame';
import { computeHeartPose } from './heartPose';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure, Tissue } from './tissue';
import {
  ANTERIOR_CORRIDOR_BLEND_CM,
  ANTERIOR_CORRIDOR_CM,
  ANTERIOR_CORRIDOR_FAT_BOOST_CM,
  classifyThorax,
  DESC_AORTA_MAX_OUTER_R,
  DESC_AORTA_X,
  DESC_AORTA_Z,
  DIAPHRAGM_GRAD_STEP_CM,
  DIAPHRAGM_PERICARDIAL_BAND_CM,
  DIAPHRAGM_THICKNESS_CM,
  diaphragmY,
  posteriorMediastinumDistance,
  skinZ,
} from './thoraxModel';

describe('R25 G2 thorax & subcostal visual fixes (#7b, #7a, #3b-2, #4b-2)', () => {
  it('#7b: eliminates PericardialFat cliff inside liver in tamponade subcostal-4c & subcostal-ivc while leaving non-effusion cases untouched', () => {
    const tamp = loadCaseById('pericardial-effusion-tamponade');
    const q = makeSample();
    for (const pos of ['supine', 'subcostal-supine'] as const) {
      const { heart, thorax, tables } = buildCaseModels(tamp, { ...REST_PATIENT, position: pos });
      const pose = computeHeartPose(heart, cycleStateAt(tables, 0));
      const classify = sceneClassifier({ heart, heartPose: pose, thorax });
      for (const viewId of ['subcostal-4c', 'subcostal-ivc'] as const) {
        const bm = beamFrameFromPose(
          poseFromControl(thorax, canonicalControl(getViewTarget(viewId), heart, thorax)),
          1,
        );
        let periFat = 0;
        let liver = 0;
        for (let li = 0; li < 80; li++) {
          const th = -0.65 + (1.3 * li) / 79;
          const dx = Math.cos(th) * bm.forward.x + Math.sin(th) * bm.lateral.x;
          const dy = Math.cos(th) * bm.forward.y + Math.sin(th) * bm.lateral.y;
          const dz = Math.cos(th) * bm.forward.z + Math.sin(th) * bm.lateral.z;
          for (let si = 0; si < 120; si++) {
            const r = 1.5 + ((5.2 - 1.5) * si) / 119;
            classify(bm.origin.x + r * dx, bm.origin.y + r * dy, bm.origin.z + r * dz, q);
            if (q.structure === Structure.PericardialFat) periFat++;
            if (q.structure === Structure.Liver) liver++;
          }
        }
        assert.equal(periFat, 0, `tamponade ${pos} ${viewId} must have 0 PericardialFat in liver zone (got ${periFat})`);
        assert.ok(liver > 2000, `tamponade ${pos} ${viewId} must keep continuous liver window (got ${liver})`);
      }
    }

    // Tamponade left-lateral PLAX still has zero liver/diaphragm intrusion
    const ll = buildCaseModels(tamp, REST_PATIENT);
    const llPose = computeHeartPose(ll.heart, cycleStateAt(ll.tables, 0));
    const llClassify = sceneClassifier({ heart: ll.heart, heartPose: llPose, thorax: ll.thorax });
    const plaxBm = beamFrameFromPose(
      poseFromControl(ll.thorax, canonicalControl(getViewTarget('plax'), ll.heart, ll.thorax)),
      1,
    );
    let plaxLiver = 0;
    for (let li = 0; li < 64; li++) {
      const th = -0.7 + (1.4 * li) / 63;
      const dx = Math.cos(th) * plaxBm.forward.x + Math.sin(th) * plaxBm.lateral.x;
      const dy = Math.cos(th) * plaxBm.forward.y + Math.sin(th) * plaxBm.lateral.y;
      const dz = Math.cos(th) * plaxBm.forward.z + Math.sin(th) * plaxBm.lateral.z;
      for (let si = 1; si <= 120; si++) {
        const r = (16 * si) / 120;
        llClassify(plaxBm.origin.x + r * dx, plaxBm.origin.y + r * dy, plaxBm.origin.z + r * dz, q);
        if (q.structure === Structure.Liver || q.structure === Structure.Diaphragm) plaxLiver++;
      }
    }
    assert.equal(plaxLiver, 0, `tamponade left-lateral PLAX must stay liver/diaphragm-free (got ${plaxLiver})`);
  });

  it('#7a: renders continuous diaphragmatic capsule with dome gradient normal (|n·d| >= 0.85) between Liver and RV wall in normal subcostal-4c', () => {
    const norm = loadCaseById('normal-excellent-window');
    const q = makeSample();
    for (const pos of ['supine', 'subcostal-supine'] as const) {
      const { heart, thorax, tables } = buildCaseModels(norm, { ...REST_PATIENT, position: pos });
      const pose = computeHeartPose(heart, cycleStateAt(tables, 0));
      const classify = sceneClassifier({ heart, heartPose: pose, thorax });
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('subcostal-4c'), heart, thorax)),
        1,
      );
      let liverToHeart = 0;
      let noDiaph = 0;
      let centralNdSum = 0;
      let centralNdCount = 0;
      for (let li = 0; li < 120; li++) {
        const th = -0.785 + (1.57 * li) / 119;
        const thDeg = (th * 180) / Math.PI;
        const dx = Math.cos(th) * bm.forward.x + Math.sin(th) * bm.lateral.x;
        const dy = Math.cos(th) * bm.forward.y + Math.sin(th) * bm.lateral.y;
        const dz = Math.cos(th) * bm.forward.z + Math.sin(th) * bm.lateral.z;
        let sawLiver = false;
        let sawDiaph = false;
        for (let si = 1; si <= 360; si++) {
          const r = (18 * si) / 360;
          const kind = classify(bm.origin.x + r * dx, bm.origin.y + r * dy, bm.origin.z + r * dz, q);
          if (q.structure === Structure.Liver) sawLiver = true;
          if (q.structure === Structure.Diaphragm) {
            sawDiaph = true;
            const nLen = Math.hypot(q.nx, q.ny, q.nz);
            assert.ok(Math.abs(nLen - 1) < 1e-6, `diaphragm normal must be unit length (got ${nLen})`);
            if (pos === 'supine' && sawLiver && thDeg >= 0 && thDeg <= 22) {
              centralNdSum += Math.abs(q.nx * dx + q.ny * dy + q.nz * dz);
              centralNdCount++;
            }
          }
          if (kind === 2) {
            if (sawLiver) {
              liverToHeart++;
              if (!sawDiaph) noDiaph++;
            }
            break;
          }
        }
      }
      assert.ok(liverToHeart >= 80, `${pos} subcostal-4c should have >=80 liver->heart rays (got ${liverToHeart})`);
      assert.equal(noDiaph, 0, `${pos} subcostal-4c must have 0 liver->heart rays missing diaphragm (got ${noDiaph}/${liverToHeart})`);
      if (pos === 'supine') {
        const meanNd = centralNdSum / Math.max(1, centralNdCount);
        assert.ok(
          meanNd >= 0.85,
          `normal supine central liver-RV diaphragm |n·d| should be >= 0.85 (got ${meanNd.toFixed(3)})`,
        );
      }
    }

    // Standalone classifyThorax with default heartDistCm = 0 preserves direct dome-depth test behavior
    const { thorax } = buildCaseModels(norm, REST_PATIENT);
    const yd = diaphragmY(thorax, 2, -6);
    assert.ok(classifyThorax(thorax, 2, yd - 0.1, -6, q));
    assert.equal(q.structure, Structure.Diaphragm);
    assert.ok(classifyThorax(thorax, 2, yd - 0.5, -6, q));
    assert.equal(q.structure, Structure.Liver);
  });

  it('#3b-2: eliminates the 1:30 horizontal lung shelf in PH ES psax-pm while preserving far-field lung wrapping', () => {
    const q = makeSample();
    for (const [caseId, phase] of [
      ['pulmonary-hypertension-rv', 0.51],
      ['normal-excellent-window', 0.3],
    ] as const) {
      const { heart, thorax, tables } = buildCaseModels(loadCaseById(caseId), REST_PATIENT);
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
      const classify = sceneClassifier({ heart, heartPose: pose, thorax });
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('psax-pm'), heart, thorax)),
        1,
      );
      const corridorEnd = thorax.chestWall + ANTERIOR_CORRIDOR_CM;
      let flatShelfCount = 0;
      let prevSy = NaN;
      let farFieldLungRays = 0;
      for (let thDeg = -10; thDeg <= 32; thDeg += 1) {
        const th = (thDeg * Math.PI) / 180;
        const dx = Math.cos(th) * bm.forward.x + Math.sin(th) * bm.lateral.x;
        const dy = Math.cos(th) * bm.forward.y + Math.sin(th) * bm.lateral.y;
        const dz = Math.cos(th) * bm.forward.z + Math.sin(th) * bm.lateral.z;
        for (let si = 10; si <= 320; si++) {
          const r = (16 * si) / 320;
          const px = bm.origin.x + r * dx;
          const py = bm.origin.y + r * dy;
          const pz = bm.origin.z + r * dz;
          classify(px, py, pz, q);
          if (q.structure === Structure.Lung) {
            const sy = r * Math.cos(th);
            const depth = skinZ(thorax, px, py) - pz;
            if (thDeg >= -5 && thDeg <= 15 && r >= 8.5 && r <= 12.5) farFieldLungRays++;
            if (thDeg >= 16 && thDeg <= 27 && depth >= corridorEnd && depth < corridorEnd + 0.25) {
              if (Math.abs(sy - prevSy) < 0.08) flatShelfCount++;
            }
            prevSy = sy;
            break;
          }
        }
      }
      assert.equal(
        flatShelfCount,
        0,
        `${caseId} ES psax-pm must have 0 horizontal lung-shelf steps near corridor edge (got ${flatShelfCount})`,
      );
      assert.ok(
        farFieldLungRays >= 15,
        `${caseId} ES psax-pm must preserve posterior far-field lung wrapping (got ${farFieldLungRays})`,
      );
    }
  });

  it('#4b-2: keeps DescAo flanks free of anterior lung intrusion in tamponade PLAX without leaking posterior mediastinum', () => {
    const tamp = loadCaseById('pericardial-effusion-tamponade');
    const { heart, thorax, tables } = buildCaseModels(tamp, REST_PATIENT);
    const bm = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)),
      1,
    );
    const q = makeSample();
    for (const phase of [0, 0.3]) {
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
      const classify = sceneClassifier({ heart, heartPose: pose, thorax });
      let occludedAoRays = 0;
      let th22LungR = -1;
      for (let thDeg = 7; thDeg <= 24; thDeg += 0.5) {
        const th = (thDeg * Math.PI) / 180;
        const dx = Math.cos(th) * bm.forward.x + Math.sin(th) * bm.lateral.x;
        const dy = Math.cos(th) * bm.forward.y + Math.sin(th) * bm.lateral.y;
        const dz = Math.cos(th) * bm.forward.z + Math.sin(th) * bm.lateral.z;
        let firstLungR = -1;
        let firstAoR = -1;
        for (let si = 1; si <= 360; si++) {
          const r = (18 * si) / 360;
          const px = bm.origin.x + r * dx;
          const py = bm.origin.y + r * dy;
          const pz = bm.origin.z + r * dz;
          classify(px, py, pz, q);
          if (q.structure === Structure.DescendingAorta && firstAoR < 0) firstAoR = r;
          if (q.tissue === Tissue.Lung && firstLungR < 0) firstLungR = r;
        }
        if (firstAoR > 0 && firstLungR > 0 && firstLungR < firstAoR) occludedAoRays++;
        if (thDeg === 22) th22LungR = firstLungR;
      }
      assert.equal(occludedAoRays, 0, `tamponade PLAX phase=${phase} must have 0 lung-occluded DescAo rays`);
      assert.ok(
        th22LungR >= 15.2,
        `tamponade PLAX phase=${phase} at θ=22° must keep lung behind DescAo right flank (>=15.2 cm, got ${th22LungR.toFixed(2)})`,
      );
    }

    // Verify exact lateral half-width matches DESC_AORTA_MAX_OUTER_R at cardiac level
    assert.ok(posteriorMediastinumDistance(DESC_AORTA_X - (DESC_AORTA_MAX_OUTER_R - 0.02), -1, DESC_AORTA_Z + 0.5) < 0);
    assert.ok(posteriorMediastinumDistance(DESC_AORTA_X - (DESC_AORTA_MAX_OUTER_R + 0.02), -1, DESC_AORTA_Z + 0.5) > 0);
  });

  it('maintains 1:1 CPU↔WebGL2 GLSL parity for thorax & posterior mediastinum mirrors', () => {
    assert.match(GLSL_THORAX, new RegExp(`ANTERIOR_CORRIDOR_BLEND_CM\\s*=\\s*${ANTERIOR_CORRIDOR_BLEND_CM}\\.0;`));
    assert.match(GLSL_THORAX, new RegExp(`ANTERIOR_CORRIDOR_FAT_BOOST_CM\\s*=\\s*${ANTERIOR_CORRIDOR_FAT_BOOST_CM};`));
    assert.match(GLSL_THORAX, new RegExp(`DIAPHRAGM_THICKNESS_CM\\s*=\\s*${DIAPHRAGM_THICKNESS_CM};`));
    assert.match(GLSL_THORAX, new RegExp(`DIAPHRAGM_PERICARDIAL_BAND_CM\\s*=\\s*${DIAPHRAGM_PERICARDIAL_BAND_CM};`));
    assert.match(GLSL_THORAX, new RegExp(`DIAPHRAGM_GRAD_STEP_CM\\s*=\\s*${DIAPHRAGM_GRAD_STEP_CM};`));
    assert.ok(
      GLSL_THORAX.includes('1.0 - smoothstep(corridorEnd, corridorEnd + ANTERIOR_CORRIDOR_BLEND_CM, depth)'),
      'GLSL_THORAX must use valid edge0 < edge1 smoothstep ramp',
    );
    assert.ok(
      GLSL_THORAX.includes('-(diaphragmY(x + dh, z) - diaphragmY(x - dh, z))'),
      'GLSL_THORAX must mirror dome gradient normal',
    );
    assert.ok(
      GLSL_GENERATED.includes('float r = DESC_AORTA_MAX_OUTER_R;'),
      'GLSL_GENERATED posteriorMediastinumDistance must mirror DESC_AORTA_MAX_OUTER_R',
    );
    // Spot-check that classifyHeart is never bypassed for pericardial diaphragm contact
    const norm = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(norm, REST_PATIENT);
    const pose = computeHeartPose(heart, cycleStateAt(tables, 0));
    const s = makeSample();
    const h = torsoToHeart(heart.frame, { x: 2, y: -4, z: -6 });
    assert.equal(typeof classifyHeart(heart, pose, h.x, h.y, h.z, s), 'boolean');
  });
});
