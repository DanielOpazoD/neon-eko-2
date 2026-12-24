import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { GLSL_GENERATED } from '@/simulator/renderer/gpu/glslGenerated';
import { GLSL_THORAX } from '@/simulator/renderer/gpu/glslThorax';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { diaphragmAtRvScale } from './diaphragm';
import { computeHeartPose } from './heartPose';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure, Tissue } from './tissue';
import {
  ANTERIOR_CORRIDOR_BLEND_CM,
  ANTERIOR_CORRIDOR_CM,
  ANTERIOR_CORRIDOR_FAT_BOOST_CM,
  classifyThorax,
  DESC_AORTA_MAX_OUTER_R,
  DESC_AORTA_R,
  DESC_AORTA_WALL,
  DESC_AORTA_X,
  DESC_AORTA_Z,
  DIAPHRAGM_CONTACT_BAND_CM,
  DIAPHRAGM_CONTACT_Z_CM,
  DIAPHRAGM_GRAD_STEP_CM,
  DIAPHRAGM_THICKNESS_CM,
  diaphragmY,
  posteriorMediastinumDistance,
  skinZ,
} from './thoraxModel';

describe('R25 G2 thorax & subcostal visual fixes (#7b, #7a, #3b-2, #4b-2)', () => {
  it('#7b: eliminates PericardialFat cliff and preserves diaphragmatic capsule in tamponade subcostal-4c without anterior-wall apical intrusion', () => {
    const tamp = loadCaseById('pericardial-effusion-tamponade');
    const q = makeSample();

    // (1) Tamponade supine & subcostal-supine subcostal-4c: 0 PericardialFat in liver zone AND 0 noDiaph gaps
    for (const pos of ['supine', 'subcostal-supine'] as const) {
      const { heart, thorax, tables } = buildCaseModels(tamp, { ...REST_PATIENT, position: pos });
      const pose = computeHeartPose(heart, cycleStateAt(tables, 0));
      const classify = sceneClassifier({ heart, heartPose: pose, thorax });
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('subcostal-4c'), heart, thorax)),
        1,
      );
      let periFat = 0;
      let liver = 0;
      let liverToHeart = 0;
      let noDiaph = 0;
      for (let li = 0; li < 80; li++) {
        const th = -0.65 + (1.3 * li) / 79;
        const dx = Math.cos(th) * bm.forward.x + Math.sin(th) * bm.lateral.x;
        const dy = Math.cos(th) * bm.forward.y + Math.sin(th) * bm.lateral.y;
        const dz = Math.cos(th) * bm.forward.z + Math.sin(th) * bm.lateral.z;
        let sawLiver = false;
        let sawDiaph = false;
        for (let si = 1; si <= 360; si++) {
          const r = (18 * si) / 360;
          const kind = classify(bm.origin.x + r * dx, bm.origin.y + r * dy, bm.origin.z + r * dz, q);
          if (r >= 1.5 && r <= 5.2) {
            if (q.structure === Structure.PericardialFat) periFat++;
            if (q.structure === Structure.Liver) liver++;
          }
          if (q.structure === Structure.Liver) sawLiver = true;
          if (q.structure === Structure.Diaphragm) sawDiaph = true;
          if (kind === 2) {
            if (sawLiver) {
              liverToHeart++;
              if (!sawDiaph) noDiaph++;
            }
            break;
          }
        }
      }
      assert.equal(periFat, 0, `tamponade ${pos} subcostal-4c must have 0 PericardialFat in liver zone (got ${periFat})`);
      assert.ok(liver > 2000, `tamponade ${pos} subcostal-4c must keep continuous liver window (got ${liver})`);
      assert.ok(liverToHeart >= 70, `tamponade ${pos} subcostal-4c must trace liver->heart rays (got ${liverToHeart})`);
      assert.equal(
        noDiaph,
        0,
        `tamponade ${pos} subcostal-4c must have 0 liver->heart rays missing diaphragm (got ${noDiaph}/${liverToHeart})`,
      );
    }

    // (2) Regression guard for B1: zero pre-heart Liver/Diaphragm intrusion in apical views across
    //     supine, subcostal-supine, and left-lateral (expiration & inspiration, ED & ES)
    for (const [pos, resp] of [
      ['supine', 'expiration'],
      ['supine', 'inspiration'],
      ['subcostal-supine', 'expiration'],
      ['subcostal-supine', 'inspiration'],
      ['left-lateral', 'expiration'],
      ['left-lateral', 'inspiration'],
    ] as const) {
      const { heart, thorax, tables } = buildCaseModels(tamp, { ...REST_PATIENT, position: pos, respiration: resp });
      const esPhase = tables.timings.ejectionEndS / tables.rrS;
      for (const phase of [0, esPhase]) {
        const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
        const tPhase = { ...thorax, diaphragmMap: diaphragmAtRvScale(thorax.diaphragmMap, pose.rvScale) };
        const classify = sceneClassifier({ heart, heartPose: pose, thorax: tPhase });
        for (const viewId of ['a4c', 'a5c', 'rv-focused'] as const) {
          const bm = beamFrameFromPose(
            poseFromControl(tPhase, canonicalControl(getViewTarget(viewId), heart, tPhase)),
            1,
          );
          let preHeartIntrusion = 0;
          for (let li = 0; li < 48; li++) {
            const th = -0.785 + (1.57 * li) / 47;
            const dx = Math.cos(th) * bm.forward.x + Math.sin(th) * bm.lateral.x;
            const dy = Math.cos(th) * bm.forward.y + Math.sin(th) * bm.lateral.y;
            const dz = Math.cos(th) * bm.forward.z + Math.sin(th) * bm.lateral.z;
            for (let si = 1; si <= 200; si++) {
              const r = (16 * si) / 200;
              const kind = classify(bm.origin.x + r * dx, bm.origin.y + r * dy, bm.origin.z + r * dz, q);
              if (kind === 2) break;
              if (q.structure === Structure.Liver || q.structure === Structure.Diaphragm) {
                preHeartIntrusion++;
                break;
              }
            }
          }
          assert.equal(
            preHeartIntrusion,
            0,
            `tamponade ${pos}/${resp} phase=${phase.toFixed(2)} ${viewId} must have 0 pre-heart Liver/Diaphragm intrusion (got ${preHeartIntrusion})`,
          );
        }
      }
    }

    // (3) Tamponade left-lateral PLAX stays liver/diaphragm-free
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

  it('#7a: renders continuous diaphragmatic capsule with dome gradient normal (|n·d| >= 0.85) in normal subcostal-4c and keeps post-IVC fibrous run <= 0.65 cm', () => {
    const norm = loadCaseById('normal-excellent-window');
    const q = makeSample();
    for (const pos of ['supine', 'subcostal-supine'] as const) {
      const { heart, thorax, tables } = buildCaseModels(norm, { ...REST_PATIENT, position: pos });
      const pose = computeHeartPose(heart, cycleStateAt(tables, 0));
      const classify = sceneClassifier({ heart, heartPose: pose, thorax });

      // subcostal-4c: 0% missing diaphragm + unit dome gradient normal with |n·d| >= 0.85 over central liver-RV interface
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

      // Regression guard for I1: normal subcostal-ivc post-IVC diaphragm stays strictly confined to the
      // 0.25 cm dome sheet (no deep-liver conversion behind IVC). Measure:
      //  1) non-grazing continuous run (|n·d| >= GRAZING_ND_CUTOFF) <= 0.65 cm,
      //  2) depth span (max−min dDome) within any post-IVC run <= DIAPHRAGM_THICKNESS_CM + 0.05 cm,
      //  3) max dome depth dDome <= DIAPHRAGM_THICKNESS_CM + 0.05 cm on every post-IVC Diaphragm sample,
      //  4) at most 2 grazing tangent rays exceeding 0.65 cm raw chord length.
      const GRAZING_ND_CUTOFF = 0.25;
      const bmIvc = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax)),
        1,
      );
      const dr = 18 / 360;
      let worstNonGrazingRunCm = 0;
      let worstRunDepthSpanCm = 0;
      let worstPostIvcDDomeCm = 0;
      let grazingLongRays = 0;
      for (let li = 0; li < 120; li++) {
        const th = -0.785 + (1.57 * li) / 119;
        const dx = Math.cos(th) * bmIvc.forward.x + Math.sin(th) * bmIvc.lateral.x;
        const dy = Math.cos(th) * bmIvc.forward.y + Math.sin(th) * bmIvc.lateral.y;
        const dz = Math.cos(th) * bmIvc.forward.z + Math.sin(th) * bmIvc.lateral.z;
        let sawIvc = false;
        let runCm = 0;
        let runMinDDome = Infinity;
        let runMaxDDome = -Infinity;
        let minNdInRun = 1;
        let rayGrazingLong = false;
        for (let si = 1; si <= 360; si++) {
          const r = si * dr;
          const x = bmIvc.origin.x + r * dx;
          const y = bmIvc.origin.y + r * dy;
          const z = bmIvc.origin.z + r * dz;
          classify(x, y, z, q);
          if (q.structure === Structure.Ivc || q.structure === Structure.HepaticVein) {
            sawIvc = true;
            runCm = 0;
            runMinDDome = Infinity;
            runMaxDDome = -Infinity;
            minNdInRun = 1;
          } else if (q.structure === Structure.Diaphragm) {
            const nd = Math.abs(q.nx * dx + q.ny * dy + q.nz * dz);
            const dDome = diaphragmY(thorax, x, z) - y;
            runCm += dr;
            runMinDDome = Math.min(runMinDDome, dDome);
            runMaxDDome = Math.max(runMaxDDome, dDome);
            minNdInRun = Math.min(minNdInRun, nd);
            if (sawIvc) {
              worstPostIvcDDomeCm = Math.max(worstPostIvcDDomeCm, dDome);
              worstRunDepthSpanCm = Math.max(worstRunDepthSpanCm, runMaxDDome - runMinDDome);
              if (minNdInRun >= GRAZING_ND_CUTOFF) worstNonGrazingRunCm = Math.max(worstNonGrazingRunCm, runCm);
              else if (runCm > 0.65) rayGrazingLong = true;
            }
          } else {
            runCm = 0;
            runMinDDome = Infinity;
            runMaxDDome = -Infinity;
            minNdInRun = 1;
          }
        }
        if (rayGrazingLong) grazingLongRays++;
      }
      assert.ok(
        worstNonGrazingRunCm <= 0.65,
        `normal ${pos} subcostal-ivc non-grazing post-IVC Diaphragm run must be <= 0.65 cm (got ${worstNonGrazingRunCm.toFixed(2)} cm)`,
      );
      assert.ok(
        worstRunDepthSpanCm <= DIAPHRAGM_THICKNESS_CM + 0.05,
        `normal ${pos} subcostal-ivc post-IVC Diaphragm depth span must be <= ${(DIAPHRAGM_THICKNESS_CM + 0.05).toFixed(2)} cm (got ${worstRunDepthSpanCm.toFixed(2)} cm)`,
      );
      assert.ok(
        worstPostIvcDDomeCm <= DIAPHRAGM_THICKNESS_CM + 0.05,
        `normal ${pos} subcostal-ivc post-IVC Diaphragm depth below dome must be <= ${(DIAPHRAGM_THICKNESS_CM + 0.05).toFixed(2)} cm (got ${worstPostIvcDDomeCm.toFixed(2)} cm)`,
      );
      assert.ok(
        grazingLongRays <= 2,
        `normal ${pos} subcostal-ivc grazing post-IVC rays > 0.65 cm must be <= 2 (got ${grazingLongRays})`,
      );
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

  it('#4b-2: keeps DescAo flanks free of anterior lung intrusion in tamponade PLAX with lateral-only widening', () => {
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

    // Lateral half-width matches DESC_AORTA_MAX_OUTER_R while anterior extent stays tied to diastolic outer radius
    const rzAnterior = (DESC_AORTA_R + DESC_AORTA_WALL) * 0.85;
    assert.ok(posteriorMediastinumDistance(DESC_AORTA_X - (DESC_AORTA_MAX_OUTER_R - 0.02), -1, DESC_AORTA_Z + 0.5) < 0);
    assert.ok(posteriorMediastinumDistance(DESC_AORTA_X - (DESC_AORTA_MAX_OUTER_R + 0.02), -1, DESC_AORTA_Z + 0.5) > 0);
    assert.ok(posteriorMediastinumDistance(DESC_AORTA_X, -1, DESC_AORTA_Z + 2.0 + rzAnterior - 0.02) < 0);
    assert.ok(posteriorMediastinumDistance(DESC_AORTA_X, -1, DESC_AORTA_Z + 2.0 + rzAnterior + 0.02) > 0);
  });

  it('maintains 1:1 CPU↔WebGL2 GLSL parity for thorax & posterior mediastinum mirrors', () => {
    const glslNum = (v: number): string => (Number.isInteger(v) ? `${v}.0` : `${v}`);
    assert.ok(GLSL_THORAX.includes(`const float ANTERIOR_CORRIDOR_BLEND_CM = ${glslNum(ANTERIOR_CORRIDOR_BLEND_CM)};`));
    assert.ok(GLSL_THORAX.includes(`const float ANTERIOR_CORRIDOR_FAT_BOOST_CM = ${glslNum(ANTERIOR_CORRIDOR_FAT_BOOST_CM)};`));
    assert.ok(GLSL_THORAX.includes(`const float DIAPHRAGM_THICKNESS_CM = ${glslNum(DIAPHRAGM_THICKNESS_CM)};`));
    assert.ok(GLSL_THORAX.includes(`const float DIAPHRAGM_GRAD_STEP_CM = ${glslNum(DIAPHRAGM_GRAD_STEP_CM)};`));
    assert.ok(
      GLSL_THORAX.includes(
        `smoothstep(${glslNum(DIAPHRAGM_CONTACT_Z_CM[0])}, ${glslNum(DIAPHRAGM_CONTACT_Z_CM[1])}, z)`,
      ),
      'GLSL_THORAX must mirror DIAPHRAGM_CONTACT_Z_CM smoothstep',
    );
    assert.ok(
      GLSL_THORAX.includes(
        `1.0 - smoothstep(${glslNum(DIAPHRAGM_CONTACT_BAND_CM[0])}, ${glslNum(DIAPHRAGM_CONTACT_BAND_CM[1])}, dDome)`,
      ),
      'GLSL_THORAX must mirror DIAPHRAGM_CONTACT_BAND_CM smoothstep',
    );
    assert.ok(
      GLSL_THORAX.includes('1.0 - smoothstep(corridorEnd, corridorEnd + ANTERIOR_CORRIDOR_BLEND_CM, depth)'),
      'GLSL_THORAX must use valid edge0 < edge1 smoothstep ramp',
    );
    assert.ok(
      GLSL_THORAX.includes('-(diaphragmY(x + dh, z) - yDome)') &&
        GLSL_THORAX.includes('-(diaphragmY(x, z + dh) - yDome)'),
      'GLSL_THORAX must mirror dome gradient normal',
    );
    assert.ok(
      GLSL_THORAX.includes('smoothstep(0.0, 1.5, x) * smoothstep(-2.5, -1.0, y)'),
      'GLSL_THORAX must scope anterior corridor fat boost to left parasternal corridor (x > 0, y > -2.5)',
    );
    assert.ok(
      GLSL_GENERATED.includes('float rx = DESC_AORTA_MAX_OUTER_R;') &&
        GLSL_GENERATED.includes('float rz = DESC_AORTA_R + DESC_AORTA_WALL;'),
      'GLSL_GENERATED posteriorMediastinumDistance must mirror lateral-only widening',
    );
  });
});
