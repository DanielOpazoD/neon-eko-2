import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { A5C_2D_FRAMING_TILT_DEG } from '@/app/store/acquisitionSlice';
import { anchorsCached, atrialReferenceHeart } from '@/simulator/anatomy/anchors';
import { AORTIC_BRANCH_SUBSEGS, buildAorticArch } from '@/simulator/anatomy/aorticArch';
import {
  AORTIC_ARCH_SEGMENTS_END,
  AORTIC_EXTENSION_SEGMENTS,
} from '@/simulator/anatomy/aorticExtension';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { heartToTorso, torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartPose';
import { lvTrabecularRelief } from '@/simulator/anatomy/lvWall';
import { rvTrabecularDepth } from '@/simulator/anatomy/rv';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import {
  DESC_AORTA_R,
  descAortaScale,
  PORTAL_TRIAD_CUFF_CM,
  PORTAL_TRIADS_CM,
} from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { add, distance, scale } from '@/core/vec3';
import { beamFrameFromPose, nudgedControl, poseFromControl } from '@/simulator/probe/pose';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  GREAT_VESSEL_GRAZING_FLOOR,
} from '@/simulator/renderer/acoustic/acoustics';
import { GLSL_GENERATED } from '@/simulator/renderer/gpu/glslGenerated';
import { GLSL_PASS_A_MAIN } from '@/simulator/renderer/gpu/glslPasses';
import { GLSL_THORAX } from '@/simulator/renderer/gpu/glslThorax';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import {
  AORTIC_DESCENDING_EDGE,
  aorticBranchEdgeStart,
  buildAorticNetwork,
  sampleAorticNetwork,
} from '@/simulator/doppler/flow-primitives/aorticNetwork';
import { DESC_AORTA_X, DESC_AORTA_Z } from '@/simulator/anatomy/thoraxModel';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

describe('R114 Wave 19 · Weak-View Anatomical Reconstruction & Organic Trabeculae (PR #125)', () => {
  it('19A: curves and tapers analytic supra-aortic trunks with proximal flare, parallel-beam grazing dropout, and exact Rodero CT invariance', () => {
    assert.equal(AORTIC_BRANCH_SUBSEGS, 3);
    assert.equal(AORTIC_EXTENSION_SEGMENTS, AORTIC_ARCH_SEGMENTS_END + 3 * AORTIC_BRANCH_SUBSEGS);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.GREAT_VESSEL_GRAZING_FLOOR, GREAT_VESSEL_GRAZING_FLOOR);
    assert.ok(GREAT_VESSEL_GRAZING_FLOOR >= 0.5 && GREAT_VESSEL_GRAZING_FLOOR <= 0.75);
    assert.match(GLSL_PASS_A_MAIN, /GREAT_VESSEL_GRAZING_FLOOR/);

    const def = loadCaseById('normal-excellent-window');
    const { heart, tables } = buildCaseModels(def, REST_PATIENT);
    const st = cycleStateAt(tables, 0.25);
    const hp = computeHeartPose(heart, st);

    // Analytic branches: 4 polyline points each, proximal ostial flare > distal taper, gentle non-zero bend
    for (const br of hp.aorta.geometry.branches) {
      assert.equal(br.length, AORTIC_BRANCH_SUBSEGS + 1);
      assert.ok(
        br[0]!.radiusCm > br[1]!.radiusCm &&
          br[1]!.radiusCm > br[2]!.radiusCm &&
          br[2]!.radiusCm > br[3]!.radiusCm,
        'analytic supra-aortic trunk must flare proximally and taper monotonically distally',
      );
      const p0 = heartToTorso(heart.frame, br[0]!.p);
      const p1 = heartToTorso(heart.frame, br[1]!.p);
      const p3 = heartToTorso(heart.frame, br[3]!.p);
      const d01 = distance(p0, p1);
      const d03 = distance(p0, p3);
      assert.ok(d01 > 0.9 && d03 > 3.85 && d03 < 4.0, `curved trunk chord ${d03.toFixed(3)} cm < 4.0 cm arc`);
    }

    // Rodero CT reference heart keeps strictly collinear straight branches with exact legacy [1.0 -> 0.85] linear taper
    const refHeart = atrialReferenceHeart(heart);
    const refHp = computeHeartPose(refHeart, st);
    const refArch = buildAorticArch(
      refHeart,
      refHp,
      DESC_AORTA_R * descAortaScale(refHeart, st.aorticPressure),
      anchorsCached(refHeart),
    );
    for (const br of refArch.branches) {
      assert.equal(br.length, AORTIC_BRANCH_SUBSEGS + 1);
      const p0 = heartToTorso(refHeart.frame, br[0]!.p);
      const p3 = heartToTorso(refHeart.frame, br[3]!.p);
      assert.ok(
        Math.abs(distance(p0, p3) - 4.0) < 1e-6,
        `Rodero CT branch must remain strictly straight 4.0 cm (got ${distance(p0, p3)})`,
      );
      assert.ok(
        Math.abs(br[3]!.radiusCm / br[0]!.radiusCm - 0.85) < 1e-6,
        'Rodero CT branch preserves exact 0.85 distal taper',
      );
    }

    // Multi-segment aortic Doppler network keeps non-zero systolic flow in BCA, LCCA, LSA, and Descending Thoracic Aorta
    const { thorax } = buildCaseModels(def, REST_PATIENT);
    const sysPh = 0.14;
    const hpSys = computeHeartPose(heart, cycleStateAt(tables, sysPh));
    const net = buildAorticNetwork(heart, thorax, tables, hpSys, sysPh);
    assert.equal(net.edges.length, AORTIC_DESCENDING_EDGE + 1);
    const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    for (let b = 0; b < 3; b++) {
      const midEdge = net.edges[aorticBranchEdgeStart(b) + 1]!;
      const mx = 0.5 * (midEdge[0].p.x + midEdge[1].p.x);
      const my = 0.5 * (midEdge[0].p.y + midEdge[1].p.y);
      const mz = 0.5 * (midEdge[0].p.z + midEdge[1].p.z);
      const hit = sampleAorticNetwork(heart, thorax, tables, hpSys, sysPh, mx, my, mz, fs);
      const spd = Math.hypot(fs.vx, fs.vy, fs.vz);
      const minSpd = b === 0 ? 0.22 : 0.1;
      assert.ok(hit && spd > minSpd, `branch ${b} mid-trunk must sustain brisk systolic Doppler flow (got ${spd.toFixed(3)} m/s)`);
    }
    const descTorso = {
      x: DESC_AORTA_X,
      y: hpSys.aorta.geometry.descendingTopTorsoY - 2.0,
      z: DESC_AORTA_Z + thorax.columnShiftCm,
    };
    const descHeart = torsoToHeart(heart.frame, descTorso);
    const hitDesc = sampleAorticNetwork(heart, thorax, tables, hpSys, sysPh, descHeart.x, descHeart.y, descHeart.z, fs);
    const spdDesc = Math.hypot(fs.vx, fs.vy, fs.vz);
    assert.ok(hitDesc && spdDesc > 0.45, `descending thoracic aorta must sustain brisk systolic flow (got ${spdDesc.toFixed(3)} m/s)`);
  });

  it('19B: distributes echogenic portal triads across both subcostal-IVC (above & below cava) and subcostal-4C liver with GLSL mirror parity', () => {
    assert.ok(PORTAL_TRIADS_CM.length >= 8, `expected >= 8 distributed portal triads, got ${PORTAL_TRIADS_CM.length}`);
    assert.ok(PORTAL_TRIAD_CUFF_CM >= 0.05 && PORTAL_TRIAD_CUFF_CM <= 0.075);
    assert.match(GLSL_THORAX, /x >= -3\.6 && x <= 3\.7 && z >= -7\.6 && z <= -3\.1/);
    assert.match(GLSL_THORAX, /yl >= -11\.7 && yl <= -6\.3/);

    const def = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(def, { ...REST_PATIENT, position: 'subcostal-supine' });
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.85));
    const cl = sceneClassifier({ heart, heartPose: hp, thorax });
    const q = makeSample();

    for (const vid of ['subcostal-ivc', 'subcostal-4c'] as const) {
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget(vid)!, heart, thorax)),
        1,
      );
      let ptBlood = 0;
      let ptCuff = 0;
      for (let sy = 2.0; sy <= 13.5; sy += 0.12) {
        for (let sx = -7.5; sx <= 7.5; sx += 0.12) {
          if (Math.abs(Math.atan2(sx, sy)) > (40 * Math.PI) / 180) continue;
          const x = bm.origin.x + sy * bm.forward.x + sx * bm.lateral.x;
          const y = bm.origin.y + sy * bm.forward.y + sx * bm.lateral.y;
          const z = bm.origin.z + sy * bm.forward.z + sx * bm.lateral.z;
          cl(x, y, z, q);
          if (q.structure === Structure.Liver) {
            if (q.tissue === Tissue.Blood) ptBlood++;
            else if (q.tissue === Tissue.Fibrous) ptCuff++;
          }
        }
      }
      assert.ok(
        ptBlood >= 15 && ptCuff >= 15,
        `${vid} must display visible portal triads with echogenic Glisson cuffs (blood=${ptBlood}, cuff=${ptCuff})`,
      );
    }
  });

  it('19C: frames 2D A5C at A5C_2D_FRAMING_TILT_DEG (-3.0°) for full LVOT->AV->sinuses corridor, generous LA, and zero LAA in Normal ES', () => {
    assert.equal(A5C_2D_FRAMING_TILT_DEG, -3.0);
    const renderer = new ProceduralSliceRenderer();
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
    const frame = allocPolarFrame(spec);

    for (const cid of ['normal-excellent-window', 'aortic-stenosis-severe', 'hocm-sam'] as const) {
      const def = loadCaseById(cid);
      const { heart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.25));
      const ctrl = nudgedControl(canonicalControl(getViewTarget('a5c')!, heart, thorax), A5C_2D_FRAMING_TILT_DEG, 0);
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      renderer.render({ heart, thorax, heartPose: hp, physics: scenePhysicsFor(def, DEFAULT_ACQUISITION) }, bm, spec, 0.25, frame);

      let lvot = 0;
      let av = 0;
      let root = 0;
      let la = 0;
      for (let i = 0; i < frame.structure.length; i++) {
        const st = frame.structure[i];
        const ti = frame.tissue[i];
        if (st === Structure.Lvot && ti === Tissue.Blood) lvot++;
        else if (st === Structure.AorticValve) av++;
        else if (st === Structure.AorticRoot && ti === Tissue.Blood) root++;
        else if (st === Structure.LaCavity && ti === Tissue.Blood) la++;
      }
      assert.ok(lvot >= 120, `${cid} 2D A5C must show clear LVOT (got ${lvot})`);
      assert.ok(av >= 25, `${cid} 2D A5C must show crisp aortic valve cusps (got ${av})`);
      assert.ok(root >= 180, `${cid} 2D A5C must show full aortic root (got ${root})`);
      assert.ok(la >= 250, `${cid} 2D A5C must retain clear left atrium (got ${la})`);
    }

    // Normal ES at A5C_2D_FRAMING_TILT_DEG stays strictly LAA-free (0 hits)
    const norm = loadCaseById('normal-excellent-window');
    const { heart: normH, thorax: normT, tables: normTab } = buildCaseModels(norm, REST_PATIENT);
    const hpEs = computeHeartPose(normH, cycleStateAt(normTab, 0.35));
    const bmEs = beamFrameFromPose(
      poseFromControl(normT, nudgedControl(canonicalControl(getViewTarget('a5c')!, normH, normT), A5C_2D_FRAMING_TILT_DEG, 0)),
      1,
    );
    const q = makeSample();
    let laaHits = 0;
    for (let li = 0; li < 128; li++) {
      const th = ((-45 + (90 * (li + 0.5)) / 128) * Math.PI) / 180;
      const cf = Math.cos(th);
      const sl = Math.sin(th);
      for (let si = 0; si < 200; si++) {
        const r = (18 * (si + 0.5)) / 200;
        const h = torsoToHeart(
          normH.frame,
          add(bmEs.origin, add(scale(bmEs.forward, r * cf), scale(bmEs.lateral, r * sl))),
        );
        if (classifyHeart(normH, hpEs, h.x, h.y, h.z, q) && q.structure === Structure.LaAppendage) laaHits++;
      }
    }
    assert.equal(laaHits, 0, `Normal A5C at ${A5C_2D_FRAMING_TILT_DEG}° ES must remain LAA-free`);
  });

  it('19D: enriches 3-harmonic LV and RV endocardial trabeculations while keeping basal calipers strictly 0 and GLSL mirrored', () => {
    // Basal PLAX/PSAX caliper protection: strictly +0 (never -0) for levelFrac <= 0.45 and RV z <= 0.36*L
    assert.ok(Object.is(lvTrabecularRelief(0.7, -3.2, 0.25, -0.4), 0));
    assert.ok(Object.is(lvTrabecularRelief(0.7, -3.2, 0.45, -0.4), 0));
    assert.equal(rvTrabecularDepth(2.8, 8.0, 0.5), 0);

    // Rich mid-to-apical LV organic relief (peak 2.2..3.8 mm on free wall, strictly zero-mean over azimuth)
    let lvPeak = 0;
    let lvMean = 0;
    const N = 360;
    for (let i = 0; i < N; i++) {
      const az = -Math.PI + (2 * Math.PI * i) / N;
      const v = lvTrabecularRelief(az, -1.2, 0.82, 0);
      lvPeak = Math.max(lvPeak, Math.abs(v));
      lvMean += v;
    }
    lvMean /= N;
    assert.ok(lvPeak >= 0.2 && lvPeak <= 0.36, `apical LV trabecular peak ${lvPeak.toFixed(3)} cm should be in [0.20, 0.36]`);
    assert.ok(Math.abs(lvMean) < 0.015, `LV trabecular relief must remain near zero-mean over azimuth (got ${lvMean.toFixed(4)})`);

    // Coarse RV apical trabeculae (peak 3.6..5.6 mm inside lumen)
    let rvPeak = 0;
    for (let i = 0; i < 180; i++) {
      const az = -Math.PI + (2 * Math.PI * i) / 180;
      rvPeak = Math.max(rvPeak, rvTrabecularDepth(6.8, 8.0, az));
    }
    assert.ok(rvPeak >= 0.36 && rvPeak <= 0.56, `apical RV trabecular peak ${rvPeak.toFixed(3)} cm should be in [0.36, 0.56]`);

    // GLSL mirrors carry the 3-harmonic upgrades
    assert.match(GLSL_GENERATED, /float t3 = 14\.0 \* a \+ mz \* 0\.19 - 0\.33;/);
    assert.match(GLSL_GENERATED, /float t3 = 13\.0 \* a \+ z \* 0\.19 - 0\.35;/);
  });
});
