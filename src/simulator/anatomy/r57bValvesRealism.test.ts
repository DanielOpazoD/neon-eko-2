import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { anchorsCached } from './anchors';
import { computeHeartPose } from './heartPose';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { canonicalBeam, getViewTarget } from '@/simulator/windows/viewTargets';
import { ROOT_EXCURSION, torsoToHeart } from './heartFrame';
import { classifyHeart } from './classify';
import { makeSample, Structure, Tissue } from './tissue';
import {
  AV_COAPT_HALF,
  aorticCoaptHalf,
  aorticCuspTip,
  aorticStiffness,
} from './aorticValve';
import {
  mitralClosedArchCm,
  mitralLeafletPoint,
  mitralSegOpenness,
} from './mitralValve';
import { skirtDistance, skirtHit } from './valveSkirt';
import {
  AV_CLOSED_GRAZING_FLOOR,
  PV_GRAZING_DIFFUSE_BOOST,
  TV_GRAZING_DIFFUSE_BOOST,
} from '@/simulator/renderer/acoustic/acoustics';
import { cross, dot, normalize, sub, v3 } from '@/core/vec3';

describe('R57b — Visual & anatomical realism across all 4 cardiac valves', () => {
  it('severe calcific AS shows a truly restricted triangular/stellate orifice right on canonical PSAX-AV across systole', () => {
    // Non-AS cases must have zero calcific stiffness (100% unchanged geometry)
    for (const ci of CASE_INPUTS) {
      const c = loadCaseById(ci.id);
      const stiff = aorticStiffness(c.anatomy.aorticValve.cuspThicknessCm);
      if (ci.id === 'aortic-stenosis-severe') {
        assert.equal(stiff, 1, 'severe AS must have full calcific stiffness = 1');
      } else {
        assert.equal(stiff, 0, `${ci.id} must have zero calcific stiffness (got ${stiff})`);
        assert.equal(
          aorticCoaptHalf(c.anatomy.aorticValve.cuspThicknessCm, 1),
          AV_COAPT_HALF,
          `${ci.id} coaptation half-width must match calibrated AV_COAPT_HALF`,
        );
      }
    }

    const c = loadCaseById('aortic-stenosis-severe');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const A = anchorsCached(heart);
    const view = getViewTarget('psax-av')!;
    const bf = canonicalBeam(view, heart, thorax);
    const oH = torsoToHeart(heart.frame, bf.origin);
    const nH = normalize(
      v3(
        dot(bf.normal, heart.frame.ex),
        dot(bf.normal, heart.frame.ey),
        dot(bf.normal, heart.frame.ez),
      ),
    );
    const uH = normalize(cross(Math.abs(nH.y) < 0.9 ? v3(0, 1, 0) : v3(1, 0, 0), nH));
    const vH = cross(nH, uH);
    const s = makeSample();

    const areas: Record<string, number> = {};
    for (const ph of [0.18, 0.22, 0.26, 0.29, 0.33]) {
      const st = cycleStateAt(tables, ph);
      const pose = computeHeartPose(heart, st);
      const cx = A.avCenter.x + pose.swingX,
        cy = A.avCenter.y,
        cz = A.avCenter.z + pose.zAnn * ROOT_EXCURSION;
      const tPlane = -dot(nH, sub({ x: cx, y: cy, z: cz }, oH)) / dot(nH, A.avAxis);
      const nPhi = 96,
        dPhi = (2 * Math.PI) / nPhi;
      let area = 0;
      for (let i = 0; i < nPhi; i++) {
        const phi = (i + 0.5) * dPhi;
        const cphi = Math.cos(phi),
          sphi = Math.sin(phi);
        let r = 0;
        for (; r < 1.8; r += 0.01) {
          const px = cx + A.avAxis.x * tPlane + (uH.x * cphi + vH.x * sphi) * r;
          const py = cy + A.avAxis.y * tPlane + (uH.y * cphi + vH.y * sphi) * r;
          const pz = cz + A.avAxis.z * tPlane + (uH.z * cphi + vH.z * sphi) * r;
          if (
            classifyHeart(heart, pose, px, py, pz, s) &&
            (s.tissue === Tissue.Valve || s.tissue === Tissue.VesselWall)
          ) {
            break;
          }
        }
        area += 0.5 * r * r * dPhi;
      }
      areas[ph.toFixed(2)] = area;
    }

    // Previously canonical PSAX-AV measured 1.72–2.20 cm² (falsely wide); now restricted severe AS throughout systole
    assert.ok(
      areas['0.29']! <= 1.05 && areas['0.29']! >= 0.78,
      `peak-systole canonical PSAX-AV severe AS area ${areas['0.29']!.toFixed(2)} cm² expected in [0.78, 1.05]`,
    );
    for (const [ph, area] of Object.entries(areas)) {
      assert.ok(
        area <= 1.18,
        `canonical PSAX-AV severe AS area at phase ${ph} is ${area.toFixed(2)} cm² (must stay <= 1.18 cm², was 2.20)`,
      );
    }

    // Preserve authentic triangular/stellate tricuspid shape (commissures wider than cusp centres, not a circular donut)
    const peakPose = computeHeartPose(heart, cycleStateAt(tables, 0.29));
    const tipCenter = aorticCuspTip(peakPose.valves.aortic, peakPose.valves.root, 0);
    const tipComm = aorticCuspTip(peakPose.valves.aortic, peakPose.valves.root, 0.85);
    assert.ok(
      tipComm.r > tipCenter.r * 1.15,
      `severe AS tips must retain triangular/stellate tricuspid contour (comm ${tipComm.r.toFixed(2)} > 1.15 * center ${tipCenter.r.toFixed(2)})`,
    );
    assert.ok(aorticCoaptHalf(0.25, 1) > AV_COAPT_HALF * 2, 'closed severe AS coaptation fin must be visibly thickened');
  });

  it('HOCM SAM bends progressively from basal curtain to distal tip and MVP billows convexly into LA', () => {
    // Progressive SAM bend (0.24 basal < 0.76 mid < 1.0 tip)
    const s0 = mitralSegOpenness(0, 1.0, 0, 0);
    const s1 = mitralSegOpenness(0, 1.0, 0, 1);
    const s2 = mitralSegOpenness(0, 1.0, 0, 2);
    assert.ok(s0 < s1 && s1 < s2 && s2 === 1.0, `SAM bend must be progressive (${s0}, ${s1}, ${s2})`);

    // MVP smooth convex atrial billowing arch on closed prolapsing posterior leaflet (negative tent)
    assert.equal(mitralClosedArchCm(0.35, 0), 0);
    assert.equal(mitralClosedArchCm(0.35, 1), 0);
    assert.ok(mitralClosedArchCm(-0.5, 0) < -0.15, 'prolapsing basal segment must billow toward LA');
    assert.ok(mitralClosedArchCm(-0.5, 1) < -0.2, 'prolapsing mid-belly must billow deepest toward LA');
    assert.equal(mitralClosedArchCm(-0.5, 2), 0, 'free edge curves back toward coaptation');

    // MVP mid-systole posterior leaflet forms a true convex LA dome (mid-belly strictly more atrial than free edge)
    const mvp = loadCaseById('mvp-primary-mr');
    const { heart: mvpHeart, tables: mvpTables } = buildCaseModels(mvp, REST_PATIENT);
    const mvpPose = computeHeartPose(mvpHeart, cycleStateAt(mvpTables, 0.25));
    const pBase: number[] = [];
    const pMid: number[] = [];
    const pTip: number[] = [];
    mitralLeafletPoint(mvpPose.valves.mitral, 1, 0, 0.33, pBase);
    mitralLeafletPoint(mvpPose.valves.mitral, 1, 0, 0.66, pMid);
    mitralLeafletPoint(mvpPose.valves.mitral, 1, 0, 1.0, pTip);
    assert.ok(
      pMid[2]! < mvpPose.valves.mitral.cz - 0.4,
      `MVP P2 mid-belly z=${pMid[2]!.toFixed(2)} must billow clearly into LA above hinge z=${mvpPose.valves.mitral.cz.toFixed(2)}`,
    );
    assert.ok(
      pTip[2]! > pMid[2]! + 0.02,
      `MVP P2 free edge z=${pTip[2]!.toFixed(2)} must curve back toward coaptation from convex mid-belly dome z=${pMid[2]!.toFixed(2)}`,
    );
  });

  it('tricuspid valve eliminates septal radial thickness inflation, has contiguous sectors, and tents apically in PH', () => {
    const norm = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const ph = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
    const normSys = computeHeartPose(norm.heart, cycleStateAt(norm.tables, 0.26));
    const phSys = computeHeartPose(ph.heart, cycleStateAt(ph.tables, 0.26));

    // Contiguous 3-leaflet sectors sum tightly around 2π with balanced commissural blending
    const tvZones = normSys.valves.tv.zones;
    assert.equal(tvZones.length, 3);
    const totalSpan = tvZones.reduce((acc, z) => acc + 2 * z.halfSpan, 0);
    assert.ok(totalSpan <= 2 * Math.PI + 0.4, `TV sectors total span ${totalSpan.toFixed(2)} rad must not excessively overlap`);

    // Physical septal thickness in unwarped `skirtDistance` eliminates the 1.7–2.2× warped-metric radial bloat
    const normDia = computeHeartPose(norm.heart, cycleStateAt(norm.tables, 0.65));
    const tv = normDia.valves.tv;
    const measureRadialWidth = (phi: number, warped: boolean): number => {
      const ca = Math.cos(phi),
        sa = Math.sin(phi);
      let inside = 0;
      const zTest = tv.cz + 0.7;
      for (let r = 0.2; r <= tv.R + 2.0; r += 0.005) {
        const halfT = skirtDistance(tv.cx + r * ca, tv.cy + r * sa, zTest, tv, warped);
        if (skirtHit.d < halfT) inside += 0.005;
      }
      return inside;
    };
    const wUnwarped = measureRadialWidth(0.35, false);
    const wWarped = measureRadialWidth(0.35, true);
    assert.ok(wUnwarped > 0.04 && wWarped > 0.04, `septal TV leaflet must be intersected (unwarped=${wUnwarped.toFixed(3)}, warped=${wWarped.toFixed(3)})`);
    assert.ok(
      wWarped / wUnwarped >= 1.45,
      `unwarped skirtDistance must cut warped-metric septal inflation sharply (warped=${wWarped.toFixed(3)}, unwarped=${wUnwarped.toFixed(3)})`,
    );
    assert.ok(
      wUnwarped <= 0.28,
      `unwarped septal radial width ${wUnwarped.toFixed(3)} cm must match physical slanted leaflet width (~0.27 cm, <= 0.28 cm vs warped ${wWarped.toFixed(3)} cm)`,
    );

    // PH functional TR shows deeper apical mid-belly tenting than normal closed TV
    const normMidZ = normSys.valves.tv.zones[0]!.prof[5]!;
    const phMidZ = phSys.valves.tv.zones[0]!.prof[5]!;
    assert.ok(
      phMidZ > normMidZ + 0.12,
      `PH systolic TV mid-belly tenting depth ${phMidZ.toFixed(2)} cm must exceed normal ${normMidZ.toFixed(2)} cm by > 1.2 mm`,
    );
  });

  it('pulmonary valve scales dynamically in PH while keeping normal exact, and exports valve grazing constants', () => {
    const normA = anchorsCached(buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT).heart);
    const phA = anchorsCached(buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT).heart);
    assert.equal(normA.paRootR, 1.15);
    assert.equal(normA.pvR, 1.05);
    assert.ok(phA.paRootR > 1.25, `PH paRootR ${phA.paRootR.toFixed(2)} must dilate with trunk diameter`);
    assert.ok(phA.pvR > 1.15, `PH pvR ${phA.pvR.toFixed(2)} must dilate with trunk diameter`);
    assert.ok(AV_CLOSED_GRAZING_FLOOR > 0.15 && TV_GRAZING_DIFFUSE_BOOST >= 0.25 && PV_GRAZING_DIFFUSE_BOOST > 0.5);
  });
});
