import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { anchorsCached } from './anchors';
import { computeHeartPose } from './heartPose';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { canonicalBeam, getViewTarget } from '@/simulator/windows/viewTargets';
import { ROOT_EXCURSION, torsoToHeart } from './heartFrame';
import { classifyHeart } from './classify';
import { makeSample, Structure, Tissue } from './tissue';
import { AV_PHI0, aorticOpenCuspRadius, rootRadiusAt } from './aorticValve';
import { lvTrabecularRelief, papillaryFluting } from './lvWall';
import { dot, normalize, sub, v3 } from '@/core/vec3';

describe('R98 Wave 1 · Valves & PSAX Anatomical Fidelity (PR #107)', () => {
  it('opens normal tricuspid aortic valve into a flat-sided rounded triangle seated at the 3 commissures (no concentric circle)', () => {
    // Pure scalar contract: at cusp center (aq=0) sits near hangR; at commissure (aq=1) seats onto wallR
    const r0 = aorticOpenCuspRadius(1.55, 0.96, 0, 3, 0);
    const rMid = aorticOpenCuspRadius(1.52, 0.96, 0.5, 3, 0);
    const rComm = aorticOpenCuspRadius(1.48, 0.96, 1.0, 3, 0);
    assert.ok(Math.abs(r0 - 0.96) < 0.01, `cusp centre radius ${r0.toFixed(3)} must preserve PLAX hangR`);
    // Flat-sided triangle chord: x(30°) = r(30°) * cos(30°) stays close to r(0°) (not curving inward like a circle)
    const xMid = rMid * Math.cos(Math.PI / 6);
    assert.ok(xMid >= r0 * 0.96, `open cusp belly must stay flat-sided (xMid=${xMid.toFixed(3)} vs r0=${r0.toFixed(3)})`);
    assert.ok(rComm >= 1.46 && rComm / r0 >= 1.5, `commissural vertex must seat on root wall (rComm=${rComm.toFixed(3)}, ratio=${(rComm / r0).toFixed(2)})`);

    // End-to-end canonical PSAX-AV systole check on normal heart
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const A = anchorsCached(heart);
    const bf = canonicalBeam(getViewTarget('psax-av')!, heart, thorax);
    const oH = torsoToHeart(heart.frame, bf.origin);
    const nH = normalize(
      v3(dot(bf.normal, heart.frame.ex), dot(bf.normal, heart.frame.ey), dot(bf.normal, heart.frame.ez)),
    );
    const pose = computeHeartPose(heart, cycleStateAt(tables, 0.22));
    const cx = A.avCenter.x + pose.swingX,
      cy = A.avCenter.y,
      cz = A.avCenter.z + pose.zAnn * ROOT_EXCURSION;
    const tPlane = -dot(nH, sub({ x: cx, y: cy, z: cz }, oH)) / dot(nH, A.avAxis);
    const s = makeSample();
    const hitAt = (deg: number): { rIn: number; rOut: number; wR: number } => {
      const phi = AV_PHI0 + (deg * Math.PI) / 180;
      const u = Math.cos(phi),
        v = Math.sin(phi);
      const wR = rootRadiusAt(pose.valves.root, tPlane, phi);
      let rIn = -1,
        rOut = -1;
      for (let r = 0; r <= wR + 0.02; r += 0.01) {
        const px = cx + A.avAxis.x * tPlane + (A.avE1.x * u + A.avE2.x * v) * r;
        const py = cy + A.avAxis.y * tPlane + (A.avE1.y * u + A.avE2.y * v) * r;
        const pz = cz + A.avAxis.z * tPlane + (A.avE1.z * u + A.avE2.z * v) * r;
        if (classifyHeart(heart, pose, px, py, pz, s) && s.tissue === Tissue.Valve) {
          if (rIn < 0) rIn = r;
          rOut = r;
        }
      }
      return { rIn, rOut, wR };
    };
    const h0 = hitAt(0);
    const h30 = hitAt(30);
    const h50 = hitAt(50);
    assert.ok(h0.rIn > 0.9 && h30.rIn > 1.1 && h50.rOut > 1.4, `open cusp hits: 0°=${h0.rIn}, 30°=${h30.rIn}, 50°=${h50.rOut}`);
    // Clear dark sinus blood crescent behind cusp center (>= 4 mm) while corner meets wall within <= 0.8 mm
    assert.ok(h0.wR - h0.rOut >= 0.42, `cusp centre sinus pocket ${(h0.wR - h0.rOut).toFixed(2)} cm must be >= 0.42 cm`);
    assert.ok(h50.wR - h50.rOut <= 0.08, `commissural corner gap ${(h50.wR - h50.rOut).toFixed(2)} cm must seat flush <= 0.08 cm`);
    assert.ok(h50.rIn / h0.rIn >= 1.32, `triangular flare h50/h0=${(h50.rIn / h0.rIn).toFixed(2)} must exceed 1.32 (was 1.25 circle)`);
  });

  it('preserves dark sinus-of-Valsalva pockets behind severe calcific AS cusps without losing commissural anchoring', () => {
    const c = loadCaseById('aortic-stenosis-severe');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const A = anchorsCached(heart);
    const bf = canonicalBeam(getViewTarget('psax-av')!, heart, thorax);
    const oH = torsoToHeart(heart.frame, bf.origin);
    const nH = normalize(
      v3(dot(bf.normal, heart.frame.ex), dot(bf.normal, heart.frame.ey), dot(bf.normal, heart.frame.ez)),
    );
    const pose = computeHeartPose(heart, cycleStateAt(tables, 0.23));
    const cx = A.avCenter.x + pose.swingX,
      cy = A.avCenter.y,
      cz = A.avCenter.z + pose.zAnn * ROOT_EXCURSION;
    const tPlane = -dot(nH, sub({ x: cx, y: cy, z: cz }, oH)) / dot(nH, A.avAxis);
    const s = makeSample();
    let pocketRays = 0;
    for (let i = 0; i < 72; i++) {
      const phi = (i / 72) * 2 * Math.PI;
      const u = Math.cos(phi),
        v = Math.sin(phi);
      const wR = rootRadiusAt(pose.valves.root, tPlane, phi);
      let seenValve = false;
      let outerBloodCm = 0;
      for (let r = 0.1; r <= wR; r += 0.02) {
        const px = cx + A.avAxis.x * tPlane + (A.avE1.x * u + A.avE2.x * v) * r;
        const py = cy + A.avAxis.y * tPlane + (A.avE1.y * u + A.avE2.y * v) * r;
        const pz = cz + A.avAxis.z * tPlane + (A.avE1.z * u + A.avE2.z * v) * r;
        if (classifyHeart(heart, pose, px, py, pz, s)) {
          if (s.tissue === Tissue.Valve) seenValve = true;
          else if (seenValve && s.structure === Structure.AorticRoot && s.tissue === Tissue.Blood) outerBloodCm += 0.02;
        }
      }
      if (outerBloodCm >= 0.14) pocketRays++;
    }
    assert.ok(
      pocketRays >= 22,
      `Severe AS PSAX-AV systole must preserve visible dark sinus-of-Valsalva pockets on >= 22/72 rays (got ${pocketRays}/72)`,
    );
  });

  it('gives AL and PM papillary muscles C¹-smooth asymmetric lobulation while keeping basal LV caliper zone smooth', () => {
    let maxAbs = 0;
    let asymSum = 0;
    let n = 0;
    for (let ix = -10; ix <= 10; ix++) {
      const mx = ix * 0.25;
      // Strict C¹ continuity across my = 0 (AL papillary straddles y = 0 in systole)
      const jump0 = Math.abs(papillaryFluting(mx, 1e-4, 3.5) - papillaryFluting(mx, -1e-4, 3.5));
      assert.ok(jump0 < 1e-3, `papillaryFluting must have zero cliff at my=0 (mx=${mx}: jump=${jump0})`);
      for (let iy = 2; iy <= 10; iy++) {
        const my = iy * 0.25;
        const al = papillaryFluting(mx, my, 3.5);
        const pm = papillaryFluting(mx, -my - 0.8, 3.5);
        maxAbs = Math.max(maxAbs, Math.abs(al), Math.abs(pm));
        asymSum += Math.abs(al - pm);
        n++;
      }
    }
    assert.ok(maxAbs >= 0.06 && maxAbs <= 0.11, `papillary lobulation amplitude ${maxAbs.toFixed(3)} cm must be visible yet bounded in [0.06, 0.11]`);
    assert.ok(asymSum / n >= 0.02, `AL vs PM papillary lobulation must be asymmetric (mean diff ${(asymSum / n).toFixed(3)} cm)`);
    // Defensive domain check on exported aorticOpenCuspRadius
    assert.ok(Number.isFinite(aorticOpenCuspRadius(1.5, 0.96, 2.0, 3, 0)) && aorticOpenCuspRadius(1.5, 0.96, 2.0, 3, 0) > 0);
    // Basal PLAX caliper protection remains strictly 0
    assert.equal(lvTrabecularRelief(0.5, -3.0, 0.45, 0.4), 0);
  });
});
