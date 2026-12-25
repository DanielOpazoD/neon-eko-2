import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { anchorsCached } from './anchors';
import { computeHeartPose } from './heartPose';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { canonicalBeam, getViewTarget } from '@/simulator/windows/viewTargets';
import { ROOT_EXCURSION, heartToTorso, torsoToHeart } from './heartFrame';
import { classifyHeart } from './classify';
import { makeSample, Structure, Tissue } from './tissue';
import {
  AV_COAPT_HALF,
  AV_CONTRACTION_COEFFICIENT,
  AV_PHI0,
  aorticCoaptHalf,
  aorticCoaptNodule,
  aorticCuspDistance,
  aorticCuspTip,
  aorticHit,
  aorticOrificeAreaCm2,
  aorticOutwardNodule,
  aorticStiffness,
  buildAorticValve,
  rootRadiusAt,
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
import { add, cross, dot, normalize, scale, sub, v3 } from '@/core/vec3';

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

  it('severe calcific AS breaks 3-fold CAD symmetry with aperiodic outward aortic-face bosses (systole + diastole) and monotone GOA without inward encroachment', () => {
    // 1. Outward calcific nodularity is sharply aperiodic & lumpy at distal cusps (no 3-fold periodic beads)
    const samplesAt096: number[] = [];
    for (let i = 0; i < 72; i++) {
      const phi = (i / 72) * 2 * Math.PI;
      samplesAt096.push(aorticOutwardNodule(0.96, phi, 3, 0.2));
    }
    const maxDistalNodule = Math.max(...samplesAt096);
    const minDistalNodule = Math.min(...samplesAt096);
    assert.ok(
      maxDistalNodule >= 0.55 && minDistalNodule <= 0.05,
      `distal outward calcific nodularity must be coarse & localized (range [${minDistalNodule.toFixed(2)}, ${maxDistalNodule.toFixed(2)}])`,
    );
    // 3-fold shifted samples must differ strongly (aperiodic plaques, not identical beads on all 3 cusps)
    let shiftDiffSum = 0;
    for (let i = 0; i < 72; i++) shiftDiffSum += Math.abs(samplesAt096[i]! - samplesAt096[(i + 24) % 72]!);
    assert.ok(
      shiftDiffSum / 72 >= 0.12,
      `outward nodules must break 3-fold periodicity (mean 120° shift diff ${(shiftDiffSum / 72).toFixed(3)} < 0.12)`,
    );

    // 2. Monotonicity sweep of aorticOrificeAreaCm2 across open ∈ [0, 1] for severe AS (calibration solver requirement)
    const asCase = loadCaseById('aortic-stenosis-severe');
    const asModels = buildCaseModels(asCase, REST_PATIENT);
    const asPose = computeHeartPose(asModels.heart, cycleStateAt(asModels.tables, 0.29));
    const root = asPose.valves.root;
    let prevArea = -1;
    let firstPositiveOpen = -1;
    for (let step = 0; step <= 50; step++) {
      const open = step / 50;
      const area = aorticOrificeAreaCm2(buildAorticValve(root.count, open, asPose.valves.aortic.thickness), root);
      if (area > 0 && firstPositiveOpen < 0) firstPositiveOpen = open;
      if (prevArea > 0) {
        assert.ok(
          area > prevArea,
          `aorticOrificeAreaCm2 must strictly increase once open at open=${open.toFixed(2)} (${area.toFixed(4)} <= ${prevArea.toFixed(4)})`,
        );
      } else {
        assert.ok(area >= prevArea, `aorticOrificeAreaCm2 must be non-decreasing at open=${open.toFixed(2)}`);
      }
      prevArea = area;
    }
    assert.ok(firstPositiveOpen > 0 && firstPositiveOpen <= 0.22, `thick AS cusps must separate by open<=0.22 (got ${firstPositiveOpen})`);

    // 3. Severe AS peak systole: inter-cusp free-margin asymmetry AND outward-only growth (zero inward encroachment!)
    const asA = anchorsCached(asModels.heart);
    const asCx = asA.avCenter.x + asPose.swingX;
    const asCy = asA.avCenter.y;
    const asCz = asA.avCenter.z + asPose.zAnn * ROOT_EXCURSION;
    const s = makeSample();
    const tTip = aorticCuspTip(asPose.valves.aortic, asPose.valves.root, 0).t - 0.04;

    const cuspInnerR: number[] = [];
    for (let k = 0; k < 3; k++) {
      const phi = AV_PHI0 + (k * 2 * Math.PI) / 3;
      const u = Math.cos(phi),
        v = Math.sin(phi);
      let rIn = -1;
      for (let r = 0; r < 1.4; r += 0.005) {
        const px = asCx + asA.avAxis.x * tTip + (asA.avE1.x * u + asA.avE2.x * v) * r;
        const py = asCy + asA.avAxis.y * tTip + (asA.avE1.y * u + asA.avE2.y * v) * r;
        const pz = asCz + asA.avAxis.z * tTip + (asA.avE1.z * u + asA.avE2.z * v) * r;
        if (classifyHeart(asModels.heart, asPose, px, py, pz, s) && s.tissue === Tissue.Valve) {
          rIn = r;
          break;
        }
      }
      assert.ok(rIn > 0.12, `AS cusp ${k} must be hit at tip plane with open lumen (rIn=${rIn})`);
      cuspInnerR.push(rIn);
    }
    const innerSpan = Math.max(...cuspInnerR) - Math.min(...cuspInnerR);
    assert.ok(
      innerSpan >= 0.16,
      `severe AS 3 cusps must show clearly visible asymmetry at 16 cm depth (inner radii ${cuspInnerR.map((v) => v.toFixed(3)).join(', ')}, span=${innerSpan.toFixed(3)} cm < 0.16)`,
    );

    // Relative cusp-body height tied to tip (not hardcoded): check outward thickness range AND zero inward shift vs baseHalf
    const tBody = tTip * 0.82;
    let minBodyThick = Infinity;
    let maxBodyThick = 0;
    let maxInwardErr = 0;
    for (let i = 0; i < 72; i++) {
      const phi = (i / 72) * 2 * Math.PI;
      const u = Math.cos(phi),
        v = Math.sin(phi);
      const per = (2 * Math.PI) / 3;
      let psi = (phi - AV_PHI0) % per;
      if (psi < 0) psi += per;
      if (psi > per / 2) psi -= per;
      if (Math.abs(psi / (per / 2)) > 0.7) continue;
      let rInFull = -1,
        rInBase = -1,
        rOutFull = -1;
      for (let r = 0; r < 1.4; r += 0.005) {
        const px = asCx + asA.avAxis.x * tBody + (asA.avE1.x * u + asA.avE2.x * v) * r;
        const py = asCy + asA.avAxis.y * tBody + (asA.avE1.y * u + asA.avE2.y * v) * r;
        const pz = asCz + asA.avAxis.z * tBody + (asA.avE1.z * u + asA.avE2.z * v) * r;
        const baseHalf = aorticCuspDistance(asPose.valves.aortic, asPose.valves.root, tBody, r, phi);
        if (rInBase < 0 && aorticHit.d < baseHalf) rInBase = r;
        if (classifyHeart(asModels.heart, asPose, px, py, pz, s) && s.tissue === Tissue.Valve) {
          if (rInFull < 0) rInFull = r;
          rOutFull = r;
        } else if (rInFull >= 0 && r > rOutFull + 0.15) break;
      }
      if (rInFull >= 0 && rInBase >= 0) {
        const th = rOutFull - rInFull;
        if (th < minBodyThick) minBodyThick = th;
        if (th > maxBodyThick) maxBodyThick = th;
        // Outward nodules must NOT shift the inner lumen edge inward compared to bare baseHalf
        maxInwardErr = Math.max(maxInwardErr, rInBase - rInFull);
      }
    }
    assert.ok(
      maxBodyThick - minBodyThick >= 0.12,
      `severe AS outward bosses must produce >= 1.2 mm azimuthal thickness heterogeneity (range [${minBodyThick.toFixed(3)}, ${maxBodyThick.toFixed(3)}] cm)`,
    );
    assert.ok(
      maxInwardErr <= 0.015,
      `outward calcific nodules must not encroach on inner lumen edge (max inward shift ${maxInwardErr.toFixed(3)} cm > 0.015)`,
    );

    // 4. Closed diastole: signedOut tracks the aortic/sinus face axially AND coaptation fins thicken coarsely in-plane
    const asDias = computeHeartPose(asModels.heart, cycleStateAt(asModels.tables, 0.02));
    const phiPlaque = 2.25;
    aorticCuspDistance(asDias.valves.aortic, asDias.valves.root, 0.45, 0.55, phiPlaque);
    const signedAbove = aorticHit.signedOut;
    aorticCuspDistance(asDias.valves.aortic, asDias.valves.root, -0.15, 0.55, phiPlaque);
    const signedBelow = aorticHit.signedOut;
    assert.ok(
      signedAbove > 0.05 && signedBelow < -0.05,
      `closed-diastole signedOut must be >0 on aortic face (${signedAbove.toFixed(3)}) and <0 on ventricular face (${signedBelow.toFixed(3)})`,
    );
    assert.ok(
      aorticCoaptNodule(0.05, 1.0, 3) >= 0.55 && aorticCoaptNodule(0.54, 0.4, 3) >= 0.55,
      'closed severe AS coaptation hub and arms must have strong nodular thickening in PSAX-AV',
    );
    // End-to-end closed-diastole check right along the ACTUAL canonical PSAX-AV scan plane (not a hardcoded offset)
    const normDiasModels = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const normDiasPose = computeHeartPose(normDiasModels.heart, cycleStateAt(normDiasModels.tables, 0.02));
    const psaxView = getViewTarget('psax-av')!;
    const scanClosedPsaxAv = (
      m: ReturnType<typeof buildCaseModels>,
      p: ReturnType<typeof computeHeartPose>,
    ): { hits: number; thickMemHits: number } => {
      const anch = anchorsCached(m.heart);
      const bfPsax = canonicalBeam(psaxView, m.heart, m.thorax);
      const avT = heartToTorso(m.heart.frame, {
        x: anch.avCenter.x + p.swingX,
        y: anch.avCenter.y,
        z: anch.avCenter.z + p.zAnn * ROOT_EXCURSION,
      });
      const d0 = sub(avT, bfPsax.origin);
      const r0 = dot(d0, bfPsax.forward);
      const l0 = dot(d0, bfPsax.lateral);
      let hits = 0,
        thickMemHits = 0;
      for (let dr = -1.2; dr <= 1.2; dr += 0.05) {
        for (let dl = -1.2; dl <= 1.2; dl += 0.05) {
          const pt = add(bfPsax.origin, add(scale(bfPsax.forward, r0 + dr), scale(bfPsax.lateral, l0 + dl)));
          const pH = torsoToHeart(m.heart.frame, pt);
          if (classifyHeart(m.heart, p, pH.x, pH.y, pH.z, s) && s.structure === Structure.AorticValve) {
            hits++;
            if ((s.membraneCm ?? 0) >= 0.25) thickMemHits++;
          }
        }
      }
      return { hits, thickMemHits };
    };
    const asClosedScan = scanClosedPsaxAv(asModels, asDias);
    const normClosedScan = scanClosedPsaxAv(normDiasModels, normDiasPose);
    assert.ok(
      asClosedScan.hits >= normClosedScan.hits * 2.0 && asClosedScan.thickMemHits >= asClosedScan.hits * 0.7,
      `closed severe AS on actual canonical PSAX-AV (${asClosedScan.hits} hits, ${asClosedScan.thickMemHits} with membraneCm>=0.25) must be >=2x thicker than normal (${normClosedScan.hits})`,
    );
    // Open systolic distal cusps show true dark-fibrous (0 extraReflect, thin membraneCm) to bright-plaque contrast
    let maxOpenTipReflect = 0;
    let minOpenTipReflect = 1;
    let minOpenMem = 10;
    let maxOpenMem = 0;
    for (let i = 0; i < 72; i++) {
      const phi = (i / 72) * 2 * Math.PI;
      const u = Math.cos(phi),
        v = Math.sin(phi);
      for (let r = 0.2; r < 1.3; r += 0.015) {
        const px = asCx + asA.avAxis.x * tTip + (asA.avE1.x * u + asA.avE2.x * v) * r;
        const py = asCy + asA.avAxis.y * tTip + (asA.avE1.y * u + asA.avE2.y * v) * r;
        const pz = asCz + asA.avAxis.z * tTip + (asA.avE1.z * u + asA.avE2.z * v) * r;
        if (classifyHeart(asModels.heart, asPose, px, py, pz, s) && s.tissue === Tissue.Valve) {
          if (s.extraReflect > maxOpenTipReflect) maxOpenTipReflect = s.extraReflect;
          if (s.extraReflect < minOpenTipReflect) minOpenTipReflect = s.extraReflect;
          const mem = s.membraneCm ?? 0;
          if (mem > 0 && mem < minOpenMem) minOpenMem = mem;
          if (mem > maxOpenMem) maxOpenMem = mem;
        }
      }
    }
    assert.ok(
      minOpenTipReflect <= 0.02 && maxOpenTipReflect >= 0.24 && maxOpenTipReflect <= 0.42 && maxOpenMem >= minOpenMem * 4,
      `open systolic tip must span fibrous gray to bright plaque below comet-tail threshold ([${minOpenTipReflect.toFixed(2)}, ${maxOpenTipReflect.toFixed(2)}], membraneCm [${minOpenMem.toFixed(3)}, ${maxOpenMem.toFixed(3)}])`,
    );

    // Direct 5°-step wall-bridging check on canonical PSAX-AV across early, mid-peak, and peak systole:
    // calcified cusp bodies must anchor flush (gap <= 0.05 cm) into the sinus wall at fused commissures
    // (33%-67% of the circle) while preserving dark anechoic sinus-of-Valsalva pockets behind mid-bellies.
    const bfAsPsax = canonicalBeam(psaxView, asModels.heart, asModels.thorax);
    const oHAs = torsoToHeart(asModels.heart.frame, bfAsPsax.origin);
    const nHAs = normalize(
      v3(
        dot(bfAsPsax.normal, asModels.heart.frame.ex),
        dot(bfAsPsax.normal, asModels.heart.frame.ey),
        dot(bfAsPsax.normal, asModels.heart.frame.ez),
      ),
    );
    for (const phSys of [0.21, 0.26, 0.29]) {
      const pSys = computeHeartPose(asModels.heart, cycleStateAt(asModels.tables, phSys));
      const cxS = asA.avCenter.x + pSys.swingX,
        cyS = asA.avCenter.y,
        czS = asA.avCenter.z + pSys.zAnn * ROOT_EXCURSION;
      const tPl = -dot(nHAs, sub({ x: cxS, y: cyS, z: czS }, oHAs)) / dot(nHAs, asA.avAxis);
      let contBridged = 0;
      let outerMemSum = 0;
      let outerMemN = 0;
      for (let i = 0; i < 72; i++) {
        const phi = (i / 72) * 2 * Math.PI;
        const u = Math.cos(phi),
          v = Math.sin(phi);
        const rrWall = rootRadiusAt(pSys.valves.root, tPl, phi);
        let rIn = -1,
          rOut = 0,
          curGap = 0,
          maxInternalGap = 0;
        for (let r = 0.1; r <= rrWall + 0.02; r += 0.015) {
          const px = cxS + asA.avAxis.x * tPl + (asA.avE1.x * u + asA.avE2.x * v) * r;
          const py = cyS + asA.avAxis.y * tPl + (asA.avE1.y * u + asA.avE2.y * v) * r;
          const pz = czS + asA.avAxis.z * tPl + (asA.avE1.z * u + asA.avE2.z * v) * r;
          const isAv = classifyHeart(asModels.heart, pSys, px, py, pz, s) && s.structure === Structure.AorticValve;
          if (isAv) {
            if (rIn < 0) rIn = r;
            rOut = r;
            if (curGap > maxInternalGap) maxInternalGap = curGap;
            curGap = 0;
            if (r >= 1.1 && r <= rrWall - 0.05) {
              outerMemSum += s.membraneCm ?? 0;
              outerMemN++;
            }
          } else if (rIn >= 0) {
            curGap += 0.015;
          }
        }
        // Require strict continuous valve hits from inner edge to wall (no internal non-valve gap > 0.05 cm)
        if (rIn >= 0 && maxInternalGap <= 0.05 && Math.max(0, rrWall - rOut) <= 0.05) contBridged++;
      }
      assert.ok(
        contBridged >= 24 && contBridged <= 48,
        `PSAX-AV systole ph=${phSys}: continuously wall-bridged rays ${contBridged}/72 (${((100 * contBridged) / 72).toFixed(1)}%) must anchor at fused commissures [33%, 67%] while preserving dark sinus blood pockets`,
      );
      const meanOuterMem = outerMemSum / Math.max(1, outerMemN);
      assert.ok(
        meanOuterMem >= 0.14,
        `PSAX-AV systole ph=${phSys}: outer bridged cusp body mean membraneCm ${meanOuterMem.toFixed(3)} cm must stay >= 0.14 cm (no dark outer moat)`,
      );
    }

    // 5. Calibrated GOA remains exact (EOA / Cc within 1.5%)
    const goa = aorticOrificeAreaCm2(asPose.valves.aortic, asPose.valves.root);
    const targetGoa = asCase.hemodynamics.avEffectiveAreaCm2 / AV_CONTRACTION_COEFFICIENT;
    assert.ok(
      Math.abs(goa - targetGoa) / targetGoa < 0.015,
      `severe AS GOA ${goa.toFixed(3)} cm² must stay within 1.5% of calibrated ${targetGoa.toFixed(3)} cm²`,
    );

    // 6. Normal (systole) & severe AR (diastole) stay strictly 3-fold symmetric and preserve exact AR diastolic EROA
    for (const [id, ph] of [
      ['normal-excellent-window', 0.25],
      ['aortic-regurgitation-severe', 0.72],
    ] as const) {
      const c = loadCaseById(id);
      const m = buildCaseModels(c, REST_PATIENT);
      const pose = computeHeartPose(m.heart, cycleStateAt(m.tables, ph));
      assert.equal(aorticStiffness(pose.valves.aortic.thickness), 0, `${id}: stiffness must be 0`);
      const A = anchorsCached(m.heart);
      const cx = A.avCenter.x + pose.swingX,
        cy = A.avCenter.y,
        cz = A.avCenter.z + pose.zAnn * ROOT_EXCURSION;
      const tCheck = ph < 0.5 ? aorticCuspTip(pose.valves.aortic, pose.valves.root, 0).t - 0.05 : 0.35;
      const hitRadii: number[] = [];
      for (let k = 0; k < 3; k++) {
        const phi = AV_PHI0 + (k * 2 * Math.PI) / 3;
        const u = Math.cos(phi),
          v = Math.sin(phi);
        let firstR = -1;
        for (let r = 0; r < 1.5; r += 0.005) {
          const px = cx + A.avAxis.x * tCheck + (A.avE1.x * u + A.avE2.x * v) * r;
          const py = cy + A.avAxis.y * tCheck + (A.avE1.y * u + A.avE2.y * v) * r;
          const pz = cz + A.avAxis.z * tCheck + (A.avE1.z * u + A.avE2.z * v) * r;
          if (classifyHeart(m.heart, pose, px, py, pz, s) && s.tissue === Tissue.Valve) {
            firstR = r;
            break;
          }
        }
        hitRadii.push(firstR);
      }
      assert.ok(
        Math.max(...hitRadii) - Math.min(...hitRadii) <= 0.01,
        `${id} at ph=${ph}: all 3 cusps must remain 3-fold symmetric (hit radii ${hitRadii.join(', ')})`,
      );
      if (id === 'aortic-regurgitation-severe') {
        const arArea = aorticOrificeAreaCm2(pose.valves.aortic, pose.valves.root);
        const expectedAr = (c.hemodynamics.regurgitation.ar?.eroaCm2 ?? 0) / AV_CONTRACTION_COEFFICIENT;
        assert.ok(
          Math.abs(arArea - expectedAr) < 0.02,
          `severe AR diastolic orifice area ${arArea.toFixed(3)} must preserve calibrated ${expectedAr.toFixed(3)} cm²`,
        );
      }
    }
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
