import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import {
  LAA_BASE_R_CM,
  LAA_R_REF_CM,
  LAA_TIP_DY_ANALYTIC_CM,
  LAA_TIP_DY_CM,
  LAA_TIP_R_CM,
} from './atrialAppendages';
import { classifyHeart, computeHeartPose } from './heartModel';
import { atrialReferenceHeart, heartAnchors } from './anchors';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { makeSample, Structure, Tissue } from './tissue';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  IAS_WALL_OBLIQUE,
  PERI_ATRIAL_GAIN,
  RA_WALL_NORMAL_GAIN,
} from '@/simulator/renderer/acoustic/acoustics';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { torsoToHeart } from './heartFrame';
import { add, normalize, scale, sub } from '@/core/vec3';

describe('Wave 5 · Atria, IAS, Conical LAA & Venous Confluence Fidelity', () => {
  it('enforces conical tapering analytic LAA and balanced atrial/IAS/retro-atrial acoustics synced to GLSL', () => {
    // 1. Conical analytic LAA tapers from wide ostium to narrower tip (no bulbous club) while keeping Rodero CT untouched
    assert.ok(
      LAA_TIP_R_CM < LAA_BASE_R_CM,
      `Analytic LAA must taper toward its tip: base=${LAA_BASE_R_CM} -> tip=${LAA_TIP_R_CM}`,
    );
    assert.ok(LAA_TIP_DY_ANALYTIC_CM < LAA_TIP_DY_CM);
    assert.equal(LAA_R_REF_CM, 0.55);

    // 2. Balanced atrial/septal/retro-atrial acoustic constants exported identically to GLSL
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.IAS_WALL_OBLIQUE, IAS_WALL_OBLIQUE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.RA_WALL_NORMAL_GAIN, RA_WALL_NORMAL_GAIN);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.PERI_ATRIAL_GAIN, PERI_ATRIAL_GAIN);
    assert.ok(IAS_WALL_OBLIQUE <= 0.95 && IAS_WALL_OBLIQUE >= 0.75);
    assert.ok(RA_WALL_NORMAL_GAIN <= 0.9 && RA_WALL_NORMAL_GAIN >= 0.75);
    assert.ok(PERI_ATRIAL_GAIN <= 0.56 && PERI_ATRIAL_GAIN >= 0.45);
  });

  it('tapers the analytic hepatic vein organically toward the liver while preserving smooth caval confluence and Rodero CT invariance', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, tables } = buildCaseModels(c, REST_PATIENT);
    const refHeart = atrialReferenceHeart(heart);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.4));
    const hpRef = computeHeartPose(refHeart, cycleStateAt(tables, 0.4));
    const A = heartAnchors(heart);
    const s = makeSample();

    // Measure hepatic vein cross-sectional radius at proximal (52%) vs distal (90%) along hvA -> hvB
    const hvDir = normalize(sub(A.hvB, A.hvA));
    const up = Math.abs(hvDir.z) < 0.9 ? { x: 0, y: 0, z: 1 } : { x: 1, y: 0, z: 0 };
    const perp = normalize({
      x: hvDir.y * up.z - hvDir.z * up.y,
      y: hvDir.z * up.x - hvDir.x * up.z,
      z: hvDir.x * up.y - hvDir.y * up.x,
    });
    const measureHvRadius = (model: typeof heart, pose: typeof hp, frac: number) => {
      const p0 = add(A.hvA, scale(sub(A.hvB, A.hvA), frac));
      let maxR = 0;
      for (let r = 0.02; r <= 0.6; r += 0.01) {
        const p = add(p0, scale(perp, r));
        if (classifyHeart(model, pose, p.x, p.y, p.z, s) && s.structure === Structure.HepaticVein && s.tissue === Tissue.Blood) {
          maxR = r;
        }
      }
      return maxR;
    };

    const rProx = measureHvRadius(heart, hp, 0.52);
    const rDist = measureHvRadius(heart, hp, 0.9);
    assert.ok(
      rProx >= 0.37 && rDist >= 0.32 && rProx - rDist >= 0.025,
      `Analytic HV must taper smoothly from ostium toward liver: prox=${rProx.toFixed(2)} cm -> dist=${rDist.toFixed(2)} cm`,
    );

    // Rodero CT reference keeps uniform cylinder (rProx ≈ rDist ≈ 0.40 cm)
    const rRefProx = measureHvRadius(refHeart, hpRef, 0.52);
    const rRefDist = measureHvRadius(refHeart, hpRef, 0.9);
    assert.ok(
      Math.abs(rRefProx - rRefDist) <= 0.03,
      `Rodero CT reference HV must stay uniform: prox=${rRefProx.toFixed(2)} vs dist=${rRefDist.toFixed(2)}`,
    );

    // Subcostal-IVC slice preserves open continuous RA, IVC, and HV blood lumens
    const { thorax } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('subcostal-ivc')!, heart, thorax);
    const bf = beamFrameFromPose(poseFromControl(thorax, ctrl));
    let ivcN = 0,
      hvN = 0,
      raN = 0;
    for (let thDeg = -32; thDeg <= 32; thDeg += 1) {
      const th = (thDeg * Math.PI) / 180;
      const dir = add(scale(bf.forward, Math.cos(th)), scale(bf.lateral, Math.sin(th)));
      for (let r = 3; r <= 14; r += 0.2) {
        const hpPt = torsoToHeart(heart.frame, add(bf.origin, scale(dir, r)));
        if (!classifyHeart(heart, hp, hpPt.x, hpPt.y, hpPt.z, s) || s.tissue !== Tissue.Blood) continue;
        if (s.structure === Structure.Ivc) ivcN++;
        else if (s.structure === Structure.HepaticVein) hvN++;
        else if (s.structure === Structure.RaCavity) raN++;
      }
    }
    assert.ok(ivcN >= 150 && hvN >= 25 && raN >= 150, `Subcostal-IVC lumens must stay open (ivc=${ivcN}, hv=${hvN}, ra=${raN})`);
  });
});
