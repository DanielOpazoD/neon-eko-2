import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { add, scale } from '@/core/vec3';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { atrialReferenceHeart, heartAnchors } from './anchors';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import {
  CS_RADIUS_CM,
  CS_RAP_DILATION_MAX_CM,
  csRadiusForHeart,
  csRadiusFromRap,
} from './classify/atriaVessels';
import { torsoToHeart } from './heartFrame';
import { classifyHeart, computeHeartPose } from './heartModel';
import {
  MITRAL_ANNULUS_CALCIUM_SHARE,
  MITRAL_ANNULUS_RADIUS_CM,
  mitralAnnulusCalcium,
  mitralAnnulusDistance,
  mitralAnnulusMacThickCm,
} from './mitralValve';
import { makeSample, Structure, Tissue } from './tissue';

describe('Wave 12 · 2D Micro-Anatomy Atlas (Dynamic CS, Posterior MAC, Eustachian Valve)', () => {
  it('12A: scales coronary sinus lumen physiologically with RAP in PH/tamponade without LA unroofing or Rodero CT drift', () => {
    assert.equal(csRadiusFromRap(5), CS_RADIUS_CM);
    assert.equal(csRadiusFromRap(3), CS_RADIUS_CM);
    assert.ok(
      Math.abs(csRadiusFromRap(16) - (CS_RADIUS_CM + CS_RAP_DILATION_MAX_CM)) < 1e-12,
      'RAP 16 mmHg must saturate at CS_RADIUS_CM + CS_RAP_DILATION_MAX_CM',
    );

    const measureA2cCsBlood = (caseId: string, useRef = false) => {
      const c = loadCaseById(caseId);
      const { heart: rawHeart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const heart = useRef ? atrialReferenceHeart(rawHeart) : rawHeart;
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.92));
      const ctrl = canonicalControl(getViewTarget('a2c')!, rawHeart, thorax);
      const bf = beamFrameFromPose(poseFromControl(thorax, ctrl));
      const s = makeSample();
      let csBlood = 0;
      let laUnroofed = 0;
      for (let thDeg = -36; thDeg <= 36; thDeg += 0.4) {
        const th = (thDeg * Math.PI) / 180;
        const dir = add(scale(bf.forward, Math.cos(th)), scale(bf.lateral, Math.sin(th)));
        let prev = Structure.None;
        let prevTissue: Tissue | null = null;
        for (let r = 6; r <= 17; r += 0.1) {
          const hpPt = torsoToHeart(heart.frame, add(bf.origin, scale(dir, r)));
          const hit = classifyHeart(heart, hp, hpPt.x, hpPt.y, hpPt.z, s);
          const st = hit ? s.structure : Structure.None;
          const ti: Tissue | null = hit ? s.tissue : null;
          if (st === Structure.CoronarySinus && ti === Tissue.Blood) csBlood++;
          if (
            (prev === Structure.CoronarySinus && prevTissue === Tissue.Blood && st === Structure.LaCavity && ti === Tissue.Blood) ||
            (prev === Structure.LaCavity && prevTissue === Tissue.Blood && st === Structure.CoronarySinus && ti === Tissue.Blood)
          ) {
            laUnroofed++;
          }
          prev = st;
          prevTissue = ti;
        }
      }
      return { csBlood, laUnroofed, csR: csRadiusForHeart(heart) };
    };

    const norm = measureA2cCsBlood('normal-excellent-window');
    const ph = measureA2cCsBlood('pulmonary-hypertension-rv');
    const tamp = measureA2cCsBlood('pericardial-effusion-tamponade');
    const phRef = measureA2cCsBlood('pulmonary-hypertension-rv', true);

    assert.equal(norm.csR, CS_RADIUS_CM);
    assert.ok(ph.csR >= 0.44 && tamp.csR >= 0.47, `PH/tamponade CS radius must dilate (ph=${ph.csR}, tamp=${tamp.csR})`);
    assert.equal(phRef.csR, CS_RADIUS_CM, 'Rodero CT reference heart must lock CS radius at baseline');
    assert.ok(
      norm.csBlood >= 25 && ph.csBlood > norm.csBlood * 1.5,
      `PH A2C CS lumen area must clearly exceed Normal (ph=${ph.csBlood} vs norm=${norm.csBlood})`,
    );
    assert.ok(
      tamp.csBlood > norm.csBlood * 1.35,
      `Tamponade A2C CS lumen area must clearly exceed Normal (tamp=${tamp.csBlood} vs norm=${norm.csBlood})`,
    );
    assert.equal(norm.laUnroofed, 0, 'Normal A2C CS must stay separated from LA lumen by intact wall');
    assert.equal(ph.laUnroofed, 0, 'Dilated PH A2C CS must not unroof into LA cavity');
    assert.equal(tamp.laUnroofed, 0, 'Dilated Tamponade A2C CS must not unroof into LA cavity');
  });

  it('12B: generates focal posterior nodular MAC and acoustic-shadow calcium only in degenerative-basal cases and leaves anterior/rheumatic/Rodero untouched', () => {
    // Pure helper invariants
    assert.equal(mitralAnnulusMacThickCm(0.3, 0, 1.0, 0), 0, 'Non-degenerative pattern must have zero MAC thickening');
    assert.equal(mitralAnnulusMacThickCm(0.3, 1, 0.0, 0), 0, 'Anterior curtain (mural=0) must have zero MAC thickening');
    assert.equal(mitralAnnulusCalcium(0.7, 0, 1.0, 0), MITRAL_ANNULUS_CALCIUM_SHARE * 0.7, 'Rheumatic MS annulus keeps baseline share only');
    assert.ok(
      mitralAnnulusMacThickCm(0.3, 1, 1.0, -0.39) > 0.11,
      'Severe AS posterior mural annulus must gain nodular MAC thickness',
    );
    assert.ok(
      mitralAnnulusCalcium(0.3, 1, 1.0, -0.39) > 0.60,
      'Severe AS posterior MAC calcium must cross attenuation threshold (>0.40) for subtle posterior shadow',
    );
    assert.ok(
      mitralAnnulusCalcium(0.15, 1, 1.0, -0.39) > 0.40 && mitralAnnulusCalcium(0.15, 1, 1.0, -0.39) < 0.55,
      'HFpEF posterior MAC must produce bright focal calcium weaker than severe AS',
    );

    const inspectPlaxAnnulus = (caseId: string, useRef = false) => {
      const c = loadCaseById(caseId);
      const { heart: rawHeart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const heart = useRef ? atrialReferenceHeart(rawHeart) : rawHeart;
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.92));
      const ctrl = canonicalControl(getViewTarget('plax')!, rawHeart, thorax);
      const bf = beamFrameFromPose(poseFromControl(thorax, ctrl));
      const s = makeSample();
      let postMacHits = 0;
      let maxPostCalc = 0;
      let maxAntCalc = 0;
      const mv = hp.valves.mitral;
      for (let thDeg = -32; thDeg <= 32; thDeg += 0.35) {
        const th = (thDeg * Math.PI) / 180;
        const dir = add(scale(bf.forward, Math.cos(th)), scale(bf.lateral, Math.sin(th)));
        for (let r = 5; r <= 14; r += 0.06) {
          const hpPt = torsoToHeart(heart.frame, add(bf.origin, scale(dir, r)));
          if (!classifyHeart(heart, hp, hpPt.x, hpPt.y, hpPt.z, s)) continue;
          if (s.structure !== Structure.MitralAnnulus) continue;
          const vM = (hpPt.x - mv.cx) * mv.ux + (hpPt.y - mv.cy) * mv.uy;
          if (vM < -0.25 * mv.R) {
            postMacHits++;
            maxPostCalc = Math.max(maxPostCalc, s.extraReflect);
          } else if (vM > 0.25 * mv.R) {
            maxAntCalc = Math.max(maxAntCalc, s.extraReflect);
          }
        }
      }
      return { postMacHits, maxPostCalc, maxAntCalc };
    };

    const norm = inspectPlaxAnnulus('normal-excellent-window');
    const hfpef = inspectPlaxAnnulus('hfpef-concentric-lvh');
    const as = inspectPlaxAnnulus('aortic-stenosis-severe');
    const ms = inspectPlaxAnnulus('mitral-stenosis-severe');
    const asRef = inspectPlaxAnnulus('aortic-stenosis-severe', true);

    assert.equal(norm.maxPostCalc, 0, 'Normal heart must have zero posterior MAC');
    assert.ok(hfpef.postMacHits >= 4 && hfpef.maxPostCalc >= 0.42, `HFpEF PLAX must show bright posterior MAC (hits=${hfpef.postMacHits}, calc=${hfpef.maxPostCalc.toFixed(3)})`);
    assert.ok(as.postMacHits >= 6 && as.maxPostCalc >= 0.60, `Severe AS PLAX must show nodular posterior MAC (hits=${as.postMacHits}, calc=${as.maxPostCalc.toFixed(3)})`);
    assert.ok(as.maxAntCalc <= MITRAL_ANNULUS_CALCIUM_SHARE * 0.3 + 1e-6, `Anterior aortomitral curtain must stay MAC-free (${as.maxAntCalc})`);
    assert.ok(ms.maxPostCalc <= MITRAL_ANNULUS_CALCIUM_SHARE * 0.7 + 1e-6, `Rheumatic MS annulus must not get degenerative MAC (${ms.maxPostCalc})`);
    assert.ok(asRef.maxPostCalc <= MITRAL_ANNULUS_CALCIUM_SHARE * 0.3 + 1e-6, `Rodero CT reference must disable posterior MAC (${asRef.maxPostCalc})`);

    // Direct distance comparison confirms reference valve ignores macCalc/macBasal
    const cAs = loadCaseById('aortic-stenosis-severe');
    const { heart: hAs, tables: tAs } = buildCaseModels(cAs, REST_PATIENT);
    const mvRef = computeHeartPose(atrialReferenceHeart(hAs), cycleStateAt(tAs, 0.92)).valves.mitral;
    const px = mvRef.cx - mvRef.ux * mvRef.R;
    const py = mvRef.cy - mvRef.uy * mvRef.R;
    assert.equal(
      mitralAnnulusDistance(px, py, mvRef.cz, mvRef, MITRAL_ANNULUS_RADIUS_CM, undefined, 0.3, 1),
      mitralAnnulusDistance(px, py, mvRef.cz, mvRef, MITRAL_ANNULUS_RADIUS_CM, undefined, 0, 0),
    );
  });

  it('12C: places a delicate crescentic Eustachian valve at the anterior IVC–RA ostium without affecting IVC measurement zone, TricuspidValve, or Rodero CT', () => {
    const inspectSubcostalIvc = (caseId: string, useRef = false) => {
      const c = loadCaseById(caseId);
      const { heart: rawHeart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const heart = useRef ? atrialReferenceHeart(rawHeart) : rawHeart;
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.92));
      const A = heartAnchors(heart);
      const ctrl = canonicalControl(getViewTarget('subcostal-ivc')!, rawHeart, thorax);
      const bf = beamFrameFromPose(poseFromControl(thorax, ctrl));
      const s = makeSample();
      let eustHits = 0;
      let maxMembraneCm = 0;
      let tvOstiumHits = 0;
      let distalIvcValveHits = 0;
      for (let thDeg = -34; thDeg <= 34; thDeg += 0.5) {
        const th = (thDeg * Math.PI) / 180;
        const dir = add(scale(bf.forward, Math.cos(th)), scale(bf.lateral, Math.sin(th)));
        for (let r = 4; r <= 15; r += 0.08) {
          const hpPt = torsoToHeart(heart.frame, add(bf.origin, scale(dir, r)));
          if (!classifyHeart(heart, hp, hpPt.x, hpPt.y, hpPt.z, s)) continue;
          const distFromOstium = Math.hypot(hpPt.x - A.ivcA.x, hpPt.y - A.ivcA.y, hpPt.z - A.ivcA.z);
          if (s.tissue === Tissue.Valve && s.structure === Structure.RaWall) {
            if (distFromOstium <= 1.8) {
              eustHits++;
              maxMembraneCm = Math.max(maxMembraneCm, s.membraneCm ?? 0);
            } else {
              distalIvcValveHits++;
            }
          }
          if (s.structure === Structure.TricuspidValve && distFromOstium <= 1.2) {
            tvOstiumHits++;
          }
        }
      }
      return { eustHits, maxMembraneCm, tvOstiumHits, distalIvcValveHits };
    };

    const norm = inspectSubcostalIvc('normal-excellent-window');
    const ph = inspectSubcostalIvc('pulmonary-hypertension-rv');
    const normRef = inspectSubcostalIvc('normal-excellent-window', true);

    assert.ok(norm.eustHits >= 4 && norm.eustHits <= 120, `Normal subcostal-ivc must show delicate Eustachian valve (hits=${norm.eustHits})`);
    assert.ok(ph.eustHits >= 4 && ph.eustHits <= 120, `PH subcostal-ivc must show delicate Eustachian valve (hits=${ph.eustHits})`);
    assert.ok(norm.maxMembraneCm > 0 && norm.maxMembraneCm <= 0.12, `Eustachian valve must remain paper-thin (membraneCm=${norm.maxMembraneCm})`);
    assert.equal(norm.distalIvcValveHits, 0, 'Eustachian valve must not encroach on proximal hepatic IVC caliper zone');
    assert.equal(ph.distalIvcValveHits, 0, 'PH Eustachian valve must not encroach on proximal hepatic IVC caliper zone');
    assert.equal(norm.tvOstiumHits, 0, 'Subcostal-IVC ostium must stay free of TricuspidValve shelf');
    assert.equal(normRef.eustHits, 0, 'Rodero CT reference heart must disable analytic Eustachian valve');
  });
});
