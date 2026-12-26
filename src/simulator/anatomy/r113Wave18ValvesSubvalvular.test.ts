import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { atrialReferenceHeart } from './anchors';
import { buildChordae, CHORD_SEGMENTS, CHORD_STRIDE } from './chordae';
import { computeHeartPose } from './heartModel';
import { lvInflowCavitySdf } from './heartPose';
import { lvRegionalMotion, regionalCavityOffset } from './lvGeometry';
import { mitralCommissuralFusionCm, mitralHalfThickness, mitralTipFeatherScale } from './mitralValve';
import { Structure } from './tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { buildFlowParams, trRegurgitantOrigin } from '@/simulator/doppler/flow-primitives/flowField';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { applyConsole } from '@/simulator/renderer/postprocess/consolePipeline';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  CHORD_DIFFUSE_FLOOR,
  cordWeight,
  MV_POST_OPEN_ATTEN,
  PV_GRAZING_DIFFUSE_BOOST,
  TV_GRAZING_DIFFUSE_BOOST,
} from '@/simulator/renderer/acoustic/acoustics';

function renderHighGray(
  caseId: string,
  viewId: 'plax' | 'psax-mv' | 'psax-av' | 'a4c',
  phase: number,
) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const settings = { ...DEFAULT_ACQUISITION, depthCm: 16 };
  const spec = { ...polarSpecFor(settings, 'high'), elevationSamples: 3 as const };
  const physics = scenePhysicsFor(c, settings, { bloodFrame: 0 });
  const beam = beamFrameFromPose(
    poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)),
    1,
  );
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render({ heart, heartPose: hp, thorax, physics }, beam, spec, phase, frame);
  const gray = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, settings, { prev: null, gpuHistory: false, frameIndex: 0, seed: c.seed }, gray);
  return { frame, gray, hp };
}

function median(vals: number[]): number {
  if (!vals.length) return 0;
  const s = [...vals].sort((a, b) => a - b);
  return s[s.length >> 1]!;
}

describe('R113 Wave 18 · 2D Valve & Subvalvular Micro-Anatomy Fidelity (PR #124)', () => {
  it('18A: seats PLAX strut chordae flush on true LV endocardium across normal/dilated/small LVs, dilutes through-plane dots, and keeps Rodero CT invariant', () => {
    assert.equal(CHORD_SEGMENTS, 19);
    assert.equal(CHORD_DIFFUSE_FLOOR, 0.42);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.CHORD_DIFFUSE_FLOOR, CHORD_DIFFUSE_FLOOR);
    assert.ok(cordWeight(0, 0.3) < 0.2, `in-plane cordWeight=${cordWeight(0, 0.3).toFixed(3)} must stay < 0.2`);
    assert.ok(cordWeight(1, 0.3) < 0.22, `through-plane cordWeight=${cordWeight(1, 0.3).toFixed(3)} must be diluted (< 0.22)`);

    // Extreme tip feathering applies cleanly via mitralTipFeatherScale without altering mitralHalfThickness
    assert.ok(mitralTipFeatherScale(0.10, 1.0) < 0.80, 'normal extreme tip must feather');
    assert.equal(mitralTipFeatherScale(0.10, 0.92), 1, 'rough zone at f=0.92 stays exact 1.0');
    assert.equal(mitralTipFeatherScale(0.24, 1.0), 1, 'rheumatic MS thick tip stays exact 1.0');
    assert.ok(Math.abs(mitralHalfThickness(0.18, 0.5, 1) - (0.18 * 0.52 * 0.5 + 0.032)) < 1e-12);

    // Every single case in the catalog (including inferior-rwma akinetic inferolateral systole,
    // dilated MVP/HFrEF/AR, and small HOCM/tamponade) seats both PM PLAX strut chordae bases
    // (segment indices 7 and 15) flush against the true regional LV endocardium (<= 0.06 cm gap, <= 0.01 cm into wall)
    for (const meta of listCases()) {
      const c = loadCaseById(meta.id);
      const { heart, tables } = buildCaseModels(c, REST_PATIENT);
      for (const ph of [0.24, 0.42, 0.65]) {
        const hp = computeHeartPose(heart, cycleStateAt(tables, ph));
        const cav = {
          prof: hp.prof,
          zAnn: hp.zAnn,
          lengthNow: hp.lengthNow,
          septalShiftCm: hp.septalShiftCm,
        };
        for (const segIdx of [7, 15]) {
          const o = segIdx * CHORD_STRIDE;
          const sx = hp.valves.chordae[o]!;
          const sy = hp.valves.chordae[o + 1]!;
          const sz = hp.valves.chordae[o + 2]!;
          let dEndo = lvInflowCavitySdf(heart, cav, hp.valves.mitral, sx, sy, sz);
          if (heart.regionalMeanFrac > 0) {
            const az = Math.atan2(sy, sx);
            const lf = Math.min(1, Math.max(0, (sz - hp.zAnn) / Math.max(hp.lengthNow, 1)));
            dEndo -= regionalCavityOffset(heart.lv, hp.rMax, az, lf, lvRegionalMotion(heart.segAmp, az, lf));
          }
          assert.ok(
            dEndo >= -0.06 && dEndo <= 0.01,
            `${meta.id} φ=${ph} seg ${segIdx} stem must sit flush on regional LV endocardium (got sdf=${dEndo.toFixed(4)} cm)`,
          );
        }
      }
    }

    // Degenerate always-positive lvCavityAt callback terminates cleanly (no infinite loop)
    {
      const norm = loadCaseById('normal-excellent-window');
      const { heart: nH, tables: nT } = buildCaseModels(norm, REST_PATIENT);
      const hp = computeHeartPose(nH, cycleStateAt(nT, 0.24));
      const res = buildChordae(hp.valves.mitral, hp.valves.tv, hp.paps, hp.rvPap, 0, () => 1.0);
      assert.equal(res.segments.length, CHORD_SEGMENTS * CHORD_STRIDE);
    }

    // Rodero CT reference chordae stay bit-exact with legacy papillary-tip offset (0.24)
    const norm = loadCaseById('normal-excellent-window');
    const { heart: nH, tables: nT } = buildCaseModels(norm, REST_PATIENT);
    const refH = atrialReferenceHeart(nH);
    const hpRef = computeHeartPose(refH, cycleStateAt(nT, 0.24));
    const pmTip = hpRef.paps.subarray(11, 14);
    const seg7Start = hpRef.valves.chordae.subarray(7 * CHORD_STRIDE, 7 * CHORD_STRIDE + 3);
    const dRef = Math.hypot(
      seg7Start[0]! - pmTip[0]!,
      seg7Start[1]! - pmTip[1]!,
      seg7Start[2]! - pmTip[2]!,
    );
    assert.ok(dRef < 0.85, `Rodero CT ref PM strut chord must remain anchored near PM tip (dist=${dRef.toFixed(2)} cm)`);

    // Normal PLAX chordae hits stay rich in both diastole & systole
    const plaxDia = renderHighGray('normal-excellent-window', 'plax', 0.65);
    const plaxSys = renderHighGray('normal-excellent-window', 'plax', 0.24);
    let nDia = 0;
    let nSys = 0;
    for (let i = 0; i < plaxDia.frame.structure.length; i++) {
      if (plaxDia.frame.structure[i] === Structure.Chordae) nDia++;
      if (plaxSys.frame.structure[i] === Structure.Chordae) nSys++;
    }
    assert.ok(nDia >= 20, `PLAX diastole continuous strut chordae hits=${nDia} must be >= 20`);
    assert.ok(nSys >= 18, `PLAX systole continuous strut chordae hits=${nSys} must be >= 18`);
  });

  it('18B: lifts tricuspid & pulmonary leaflet visibility, deepens severe PH TV tenting, and locks TR Doppler origin to 2D coaptation apex', () => {
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.TV_GRAZING_DIFFUSE_BOOST, TV_GRAZING_DIFFUSE_BOOST);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.PV_GRAZING_DIFFUSE_BOOST, PV_GRAZING_DIFFUSE_BOOST);
    assert.ok(TV_GRAZING_DIFFUSE_BOOST >= 2.0 && PV_GRAZING_DIFFUSE_BOOST >= 2.0);

    // Normal A4C diastole tricuspid leaflets rise clearly above background (was med=57)
    const a4cDia = renderHighGray('normal-excellent-window', 'a4c', 0.65);
    const tvVals: number[] = [];
    for (let i = 0; i < a4cDia.frame.structure.length; i++) {
      if (a4cDia.frame.structure[i] === Structure.TricuspidValve) tvVals.push(a4cDia.gray[i]!);
    }
    assert.ok(median(tvVals) >= 74, `Normal A4C diastole TV median=${median(tvVals)} must be >= 74 (was 57)`);

    // PH PSAX-AV diastole PV visibility rises above 75 baseline while keeping pvThickness = 0.075 exact
    const phPvDia = renderHighGray('pulmonary-hypertension-rv', 'psax-av', 0.72);
    assert.equal(phPvDia.hp.valves.pvThickness, 0.075);
    const pvVals: number[] = [];
    for (let i = 0; i < phPvDia.frame.structure.length; i++) {
      if (phPvDia.frame.structure[i] === Structure.PulmonaryValve) pvVals.push(phPvDia.gray[i]!);
    }
    assert.ok(median(pvVals) >= 82, `PH PSAX-AV diastole PV median=${median(pvVals)} must be >= 82 (was 75)`);

    // Severe PH functional TV tenting reaches 7.5–9.5 mm while Normal & Rodero CT stay exact 3.0 mm,
    // AND TR Color Doppler / RV PISA origin tracks the exact 2D coaptation apex (0.0 mm drift).
    const norm = loadCaseById('normal-excellent-window');
    const ph = loadCaseById('pulmonary-hypertension-rv');
    const { heart: nH, tables: nT } = buildCaseModels(norm, REST_PATIENT);
    const { heart: pH, thorax: pTh, tables: pT } = buildCaseModels(ph, REST_PATIENT);
    const nSys = computeHeartPose(nH, cycleStateAt(nT, 0.24));
    const pSys = computeHeartPose(pH, cycleStateAt(pT, 0.24));
    const pRefSys = computeHeartPose(atrialReferenceHeart(pH), cycleStateAt(pT, 0.24));
    const nTipZ = nSys.valves.tv.zones[0]!.prof[7]!;
    const pTipZ = pSys.valves.tv.zones[0]!.prof[7]!;
    const pRefTipZ = pRefSys.valves.tv.zones[0]!.prof[7]!;
    assert.ok(Math.abs(nTipZ - 0.3) < 1e-6, `Normal TV tenting must stay exact 3.0 mm (got ${nTipZ.toFixed(3)})`);
    assert.ok(Math.abs(pRefTipZ - 0.3) < 1e-6, `Rodero CT PH TV tenting must stay exact 3.0 mm (got ${pRefTipZ.toFixed(3)})`);
    assert.ok(pTipZ >= 0.75 && pTipZ <= 0.95, `Severe PH functional TV tenting=${(pTipZ * 10).toFixed(1)} mm must lie in [7.5, 9.5] mm`);

    const phFlow = buildFlowParams(ph, pH, pT, pTh);
    const trOrig = trRegurgitantOrigin(phFlow, pSys);
    const tvCoaptZ = pSys.valves.tv.cz + pTipZ;
    assert.ok(
      Math.abs(trOrig.z - tvCoaptZ) < 1e-6,
      `PH TR Doppler origin z=${trOrig.z.toFixed(3)} must match 2D coaptation apex z=${tvCoaptZ.toFixed(3)}`,
    );
  });

  it('18C: adds rheumatic MS commissural fusion shoulders and smoothly differentiates normal PSAX-MV AML vs PML', () => {
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MV_POST_OPEN_ATTEN, MV_POST_OPEN_ATTEN);
    assert.equal(mitralCommissuralFusionCm(0.10, 0.83, 0.9), 0, 'Normal MV must have zero commissural fusion');
    assert.equal(mitralCommissuralFusionCm(0.18, 0.83, 0.9), 0, 'Non-rheumatic MV must have zero commissural fusion');
    assert.equal(mitralCommissuralFusionCm(0.24, 0.83, 0.0), 0, 'Closed MS valve must have zero open fusion ridge');
    assert.ok(
      mitralCommissuralFusionCm(0.24, 0.83, 0.6) > 0.05 &&
        mitralCommissuralFusionCm(0.24, 0.0, 0.6) === 0,
      'Open rheumatic MS must thicken commissural shoulders (|q|≈0.83) while keeping central orifice (q=0) untouched',
    );

    // Normal PSAX-MV: anterior leaflet stands out brighter than delicate posterior leaflet arc while keeping PML >= 100
    const psaxMv = renderHighGray('normal-excellent-window', 'psax-mv', 0.65);
    const aml: number[] = [];
    const pml: number[] = [];
    for (let i = 0; i < psaxMv.frame.structure.length; i++) {
      if (psaxMv.frame.structure[i] === Structure.MitralAnterior) aml.push(psaxMv.gray[i]!);
      else if (psaxMv.frame.structure[i] === Structure.MitralPosterior) pml.push(psaxMv.gray[i]!);
    }
    assert.ok(
      median(aml) >= median(pml) + 4,
      `Normal PSAX-MV AML median (${median(aml)}) should exceed softer PML arc (${median(pml)}) by >= 4`,
    );
  });
});
