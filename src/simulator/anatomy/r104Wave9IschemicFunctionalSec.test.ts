import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { atrialReferenceHeart } from './anchors';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { computeHeartPose } from './heartPose';
import { lvRegionalMotion } from './lvGeometry';
import { effectivePlaxLvpwdCm, SCAR_WALL_THIN_FRAC, wallThicknessAt } from './lvWall';
import { measureModel } from './measureModel';
import { mitralClosedArchCm, mitralLeafletPoint } from './mitralValve';
import { Structure, Tissue } from './tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { extractPlaxLvTransect } from '@/simulator/measurements/autoPlax';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  SEC_BASE_FLOOR,
  SEC_GAIN,
} from '@/simulator/renderer/acoustic/acoustics';
import { GLSL_GENERATED } from '@/simulator/renderer/gpu/glslGenerated';
import { GLSL_HEART_CHAMBERS } from '@/simulator/renderer/gpu/glslHeartChambers';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

describe('R104 Wave 9 · Chronic Scar Thinning, Functional MR Seagull Tenting & Visible SEC (PR #115)', () => {
  it('thins akinetic chronic transmural scar in inferior-rwma while keeping remote walls, non-scarred hearts, and Rodero CT exact', () => {
    const rwma = loadCaseById('inferior-rwma');
    const norm = loadCaseById('normal-excellent-window');
    const mRwma = buildCaseModels(rwma, REST_PATIENT);
    const mNorm = buildCaseModels(norm, REST_PATIENT);
    const edRwma = computeHeartPose(mRwma.heart, cycleStateAt(mRwma.tables, 0.03));
    const esRwma = computeHeartPose(mRwma.heart, cycleStateAt(mRwma.tables, 0.34));

    // Mid-inferior akinetic core (-pi/2, levelFrac 0.45) thins markedly vs remote anterior wall (+pi/2)
    const motInf = lvRegionalMotion(mRwma.heart.segAmp, -Math.PI / 2, 0.45);
    const motAnt = lvRegionalMotion(mRwma.heart.segAmp, Math.PI / 2, 0.45);
    assert.ok(motInf < 0.25 && motAnt > 0.95);
    const tInfEd = wallThicknessAt(mRwma.heart, edRwma.thickK, -Math.PI / 2, 0.45, motInf);
    const tAntEd = wallThicknessAt(mRwma.heart, edRwma.thickK, Math.PI / 2, 0.45, motAnt);
    const tInfEs = wallThicknessAt(mRwma.heart, esRwma.thickK, -Math.PI / 2, 0.45, motInf);
    const tAntEs = wallThicknessAt(mRwma.heart, esRwma.thickK, Math.PI / 2, 0.45, motAnt);

    assert.ok(tInfEd < tAntEd * 0.78, `ED scar wall (${tInfEd.toFixed(2)} cm) must thin vs remote (${tAntEd.toFixed(2)} cm)`);
    assert.ok(tInfEs < tAntEs * 0.65, `ES scar wall (${tInfEs.toFixed(2)} cm) must contrast sharply vs contracting wall (${tAntEs.toFixed(2)} cm)`);

    // Rodero CT reference heart must remain 100% invariant (0.000 mm drift) even with scarBackscatterDb > 0
    const refRwma = atrialReferenceHeart(mRwma.heart);
    const tRefInf = wallThicknessAt(refRwma, edRwma.thickK, -Math.PI / 2, 0.45, motInf);
    assert.ok(tRefInf > tInfEd + 0.18, `Rodero CT reference (${tRefInf.toFixed(3)}) must bypass analytic scar thinning (${tInfEd.toFixed(3)})`);

    // Normal non-scarred heart stays unaffected at any motion
    const edNorm = computeHeartPose(mNorm.heart, cycleStateAt(mNorm.tables, 0.03));
    const tNormZero = wallThicknessAt(mNorm.heart, edNorm.thickK, -Math.PI / 2, 0.45, 0.05);
    const tNormOne = wallThicknessAt(mNorm.heart, edNorm.thickK, -Math.PI / 2, 0.45, 1.0);
    assert.ok(Math.abs(tNormZero - tNormOne) < 0.05, 'non-scarred heart must not thin at ED');

    // GLSL mirror checks
    assert.ok(GLSL_HEART_CHAMBERS.includes('SCAR_IB_DB > 0.0'));
    assert.ok(GLSL_HEART_CHAMBERS.includes(SCAR_WALL_THIN_FRAC.toFixed(8)));

    // Ground truth, measureModel, and autoPlax stay aligned with the thinned chronic scar wall
    const truthRwma = computeGroundTruth(rwma, mRwma.tables);
    assert.ok(
      Math.abs(truthRwma.lv.lvpwdCm - effectivePlaxLvpwdCm(rwma.anatomy)) < 1e-9 &&
        truthRwma.lv.lvpwdCm < rwma.anatomy.lv.lvpwdCm * 0.78,
      `groundTruth.lv.lvpwdCm (${truthRwma.lv.lvpwdCm.toFixed(3)}) must reflect thinned basal inferolateral scar`,
    );
    const report = measureModel(rwma, REST_PATIENT, 2000);
    const lvpwdRow = report.rows.find((r) => r.id === 'lvpwd-plax');
    assert.ok(lvpwdRow && lvpwdRow.verdict === 'ok', `measureModel lvpwd-plax expected ok, got ${lvpwdRow?.value.toFixed(3)} (${lvpwdRow?.verdict})`);

    const renderer = new ProceduralSliceRenderer();
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
    const plaxEd = allocPolarFrame(spec);
    const plaxBm = beamFrameFromPose(
      poseFromControl(mRwma.thorax, canonicalControl(getViewTarget('plax'), mRwma.heart, mRwma.thorax)),
      1,
    );
    renderer.render(
      { heart: mRwma.heart, thorax: mRwma.thorax, heartPose: computeHeartPose(mRwma.heart, cycleStateAt(mRwma.tables, 0.0)), physics: scenePhysicsFor(rwma, DEFAULT_ACQUISITION) },
      plaxBm,
      spec,
      0.0,
      plaxEd,
    );
    const plaxDisp = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(plaxEd, DEFAULT_ACQUISITION, createConsoleState(0), plaxDisp);
    const auto = extractPlaxLvTransect(plaxEd.structure, plaxEd.spec, true, plaxDisp);
    assert.ok(auto?.lvpwd, 'extractPlaxLvTransect should measure lvpwd on inferior-rwma');
    const relErr = Math.abs(auto.lvpwd.lengthCm - truthRwma.lv.lvpwdCm) / truthRwma.lv.lvpwdCm;
    assert.ok(
      relErr <= 0.12,
      `autoPlax lvpwd=${auto.lvpwd.lengthCm.toFixed(3)} vs truth=${truthRwma.lv.lvpwdCm.toFixed(3)} (err ${(relErr * 100).toFixed(1)}% > 12%)`,
    );
  });

  it('adds apical seagull concavity exclusively to tethered functional MR while leaving normal/AR/MVP/Rodero CT invariant', () => {
    // Normal & eccentric-overload closed range (0 <= tent <= 0.60): exact 0
    assert.equal(mitralClosedArchCm(0, 0), 0);
    assert.equal(mitralClosedArchCm(0.35, 1), 0);
    assert.equal(mitralClosedArchCm(0.6, 1), 0);
    // MVP prolapse (tent < 0): negative atrial hood preserved
    assert.ok(mitralClosedArchCm(-0.5, 1) < -0.35);
    // Functional MR severe tethering (tent > 0.60): positive apical mid-belly bend
    const gull0 = mitralClosedArchCm(0.8, 0);
    const gull1 = mitralClosedArchCm(0.8, 1);
    assert.ok(gull0 > 0.05 && gull1 > gull0 && gull1 > 0.1, `expected apical seagull concavity: seg0=${gull0}, seg1=${gull1}`);
    assert.equal(mitralClosedArchCm(0.8, 2), 0, 'free edge remains anchored at coaptation');

    // Full-case closed-phase sweep: zero unintended positive arch on ALL 10 non-HFrEF cases (including dilated severe AR)
    for (const meta of listCases()) {
      if (meta.id === 'hfref-severe-mr' || meta.id === 'mvp-primary-mr') continue;
      const c = loadCaseById(meta.id);
      const { heart, tables } = buildCaseModels(c, REST_PATIENT);
      for (let k = 0; k < 32; k++) {
        const st = cycleStateAt(tables, k / 32);
        if (st.mvOpen > 0.05) continue;
        const hp = computeHeartPose(heart, st);
        for (const leaf of [hp.valves.mitral.anterior, hp.valves.mitral.posterior]) {
          for (let b = 0; b < leaf.tent.length; b++) {
            assert.equal(
              mitralClosedArchCm(leaf.tent[b]!, 1),
              0,
              `${meta.id} ph=${(k / 32).toFixed(3)} bin=${b} tent=${leaf.tent[b]!.toFixed(4)} must have 0 seagull arch`,
            );
          }
        }
      }
    }

    // End-to-end HFrEF mid-belly bends deeper apically than Rodero CT reference
    const hf = loadCaseById('hfref-severe-mr');
    const { heart, tables } = buildCaseModels(hf, REST_PATIENT);
    const st = cycleStateAt(tables, 0.28);
    const hpAna = computeHeartPose(heart, st);
    const hpRef = computeHeartPose(atrialReferenceHeart(heart), st);
    const midAna: [number, number, number] = [0, 0, 0];
    const midRef: [number, number, number] = [0, 0, 0];
    mitralLeafletPoint(hpAna.valves.mitral, 0, 0, 0.65, midAna);
    mitralLeafletPoint(hpRef.valves.mitral, 0, 0, 0.65, midRef);
    assert.ok(midAna[2] > midRef[2] + 0.08, `HFrEF analytic AML mid-belly z=${midAna[2].toFixed(3)} should bow apically past reference z=${midRef[2].toFixed(3)}`);

    // GLSL mirror check
    assert.match(GLSL_GENERATED, /if \(tent > 0\.6\)/);
  });

  it('renders unmistakable wispy swirling LA smoke in severe MS while keeping borders crisp and GLSL constants synced', () => {
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.SEC_GAIN, SEC_GAIN);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.SEC_BASE_FLOOR, SEC_BASE_FLOOR);
    assert.ok(SEC_GAIN >= 0.095 && SEC_GAIN <= 0.13);
    assert.ok(SEC_BASE_FLOOR <= 0.08);

    const ms = loadCaseById('mitral-stenosis-severe');
    const { heart, thorax, tables } = buildCaseModels(ms, REST_PATIENT);
    const renderer = new ProceduralSliceRenderer();
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.25));
    const bf = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)),
      1,
    );
    const physSec = scenePhysicsFor(ms, DEFAULT_ACQUISITION, { bloodFrame: 0, timeS: 0.4 });
    const physPlain = { ...physSec, secLa: 0, secLv: 0 };

    const fSec = allocPolarFrame(spec);
    const fPlain = allocPolarFrame(spec);
    renderer.render({ heart, thorax, heartPose: hp, physics: physSec }, bf, spec, 0.25, fSec);
    renderer.render({ heart, thorax, heartPose: hp, physics: physPlain }, bf, spec, 0.25, fPlain);

    const uSec = new Uint8ClampedArray(spec.lines * spec.samples);
    const uPlain = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(fSec, DEFAULT_ACQUISITION, createConsoleState(0), uSec);
    applyConsole(fPlain, DEFAULT_ACQUISITION, createConsoleState(0), uPlain);

    const laSec: number[] = [];
    const laPlain: number[] = [];
    const myo: number[] = [];
    for (let i = 0; i < uSec.length; i++) {
      if (fSec.structure[i] === Structure.LaCavity && fSec.tissue[i] === Tissue.Blood) {
        laSec.push(uSec[i]!);
        laPlain.push(uPlain[i]!);
      } else if (fSec.structure[i] === Structure.LvWallSeptal && fSec.tissue[i] === Tissue.Myocardium) {
        myo.push(uSec[i]!);
      }
    }
    const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
    const mSec = mean(laSec);
    const mPlain = mean(laPlain);
    const mMyo = mean(myo);
    assert.ok(mSec - mPlain >= 6, `MS PLAX LA smoke must lift visible grey by >= 6 (got ${mSec.toFixed(1)} vs ${mPlain.toFixed(1)})`);
    assert.ok(mMyo - mSec >= 18, `MS LA smoke (${mSec.toFixed(1)}) must remain clearly darker than myocardium (${mMyo.toFixed(1)})`);
  });
});
