import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { sceneClassifier, type HeartClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue, TISSUE_PROPS, type TissueSample } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, nudgedControl, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  CALCIUM_AMP,
  CALCIUM_BASE,
  CALCIUM_GAIN,
  coaptationWeight,
  cordWeight,
  elevSideWeight,
  FIBROUS_CENTRE_DB,
  LEAFLET_DIFFUSE_FLOOR,
  membraneWeight,
  mitralInsertionShare,
} from '../acoustic/acoustics';
import { sliceHalfWidthCm } from '../acoustic/psf';
import { GLSL_PASS_A_SIDE_MAIN, GLSL_PASS_B_MAIN } from '../gpu/glslPasses';
import { applyConsole } from '../postprocess/consolePipeline';
import { scenePhysicsFor } from '../scenePhysics';
import {
  allocPolarFrame,
  DEFAULT_ACQUISITION,
  polarSpecFor,
  type AcquisitionSettings,
  type PolarFrame,
  type PolarFrameSpec,
} from '../types';
import { ProceduralSliceRenderer } from './sliceRenderer';

interface GreyStats {
  n: number;
  mean: number;
  p50: number;
  p90: number;
}

function bloodGreyStats(frame: PolarFrame, display: Uint8ClampedArray, structure: Structure): GreyStats {
  const vals: number[] = [];
  for (let i = 0; i < frame.structure.length; i++) {
    if (frame.structure[i] === structure && frame.tissue[i] === Tissue.Blood) {
      vals.push(display[i]!);
    }
  }
  vals.sort((a, b) => a - b);
  const n = vals.length;
  if (n === 0) return { n: 0, mean: 0, p50: 0, p90: 0 };
  const mean = vals.reduce((s, v) => s + v, 0) / n;
  return { n, mean, p50: vals[n >> 1]!, p90: vals[Math.floor(0.9 * (n - 1))]! };
}

function tissueGreyStats(frame: PolarFrame, display: Uint8ClampedArray, tissue: Tissue): GreyStats {
  const vals: number[] = [];
  for (let i = 0; i < frame.tissue.length; i++) {
    if (frame.tissue[i] === tissue) vals.push(display[i]!);
  }
  vals.sort((a, b) => a - b);
  const n = vals.length;
  if (n === 0) return { n: 0, mean: 0, p50: 0, p90: 0 };
  const mean = vals.reduce((s, v) => s + v, 0) / n;
  return { n, mean, p50: vals[n >> 1]!, p90: vals[Math.floor(0.9 * (n - 1))]! };
}

function renderClinicalView(
  caseId: string,
  viewId: Parameters<typeof getViewTarget>[0],
  phase: number,
  elevationSamples: 1 | 3 = 3,
  settings: AcquisitionSettings = DEFAULT_ACQUISITION,
  nudgeTiltDeg = 0,
): { frame: PolarFrame; display: Uint8ClampedArray; spec: PolarFrameSpec } {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const baseCtrl = canonicalControl(getViewTarget(viewId), heart, thorax);
  const ctrl = nudgeTiltDeg === 0 ? baseCtrl : nudgedControl(baseCtrl, nudgeTiltDeg, 0);
  const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
  const baseSpec = polarSpecFor(settings, 'high');
  const spec: PolarFrameSpec = { ...baseSpec, elevationSamples };
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render(
    { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, settings, { bloodFrame: 0 }) },
    bm,
    spec,
    phase,
    frame,
  );
  const display = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, settings, { prev: null, gpuHistory: false, frameIndex: 0, seed: c.seed }, display);
  return { frame, display, spec };
}

/**
 * Controlled slab in heart-frame elevation coordinates: central plane (|dElev| < 0.05 cm) returns `central`,
 * while both HIGH elevation side planes (|dElev| >= 0.05 cm) return `side`. Measures mean linear envelope
 * across a clean mid-depth patch (away from near-field clutter and sector edges).
 */
function renderElevationSlabMean(
  central: { tissue: Tissue; structure: Structure },
  side: (ctx: { nrmH: { x: number; y: number; z: number }; dirH: { x: number; y: number; z: number } }, q: TissueSample) => void,
  elevationSamples: 1 | 3,
  harmonics = false,
): { meanAmp: number; midR: number; spec: PolarFrameSpec; nrmH: { x: number; y: number; z: number }; dirH: { x: number; y: number; z: number } } {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, 0.0));
  const settings: AcquisitionSettings = {
    ...DEFAULT_ACQUISITION,
    depthCm: 12,
    sectorDeg: 60,
    harmonics,
    spatialCompound: 0,
    focusCm: 6,
  };
  const bm = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('a4c'), heart, thorax)), 1);
  const originH = torsoToHeart(heart.frame, bm.origin);
  const hf = heart.frame;
  const toHeartDir = (v: { x: number; y: number; z: number }) => ({
    x: v.x * hf.ex.x + v.y * hf.ex.y + v.z * hf.ex.z,
    y: v.x * hf.ey.x + v.y * hf.ey.y + v.z * hf.ey.z,
    z: v.x * hf.ez.x + v.y * hf.ez.y + v.z * hf.ez.z,
  });
  const nrmH = toHeartDir(bm.normal);
  const dirH = toHeartDir(bm.forward);
  const spec: PolarFrameSpec = {
    lines: 48,
    samples: 120,
    depthCm: settings.depthCm,
    sectorRad: (settings.sectorDeg * Math.PI) / 180,
    focusCm: settings.focusCm,
    elevationSamples,
  };
  const heartClassifier: HeartClassifier = (hx, hy, hz, q) => {
    const dElev = (hx - originH.x) * nrmH.x + (hy - originH.y) * nrmH.y + (hz - originH.z) * nrmH.z;
    q.sdf = -1.0;
    q.nx = nrmH.x;
    q.ny = nrmH.y;
    q.nz = nrmH.z;
    q.mx = hx;
    q.my = hy;
    q.mz = hz;
    q.extraReflect = 0;
    q.segment = 0;
    q.scar = 0;
    q.transmural = -1;
    q.membraneCm = 0;
    q.ctSeptalWeight = 0;
    if (Math.abs(dElev) < 0.05) {
      q.tissue = central.tissue;
      q.structure = central.structure;
    } else {
      side({ nrmH, dirH }, q);
    }
    return true;
  };
  const physics = {
    ...scenePhysicsFor(c, settings, { bloodFrame: 0 }),
    clutterLevel: 0,
    windowAttenuation: 0,
    secLa: 0,
    secLv: 0,
  };
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render(
    { heart, heartPose: hp, thorax, physics, heartClassifier },
    bm,
    spec,
    0.0,
    frame,
  );
  // Sample central lines at mid-depth (5.5..6.5 cm, around focus) where transmission & focusing are uniform
  const dr = spec.depthCm / spec.samples;
  const sLo = Math.floor(5.5 / dr);
  const sHi = Math.floor(6.5 / dr);
  const lLo = 16;
  const lHi = 32;
  let sum = 0;
  let count = 0;
  for (let li = lLo; li < lHi; li++) {
    for (let si = sLo; si < sHi; si++) {
      const i = li * spec.samples + si;
      if (frame.tissue[i] === central.tissue) {
        sum += frame.amplitude[i]!;
        count++;
      }
    }
  }
  assert.ok(count > 100, `expected >100 central slab samples, got ${count}`);
  return { meanAmp: sum / count, midR: 6.0, spec, nrmH, dirH };
}

describe('HIGH elevation fidelity & CPU↔WebGL2 parity', () => {
  it('applies membraneWeight, coaptationWeight, no-centralMitral, and cordWeight to HIGH side-plane Tissue.Valve / Tissue.Chordae (matching GLSL_PASS_A_ECHO)', () => {
    const centralBlood = { tissue: Tissue.Blood, structure: Structure.LvCavity };
    const baseBlood = renderElevationSlabMean(
      centralBlood,
      (_ctx, q) => {
        q.tissue = Tissue.Blood;
        q.structure = Structure.LvCavity;
      },
      1,
    );
    const e = sliceHalfWidthCm(baseBlood.midR);
    const wSide = elevSideWeight(0);
    const wCenter = 1 - 2 * wSide;

    // 1. Calcified valve on side plane (membraneCm = 0 -> membraneWeight, normal along nrmH so |n·nrm| = 1)
    const wm = membraneWeight(1, e);
    assert.ok(wm < 0.25, `expected small membraneWeight at focus, got ${wm}`);
    const valveSlab = renderElevationSlabMean(
      centralBlood,
      ({ nrmH }, q) => {
        q.tissue = Tissue.Valve;
        q.structure = Structure.AorticValve;
        q.nx = nrmH.x;
        q.ny = nrmH.y;
        q.nz = nrmH.z;
        q.extraReflect = 0.8;
        q.membraneCm = 0;
      },
      3,
    );
    // Analytical GPU-weighted ratio for side-plane calcified Tissue.Valve (uElevK != 0 -> wm applied linearly):
    const sigBlood = TISSUE_PROPS[Tissue.Blood]!.reflect;
    const sigValveCalc =
      TISSUE_PROPS[Tissue.Valve]!.reflect * LEAFLET_DIFFUSE_FLOOR * Math.pow(10, FIBROUS_CENTRE_DB / 20) +
      0.8 * CALCIUM_GAIN * (CALCIUM_BASE + 0.5 * CALCIUM_AMP);
    const expectedValveRatio = (wCenter * sigBlood + 2 * wSide * sigValveCalc * wm) / sigBlood;
    const rawValveRatio = (wCenter * sigBlood + 2 * wSide * sigValveCalc) / sigBlood;
    const valveRatio = valveSlab.meanAmp / baseBlood.meanAmp;
    assert.ok(
      Math.abs(valveRatio - expectedValveRatio) / expectedValveRatio < 0.12 &&
        valveRatio < 0.3 * rawValveRatio,
      `side-plane calcified Tissue.Valve ratio=${valveRatio.toFixed(2)} must match GPU-weighted=${expectedValveRatio.toFixed(2)} (raw=${rawValveRatio.toFixed(2)}, wm=${wm.toFixed(3)})`,
    );

    // 2. Coapted valve on side plane (membraneCm > 0 -> coaptationWeight > membraneWeight for thicker apposed cusps)
    const coaptCm = 0.24;
    const dr = baseBlood.spec.depthCm / baseBlood.spec.samples;
    const dTheta = baseBlood.spec.sectorRad / baseBlood.spec.lines;
    const wCoapt = coaptationWeight(coaptCm, 2 * e, 1, 0, dr, baseBlood.midR * dTheta);
    assert.ok(wCoapt > wm * 1.5, `precondition: coaptationWeight (${wCoapt}) > membraneWeight (${wm})`);
    const coaptSlab = renderElevationSlabMean(
      centralBlood,
      ({ nrmH }, q) => {
        q.tissue = Tissue.Valve;
        q.structure = Structure.AorticValve;
        q.nx = nrmH.x;
        q.ny = nrmH.y;
        q.nz = nrmH.z;
        q.extraReflect = 0.8;
        q.membraneCm = coaptCm;
      },
      3,
    );
    assert.ok(
      coaptSlab.meanAmp > valveSlab.meanAmp * 1.3,
      `coaptationWeight (membraneCm=${coaptCm}) must lift side-plane valve echo above thin membraneWeight: ${coaptSlab.meanAmp.toFixed(5)} vs ${valveSlab.meanAmp.toFixed(5)}`,
    );

    // 3. Basal MitralAnterior on side plane: GPU sets centralMitral = false when uElevK != 0,
    // so side-plane mitral must NOT get sqrt(wm) diffuse boost over an identical non-mitral valve.
    const basalZ = 0.18;
    assert.ok(
      mitralInsertionShare(basalZ) > 0.85,
      `precondition: basal mz=${basalZ} has high mitralInsertionShare (got ${mitralInsertionShare(basalZ)})`,
    );
    const sideAorticThin = renderElevationSlabMean(
      centralBlood,
      ({ nrmH }, q) => {
        q.tissue = Tissue.Valve;
        q.structure = Structure.AorticValve;
        q.nx = nrmH.x;
        q.ny = nrmH.y;
        q.nz = nrmH.z;
        q.mz = basalZ;
        q.extraReflect = 0.4;
      },
      3,
    );
    const sideMitralBasal = renderElevationSlabMean(
      centralBlood,
      ({ nrmH }, q) => {
        q.tissue = Tissue.Valve;
        q.structure = Structure.MitralAnterior;
        q.nx = nrmH.x;
        q.ny = nrmH.y;
        q.nz = nrmH.z;
        q.mz = basalZ;
        q.extraReflect = 0.4;
      },
      3,
    );
    const mitralDiffRel = Math.abs(sideMitralBasal.meanAmp - sideAorticThin.meanAmp) / sideAorticThin.meanAmp;
    assert.ok(
      mitralDiffRel < 0.01,
      `side-plane MitralAnterior must omit centralMitral sqrt(w) boost (matching GPU uElevK != 0): relDiff=${mitralDiffRel.toFixed(4)}`,
    );

    // 4. Chordae on side plane (axis perpendicular to nrmH -> axisDotPlane = 0 -> small cordWeight)
    const wc = cordWeight(0, e);
    assert.ok(wc < 0.2, `expected small cordWeight at focus, got ${wc}`);
    const chordSlab = renderElevationSlabMean(
      centralBlood,
      ({ dirH }, q) => {
        q.tissue = Tissue.Chordae;
        q.structure = Structure.Chordae;
        // cord axis along dirH (perpendicular to nrmH -> inPlane = 1, minimal cordWeight)
        q.nx = dirH.x;
        q.ny = dirH.y;
        q.nz = dirH.z;
      },
      3,
    );
    // Expected ratio vs pure blood with cordWeight applied:
    const sigmaBlood = TISSUE_PROPS[Tissue.Blood]!.reflect;
    const sigmaChord = TISSUE_PROPS[Tissue.Chordae]!.reflect;
    const expectedChordRatio = (wCenter * sigmaBlood + 2 * wSide * sigmaChord * wc) / sigmaBlood;
    const rawChordRatio = (wCenter * sigmaBlood + 2 * wSide * sigmaChord) / sigmaBlood;
    const actualChordRatio = chordSlab.meanAmp / baseBlood.meanAmp;
    assert.ok(
      Math.abs(actualChordRatio - expectedChordRatio) < 0.25 * (rawChordRatio - expectedChordRatio),
      `side-plane Tissue.Chordae ratio=${actualChordRatio.toFixed(2)} must match weighted=${expectedChordRatio.toFixed(2)} (not raw=${rawChordRatio.toFixed(2)})`,
    );
  });

  it('keeps EAo psax-av and EM psax-mv cavities free of unattenuated side-plane valve/chordae spillover in HIGH tier', () => {
    // Verify real clinical EAo psax-av has side-plane valve + coaptation hits and controlled blood echo
    const asCase = loadCaseById('aortic-stenosis-severe');
    const asModels = buildCaseModels(asCase, REST_PATIENT);
    const asSys = renderClinicalView('aortic-stenosis-severe', 'psax-av', 0.15, 3);
    const asSysE1 = renderClinicalView('aortic-stenosis-severe', 'psax-av', 0.15, 1);
    const asBloodH = bloodGreyStats(asSys.frame, asSys.display, Structure.AorticRoot);
    const asBloodE1 = bloodGreyStats(asSysE1.frame, asSysE1.display, Structure.AorticRoot);
    const asValveH = tissueGreyStats(asSys.frame, asSys.display, Tissue.Valve);
    assert.ok(asBloodH.n > 500, `EAo psax-av: expected >500 AoRoot blood samples, got ${asBloodH.n}`);
    // Before side-plane membraneWeight parity, HIGH p90 overshot E1 by +27 (160 vs 133) and mean by +25.5 (100.9 vs 75.4)
    assert.ok(
      asBloodH.p90 <= asBloodE1.p90 + 6,
      `EAo psax-av HIGH AoRoot blood p90 (${asBloodH.p90}) overshot E1 (${asBloodE1.p90})`,
    );
    assert.ok(
      asBloodH.mean < asBloodE1.mean + 12,
      `EAo psax-av HIGH AoRoot blood mean (${asBloodH.mean.toFixed(1)}) overshot E1 (${asBloodE1.mean.toFixed(1)})`,
    );
    assert.ok(asValveH.mean > 140, `EAo psax-av calcified valve must remain bright, got ${asValveH.mean.toFixed(1)}`);

    // Verify EAo psax-av diastole (phase 0.72) exercises coaptationWeight (membraneCm > 0) on side planes
    {
      const hp = computeHeartPose(asModels.heart, cycleStateAt(asModels.tables, 0.72));
      const bm = beamFrameFromPose(
        poseFromControl(asModels.thorax, canonicalControl(getViewTarget('psax-av'), asModels.heart, asModels.thorax)),
        1,
      );
      const classifyAt = sceneClassifier({ heart: asModels.heart, heartPose: hp, thorax: asModels.thorax });
      const spec = asSys.spec;
      const dr = spec.depthCm / spec.samples;
      const s = makeSample();
      const s2 = makeSample();
      let sideCoaptHits = 0;
      for (let li = 0; li < spec.lines; li++) {
        const theta = -spec.sectorRad / 2 + (spec.sectorRad * (li + 0.5)) / spec.lines;
        const ct = Math.cos(theta);
        const sn = Math.sin(theta);
        const dx = bm.forward.x * ct + bm.lateral.x * sn;
        const dy = bm.forward.y * ct + bm.lateral.y * sn;
        const dz = bm.forward.z * ct + bm.lateral.z * sn;
        for (let si = 0; si < spec.samples; si++) {
          const r = (si + 0.5) * dr;
          const px = bm.origin.x + dx * r;
          const py = bm.origin.y + dy * r;
          const pz = bm.origin.z + dz * r;
          if (classifyAt(px, py, pz, s) > 0 && s.tissue !== Tissue.Lung && s.tissue !== Tissue.Valve && s.tissue !== Tissue.Chordae) {
            const e = sliceHalfWidthCm(r);
            for (const k of [-1, 1]) {
              if (classifyAt(px + bm.normal.x * k * e, py + bm.normal.y * k * e, pz + bm.normal.z * k * e, s2) > 0) {
                if (s2.tissue === Tissue.Valve && (s2.membraneCm ?? 0) > 0) sideCoaptHits++;
              }
            }
          }
        }
      }
      assert.ok(sideCoaptHits > 0, `EAo psax-av diastole should exercise side-plane coaptationWeight`);
    }

    // Real clinical EM psax-mv (ED chordae on side planes & ES valve + chordae on side planes)
    const msEd = renderClinicalView('mitral-stenosis-severe', 'psax-mv', 0.0, 3);
    const msEdE1 = renderClinicalView('mitral-stenosis-severe', 'psax-mv', 0.0, 1);
    const msEdH = bloodGreyStats(msEd.frame, msEd.display, Structure.LvCavity);
    const msEd1 = bloodGreyStats(msEdE1.frame, msEdE1.display, Structure.LvCavity);
    assert.ok(msEdH.n > 1000, `EM psax-mv ED: expected >1000 LV cavity samples, got ${msEdH.n}`);
    assert.ok(
      msEdH.p90 <= msEd1.p90 + 6,
      `EM psax-mv ED HIGH LV blood p90 (${msEdH.p90}) overshot E1 (${msEd1.p90}) from side-plane chordae`,
    );

    const msEs = renderClinicalView('mitral-stenosis-severe', 'psax-mv', 0.35, 3);
    const msEsE1 = renderClinicalView('mitral-stenosis-severe', 'psax-mv', 0.35, 1);
    const msEsH = bloodGreyStats(msEs.frame, msEs.display, Structure.LvCavity);
    const msEs1 = bloodGreyStats(msEsE1.frame, msEsE1.display, Structure.LvCavity);
    const msDia = renderClinicalView('mitral-stenosis-severe', 'psax-mv', 0.62, 3);
    const msValveH = tissueGreyStats(msDia.frame, msDia.display, Tissue.Valve);
    assert.ok(
      msEsH.mean < msEs1.mean + 9,
      `EM psax-mv ES HIGH LV blood mean (${msEsH.mean.toFixed(1)}) overshot E1 (${msEs1.mean.toFixed(1)})`,
    );
    assert.ok(msValveH.n >= 200 && msValveH.mean > 105, `EM psax-mv diastolic mitral valve must stay bright (n=${msValveH.n}, mean=${msValveH.mean.toFixed(1)})`);
  });

  it('suppresses out-of-plane en-face wall veils in HIGH tier (A2C LAA, Suprasternal AscendingAorta, basal PSAX-MV RaCavity)', () => {
    // 1. A2C LAA (LaAppendage): before fix mean 87.4 / p50 90 / p90 108 (false thrombus halo)
    const a2c = renderClinicalView('normal-excellent-window', 'a2c', 0.35, 3);
    const laa = bloodGreyStats(a2c.frame, a2c.display, Structure.LaAppendage);
    assert.ok(laa.n >= 150, `A2C ES: expected >=150 LAA samples, got ${laa.n}`);
    assert.ok(laa.mean < 70, `A2C ES LAA mean ${laa.mean.toFixed(1)} >= 70 (en-face false thrombus veil)`);
    assert.ok(laa.p50 < 70, `A2C ES LAA p50 ${laa.p50} >= 70`);
    assert.ok(laa.p90 < 92, `A2C ES LAA p90 ${laa.p90} >= 92`);

    // 2. Suprasternal AscendingAorta: before fix mean 53.0 / p50 47 / p90 85
    const supra = renderClinicalView('normal-excellent-window', 'suprasternal-arch', 0.15, 3);
    const ascAo = bloodGreyStats(supra.frame, supra.display, Structure.AscendingAorta);
    assert.ok(ascAo.n >= 800, `Suprasternal ES: expected >=800 AscendingAorta samples, got ${ascAo.n}`);
    assert.ok(ascAo.mean < 48, `Suprasternal AscendingAorta mean ${ascAo.mean.toFixed(1)} >= 48`);
    assert.ok(ascAo.p50 < 45, `Suprasternal AscendingAorta p50 ${ascAo.p50} >= 45`);
    assert.ok(ascAo.p90 < 76, `Suprasternal AscendingAorta p90 ${ascAo.p90} >= 76`);

    // 3. Basal PSAX-MV RaCavity (+4° basal tilt toward the atria, where RaWall lies en-face beside RaCavity):
    // canonical PSAX-MV now stays strictly ventricular in systole, so tilting +4° basally exercises the same
    // en-face RaWall elevation veil suppression (before fix mean 75.3 / p50 75).
    const psaxMvBasal = renderClinicalView('normal-excellent-window', 'psax-mv', 0.35, 3, DEFAULT_ACQUISITION, 4);
    const raCav = bloodGreyStats(psaxMvBasal.frame, psaxMvBasal.display, Structure.RaCavity);
    assert.ok(raCav.n >= 60, `Basal PSAX-MV ES: expected >=60 RaCavity samples, got ${raCav.n}`);
    assert.ok(raCav.mean < 60, `Basal PSAX-MV ES RaCavity mean ${raCav.mean.toFixed(1)} >= 60 (en-face RaWall veil)`);
    assert.ok(raCav.p50 < 60, `Basal PSAX-MV ES RaCavity p50 ${raCav.p50} >= 60`);
  });

  it('enforces strict pair decoupling for AscendingAorta & VOLUME_HEART guard on RaWall, with 1:1 WebGL2 sideTag contract', () => {
    const pureAscBlood = renderElevationSlabMean(
      { tissue: Tissue.Blood, structure: Structure.AscendingAorta },
      (_ctx, q) => {
        q.tissue = Tissue.Blood;
        q.structure = Structure.AscendingAorta;
      },
      3,
    );
    // AscendingAorta blood + en-face AscendingAorta vessel wall (|n·nrm| = 1) -> fully suppressed even with heartClassifier
    const ascEnFace = renderElevationSlabMean(
      { tissue: Tissue.Blood, structure: Structure.AscendingAorta },
      ({ nrmH }, q) => {
        q.tissue = Tissue.VesselWall;
        q.structure = Structure.AscendingAorta;
        q.nx = nrmH.x;
        q.ny = nrmH.y;
        q.nz = nrmH.z;
      },
      3,
    );
    assert.ok(
      Math.abs(ascEnFace.meanAmp - pureAscBlood.meanAmp) / pureAscBlood.meanAmp < 0.02,
      `en-face AscendingAorta wall must be suppressed inside AscendingAorta blood: ${ascEnFace.meanAmp} vs ${pureAscBlood.meanAmp}`,
    );

    // Transverse AscendingAorta wall (|n·nrm| = 0, normal along beam dirH) -> NOT suppressed
    const ascTransverse = renderElevationSlabMean(
      { tissue: Tissue.Blood, structure: Structure.AscendingAorta },
      ({ dirH }, q) => {
        q.tissue = Tissue.VesselWall;
        q.structure = Structure.AscendingAorta;
        q.nx = dirH.x;
        q.ny = dirH.y;
        q.nz = dirH.z;
      },
      3,
    );
    assert.ok(
      ascTransverse.meanAmp > pureAscBlood.meanAmp * 3,
      `transverse AscendingAorta wall must stay visible: ${ascTransverse.meanAmp} vs ${pureAscBlood.meanAmp}`,
    );

    // Strict pair decoupling: en-face AscendingAorta wall MUST NOT be suppressed inside LaCavity, RaCavity, or LaAppendage
    for (const [label, other] of [
      ['LaCavity', Structure.LaCavity],
      ['RaCavity', Structure.RaCavity],
      ['LaAppendage', Structure.LaAppendage],
    ] as const) {
      const leak = renderElevationSlabMean(
        { tissue: Tissue.Blood, structure: other },
        ({ nrmH }, q) => {
          q.tissue = Tissue.VesselWall;
          q.structure = Structure.AscendingAorta;
          q.nx = nrmH.x;
          q.ny = nrmH.y;
          q.nz = nrmH.z;
        },
        3,
      );
      assert.ok(
        leak.meanAmp > pureAscBlood.meanAmp * 2.5,
        `en-face AscendingAorta wall must not cross-couple into ${label}`,
      );
    }

    // VOLUME_HEART (heartClassifier present) guard: RaWall must NOT be suppressed inside RaCavity when heartClassifier is active
    const raVolumeHeart = renderElevationSlabMean(
      { tissue: Tissue.Blood, structure: Structure.RaCavity },
      ({ nrmH }, q) => {
        q.tissue = Tissue.Myocardium;
        q.structure = Structure.RaWall;
        q.nx = nrmH.x;
        q.ny = nrmH.y;
        q.nz = nrmH.z;
      },
      3,
    );
    assert.ok(
      raVolumeHeart.meanAmp > pureAscBlood.meanAmp * 2,
      `RaWall suppression must stay analytic-only (disabled under heartClassifier / VOLUME_HEART)`,
    );

    // Verify WebGL2 GLSL_PASS_A_SIDE_MAIN & GLSL_PASS_B_MAIN maintain exact 1:1 tag and occupancy contract
    assert.match(GLSL_PASS_A_SIDE_MAIN, /coaptationWeight\(/);
    assert.match(GLSL_PASS_A_SIDE_MAIN, /membraneWeight\(/);
    assert.match(GLSL_PASS_A_SIDE_MAIN, /cordWeight\(/);
    assert.match(GLSL_PASS_A_SIDE_MAIN, /uElevK\s*==\s*0\.0/);
    assert.match(
      GLSL_PASS_A_SIDE_MAIN,
      /s\.structure\s*==\s*S_ASC_AO\s*&&\s*s\.tissue\s*==\s*T_VESSEL[\s\S]*?sideTag\s*=\s*5\.0;/,
    );
    assert.match(
      GLSL_PASS_A_SIDE_MAIN,
      /#ifndef VOLUME_HEART[\s\S]*?s\.structure\s*==\s*S_LA_WALL\s*&&\s*s\.tissue\s*==\s*T_MYO[\s\S]*?sideTag\s*=\s*3\.0;[\s\S]*?s\.structure\s*==\s*S_RA_WALL\s*&&\s*s\.tissue\s*==\s*T_MYO[\s\S]*?sideTag\s*=\s*4\.0;[\s\S]*?#endif/,
    );
    assert.match(GLSL_PASS_B_MAIN, /sid == S_AO_ROOT \|\| sid == S_LVOT[\s\S]*?sa\.w < 2\.5/);
    assert.match(GLSL_PASS_B_MAIN, /sid == S_LA_CAV[\s\S]*?sa\.w > 2\.5 && sa\.w < 3\.5/);
    assert.match(GLSL_PASS_B_MAIN, /sid == S_LAA[\s\S]*?sa\.w < 3\.5/);
    assert.match(GLSL_PASS_B_MAIN, /sid == S_RA_CAV[\s\S]*?sa\.w > 3\.5 && sa\.w < 4\.5/);
    assert.match(GLSL_PASS_B_MAIN, /sid == S_ASC_AO[\s\S]*?sa\.w > 4\.5/);
  });
});
