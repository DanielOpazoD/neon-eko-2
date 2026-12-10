import { normalExcellentCase } from './normal-excellent';
import { normalizeCase } from './normalizeCase';
import type { CaseDefinition, CaseDefinitionInput } from './schema';

/**
 * Test-only fixtures for engine capabilities not exposed as standalone clinical cases in CASE_INPUTS
 * (atrial fibrillation rhythm/diastology and difficult acoustic window/phase aberration).
 * Never import this file from production UI or catalog code.
 */

const DIFFICULT_WINDOW_INPUT: CaseDefinitionInput = {
  ...normalExcellentCase,
  id: 'fixture-difficult-window',
  title: 'Fixture — ventana difícil',
  seed: 202,
  demographics: { ageYears: 61, sexForReference: 'female', heightCm: 162, weightKg: 89 },
  anatomy: {
    ...normalExcellentCase.anatomy,
    lv: {
      eddCm: 4.5,
      lengthEdCm: 8.0,
      ivsdCm: 0.8,
      lvpwdCm: 0.8,
      sphericity: 0.5,
      apexWallThicknessCm: 0.6,
    },
    la: { apDiameterCm: 3.3, volumeMl: 46 },
    rv: { basalDiameterCm: 3.1, lengthCm: 7.2, freeWallThicknessCm: 0.35 },
    ra: { volumeMl: 38 },
    aorta: { lvotDiameterCm: 1.9, annulusCm: 2.2, sinusCm: 2.95, ascendingCm: 2.75 },
    mitral: { ...normalExcellentCase.anatomy.mitral, annulusDiameterCm: 2.85 },
    tricuspid: { annulusDiameterCm: 3.05 },
  },
  physiology: {
    ...normalExcellentCase.physiology,
    edvMl: 96,
    esvMl: 36,
    mapseCm: 1.3,
    tapseCm: 2.1,
  },
  hemodynamics: { ...normalExcellentCase.hemodynamics, avEffectiveAreaCm2: 2.5 },
  bodyHabitus: {
    chestWallThicknessCm: 3.4,
    chestWidthCm: 36,
    chestDepthCm: 25,
    ribSpacingCm: 2.4,
    intercostalWidthCm: 1.2,
  },
  acousticWindow: {
    chestWallAttenuation: 0.6,
    lungOverlapCm: 1.2,
    clutterLevel: 0.55,
    obesityAttenuation: 0.5,
    emphysemaScatter: 0.4,
    cardiacRotationDeg: 0,
  },
};

const AF_DIASTOLIC_INPUT: CaseDefinitionInput = {
  ...normalExcellentCase,
  id: 'fixture-af-diastolic',
  title: 'Fixture — fibrilación auricular',
  seed: 1111,
  demographics: { ageYears: 74, sexForReference: 'female', heightCm: 158, weightKg: 71 },
  bodyHabitus: {
    chestWallThicknessCm: 2.6,
    chestWidthCm: 32,
    chestDepthCm: 22,
    ribSpacingCm: 2.4,
    intercostalWidthCm: 1.4,
  },
  rhythm: {
    type: 'atrial-fibrillation',
    heartRateBpm: 92,
    rrVariabilityPct: 22,
    pvcProbability: 0,
  },
  anatomy: {
    ...normalExcellentCase.anatomy,
    lv: {
      eddCm: 4.6,
      lengthEdCm: 8.0,
      ivsdCm: 1.1,
      lvpwdCm: 1.0,
      sphericity: 0.5,
      apexWallThicknessCm: 0.7,
    },
    la: { apDiameterCm: 4.6, volumeMl: 92 },
    rv: { basalDiameterCm: 3.2, lengthCm: 7.2, freeWallThicknessCm: 0.35, septalFlattening: 0 },
    ra: { volumeMl: 60 },
    aorta: { lvotDiameterCm: 1.9, annulusCm: 2.2, sinusCm: 3.0, ascendingCm: 2.9 },
    mitral: { ...normalExcellentCase.anatomy.mitral, annulusDiameterCm: 3.2, calcification: 0.3 },
    tricuspid: { annulusDiameterCm: 3.3 },
  },
  physiology: {
    ...normalExcellentCase.physiology,
    edvMl: 100,
    esvMl: 38,
    mapseCm: 1.2,
    ePeakMps: 0.95,
    aPeakMps: 0,
    decelerationTimeMs: 170,
    ivrtMs: 70,
    ePrimeSeptalCmps: 5.5,
    ePrimeLateralCmps: 7.5,
  },
  hemodynamics: {
    systolicBpMmHg: 138,
    diastolicBpMmHg: 82,
    rapMmHg: 5,
    paspMmHg: 40,
    avEffectiveAreaCm2: 2.6,
    trPresent: true,
    lvotPeakGradientMmHg: 0,
    regurgitation: { mr: { eroaCm2: 0.1, jetDirectionDeg: 0 } },
  },
  flowPrimitives: [
    ...normalExcellentCase.flowPrimitives,
    { id: 'mr', site: 'mr-jet', enabled: true, turbulence: 0.3 },
  ],
  requiredMeasurements: [
    { measurementId: 'mitral-e', tolerancePct: 15 },
    { measurementId: 'e-prime-septal', tolerancePct: 15 },
    { measurementId: 'e-prime-lateral', tolerancePct: 15 },
    { measurementId: 'la-ap', tolerancePct: 10 },
  ],
};

let cachedDifficult: CaseDefinition | null = null;
let cachedAf: CaseDefinition | null = null;

export function makeDifficultWindowTestCase(): CaseDefinition {
  if (!cachedDifficult) cachedDifficult = normalizeCase(DIFFICULT_WINDOW_INPUT);
  return cachedDifficult;
}

export function makeAfTestCase(): CaseDefinition {
  if (!cachedAf) cachedAf = normalizeCase(AF_DIASTOLIC_INPUT);
  return cachedAf;
}
