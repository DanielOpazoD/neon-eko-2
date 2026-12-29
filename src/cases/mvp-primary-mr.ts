import type { CaseDefinitionInput } from './schema';
import { normalExcellentCase } from './normal-excellent';

/** Case 8 — Posterior leaflet prolapse with eccentric, mid-to-late systolic MR and preserved EF. */
export const mvpPrimaryMrCase: CaseDefinitionInput = {
  ...normalExcellentCase,
  id: 'mvp-primary-mr',
  title: 'Prolapso mitral con insuficiencia mitral primaria severa',
  seed: 808,
  history:
    'Paciente sintética de 52 años con soplo apical de intensidad creciente en la segunda mitad de la sístole y disnea progresiva. Sin datos reales de paciente.',
  demographics: { ageYears: 52, sexForReference: 'female', heightCm: 165, weightKg: 62 },
  bodyHabitus: {
    chestWallThicknessCm: 2.0,
    chestWidthCm: 31,
    chestDepthCm: 20,
    ribSpacingCm: 2.5,
    intercostalWidthCm: 1.6,
  },
  rhythm: { type: 'sinus', heartRateBpm: 74, rrVariabilityPct: 2, pvcProbability: 0.01 },
  anatomy: {
    ...normalExcellentCase.anatomy,
    lv: {
      eddCm: 5.6,
      lengthEdCm: 8.8,
      ivsdCm: 0.85,
      lvpwdCm: 0.85,
      sphericity: 0.6,
      apexWallThicknessCm: 0.65,
    },
    la: { apDiameterCm: 4.5, volumeMl: 86 },
    rv: { basalDiameterCm: 2.9, lengthCm: 7.2, freeWallThicknessCm: 0.35, septalFlattening: 0 },
    ra: { volumeMl: 42 },
    aorta: { lvotDiameterCm: 2.0, annulusCm: 2.2, sinusCm: 3.0, ascendingCm: 2.9 },
    mitral: {
      ...normalExcellentCase.anatomy.mitral,
      annulusDiameterCm: 3.6,
      posteriorLeafletLengthCm: 1.9,
      thickeningCm: 0.16,
      prolapse: 0.7,
    },
    tricuspid: { annulusDiameterCm: 3.2 },
  },
  physiology: {
    ...normalExcellentCase.physiology,
    edvMl: 180,
    esvMl: 60,
    mapseCm: 1.5,
    ePeakMps: 1.2,
    aPeakMps: 0.55,
    decelerationTimeMs: 170,
    ivrtMs: 65,
    ePrimeSeptalCmps: 9,
    ePrimeLateralCmps: 12,
  },
  hemodynamics: {
    systolicBpMmHg: 125,
    diastolicBpMmHg: 72,
    rapMmHg: 3,
    paspMmHg: 42,
    avEffectiveAreaCm2: 3.0,
    trPresent: true,
    lvotPeakGradientMmHg: 0,
    // Late maximum. At mid ejection the scallop has exposed only ~0.45 cm².
    regurgitation: { mr: { eroaCm2: 0.74, jetDirectionDeg: -35, timing: 'late-systolic' } },
  },
  flowPrimitives: [
    ...normalExcellentCase.flowPrimitives,
    { id: 'mr', site: 'mr-jet', enabled: true, turbulence: 0.4 },
  ],
  learningObjectives: [
    'Reconocer el prolapso de la valva posterior en PLAX (desplazamiento del cuerpo de la valva más de 2 mm por debajo del plano anular en sístole).',
    'Caracterizar un chorro excéntrico de IM: color, PISA, vena contracta, Doppler continuo y flujo venoso pulmonar (inversión sistólica); no subestimar por la excentricidad.',
    'Interpretar el VI y la AI dilatados como sobrecarga crónica de volumen y comparar FEVI y DTSVI con los umbrales de disfunción.',
  ],
  requiredViews: [
    { viewId: 'plax', minScore: 65 },
    { viewId: 'a4c', minScore: 65 },
    { viewId: 'a2c', minScore: 55 },
    { viewId: 'a3c', minScore: 55 },
  ],
  requiredMeasurements: [
    { measurementId: 'la-volume', tolerancePct: 15 },
    { measurementId: 'lv-edd', tolerancePct: 10 },
    { measurementId: 'lv-edv-simpson', tolerancePct: 15 },
    { measurementId: 'lv-esv-simpson', tolerancePct: 18 },
    { measurementId: 'mitral-e', tolerancePct: 12 },
  ],
  difficulty: 4,
  references: [
    {
      referenceId: 'ase-eacvi-chamber-2015',
      usage: 'volúmenes del VI y de la AI en sobrecarga de volumen',
    },
    {
      referenceId: 'ase-scmr-regurgitation-2017',
      usage: 'severidad de la IM primaria e inversión sistólica venosa pulmonar',
    },
  ],
  impressionTruth: [
    'Prolapso posterior con IM primaria severa excéntrica anteromedial, de predominio telesistólico. ORE máxima de 0,74 cm² y de 0,60 cm² al pico de velocidad, volumen regurgitante ≈ 69 mL y fracción regurgitante ≈ 57 %, con inversión sistólica del flujo venoso pulmonar.',
    'La IM no es holosistólica. Contrastar el PISA de un solo cuadro con el volumen integrado.',
    'Ventrículo izquierdo dilatado con hipertrofia excéntrica por sobrecarga crónica de volumen (IMVI ≈ 102 g/m²), aún sin disfunción (FEVI ≈ 67 %, DTSVI ≈ 3,6 cm; umbrales ≤ 60 % y ≥ 4,0 cm); aurícula izquierda severamente dilatada.',
    'Presión sistólica pulmonar levemente elevada. Con IM primaria severa y FEVI conservada no se aplica el algoritmo general de presión de llenado.',
  ],
  expectedDeviations: [
    'lv-edv',
    'lv-esv',
    'lv-edvi',
    'lv-idd',
    'lv-ids',
    'la-ap',
    'lavi',
    'la-ao',
    'mv-annulus',
    'tv-mv-ratio',
  ],
};
