import type { CaseDefinitionInput } from './schema';
import { normalExcellentCase } from './normal-excellent';

/**
 * Case 4 — Old inferior/inferolateral infarction: akinesia of the basal and mid inferior and basal
 * inferolateral segments, hypokinesia of the mid inferolateral and apical inferior, with mildly reduced EF;
 * otherwise normal chamber sizes.
 */
export const inferiorRwmaCase: CaseDefinitionInput = {
  ...normalExcellentCase,
  id: 'inferior-rwma',
  title: 'Alteración segmentaria inferior e inferolateral (infarto antiguo)',
  seed: 404,
  history:
    'Paciente sintético de 58 años, infarto inferior hace 8 meses, control de función ventricular. Sin datos reales de paciente.',
  demographics: { ageYears: 58, sexForReference: 'male', heightCm: 175, weightKg: 80 },
  rhythm: { type: 'sinus', heartRateBpm: 70, rrVariabilityPct: 2, pvcProbability: 0.02 },
  anatomy: {
    ...normalExcellentCase.anatomy,
    lv: {
      eddCm: 5.2,
      lengthEdCm: 8.8,
      ivsdCm: 0.95,
      lvpwdCm: 0.9,
      sphericity: 0.55,
      apexWallThicknessCm: 0.7,
      // the akinetic segments of an 8-month-old infarct are chronic transmural scar: brighter and thinned (~28 %)
      scarBackscatterDb: 6,
    },
    la: { apDiameterCm: 3.7, volumeMl: 56 },
    // amplitude is the mechanics the simulator draws; score is the reading the case intends (pending clinical review of
    // the rendered loops, decision 152)
    wallMotion: [
      { segment: 4, amplitude: 0.05, delayPhase: 0.05, score: 3 },
      { segment: 5, amplitude: 0.1, delayPhase: 0.05, score: 3 },
      { segment: 10, amplitude: 0.1, delayPhase: 0.04, score: 3 },
      { segment: 11, amplitude: 0.25, delayPhase: 0.03, score: 2 },
      { segment: 15, amplitude: 0.45, delayPhase: 0.02, score: 2 },
    ],
  },
  physiology: {
    ...normalExcellentCase.physiology,
    edvMl: 145,
    esvMl: 78,
    mapseCm: 1.1,
    ePeakMps: 0.7,
    aPeakMps: 0.75,
    decelerationTimeMs: 215,
    ivrtMs: 95,
    ePrimeSeptalCmps: 5.5,
    ePrimeLateralCmps: 7,
  },
  hemodynamics: {
    ...normalExcellentCase.hemodynamics,
    systolicBpMmHg: 130,
    diastolicBpMmHg: 78,
    paspMmHg: 32,
    lvotPeakGradientMmHg: 0,
    regurgitation: {},
  },
  learningObjectives: [
    'Identificar acinesia de los segmentos inferior e inferolateral en PSAX papilar, A2C y A3C usando el modelo de 16 segmentos.',
    'Estimar la FEVI por Simpson biplano cuando la disfunción es regional (la FE global subestima la magnitud del daño).',
    'Reconocer la disfunción diastólica por e′ reducida y concluir la presión de llenado con E/e′, IT e IVAI.',
  ],
  requiredViews: [
    { viewId: 'plax', minScore: 65 },
    { viewId: 'psax-pm', minScore: 60 },
    { viewId: 'a4c', minScore: 65 },
    { viewId: 'a2c', minScore: 55 },
  ],
  requiredMeasurements: [
    { measurementId: 'lv-edd', tolerancePct: 10 },
    { measurementId: 'lv-edv-simpson', tolerancePct: 15 },
    { measurementId: 'lv-esv-simpson', tolerancePct: 18 },
  ],
  difficulty: 3,
  references: [
    {
      referenceId: 'ase-eacvi-chamber-2015',
      usage: 'modelo de 16 segmentos y puntuación de motilidad',
    },
  ],
  impressionTruth: [
    'Acinesia inferior basal y media e inferolateral basal, con hipocinesia inferolateral media e inferior apical (índice de motilidad ≈ 1,50), compatible con infarto inferior antiguo.',
    'Función sistólica global levemente reducida (FEVI ≈ 46 %); ventrículo izquierdo de tamaño normal.',
    'Disfunción diastólica con presión de llenado normal: e′ reducida (septal 5,5 y lateral 7 cm/s); E/e′ 11, IT ≈ 2,7 m/s e IVAI 28 mL/m² (0 de 3 criterios).',
  ],
  expectedDeviations: ['lv-esv', 'lv-ef'],
};
