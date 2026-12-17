import type { CaseDefinitionInput } from './schema';
import { normalExcellentCase } from './normal-excellent';

/**
 * Case 11 — Heart failure with preserved ejection fraction (HFpEF) / hypertensive heart disease:
 * symmetric concentric LVH (IVS 1.40 cm, PW 1.35 cm, normal cavity, normal myocardial backscatter),
 * preserved EF (≈ 63 %) with reduced longitudinal excursion (MAPSE 1.0 cm), markedly dilated LA
 * (LAVI ≈ 44 mL/m²), grade II pseudonormal filling (E 1.08 m/s, A 0.68 m/s, E/A ≈ 1.59) with
 * severely blunted annular e′ (4.5 / 6.0 cm/s, E/e′ avg ≈ 20.6) and mild post-capillary PH
 * (TR ≈ 3.0 m/s, estimated PASP ≈ 44 mmHg with RAP 8 mmHg, preserved RV size and TAPSE 2.0 cm).
 */
export const hfpefConcentricLvhCase: CaseDefinitionInput = {
  ...normalExcellentCase,
  id: 'hfpef-concentric-lvh',
  title: 'IC-FEp — cardiopatía hipertensiva con HVI concéntrica',
  seed: 1111,
  history:
    'Paciente sintética de 68 años con hipertensión arterial de larga data, disnea de esfuerzo progresiva y ortopnea. Sin datos reales de paciente.',
  demographics: { ageYears: 68, sexForReference: 'female', heightCm: 162, weightKg: 74 },
  rhythm: { type: 'sinus', heartRateBpm: 70, rrVariabilityPct: 2, pvcProbability: 0 },
  anatomy: {
    ...normalExcellentCase.anatomy,
    lv: {
      eddCm: 4.4,
      lengthEdCm: 8.0,
      ivsdCm: 1.4,
      lvpwdCm: 1.35,
      sphericity: 0.48,
      apexWallThicknessCm: 0.9,
      // hypertensive concentric LVH keeps normal myocardial reflectivity, unlike HCM disarray/fibrosis
      myocardialBackscatterDb: 0,
    },
    la: { apDiameterCm: 4.4, volumeMl: 80 },
    rv: { basalDiameterCm: 3.5, lengthCm: 7.4, freeWallThicknessCm: 0.4 },
    ra: { volumeMl: 44 },
    aorta: { lvotDiameterCm: 1.9, annulusCm: 2.2, sinusCm: 3.0, ascendingCm: 3.0 },
    mitral: {
      ...normalExcellentCase.anatomy.mitral,
      annulusDiameterCm: 2.9,
      calcification: 0.15,
      calcificationPattern: 'degenerative-basal',
      samSeverity: 0,
      prolapse: 0,
    },
    aorticValve: {
      calcification: 0.15,
      cuspThicknessCm: 0.12,
      bicuspid: false,
    },
    tricuspid: { annulusDiameterCm: 3.4 },
    // IVC ≤ 2.1 cm with collapse < 50 % maps strictly to intermediate RAP = 8 mmHg by ASE 2025
    ivc: { diameterCm: 2.0, collapsePct: 40 },
    pericardium: { effusionCm: 0 },
    wallMotion: [],
  },
  physiology: {
    ...normalExcellentCase.physiology,
    edvMl: 98,
    esvMl: 36,
    mapseCm: 1.0,
    tapseCm: 2.0,
    ePeakMps: 1.08,
    aPeakMps: 0.68,
    decelerationTimeMs: 165,
    ivrtMs: 70,
    ePrimeSeptalCmps: 4.5,
    ePrimeLateralCmps: 6.0,
    sPrimeTricuspidCmps: 11.5,
    contractility: 1,
  },
  hemodynamics: {
    systolicBpMmHg: 152,
    diastolicBpMmHg: 88,
    rapMmHg: 8,
    paspMmHg: 44,
    avEffectiveAreaCm2: 2.7,
    trPresent: true,
    lvotPeakGradientMmHg: 0,
    regurgitation: {},
  },
  flowPrimitives: [
    { id: 'mv', site: 'mitral-inflow', enabled: true, turbulence: 0.05 },
    { id: 'lvot', site: 'lvot', enabled: true, turbulence: 0.05 },
    { id: 'av', site: 'aortic-valve', enabled: true, turbulence: 0.06 },
    { id: 'tv', site: 'tricuspid-inflow', enabled: true, turbulence: 0.04 },
    { id: 'rvot', site: 'rvot', enabled: true, turbulence: 0.04 },
    { id: 'tr', site: 'tr-jet', enabled: true, turbulence: 0.25 },
  ],
  artifacts: [
    { type: 'rib-shadow', intensity: 1, enabled: true },
    { type: 'lung-reverberation', intensity: 1, enabled: true },
    { type: 'near-field-clutter', intensity: 0.3, enabled: true },
  ],
  learningObjectives: [
    'Reconocer la hipertrofia ventricular izquierda concéntrica simétrica con cavidad normal y FEVI conservada en PLAX y PSAX.',
    'Desenmascarar el patrón de llenado mitral pseudonormal (grado II) integrando Doppler pulsado mitral, TDI anular (e′ septal y lateral) e IVAI.',
    'Aplicar el algoritmo ASE 2025 de presión de llenado izquierda en ritmo sinusal junto con la velocidad pico de la IT y la VCI.',
    'Diferenciar cardiopatía hipertensiva (IC-FEp) de estenosis aórtica, MCH obstructiva e hipertensión pulmonar precapilar.',
  ],
  requiredViews: [
    { viewId: 'plax', minScore: 65 },
    { viewId: 'psax-pm', minScore: 60 },
    { viewId: 'a4c', minScore: 65 },
    { viewId: 'a2c', minScore: 60 },
  ],
  requiredMeasurements: [
    { measurementId: 'ivsd', tolerancePct: 12 },
    { measurementId: 'lvpwd', tolerancePct: 12 },
    { measurementId: 'mitral-e', tolerancePct: 15 },
    { measurementId: 'e-prime-septal', tolerancePct: 15 },
    { measurementId: 'e-prime-lateral', tolerancePct: 15 },
    { measurementId: 'la-volume', tolerancePct: 15 },
    { measurementId: 'tr-vmax', tolerancePct: 12 },
  ],
  difficulty: 3,
  references: [
    {
      referenceId: 'ase-diastolic-2025',
      usage: 'algoritmo de disfunción diastólica, presión de llenado izquierda e IC-FEp',
    },
    {
      referenceId: 'ase-eacvi-chamber-2015',
      usage: 'cuantificación de masa del VI, geometría concéntrica e IVAI',
    },
    {
      referenceId: 'ase-right-heart-2025',
      usage: 'estimación de PSVD por IT y presión de AD por VCI',
    },
  ],
  impressionTruth: [
    'Hipertrofia concéntrica del ventrículo izquierdo (SIV 1,4 cm, PP 1,35 cm, IMVI ≈ 125 g/m²) con cavidad de tamaño normal y FEVI ≈ 63 %.',
    'Disfunción diastólica grado II (patrón pseudonormal: E/A ≈ 1,6) con presión de llenado izquierda elevada: e′ anular reducida (4,5/6,0 cm/s, E/e′ promedio ≈ 20,6), aurícula izquierda dilatada (IVAI ≈ 44 mL/m²) y predominio diastólico venoso pulmonar (S/D < 1).',
    'Hallazgos sugestivos de hipertensión pulmonar leve poscapilar (IT ≈ 3,0 m/s, PSVD estimada ≈ 44 mmHg con VCI de colapso reducido) con tamaño y función sistólica del VD conservados (TAPSE ≈ 2,0 cm) y sin valvulopatía significativa.',
  ],
  expectedDeviations: [
    'ivsd',
    'lvpwd',
    'apex-thickness',
    'lv-mass',
    'la-ap',
    'lavi',
    'la-emptying',
    'la-ao',
  ],
};
