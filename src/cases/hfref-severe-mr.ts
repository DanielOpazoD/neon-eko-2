import type { CaseDefinitionInput } from './schema';
import { normalExcellentCase } from './normal-excellent';

/**
 * Case 3 — Severe global HFrEF: dilated, spherical LV with EF ≈ 29 %, reduced longitudinal function,
 * restrictive-like filling, enlarged LA and severe functional (central) MR. Sinus 88 bpm.
 */
export const hfrefSevereMrCase: CaseDefinitionInput = {
  ...normalExcellentCase,
  id: 'hfref-severe-mr',
  title: 'Insuficiencia cardíaca con FE reducida — VI dilatado, IM funcional',
  seed: 303,
  history:
    'Paciente sintético de 66 años con miocardiopatía dilatada, disnea NYHA III y ortopnea. Sin datos reales de paciente.',
  demographics: { ageYears: 66, sexForReference: 'male', heightCm: 172, weightKg: 84 },
  bodyHabitus: {
    chestWallThicknessCm: 2.4,
    chestWidthCm: 34,
    chestDepthCm: 23,
    ribSpacingCm: 2.6,
    intercostalWidthCm: 1.5,
  },
  rhythm: { type: 'sinus', heartRateBpm: 88, rrVariabilityPct: 3, pvcProbability: 0 },
  anatomy: {
    ...normalExcellentCase.anatomy,
    lv: {
      eddCm: 6.6,
      lengthEdCm: 9.8,
      ivsdCm: 0.8,
      lvpwdCm: 0.8,
      sphericity: 0.8,
      apexWallThicknessCm: 0.5,
    },
    la: { apDiameterCm: 4.7, volumeMl: 98 },
    rv: { basalDiameterCm: 3.9, lengthCm: 7.8, freeWallThicknessCm: 0.4, septalFlattening: 0 },
    ra: { volumeMl: 58 },
    aorta: { lvotDiameterCm: 2.1, annulusCm: 2.4, sinusCm: 3.3, ascendingCm: 3.2 },
    mitral: { ...normalExcellentCase.anatomy.mitral, annulusDiameterCm: 3.6, maxOpeningDeg: 55 },
    tricuspid: { annulusDiameterCm: 3.8 },
    // 55 % until decision 233 was 40 %: with 2.2 cm that is the ASE's high right atrial pressure (15), not the 8 the case
    // declares
    ivc: { diameterCm: 2.2, collapsePct: 55 },
  },
  physiology: {
    edvMl: 270,
    esvMl: 192,
    mapseCm: 0.6,
    tapseCm: 1.6,
    ePeakMps: 0.95,
    aPeakMps: 0.4,
    decelerationTimeMs: 140,
    ivrtMs: 60,
    ePrimeSeptalCmps: 4,
    ePrimeLateralCmps: 5,
    sPrimeTricuspidCmps: 9,
    contractility: 0.45,
  },
  hemodynamics: {
    systolicBpMmHg: 105,
    diastolicBpMmHg: 70,
    rapMmHg: 8,
    paspMmHg: 48,
    avEffectiveAreaCm2: 2.8,
    trPresent: true,
    lvotPeakGradientMmHg: 0,
    regurgitation: { mr: { eroaCm2: 0.42, jetDirectionDeg: 0, timing: 'functional' } },
  },
  acousticWindow: {
    chestWallAttenuation: 0.3,
    lungOverlapCm: 0.4,
    clutterLevel: 0.3,
    obesityAttenuation: 0.25,
    emphysemaScatter: 0.1,
    cardiacRotationDeg: 0,
  },
  flowPrimitives: [
    ...normalExcellentCase.flowPrimitives,
    { id: 'mr', site: 'mr-jet', enabled: true, turbulence: 0.35 },
  ],
  learningObjectives: [
    'Reconocer un VI dilatado y esférico con hipocinesia global y cuantificar la FEVI por Simpson biplano.',
    'Diferenciar el volumen sistólico total (Simpson) del volumen sistólico anterógrado (TSVI) en presencia de insuficiencia mitral.',
    'Caracterizar la IM funcional central con color y Doppler continuo y estimar la PSVD con la IT.',
  ],
  requiredViews: [
    { viewId: 'plax', minScore: 65 },
    { viewId: 'a4c', minScore: 65 },
    { viewId: 'a2c', minScore: 55 },
  ],
  requiredMeasurements: [
    { measurementId: 'lv-edv-simpson', tolerancePct: 15 },
    { measurementId: 'lv-esv-simpson', tolerancePct: 18 },
    { measurementId: 'lvot-vti', tolerancePct: 15 },
    { measurementId: 'mitral-e', tolerancePct: 12 },
  ],
  difficulty: 3,
  references: [
    {
      referenceId: 'ase-eacvi-chamber-2015',
      usage: 'volúmenes y FEVI por Simpson; dilatación del VI y la AI',
    },
    { referenceId: 'ase-diastolic-2025', usage: 'patrón de llenado restrictivo' },
    { referenceId: 'ase-scmr-regurgitation-2017', usage: 'IM secundaria: fracción regurgitante y ORE' },
  ],
  impressionTruth: [
    'Ventrículo izquierdo severamente dilatado con disfunción sistólica severa (FEVI ≈ 29 %) e hipocinesia global.',
    'Insuficiencia mitral funcional central severa por dilatación anular y tracción de los velos (tenting ≈ 0,8 cm), con inversión sistólica del flujo venoso pulmonar. Fracción regurgitante ≈ 67 %, ORE ≈ 0,42 cm² como máximo y volumen regurgitante ≈ 53 mL con bajo flujo anterógrado.',
    'El orificio regurgitante disminuye en mesosístole (PISA ≈ 0,32 cm²). En la IM secundaria integrar la fracción regurgitante y los umbrales de la tabla 7 de ESC/EACTS 2021 (≥ 45 mL si hay bajo flujo, ≥ 0,30 cm² si el orificio es elíptico).',
    'Aurícula izquierda severamente dilatada; disfunción diastólica con patrón restrictivo y presiones de llenado elevadas; hipertensión pulmonar probable (IT ≈ 3,2 m/s, PSVD estimada ≈ 48 mmHg); disfunción sistólica del VD (TAPSE ≈ 1,6 cm).',
  ],
  expectedDeviations: [
    'lv-edv',
    'lv-esv',
    'lv-ef',
    'lv-edvi',
    'lv-idd',
    'lv-ids',
    'lv-length', // the dilated ventricle is long as well: 9.8 cm at the edge of the range
    // (the LVOT, whose lumen the dilated base opened into the cavity 0.5 cm below the annulus (decision 161), measures its
    // declared 2.1 cm since the neck of the ventricle narrows into the mitral annulus, decision 226)
    'lv-shortening',
    'ivs-thickening',
    'apex-thickness',
    'rv-edvi',
    // the RV of this case is enlarged and hypokinetic (TAPSE 1.6 cm and S′ 9 cm/s, both below normal): 192-196 mL and
    // 43-44 % once the outflow tract contracts less than the body (decision 214); 190 mL and 46 % before, at the edge
    'rv-edv',
    'rv-ef',
    'la-ap',
    // (the transverse diameter, 5.2 cm while the atrium ran into the descending aorta, reads 4.5 against the posterior
    // column that now stops it, decision 330: the enlargement is drawn in the AP span, the volume and the height)
    'lavi',
    'la-emptying',
    'la-ao',
    'mv-annulus',
    // the right atrium's mid-level line reaches the septum where the fossa's edge rises from the membrane: 4.52 cm since
    // decision 369 (4.10 before, against the 7 mm limbus that stood there), with its volume normal (28.7 mL/m²)
    'ra-transverse',
  ],
};
