import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import type { ImagingModality } from '@/simulator/renderer/types';
import { Structure } from '@/simulator/anatomy/tissue';
import type { MeasurementKind } from './types';

/**
 * Measurement protocol (spec 16, 26, 28): every clinically meaningful measurement the simulator can
 * capture, with the technique it requires — modality, views, cardiac phase, placement (which
 * structure the gate/segment must sit on), beam–flow alignment — and how it maps to the model truth.
 * The technique engine (`education/technique.ts`) grades measurements against these specs; the
 * report and the exam scorer match measurements by `id`, never by "closest number".
 */
export type MeasurementTool =
  'caliper' | 'velocity' | 'vti' | 'auto-vti' | 'time' | 'slope' | 'simpson' | 'tapse';
export type PhaseRequirement =
  'ed' | 'es' | 'mid-systole' | 'early-diastole' | 'late-diastole' | 'systole' | 'diastole' | 'any';

export interface PlacementRule {
  /** Structures the gate / segment midpoint / cursor line must touch. */
  structures: number[];
  /** For caliper measurements: 'cavity' = inner-edge cavity with tissue at both ends; 'wall' = wall thickness; 'jet' = Color Doppler jet neck (e.g. vena contracta); 'space' = a fluid space between two layers (pericardial effusion). */
  segment?: 'cavity' | 'wall' | 'jet' | 'space';
  /** The target alone ('la válvula aórtica'): the technique feedback supplies «Volumen de muestra en» or «La línea
   * del cursor atraviesa». */
  label: string;
}

export interface MeasurementSpec {
  id: string;
  label: string;
  shortLabel: string;
  kind: MeasurementKind;
  units: string;
  tool: MeasurementTool;
  modalities: ImagingModality[];
  views: string[];
  phase: PhaseRequirement;
  placement?: PlacementRule;
  /** Maximum beam–flow (or beam–motion) angle in degrees for velocity-type measurements. */
  maxAngleDeg?: number;
  instruction: string;
  truth: (t: StructuredEchoTruth) => number | null;
  tolerancePct: number;
  referenceIds: string[];
  /** Group in the panel. */
  group: 'lv' | 'lvot-av' | 'diastole' | 'valves' | 'right' | 'atria' | 'pericardium';
}

const LV_CAVITY = [Structure.LvCavity];

export const PLAX_DIMENSION_IDS = ['lv-edd', 'lv-esd', 'ivsd', 'lvpwd', 'lvot-diameter', 'aortic-root', 'la-ap'] as const;

export const MEASUREMENT_SPECS: MeasurementSpec[] = [
  {
    id: 'lvot-diameter',
    label: 'Diámetro del TSVI',
    shortLabel: 'TSVI ⌀',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d'],
    views: ['plax', 'a5c', 'a3c'],
    phase: 'mid-systole',
    placement: {
      structures: [Structure.Lvot, Structure.AorticRoot],
      segment: 'cavity',
      label: 'TSVI, 0,5 cm proximal al anillo, borde interno a borde interno',
    },
    instruction:
      'En PLAX, amplía el TSVI y compara planos vecinos con un barrido corto. Mantén la sonda dos latidos en cada posición. Mide donde la luz sea más amplia y reproducible, en mesosístole, justo bajo la válvula abierta y paralelo al anillo, de borde interno a borde interno.',
    truth: (t) => t.lvot.diameterCm,
    tolerancePct: 8,
    referenceIds: ['ase-tte-2019', 'ase-eacvi-aortic-stenosis-2017'],
    group: 'lvot-av',
  },
  {
    id: 'lv-edd',
    label: 'Diámetro telediastólico del VI (DTDVI)',
    shortLabel: 'DTDVI',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d', 'm-mode'],
    views: ['plax', 'psax-pm', 'psax-mv'],
    phase: 'ed',
    placement: {
      structures: LV_CAVITY,
      segment: 'cavity',
      label: 'cavidad del VI a nivel de las puntas mitrales, perpendicular al eje largo',
    },
    instruction:
      'PLAX en telediástole (inicio del QRS): caliper del endocardio septal al endocardio posterior, perpendicular al eje largo, a nivel de las puntas de la mitral.',
    truth: (t) => t.lv.eddCm,
    tolerancePct: 8,
    referenceIds: ['ase-eacvi-chamber-2015'],
    group: 'lv',
  },
  {
    id: 'lv-esd',
    label: 'Diámetro telesistólico del VI (DTSVI)',
    shortLabel: 'DTSVI',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d', 'm-mode'],
    views: ['plax', 'psax-pm', 'psax-mv'],
    phase: 'es',
    placement: { structures: LV_CAVITY, segment: 'cavity', label: 'cavidad del VI en telesístole' },
    instruction:
      'PLAX en telesístole (cavidad mínima): mismo nivel y perpendicularidad que el DTDVI.',
    truth: (t) => t.lv.esdCm,
    tolerancePct: 10,
    referenceIds: ['ase-eacvi-chamber-2015'],
    group: 'lv',
  },
  {
    id: 'ivsd',
    label: 'Septum interventricular en diástole',
    shortLabel: 'SIVd',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d', 'm-mode'],
    views: ['plax', 'psax-pm', 'psax-mv'],
    phase: 'ed',
    placement: {
      structures: [Structure.LvWallSeptal, Structure.LvWallAnterior],
      segment: 'wall',
      label: 'grosor del septo, borde a borde',
    },
    instruction:
      'PLAX en telediástole: caliper a través del septo (del endocardio derecho al endocardio izquierdo), al mismo nivel que el DTDVI.',
    truth: (t) => t.lv.ivsdCm,
    tolerancePct: 12,
    referenceIds: ['ase-eacvi-chamber-2015'],
    group: 'lv',
  },
  {
    id: 'lvpwd',
    label: 'Pared posterior en diástole',
    shortLabel: 'PPd',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d', 'm-mode'],
    views: ['plax', 'psax-pm', 'psax-mv'],
    phase: 'ed',
    placement: {
      structures: [Structure.LvWallLateral, Structure.LvWallInferior],
      segment: 'wall',
      label: 'grosor de la pared inferolateral',
    },
    instruction:
      'PLAX en telediástole: caliper del endocardio al epicardio de la pared inferolateral, excluyendo el pericardio.',
    truth: (t) => t.lv.lvpwdCm,
    tolerancePct: 12,
    referenceIds: ['ase-eacvi-chamber-2015'],
    group: 'lv',
  },
  {
    id: 'la-ap',
    label: 'Diámetro anteroposterior de la AI',
    shortLabel: 'AI AP',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d', 'm-mode'],
    views: ['plax'],
    phase: 'es',
    placement: {
      structures: [Structure.LaCavity],
      segment: 'cavity',
      label: 'AI de pared anterior a posterior, a nivel de los senos de Valsalva',
    },
    instruction:
      'PLAX en telesístole (AI máxima): caliper perpendicular a la pared posterior aórtica, de borde interno a borde interno.',
    truth: (t) => t.la.apDiameterCm,
    tolerancePct: 10,
    referenceIds: ['ase-eacvi-chamber-2015'],
    group: 'atria',
  },
  {
    id: 'ra-area',
    label: 'Área de la aurícula derecha',
    shortLabel: 'Área AD',
    kind: 'area', units: 'cm²', tool: 'simpson',
    modalities: ['2d', 'color'], views: ['a4c', 'rv-focused'], phase: 'es',
    placement: { structures: [Structure.RaCavity], label: 'endocardio de la AD de anillo a anillo' },
    instruction: 'En apical de cuatro cámaras enfocada en la AD, traza el borde interno justo antes de la apertura tricuspídea. Cierra entre las inserciones del anillo y excluye las cavas, el seno coronario y la orejuela.',
    truth: () => null, // Planimeter the actual slice. Case volume does not determine 2D area.
    tolerancePct: 15, referenceIds: ['ase-right-heart-2025'], group: 'right',
  },
  {
    // decision 180: the AP diameter underestimates an atrium that grows along its long axis; the volume is the measure
    id: 'la-volume',
    label: 'Volumen máximo de la AI (discos)',
    shortLabel: 'Vol AI',
    kind: 'volume',
    units: 'mL',
    tool: 'simpson',
    modalities: ['2d'],
    views: ['a4c', 'a2c'],
    phase: 'es',
    placement: {
      structures: [Structure.LaCavity],
      label: 'trazado del borde de la AI de anillo a anillo, sin orejuela ni venas pulmonares',
    },
    instruction:
      'A4C y A2C centrados en la AI, en telesístole (AI máxima, justo antes de abrirse la mitral): traza el borde interno de la AI desde un lado del anillo mitral hasta el otro, excluyendo la orejuela y las venas pulmonares; doble clic para cerrar. Con los dos planos el informe da el volumen biplano y su índice.',
    truth: (t) => t.la.volumeMl,
    tolerancePct: 18,
    referenceIds: ['ase-eacvi-chamber-2015'],
    group: 'atria',
  },
  {
    // decision 175
    id: 'aortic-root',
    label: 'Raíz aórtica (senos de Valsalva)',
    shortLabel: 'Raíz Ao',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d'],
    views: ['plax'],
    phase: 'ed',
    placement: {
      structures: [Structure.AorticRoot],
      segment: 'cavity',
      label: 'raíz aórtica en los senos de Valsalva, perpendicular a su eje',
    },
    instruction:
      'PLAX en telediástole, zoom sobre la raíz: caliper en la parte más ancha de los senos de Valsalva, perpendicular al eje de la aorta.',
    truth: (t) => t.aorta.sinusCm,
    tolerancePct: 8,
    referenceIds: ['ase-eacvi-chamber-2015'],
    group: 'lvot-av',
  },
  {
    id: 'lv-edv-simpson',
    label: 'Volumen telediastólico del VI (Simpson)',
    shortLabel: 'VTD Simpson',
    kind: 'volume',
    units: 'mL',
    tool: 'simpson',
    modalities: ['2d'],
    views: ['a4c', 'a2c'],
    phase: 'ed',
    placement: {
      structures: LV_CAVITY,
      label: 'trazado del endocardio del VI de anillo a anillo pasando por el ápex',
    },
    instruction:
      'A4C (y A2C para biplano) en telediástole: traza el endocardio desde un lado del anillo mitral hasta el otro pasando por el ápex, sin acortamiento; doble clic para cerrar.',
    truth: (t) => t.lv.edvMl,
    tolerancePct: 15,
    referenceIds: ['ase-eacvi-chamber-2015'],
    group: 'lv',
  },
  {
    id: 'lv-esv-simpson',
    label: 'Volumen telesistólico del VI (Simpson)',
    shortLabel: 'VTS Simpson',
    kind: 'volume',
    units: 'mL',
    tool: 'simpson',
    modalities: ['2d'],
    views: ['a4c', 'a2c'],
    phase: 'es',
    placement: { structures: LV_CAVITY, label: 'trazado del endocardio del VI en telesístole' },
    instruction:
      'A4C (y A2C) en telesístole (cavidad mínima, justo antes de abrirse la mitral): traza el endocardio como en telediástole.',
    truth: (t) => t.lv.esvMl,
    tolerancePct: 18,
    referenceIds: ['ase-eacvi-chamber-2015'],
    group: 'lv',
  },
  {
    id: 'lvot-vti',
    label: 'VTI del TSVI',
    shortLabel: 'VTI TSVI',
    kind: 'vti',
    units: 'cm',
    tool: 'auto-vti',
    modalities: ['pw'],
    views: ['a5c', 'a3c'],
    phase: 'systole',
    placement: {
      structures: [Structure.Lvot],
      label: 'el TSVI, habitualmente de 0,5 a 1 cm por debajo del anillo aórtico',
    },
    maxAngleDeg: 20,
    instruction:
      'A5C, Doppler pulsado con el volumen de muestra en el TSVI justo proximal a la válvula (espectro limpio con clic de cierre): traza la envolvente de un latido.',
    truth: (t) => t.lvot.vtiCm,
    tolerancePct: 12,
    referenceIds: ['ase-tte-2019'],
    group: 'lvot-av',
  },
  {
    id: 'av-vti',
    label: 'VTI transaórtico',
    shortLabel: 'VTI VAo',
    kind: 'vti',
    units: 'cm',
    tool: 'auto-vti',
    modalities: ['cw'],
    views: ['a5c', 'a3c'],
    phase: 'systole',
    placement: {
      structures: [
        Structure.AorticValve,
        Structure.AorticRoot,
        Structure.AscendingAorta,
        Structure.Lvot,
      ],
      label: 'la válvula aórtica',
    },
    maxAngleDeg: 20,
    instruction:
      'A5C, Doppler continuo alineado con el chorro aórtico: traza la envolvente de la señal más densa.',
    truth: (t) => t.aorticValve.vtiCm,
    tolerancePct: 12,
    referenceIds: ['ase-eacvi-aortic-stenosis-2017'],
    group: 'lvot-av',
  },
  {
    id: 'av-vmax',
    label: 'Velocidad máxima transaórtica',
    shortLabel: 'Vmax VAo',
    kind: 'velocity',
    units: 'm/s',
    tool: 'velocity',
    modalities: ['cw'],
    views: ['a5c', 'a3c'],
    phase: 'systole',
    placement: {
      structures: [
        Structure.AorticValve,
        Structure.AorticRoot,
        Structure.AscendingAorta,
        Structure.Lvot,
      ],
      label: 'la válvula aórtica',
    },
    maxAngleDeg: 20,
    instruction:
      'A5C, Doppler continuo a través de la válvula aórtica: marca el pico de la envolvente.',
    truth: (t) => t.aorticValve.vmaxMps,
    tolerancePct: 8,
    referenceIds: ['ase-eacvi-aortic-stenosis-2017'],
    group: 'lvot-av',
  },
  {
    id: 'lvot-peak-velocity',
    label: 'Velocidad máxima en el TSVI (obstrucción)',
    shortLabel: 'Vmax TSVI',
    kind: 'velocity',
    units: 'm/s',
    tool: 'velocity',
    modalities: ['cw', 'pw'],
    views: ['a5c', 'a3c'],
    phase: 'systole',
    placement: {
      structures: [Structure.Lvot, Structure.LvCavity, Structure.AorticValve, Structure.AorticRoot],
      label: 'el TSVI',
    },
    maxAngleDeg: 20,
    instruction:
      'A5C/A3C, Doppler continuo a través del TSVI: marca el pico de la envolvente (en la obstrucción dinámica la envolvente es en daga, de pico tardío).',
    truth: (t) => t.lvot.vmaxMps,
    tolerancePct: 10,
    referenceIds: ['ase-hcm-2022', 'ase-tte-2019'],
    group: 'lvot-av',
  },
  {
    id: 'mitral-e',
    label: 'Onda E mitral',
    shortLabel: 'E',
    kind: 'velocity',
    units: 'm/s',
    tool: 'velocity',
    // CW too: across a stenotic mitral valve PW read E 1.57-1.84 m/s against 2.01 (MS case, 3 beats), CW 2.03
    modalities: ['pw', 'cw'],
    views: ['a4c'],
    phase: 'early-diastole',
    placement: {
      structures: [Structure.LvCavity, Structure.MitralAnterior, Structure.MitralPosterior],
      label: 'las puntas de las valvas mitrales',
    },
    maxAngleDeg: 20,
    instruction:
      'A4C, Doppler pulsado con el volumen de muestra (1–3 mm) en las puntas de las valvas mitrales (continuo en estenosis mitral): marca el pico de la onda E en espiración.',
    // end-expiratory E (ASE): in free breathing the mean of all beats failed a correct expiratory E in tamponade (−18 %)
    truth: (t) => t.mitral.ePeakEndExpiratoryMps ?? t.mitral.ePeakMps,
    tolerancePct: 8,
    referenceIds: ['ase-diastolic-2025'],
    group: 'diastole',
  },
  {
    id: 'mitral-a',
    label: 'Onda A mitral',
    shortLabel: 'A',
    kind: 'velocity',
    units: 'm/s',
    tool: 'velocity',
    modalities: ['pw'],
    views: ['a4c'],
    phase: 'late-diastole',
    placement: {
      structures: [Structure.LvCavity, Structure.MitralAnterior, Structure.MitralPosterior],
      label: 'las puntas de las valvas mitrales',
    },
    maxAngleDeg: 20,
    instruction: 'Mismo registro que la onda E: marca el pico de la onda A (tras la P del ECG).',
    truth: (t) => t.mitral.aPeakMps,
    tolerancePct: 8,
    referenceIds: ['ase-diastolic-2025'],
    group: 'diastole',
  },
  {
    id: 'mitral-dt',
    label: 'Tiempo de desaceleración de la onda E',
    shortLabel: 'TD E',
    kind: 'time',
    units: 'ms',
    tool: 'slope',
    modalities: ['pw'],
    views: ['a4c'],
    phase: 'early-diastole',
    placement: {
      structures: [Structure.LvCavity, Structure.MitralAnterior, Structure.MitralPosterior],
      label: 'las puntas de las valvas mitrales',
    },
    instruction:
      'Sobre la onda E: primer clic en el pico, segundo clic sobre la pendiente de desaceleración; el tiempo se extrapola hasta la línea de base.',
    truth: (t) => t.mitral.decelerationTimeMs,
    tolerancePct: 15,
    referenceIds: ['ase-diastolic-2025'],
    group: 'diastole',
  },
  {
    id: 'ivrt',
    label: 'Tiempo de relajación isovolumétrica',
    shortLabel: 'TRIV',
    kind: 'time',
    units: 'ms',
    tool: 'time',
    modalities: ['pw', 'cw'],
    views: ['a5c'],
    phase: 'early-diastole',
    placement: {
      structures: [Structure.Lvot, Structure.LvCavity, Structure.MitralAnterior],
      label: 'la zona entre el tracto de salida y el flujo de entrada mitral',
    },
    instruction:
      'A5C, Doppler pulsado (o continuo) con el volumen de muestra entre el tracto de salida y el flujo de entrada mitral: mide el intervalo desde el clic de cierre aórtico, al final de la eyección, hasta el clic de apertura mitral, al comienzo de la onda E.',
    truth: (t) => t.mitral.ivrtMs,
    tolerancePct: 15,
    referenceIds: ['ase-diastolic-2025'],
    group: 'diastole',
  },
  {
    id: 'e-prime-septal',
    label: 'e′ septal (Doppler tisular)',
    shortLabel: 'e′ sept',
    kind: 'velocity',
    units: 'cm/s',
    tool: 'velocity',
    modalities: ['tdi'],
    views: ['a4c'],
    phase: 'early-diastole',
    placement: {
      structures: [Structure.LvWallSeptal, Structure.MitralAnnulus, Structure.InteratrialSeptum],
      label: 'el anillo mitral septal',
    },
    maxAngleDeg: 20,
    instruction:
      'A4C, Doppler tisular con el volumen de muestra en el anillo mitral septal, alineado con el movimiento longitudinal: marca el pico de e′.',
    truth: (t) => t.mitral.ePrimeSeptalCmps,
    tolerancePct: 12,
    referenceIds: ['ase-diastolic-2025'],
    group: 'diastole',
  },
  {
    id: 'e-prime-lateral',
    label: 'e′ lateral (Doppler tisular)',
    shortLabel: 'e′ lat',
    kind: 'velocity',
    units: 'cm/s',
    tool: 'velocity',
    modalities: ['tdi'],
    views: ['a4c'],
    phase: 'early-diastole',
    placement: {
      structures: [Structure.LvWallLateral, Structure.MitralAnnulus],
      label: 'el anillo mitral lateral',
    },
    maxAngleDeg: 20,
    instruction: 'A4C, Doppler tisular en el anillo mitral lateral: marca el pico de e′.',
    truth: (t) => t.mitral.ePrimeLateralCmps,
    tolerancePct: 12,
    referenceIds: ['ase-diastolic-2025'],
    group: 'diastole',
  },
  {
    id: 'cmm-vp',
    label: 'Velocidad de propagación (Vp)',
    shortLabel: 'Vp',
    kind: 'velocity',
    units: 'cm/s',
    // the two-click M-mode caliper of TAPSE, read as the slope of the aliasing front (depth over time), as PHT reuses
    // the slope tool (measurementTools.ts)
    tool: 'tapse',
    modalities: ['cmm'],
    views: ['a4c'],
    phase: 'early-diastole',
    placement: {
      structures: [Structure.LvCavity, Structure.MitralAnterior, Structure.MitralPosterior],
      label: 'el llenado mitral',
    },
    instruction:
      'Modo M color en A4C alineado con el llenado mitral, barrido 100 mm/s. Baja la escala hasta ver el borde de aliasing y marca su pendiente: clic en las puntas de los velos mitrales y clic unos 4 cm hacia el ápex.',
    truth: (t) => t.mitral.vpCmps,
    // the slope depends on the isovelocity the learner follows: on a beat with the M-mode line cache full, two clicks
    // from the mitral plane to 4 cm read about +10 % at half E (normal and HFrEF), the normal front -1 % at 0.6·E and
    // +32 % at 0.4·E
    tolerancePct: 25,
    referenceIds: ['ase-diastolic-2025'],
    group: 'diastole',
  },
  {
    id: 'tapse',
    label: 'TAPSE',
    shortLabel: 'TAPSE',
    kind: 'linear',
    units: 'cm',
    tool: 'tapse',
    modalities: ['m-mode', 'cmm'],
    views: ['a4c', 'rv-focused'],
    phase: 'any',
    placement: {
      structures: [
        Structure.TricuspidAnnulus,
        Structure.RvWall,
        Structure.TricuspidValve,
        Structure.RaWall,
      ],
      label: 'el anillo tricuspídeo lateral',
    },
    instruction:
      'A4C, cursor de modo M sobre el anillo tricuspídeo lateral, lo más paralelo posible al movimiento longitudinal: caliper vertical entre la posición telediastólica y la telesistólica del anillo.',
    truth: (t) => t.rightHeart.tapseCm,
    tolerancePct: 12,
    referenceIds: ['ase-right-heart-2025'],
    group: 'right',
  },
  {
    // LV longitudinal function, as TAPSE is the RV's: the excursion of the lateral mitral annulus on an A4C M-mode, by
    // hand only (the TAPSE edge detector aimed at the mitral annulus read +50 to +240 %). The structure map steps the
    // rendered excursion by about 0.1 cm (HFrEF 0.5 for 0.6), hence 20 %. No case requires it
    id: 'mapse',
    label: 'MAPSE (lateral)',
    shortLabel: 'MAPSE',
    kind: 'linear',
    units: 'cm',
    tool: 'tapse',
    modalities: ['m-mode', 'cmm'],
    views: ['a4c'],
    phase: 'any',
    placement: {
      structures: [Structure.MitralAnnulus, Structure.LvWallLateral],
      label: 'el anillo mitral lateral',
    },
    instruction:
      'A4C, cursor de modo M sobre el anillo mitral lateral: caliper vertical entre su posición telediastólica y telesistólica.',
    truth: (t) => t.lv.mapseCm,
    tolerancePct: 20,
    referenceIds: ['ase-eacvi-chamber-2015'],
    group: 'lv',
  },
  {
    // decision 175
    id: 'rv-basal',
    label: 'Diámetro basal del VD',
    shortLabel: 'VD basal',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d'],
    views: ['rv-focused', 'a4c'],
    phase: 'ed',
    placement: {
      structures: [Structure.RvCavity],
      segment: 'cavity',
      label: 'tercio basal del VD, de la pared libre al septo',
    },
    instruction:
      'Apical enfocada en el VD, telediástole: caliper en el tercio basal, de la pared libre al septo, paralelo al anillo tricuspídeo.',
    truth: (t) => t.rv.basalDiameterCm,
    tolerancePct: 10,
    referenceIds: ['ase-eacvi-chamber-2015', 'ase-right-heart-2025'],
    group: 'right',
  },
  {
    // The LV side of the RV/LV basal ratio (> 1.0 is a pulmonary hypertension sign, ESC/ERS 2022, ASE 2025), A4C only:
    // the RV-focused view cuts the LV short (PH 3.42, MS 3.72 cm there). No model value and no score: the model's LV
    // diameter is the PLAX DTDVI, and the rendered A4C basal width at ED is the slice's own (PH 4.00, MS 4.35, normal
    // 4.82 cm; 4.40 for PH in the model's geometry). The tolerance is never applied.
    id: 'lv-basal-a4c',
    label: 'Diámetro basal del VI (A4C)',
    shortLabel: 'VI basal',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d'],
    views: ['a4c'],
    phase: 'ed',
    placement: {
      structures: LV_CAVITY,
      segment: 'cavity',
      label: 'tercio basal del VI, del septo a la pared lateral',
    },
    instruction:
      'A4C en telediástole, en el mismo cuadro que el VD basal: caliper en el tercio basal del VI, del septo a la pared lateral, paralelo al anillo mitral.',
    truth: () => null,
    tolerancePct: 10,
    referenceIds: ['ase-right-heart-2025'],
    group: 'right',
  },
  {
    // decision 175
    id: 'ivc-diameter',
    label: 'Diámetro de la vena cava inferior',
    shortLabel: 'VCI',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d', 'm-mode'],
    views: ['subcostal-ivc'],
    phase: 'any',
    placement: {
      structures: [Structure.Ivc],
      segment: 'cavity',
      label: 'VCI 1–2 cm antes de su unión con la AD, perpendicular a su eje',
    },
    instruction:
      'Subcostal, VCI en su eje largo: caliper de borde interno a borde interno, 1–2 cm antes de la desembocadura de las venas hepáticas, en espiración.',
    truth: (t) => t.rightHeart.ivcCm,
    tolerancePct: 12,
    referenceIds: ['ase-right-heart-2025'],
    group: 'right',
  },
  {
    // decision 233: with the expiratory diameter it gives the collapse the right atrial pressure is estimated from
    id: 'ivc-diameter-inspiration',
    label: 'Diámetro de la vena cava inferior en inspiración',
    shortLabel: 'VCI insp',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d', 'm-mode'],
    views: ['subcostal-ivc'],
    phase: 'any',
    placement: {
      structures: [Structure.Ivc],
      segment: 'cavity',
      label: 'VCI en el mismo sitio que en espiración, con el paciente en inspiración',
    },
    instruction:
      'Subcostal, VCI en su eje largo, con la respiración en «Insp» (inspiración brusca, olfateo): caliper de borde interno a borde interno en el mismo sitio que el diámetro en espiración.',
    truth: (t) => t.rightHeart.ivcCm * (1 - t.rightHeart.ivcCollapsePct / 100),
    tolerancePct: 15,
    referenceIds: ['ase-right-heart-2025'],
    group: 'right',
  },
  {
    id: 'rv-s-prime',
    label: 'S′ tricuspídea (Doppler tisular)',
    shortLabel: 'S′ VD',
    kind: 'velocity',
    units: 'cm/s',
    tool: 'velocity',
    modalities: ['tdi'],
    views: ['a4c', 'rv-focused'],
    phase: 'systole',
    placement: {
      structures: [Structure.RvWall, Structure.TricuspidAnnulus],
      label: 'el anillo tricuspídeo lateral (pared libre del VD)',
    },
    maxAngleDeg: 20,
    instruction:
      'A4C centrado en el VD, Doppler tisular con el volumen de muestra en el anillo tricuspídeo lateral, alineado con el movimiento longitudinal: marca el pico sistólico de S′.',
    truth: (t) => t.rightHeart.sPrimeCmps,
    tolerancePct: 12,
    referenceIds: ['ase-right-heart-2025'],
    group: 'right',
  },
  {
    id: 'rvot-acceleration-time',
    label: 'Tiempo de aceleración pulmonar',
    shortLabel: 'TAc pulm',
    kind: 'time',
    units: 'ms',
    tool: 'time',
    modalities: ['pw'],
    views: ['psax-av'],
    phase: 'systole',
    placement: {
      structures: [Structure.Rvot, Structure.PulmonaryArtery, Structure.PulmonaryValve],
      label: 'el tracto de salida del VD, proximal a la válvula pulmonar',
    },
    instruction:
      'Eje corto a nivel de la válvula aórtica, Doppler pulsado en el tracto de salida del VD justo proximal a la válvula pulmonar: mide desde el comienzo del flujo sistólico hasta su pico de velocidad. Por debajo de 105 ms apoya hipertensión pulmonar.',
    truth: (t) => t.rightHeart.rvotAccelerationTimeMs,
    tolerancePct: 15,
    referenceIds: ['ase-right-heart-2025'],
    group: 'right',
  },
  {
    id: 'tr-vmax',
    label: 'Velocidad máxima de la insuficiencia tricuspídea',
    shortLabel: 'Vmax IT',
    kind: 'velocity',
    units: 'm/s',
    tool: 'velocity',
    modalities: ['cw'],
    views: ['a4c', 'rv-focused', 'psax-av', 'subcostal-4c'],
    phase: 'systole',
    placement: {
      structures: [
        Structure.TricuspidValve,
        Structure.RaCavity,
        Structure.RvCavity,
        Structure.TricuspidAnnulus,
      ],
      label: 'la válvula tricúspide',
    },
    maxAngleDeg: 20,
    instruction:
      'Alinea el CW con el chorro de IT identificado en color. Compara la ventana apical con la paraesternal baja de entrada al VD y mide la cresta densa de una envolvente sistólica completa.',
    truth: (t) => t.rightHeart.trVmaxMps,
    tolerancePct: 8,
    referenceIds: ['ase-right-heart-2025'],
    group: 'right',
  },
  {
    id: 'tricuspid-e',
    label: 'Onda E tricuspídea',
    shortLabel: 'E tric',
    kind: 'velocity',
    units: 'm/s',
    tool: 'velocity',
    modalities: ['pw'],
    views: ['a4c', 'rv-focused'],
    phase: 'early-diastole',
    placement: {
      structures: [Structure.RvCavity, Structure.TricuspidValve],
      label: 'las puntas tricuspídeas en A4C o vista enfocada en VD',
    },
    maxAngleDeg: 25,
    instruction:
      'A4C o vista enfocada en VD, Doppler pulsado con el volumen de muestra en las puntas de las valvas tricuspídeas: marca el pico de la onda E en espiración y en inspiración en respiración libre (> 60 % de aumento inspiratorio apoya taponamiento).',
    truth: (t) => t.rightHeart.tricuspidEPeakEndExpiratoryMps ?? null,
    tolerancePct: 15,
    referenceIds: ['ase-tte-2019', 'ase-right-heart-2025'],
    group: 'right',
  },
  {
    id: 'rv-edv',
    label: 'Volumen telediastólico del VD (2D)',
    shortLabel: 'VTD VD',
    kind: 'volume',
    units: 'mL',
    tool: 'simpson',
    modalities: ['2d'],
    views: ['rv-focused', 'a4c'],
    phase: 'ed',
    placement: {
      structures: [Structure.RvCavity, Structure.RvPapillary, Structure.ModeratorBand],
      label: 'trazado del endocardio del VD desde el anillo tricuspídeo pasando por el ápex',
    },
    instruction:
      'Vista apical enfocada en VD (o A4C) en telediástole: traza el borde endocárdico del VD incluyendo trabéculas y banda moderadora (o usa Auto-FE VD). Con VTS VD el informe calcula FEVD estimada y CAF.',
    truth: () => null,
    tolerancePct: 20,
    referenceIds: ['ase-right-heart-2025'],
    group: 'right',
  },
  {
    id: 'rv-esv',
    label: 'Volumen telesistólico del VD (2D)',
    shortLabel: 'VTS VD',
    kind: 'volume',
    units: 'mL',
    tool: 'simpson',
    modalities: ['2d'],
    views: ['rv-focused', 'a4c'],
    phase: 'es',
    placement: {
      structures: [Structure.RvCavity, Structure.RvPapillary, Structure.ModeratorBand],
      label: 'trazado del endocardio del VD en telesístole',
    },
    instruction:
      'Vista apical enfocada en VD (o A4C) en telesístole (cavidad mínima): traza el borde endocárdico del VD como en telediástole (o usa Auto-FE VD).',
    truth: () => null,
    tolerancePct: 20,
    referenceIds: ['ase-right-heart-2025'],
    group: 'right',
  },
  {
    id: 'mr-vena-contracta',
    label: 'Vena contracta de la insuficiencia mitral',
    shortLabel: 'VC IM',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['color'],
    views: ['plax', 'a4c', 'a3c'],
    phase: 'systole',
    placement: {
      structures: [
        Structure.LaCavity,
        Structure.LvCavity,
        Structure.MitralAnterior,
        Structure.MitralPosterior,
        Structure.MitralAnnulus,
      ],
      segment: 'jet',
      label: 'cuello del chorro de IM en la zona de coaptación mitral',
    },
    instruction:
      'PLAX (o A4C/A3C) con Doppler color y zoom sobre la válvula mitral, cuadro sistólico: mide con el caliper el ancho más estrecho del cuello del chorro justo distal al orificio regurgitante.',
    truth: (t) => t.regurgitation.mr?.expectedVenaContractaCm ?? null,
    tolerancePct: 20,
    referenceIds: ['ase-scmr-regurgitation-2017'],
    group: 'valves',
  },
  {
    id: 'mr-vmax',
    label: 'Velocidad máxima de la insuficiencia mitral',
    shortLabel: 'Vmax IM',
    kind: 'velocity',
    units: 'm/s',
    tool: 'velocity',
    modalities: ['cw'],
    views: ['a4c', 'a3c', 'a2c'],
    phase: 'systole',
    placement: {
      structures: [
        Structure.LaCavity,
        Structure.LvCavity,
        Structure.MitralAnterior,
        Structure.MitralPosterior,
        Structure.MitralAnnulus,
      ],
      label: 'el orificio mitral',
    },
    maxAngleDeg: 20,
    instruction:
      'A4C/A3C/A2C, Doppler continuo alineado con el chorro regurgitante mitral (guiado por color): marca el pico de la envolvente regurgitante sistólica.',
    truth: (t) => t.regurgitation.mr?.vmaxMps ?? null,
    tolerancePct: 8,
    referenceIds: ['ase-scmr-regurgitation-2017'],
    group: 'valves',
  },
  {
    id: 'mr-vti',
    label: 'VTI de la insuficiencia mitral',
    shortLabel: 'VTI IM',
    kind: 'vti',
    units: 'cm',
    tool: 'auto-vti',
    modalities: ['cw'],
    views: ['a4c', 'a3c', 'a2c'],
    phase: 'systole',
    placement: {
      structures: [
        Structure.LaCavity,
        Structure.LvCavity,
        Structure.MitralAnterior,
        Structure.MitralPosterior,
        Structure.MitralAnnulus,
      ],
      label: 'el orificio mitral',
    },
    maxAngleDeg: 20,
    instruction:
      'A4C/A3C/A2C, Doppler continuo alineado con el chorro de IM: traza la envolvente sistólica completa para cuantificar el volumen regurgitante (PISA × VTI).',
    truth: (t) => t.regurgitation.mr?.vtiCm ?? null,
    tolerancePct: 12,
    referenceIds: ['ase-scmr-regurgitation-2017'],
    group: 'valves',
  },
  {
    id: 'ar-vmax',
    label: 'Velocidad máxima de la insuficiencia aórtica',
    shortLabel: 'Vmax IAo',
    kind: 'velocity',
    units: 'm/s',
    tool: 'velocity',
    modalities: ['cw'],
    views: ['a5c', 'a3c'],
    phase: 'early-diastole',
    placement: {
      structures: [
        Structure.AorticValve,
        Structure.AorticRoot,
        Structure.Lvot,
        Structure.LvCavity,
      ],
      label: 'la válvula aórtica y el TSVI',
    },
    maxAngleDeg: 20,
    instruction:
      'A5C o A3C, Doppler continuo alineado con el chorro diastólico de IAo: marca el pico protodiastólico de la envolvente.',
    truth: (t) => t.regurgitation.ar?.vmaxMps ?? null,
    tolerancePct: 10,
    referenceIds: ['ase-scmr-regurgitation-2017'],
    group: 'valves',
  },
  {
    id: 'ar-pht',
    label: 'Tiempo de hemipresión de la insuficiencia aórtica (PHT)',
    shortLabel: 'PHT IAo',
    kind: 'time',
    units: 'ms',
    tool: 'slope',
    modalities: ['cw'],
    views: ['a5c', 'a3c'],
    phase: 'early-diastole',
    placement: {
      structures: [
        Structure.AorticValve,
        Structure.AorticRoot,
        Structure.Lvot,
        Structure.LvCavity,
      ],
      label: 'la válvula aórtica y el TSVI',
    },
    maxAngleDeg: 20,
    instruction:
      'A5C o A3C, Doppler continuo sobre el chorro diastólico de IAo: primer clic en el pico inicial y segundo clic sobre la pendiente de caída (< 200 ms orienta a IAo severa).',
    truth: (t) => t.regurgitation.ar?.phtMs ?? null,
    tolerancePct: 18,
    referenceIds: ['ase-scmr-regurgitation-2017'],
    group: 'valves',
  },
  {
    // the neck the colour field builds, 2·√(EROA/π), 0.77 cm on the severe AR case: PLAX at 0 dB reads 0.70–0.76 cm
    // over the quality tiers (0.68–0.83 zoomed), within 20 % as the MR neck is, and overgain widens it as on a scanner
    // (+6 dB: 0.73–1.06). PLAX only, as ASE 2017 measures it: the A5C and A3C planes pass 0.52 and 0.34 cm beside the
    // orifice centre (PLAX 0.08) and read 0.74–1.14 and 0.89–0.91 cm at 0 dB depending on the tier
    id: 'ar-vena-contracta',
    label: 'Vena contracta de la insuficiencia aórtica',
    shortLabel: 'VC IAo',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['color'],
    views: ['plax'],
    phase: 'diastole',
    placement: {
      structures: [Structure.Lvot, Structure.AorticValve, Structure.AorticRoot, Structure.LvCavity],
      segment: 'jet',
      label: 'cuello del chorro de IAo justo bajo la válvula aórtica',
    },
    instruction:
      'PLAX con Doppler color y zoom sobre la válvula aórtica, cuadro diastólico: mide con el caliper el ancho más estrecho del cuello del chorro justo bajo la válvula.',
    truth: (t) => t.regurgitation.ar?.expectedVenaContractaCm ?? null,
    tolerancePct: 20,
    referenceIds: ['ase-scmr-regurgitation-2017'],
    group: 'valves',
  },
  {
    id: 'mr-pisa-radius',
    label: 'Radio PISA de la insuficiencia mitral',
    shortLabel: 'PISA IM',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['color'],
    views: ['a4c', 'a3c', 'a2c', 'plax'],
    phase: 'systole',
    placement: {
      structures: [
        Structure.LvCavity,
        Structure.LaCavity,
        Structure.MitralAnterior,
        Structure.MitralPosterior,
        Structure.MitralAnnulus,
      ],
      segment: 'jet',
      label: 'hemisferio de convergencia proximal (PISA) en el lado ventricular del orificio mitral',
    },
    instruction:
      'A4C (o A3C/PLAX) con Doppler color, desplaza la línea base en dirección del chorro hasta v_a ≈ 0,40 m/s y mide con el caliper el radio del hemisferio de aliasing en mesosístole. Con Vmax IM y VTI IM el informe calcula el ORE y el volumen regurgitante.',
    truth: (t) => t.regurgitation.mr?.pisaRadius40Cm ?? null,
    tolerancePct: 20,
    referenceIds: ['ase-scmr-regurgitation-2017'],
    group: 'valves',
  },
  {
    id: 'mitral-vti',
    label: 'Integral del llenado transmitral (CW)',
    shortLabel: 'VTI mitral',
    kind: 'vti', units: 'cm', tool: 'vti',
    modalities: ['cw'], views: ['a4c', 'a3c'], phase: 'any',
    placement: {structures: [Structure.MitralAnterior, Structure.MitralPosterior, Structure.MitralAnnulus],
      label: 'las puntas abiertas de la mitral'},
    maxAngleDeg: 20,
    instruction: 'En A4C o A3C, identifica en color el llenado mitral y traza en CW su borde denso durante toda la diástole.',
    truth: () => null, tolerancePct: 10, referenceIds: ['ase-rheumatic-2023'], group: 'diastole',
  },
  {
    id: 'mitral-pht',
    label: 'Tiempo de hemipresión mitral (PHT)',
    shortLabel: 'PHT mitral',
    kind: 'time',
    units: 'ms',
    tool: 'slope',
    modalities: ['cw', 'pw'],
    // the CW mitral gradient is traced in A4C or A3C, and its PHT comes from the same diastole
    views: ['a4c', 'a3c'],
    phase: 'early-diastole',
    placement: {
      structures: [Structure.LvCavity, Structure.MitralAnterior, Structure.MitralPosterior],
      label: 'el flujo transmitral',
    },
    maxAngleDeg: 20,
    instruction:
      'A4C o A3C, Doppler continuo (o pulsado) alineado con el llenado transmitral: primer clic en el pico E y segundo sobre la pendiente de desaceleración; el informe deriva el área valvular mitral (220 / PHT).',
    truth: (t) => (t.mitral.decelerationTimeMs > 0 ? t.mitral.decelerationTimeMs * 0.29 : null),
    tolerancePct: 15,
    referenceIds: ['ase-tte-2019'],
    group: 'valves',
  },
  {
    id: 'pv-s',
    label: 'Onda S venosa pulmonar',
    shortLabel: 'VP S',
    kind: 'velocity',
    units: 'm/s',
    tool: 'velocity',
    modalities: ['pw'],
    views: ['a4c'],
    phase: 'systole',
    placement: {
      structures: [Structure.PulmonaryVein, Structure.LaCavity],
      label: 'la vena pulmonar superior derecha (1 cm en la desembocadura)',
    },
    maxAngleDeg: 25,
    instruction:
      'A4C, Doppler pulsado con el volumen de muestra en la vena pulmonar superior derecha: marca el pico de la onda sistólica S.',
    truth: (t) => (t.pulmonaryVein.sMps > 0 ? t.pulmonaryVein.sMps : null),
    tolerancePct: 15,
    referenceIds: ['ase-diastolic-2025'],
    group: 'diastole',
  },
  {
    id: 'pv-d',
    label: 'Onda D venosa pulmonar',
    shortLabel: 'VP D',
    kind: 'velocity',
    units: 'm/s',
    tool: 'velocity',
    modalities: ['pw'],
    views: ['a4c'],
    phase: 'early-diastole',
    placement: {
      structures: [Structure.PulmonaryVein, Structure.LaCavity],
      label: 'la vena pulmonar superior derecha (1 cm en la desembocadura)',
    },
    maxAngleDeg: 25,
    instruction:
      'Mismo registro venoso pulmonar: marca el pico de la onda diastólica D en espiración (con S el informe calcula la relación S/D).',
    truth: (t) => (t.pulmonaryVein.dMps > 0 ? t.pulmonaryVein.dMps : null),
    tolerancePct: 15,
    referenceIds: ['ase-diastolic-2025'],
    group: 'diastole',
  },
  {
    // ASE 2019 / ASE-EACVI 2013: the largest echo-free space at end-diastole; < 1 small, 1-2 moderate, > 2 cm large.
    // No subcostal view and no colour: either would make it the only chip on a frozen subcostal 4C or colour PSAX in
    // every case.
    id: 'pericardial-effusion',
    label: 'Derrame pericárdico (telediástole)',
    shortLabel: 'Derrame',
    kind: 'linear',
    units: 'cm',
    tool: 'caliper',
    modalities: ['2d'],
    views: ['plax', 'psax-pm'],
    phase: 'ed',
    placement: {
      structures: [Structure.PericardialEffusion],
      segment: 'space',
      label: 'el espacio pericárdico libre de ecos',
    },
    instruction:
      'En telediástole, mide el mayor espacio libre de ecos, perpendicular al epicardio, de la hoja visceral a la parietal.',
    truth: (t) => (t.pericardium.effusionCm > 0 ? t.pericardium.effusionCm : null),
    tolerancePct: 20,
    referenceIds: ['ase-tte-2019'],
    group: 'pericardium',
  },
];

export function getMeasurementSpec(id: string): MeasurementSpec | undefined {
  return MEASUREMENT_SPECS.find((s) => s.id === id);
}
