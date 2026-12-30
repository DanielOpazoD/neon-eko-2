import { useSyncExternalStore } from 'react';
import { PLAX_DIMENSION_IDS } from '@/simulator/measurements/protocol';
import type { AutoPlaxSuccess } from '@/simulator/measurements/autoPlax';
import { specFor } from '@/simulator/measurements/contourMath';
import type { ProbeControl } from '@/simulator/probe/pose';
import type { AutoLvotGateSuccess } from '@/simulator/measurements/autoLvotGate';
import { LVOT_PW_LABELS, lvotSurveySequence, pwShowsSubvalvularRise, type LvotView, type LvotSurvey, type LvotPwSample } from '@/simulator/measurements/lvotSurveyFormat';
import { type FrameAcquisition, type PhaseMarks, type SimOutput } from '@/simulator/core/protocol';
import { Structure } from '@/simulator/anatomy/tissue';
import { loadCaseById } from '@/cases';
import { rvspFromTr } from '@/clinical/formulas';
import { measuredRightAtrialPressure } from '@/education/report';
import { gateOnTarget } from '@/education/technique';
import type { TrWindow, TrWindowSeries } from '@/simulator/measurements/types';
import { frameBus } from '@/app/frameBus';
import { formatAtrialSize } from '../format';
import { cwPhaseSignalCompatible, cwRayCompatible } from '../console/measureContext';
import { acquireGuidedPlaxSweep, recoverGuidedPlaxRoot } from './guidedPlaxSweep';
import { placeAppProbe } from './appProbe';
import { examClosed, modePolicy, showsExamNotice } from '@/app/modePolicy';
import { A5C_2D_FRAMING_TILT_DEG, a4cCwValveCursor } from '@/app/store/acquisitionSlice';
import { useHudStore, useSimStore, type SimStore } from '@/app/store';
import type { GuidedPlacement } from '@/app/store/types';
import { cancelPendingPresets, clampProbe, clampSettings, currentPresetToken, frameOfSession } from '@/app/store/helpers';
import { sameAcquisitionPose, sameAcquisitionStudy, sameCineProbePosition } from '@/simulator/measurements/acquisitionPose';
import { patientModelKey, probeKey, stripAcquisitionKey } from '@/simulator/core/acquisitionKeys';
import type { AutoChamberFailureReason, AutoChamberVolumeSuccess } from '@/simulator/measurements/autoVolume';
import type { AutoStripMeasureTarget } from '@/simulator/core/strip/autoMeasureStrip';
import type { DopplerTargetId } from '@/simulator/measurements/autoDopplerTarget';
import {
  adaptSpectralWallFilterMps,
  type SpectralModality,
} from '@/simulator/doppler/spectral/spectralSettings';
import type { ImagingModality } from '@/simulator/renderer/types';
import { viewLabel } from '@/simulator/windows/viewLabels';
import {
  OBLIQUE_BLIND_MESSAGE,
  runAutoChamberVolume,
  runAutoDopplerTarget,
  runAutoIvc,
  runAutoLaVolume,
  runAutoRaArea,
  runAutoLvotGate,
  runAutoPlax,
  runAutoSpectralVti,
  runAutoStripMeasure,
} from './measurementTools';

const LVOT_HINT: Record<NonNullable<AutoPlaxSuccess['lvotLimit']>, string> = {
  tract: 'El cine no delimita el TSVI. Si ves ambos bordes bajo la válvula abierta, puedes usar el calibre manual.',
  annulus: 'Reencuadra en PLAX hasta distinguir el plano de inserción de las valvas aórticas abiertas.',
  walls: 'Busca en mesosístole la cara interna del septo y la continuidad mitroaórtica bajo el anillo.',
  signal: 'Ajusta la ganancia hasta distinguir la sangre de las paredes del TSVI en mesosístole.',
  eccentric: 'El barrido muestra un TSVI más amplio en un plano vecino. Vuelve a ese plano, mantén la sonda estable dos latidos y repite.',
  moving: 'La sonda se movió desde la mesosístole. Mantenla estable en el plano elegido y adquiere otro latido.',
};

function pendingPlaxDimensions({ calipers, aorticRootClipped, lvotLimit, lvotSweep }: AutoPlaxSuccess): string {
  const present = new Set(calipers.map(c => c.measurementId));
  const missing = PLAX_DIMENSION_IDS.filter(id => !present.has(id)).map(id => specFor(id)!.shortLabel);
  const note = missing.length ? ' Pendiente de otra adquisición: ' + missing.join(', ') + '.' : '';
  const rootHint = aorticRootClipped ? ' Centra la raíz aórtica o amplía el sector hasta ver sus dos paredes.' : '';
  const measured = present.has('lvot-diameter');
  const comparison = measured && lvotSweep?.status === 'single'
    ? ' TSVI medido en un solo plano. Haz un barrido corto y mantén dos latidos en cada posición para comparar.'
    : measured && lvotSweep?.status === 'partial' ? ' Barrido del TSVI por un solo lado. Compara también hacia el lado opuesto.'
    : measured && lvotSweep?.status === 'compared' ? ' TSVI comparado a ambos lados del plano medido.' : '';
  return note + rootHint + (lvotLimit ? ' ' + LVOT_HINT[lvotLimit] : comparison);
}

function rvAreaSummary(res: AutoChamberVolumeSuccess): string {
  const basal = res.rvBasal ? `, basal ${res.rvBasal.valueCm.toFixed(1)} cm` : '';
  return `VD trazado (EDA ${res.edAreaCm2.toFixed(1)} cm², ESA ${res.esAreaCm2.toFixed(1)} cm², FAC ${res.facPct.toFixed(0)} %${basal}).`;
}

export function examChamberWarning(reason: AutoChamberFailureReason, message: string): string {
  const state = useSimStore.getState();
  if (reason === 'oblique-a2c' && !modePolicy(state.mode).showViewFeedback) {
    return OBLIQUE_BLIND_MESSAGE;
  }
  const acquired = useHudStore.getState().hud?.acquisition?.settings;
  const depth = acquired?.depthCm;
  if (reason === 'insufficient-depth' && state.frozen && depth !== undefined && state.settings.depthCm > depth) {
    return `El cine congelado se adquirió a ${depth} cm. Reanuda la imagen para adquirir un latido a ${state.settings.depthCm} cm y repite la medición.`;
  }
  const acquiredSector = acquired?.sectorDeg;
  if (reason === 'sector-clipped' && state.frozen && acquiredSector !== undefined && state.settings.sectorDeg > acquiredSector) {
    return `El cine congelado se adquirió con un sector de ${acquiredSector}°. Reanuda la imagen para adquirir un latido a ${state.settings.sectorDeg}° y repite la medición.`;
  }
  return message;
}

/** Every clinical 1-click automatic measurement supported by the guided orchestrator. */
export type AutoMeasureActionId =
  | 'plax-all'
  | 'lv-a4c'
  | 'lv-a2c'
  | 'la-a4c'
  | 'la-a2c'
  | 'lvot-peak-velocity'
  | 'lvot-vti'
  | 'av-vti'
  | 'ar-pht'
  | 'mitral-ea'
  | 'mitral-mean-gradient'
  | 'mr-cw'
  | 'tdi-septal'
  | 'tdi-lateral'
  | 'ra-area'
  | 'rv-2d'
  | 'tapse'
  | 'rv-s-prime'
  | 'tr-vmax'
  | 'rvot-at'
  | 'ivc-full';

export interface AutoMeasureSpec {
  id: AutoMeasureActionId;
  label: string;
  shortLabel: string;
  modalityBadge: '2D' | 'PW' | 'CW' | 'TDI' | 'M';
  targetViewId: string;
  /** All canonical views accepted when measuring a learner's frozen acquisition in place (defaults to `[targetViewId]`). */
  acceptedViews?: readonly string[];
  targetModality: ImagingModality;
  /** All modalities accepted when measuring a learner's frozen acquisition in place (defaults to `[targetModality]`). */
  acceptedModalities?: readonly ImagingModality[];
  posture: 'left-lateral' | 'subcostal-supine';
  tip: string;
}

export const AUTO_MEASURE_SPECS: Record<AutoMeasureActionId, AutoMeasureSpec> = {
  'plax-all': {
    id: 'plax-all',
    label: 'Dimensiones PLAX',
    shortLabel: 'PLAX completo',
    modalityBadge: '2D',
    targetViewId: 'plax',
    targetModality: '2d',
    posture: 'left-lateral',
    tip: 'Cambia a PLAX 2D y mide SIVd, DTDVI, PPd, raíz Ao (TD), TSVI ⌀ (mesosístole) y DTSVI + AI (TS) en la misma línea perpendicular.',
  },
  'lv-a4c': {
    id: 'lv-a4c',
    label: 'Simpson · A4C',
    shortLabel: 'FEVI A4C',
    modalityBadge: '2D',
    targetViewId: 'a4c',
    targetModality: '2d',
    posture: 'left-lateral',
    tip: 'Cambia a A4C 2D y traza el endocardio del VI en TD y TS (Simpson).',
  },
  'lv-a2c': {
    id: 'lv-a2c',
    label: 'Simpson · A2C',
    shortLabel: 'FEVI A2C',
    modalityBadge: '2D',
    targetViewId: 'a2c',
    targetModality: '2d',
    posture: 'left-lateral',
    tip: 'Cambia a A2C 2D y traza el endocardio del VI en TD y TS para completar Simpson biplano.',
  },
  'la-a4c': {
    id: 'la-a4c',
    label: 'Área y volumen AI · A4C',
    shortLabel: 'AI A4C',
    modalityBadge: '2D',
    targetViewId: 'a4c',
    targetModality: '2d',
    posture: 'left-lateral',
    tip: 'Mide el área y el volumen de la aurícula izquierda completa en telesístole.',
  },
  'la-a2c': {
    id: 'la-a2c',
    label: 'Área y volumen AI · A2C',
    shortLabel: 'AI A2C',
    modalityBadge: '2D',
    targetViewId: 'a2c',
    targetModality: '2d',
    posture: 'left-lateral',
    tip: 'Traza la aurícula completa en A2C para medir su área y completar el volumen biplano.',
  },
  'lvot-vti': {
    id: 'lvot-vti',
    label: 'VTI TSVI',
    shortLabel: 'VTI TSVI',
    modalityBadge: 'PW',
    targetViewId: 'a5c',
    acceptedViews: ['a5c', 'a3c'],
    targetModality: 'pw',
    posture: 'left-lateral',
    tip: 'Busca flujo sistólico laminar en A5C o A3C, coloca la muestra PW de 3 mm bajo la válvula aórtica y traza un latido.',
  },
  'av-vti': {
    id: 'av-vti',
    label: 'VTI / Vmáx VAo',
    shortLabel: 'VTI VAo',
    modalityBadge: 'CW',
    targetViewId: 'a5c',
    acceptedViews: ['a5c', 'a3c'],
    targetModality: 'cw',
    posture: 'left-lateral',
    tip: 'Cambia a A5C, alinea Doppler continuo (CW) sobre la válvula aórtica, adquiere 1 latido y mide VTI, Vmáx y ΔPm.',
  },
  'ar-pht': {
    id: 'ar-pht',
    label: 'PHT / Vmáx IAo',
    shortLabel: 'PHT IAo',
    modalityBadge: 'CW',
    targetViewId: 'a5c',
    acceptedViews: ['a5c', 'a3c'],
    targetModality: 'cw',
    posture: 'left-lateral',
    tip: 'Alinea Doppler continuo (CW) sobre el chorro diastólico de IAo en A5C o A3C y mide Vmáx y tiempo de hemipresión (PHT).',
  },
  'mitral-mean-gradient': {
    id: 'mitral-mean-gradient', label: 'Gradiente medio / PHT mitral', shortLabel: 'Gradiente / PHT mitral',
    modalityBadge: 'CW', targetViewId: 'a4c', acceptedViews: ['a4c', 'a3c'], targetModality: 'cw', posture: 'left-lateral',
    tip: 'Localiza en color el llenado mitral en A4C o A3C y traza en CW la diástole completa. En estenosis añade E y PHT.',
  },
  'mr-cw': {
    id: 'mr-cw', label: 'VTI / Vmáx IM', shortLabel: 'VTI IM',
    modalityBadge: 'CW', targetViewId: 'a4c', acceptedViews: ['a4c', 'a3c', 'a2c'], targetModality: 'cw', posture: 'left-lateral',
    tip: 'Traza la envolvente sistólica de la insuficiencia mitral en CW y marca su velocidad máxima.',
  },
  'mitral-ea': {
    id: 'mitral-ea',
    label: 'Mitral E / A / TD',
    shortLabel: 'E / A / TD',
    modalityBadge: 'PW',
    targetViewId: 'a4c',
    targetModality: 'pw',
    posture: 'left-lateral',
    tip: 'Cambia a A4C, coloca el gate PW en las puntas mitrales, adquiere 1 latido y mide onda E, onda A y tiempo de desaceleración.',
  },
  'tdi-septal': {
    id: 'tdi-septal',
    label: 'e′ Septal',
    shortLabel: 'e′ septal',
    modalityBadge: 'TDI',
    targetViewId: 'a4c',
    targetModality: 'tdi',
    posture: 'left-lateral',
    tip: 'Cambia a A4C, coloca el gate TDI en el anillo mitral septal, adquiere 1 latido y mide e′ septal.',
  },
  'tdi-lateral': {
    id: 'tdi-lateral',
    label: 'e′ Lateral',
    shortLabel: 'e′ lateral',
    modalityBadge: 'TDI',
    targetViewId: 'a4c',
    targetModality: 'tdi',
    posture: 'left-lateral',
    tip: 'Cambia a A4C, coloca el gate TDI en el anillo mitral lateral, adquiere 1 latido y mide e′ lateral.',
  },
  'ra-area': {
    id: 'ra-area', label: 'Área AD', shortLabel: 'Área AD',
    modalityBadge: '2D', targetViewId: 'rv-focused', acceptedViews: ['rv-focused', 'a4c'], targetModality: '2d', posture: 'left-lateral',
    tip: 'Enfoca la aurícula derecha y mide su área justo antes de la apertura tricuspídea.',
  },
  'rv-2d': {
    id: 'rv-2d',
    label: 'FAC del VD',
    shortLabel: 'VD 2D + basal',
    modalityBadge: '2D',
    targetViewId: 'rv-focused',
    acceptedViews: ['rv-focused', 'a4c'],
    targetModality: '2d',
    posture: 'left-lateral',
    tip: 'Mide las áreas del VD en telediástole y telesístole, el cambio de área fraccional (FAC) y el diámetro basal en la apical enfocada en VD.',
  },
  tapse: {
    id: 'tapse',
    label: 'TAPSE',
    shortLabel: 'TAPSE',
    modalityBadge: 'M',
    targetViewId: 'rv-focused',
    acceptedViews: ['rv-focused', 'a4c'],
    targetModality: 'm-mode',
    acceptedModalities: ['m-mode', 'cmm'],
    posture: 'left-lateral',
    tip: 'Cambia a apical enfocada en VD, alinea Modo M en el anillo tricuspídeo lateral, adquiere 1 latido y mide TAPSE.',
  },
  'rv-s-prime': {
    id: 'rv-s-prime',
    label: 'S′ VD',
    shortLabel: 'S′ VD',
    modalityBadge: 'TDI',
    targetViewId: 'rv-focused',
    acceptedViews: ['rv-focused', 'a4c'],
    targetModality: 'tdi',
    posture: 'left-lateral',
    tip: 'Cambia a apical enfocada en VD, coloca el gate TDI en el anillo tricuspídeo lateral, adquiere 1 latido y mide S′ VD.',
  },
  'lvot-peak-velocity': {
    id: 'lvot-peak-velocity', label: 'Gradiente dinámico TSVI', shortLabel: 'Gradiente TSVI',
    modalityBadge: 'CW', targetViewId: 'a5c', acceptedViews: ['a5c', 'a3c'], targetModality: 'cw', posture: 'left-lateral',
    tip: 'Localiza la aceleración con color y tres muestras PW en A5C y A3C. Marca el pico tardío en la mejor envolvente CW subaórtica.',
  },
  'tr-vmax': {
    id: 'tr-vmax',
    label: 'Vmáx IT',
    shortLabel: 'Vmáx IT',
    modalityBadge: 'CW',
    targetViewId: 'rv-focused',
    acceptedViews: ['rv-focused', 'a4c', 'psax-av', 'subcostal-4c'],
    targetModality: 'cw',
    posture: 'left-lateral',
    tip: 'Compara el CW del chorro de IT en apical y paraesternal. Calcula la PSVD con la presión auricular estimada por la VCI.',
  },
  'rvot-at': {
    id: 'rvot-at',
    label: 'TAc Pulmonar',
    shortLabel: 'TAc pulm.',
    modalityBadge: 'PW',
    targetViewId: 'psax-av',
    targetModality: 'pw',
    posture: 'left-lateral',
    tip: 'Cambia a PSAX válvula aórtica, coloca el gate PW en el TSVD / válvula pulmonar y mide el tiempo de aceleración pulmonar.',
  },
  'ivc-full': {
    id: 'ivc-full',
    label: 'VCI (Esp + Insp)',
    shortLabel: 'VCI + PAD',
    modalityBadge: '2D',
    targetViewId: 'subcostal-ivc',
    targetModality: '2d',
    posture: 'subcostal-supine',
    tip: 'Cambia a subcostal VCI en decúbito supino y mide automáticamente espiración + inspiración (olfateo) para calcular colapso y PAD.',
  },
};

/**
 * Where an automatic measurement measures: 'preset' acquires the canonical image in practice; 'current' measures the
 * acquired image with optional scale adjustment. The frozen overlay never permits re-acquisition.
 */
export type AutoMeasureSource = 'preset' | 'current' | 'current-pw' | 'frozen-in-place';

/**
 * Practice flows that keep their own acquisition: those that compare windows or acquire twice, and the two e′ sites,
 * which share view and modality: the button, not the frozen strip, names the annulus, so a strip left at the septal
 * annulus (by «e′ sept» itself) was recorded as e′ lateral.
 */
const ACQUIRING_ACTIONS: ReadonlySet<AutoMeasureActionId> = new Set([
  'tr-vmax',
  'lvot-peak-velocity',
  'ivc-full',
  'tdi-septal',
  'tdi-lateral',
]);

export type OneClickAimFocus = 'default' | 'la' | 'ra' | 'ar' | 'rvot' | 'mr';
export interface OneClickAim {
  pose: ProbeControl;
  focus: OneClickAimFocus;
}

function aimFocusForAction(actionId: AutoMeasureActionId): OneClickAimFocus {
  if (actionId === 'la-a4c' || actionId === 'la-a2c') return 'la';
  if (actionId === 'ra-area') return 'ra';
  if (actionId === 'ar-pht') return 'ar';
  if (actionId === 'mr-cw') return 'mr';
  if (actionId === 'rvot-at') return 'rvot';
  return 'default';
}

/**
 * The pose the last one-click acquisition moved the probe to, and which chamber/jet focus it aimed for (`'default'`
 * view preset, `'la'`-focused, `'ra'`-focused, or `'ar'`-aligned). An image acquired there is the app's, not the
 * learner's: after «FEVI A4C» the LA was traced on the frozen LV preset (HOCM biplane LAVI 33.1 for 36.8 mL/m², under
 * the 34 cut-off), after «AI A4C» the LV on the frozen LA-focused plane (normal EDV 110 for 120 mL), after «VD 2D +
 * basal» the RA on the RV-focused preset (-24 % area foreshortening on severe MS), and after «VTI / Vmáx VAo» the AR
 * CW jet was read on the wider-angle ejection pose instead of sliding to the AR-aligned intercostal window.
 */
let oneClickAim: OneClickAim | null = null;

/** Whether `pose` is where a one-click acquisition for another chamber focus left the probe. */
function aimedForOtherPlane(actionId: AutoMeasureActionId, pose: ProbeControl | undefined): boolean {
  return (
    oneClickAim !== null &&
    pose !== undefined &&
    oneClickAim.focus !== aimFocusForAction(actionId) &&
    sameCineProbePosition(pose, oneClickAim.pose, true)
  );
}

/** Test hook: forget or set the last one-click aim. */
export function resetOneClickAim(aim: OneClickAim | null = null): void {
  oneClickAim = aim;
}

/** Protocol specs used to confirm gate/cursor placement before reusing a secondary-view or CMM strip. */
const STRIP_TARGET_SPEC_ID: Partial<Record<AutoMeasureActionId, string>> = {
  'lvot-vti': 'lvot-vti',
  'av-vti': 'av-vti',
  'ar-pht': 'ar-vmax',
  'mitral-mean-gradient': 'mitral-vti',
  'mr-cw': 'mr-vti',
  'mitral-ea': 'mitral-e',
  'tdi-septal': 'e-prime-septal',
  'tdi-lateral': 'e-prime-lateral',
  'tr-vmax': 'tr-vmax',
  'lvot-peak-velocity': 'lvot-peak-velocity',
  'rvot-at': 'rvot-acceleration-time',
  tapse: 'tapse',
  'rv-s-prime': 'rv-s-prime',
};

/** Includes MR and transmitral filling, whose action IDs differ from the saved VTI. */
export function isAutoVtiAction(actionId: AutoMeasureActionId): boolean {
  return specFor(STRIP_TARGET_SPEC_ID[actionId] ?? null)?.kind === 'vti';
}

/**
 * Whether the learner's frozen image already is what an automatic measurement acquires (its modality and view, including
 * guarded secondary canonical views or compatible strip modalities): it is then measured as acquired, as AutoDoppler or
 * Auto EF do on a scanner, instead of re-acquired at the preset. An image a one-click acquisition aimed for another
 * chamber focus (the LV preset for the LA/RA, the LA-focused plane for the LV, the RA-focused plane for the RV) is not.
 */
export function measuresAcquiredImage(
  spec: AutoMeasureSpec,
  hud: Pick<SimOutput, 'acquisition' | 'view' | 'gate'> | null,
  frozen: boolean,
): boolean {
  return frozen && !ACQUIRING_ACTIONS.has(spec.id) && matchesAcquisition(spec, hud, false);
}

/** In-place actions use the displayed gate, even when the corresponding preset normally acquires multiple windows. */
export function matchesAcquisition(
  spec: AutoMeasureSpec,
  hud: Pick<SimOutput, 'acquisition' | 'view' | 'gate'> | null,
  inPlace: boolean,
): boolean {
  if (!hud?.acquisition || !hud.view) return false;
  const modality = hud.acquisition.modality;
  const viewId = hud.view.bestViewId;
  const modalities = spec.acceptedModalities ?? [spec.targetModality];
  const views = spec.acceptedViews ?? [spec.targetViewId];
  if (!viewId || !modalities.includes(modality) || !views.includes(viewId)) return false;
  if (inPlace && (modality === 'cmm' || hud.view.score < 35)) return false;
  // A 2D cava frame normally has no sample volume. Never infer a second respiratory phase.
  if (spec.id === 'ivc-full') return !hud.gate || hud.gate.structure === Structure.Ivc;
  if (spec.id === 'tapse' && hud.acquisition.anatomicalMmode?.enabled) return false;
  if ((!inPlace || modality === '2d') && aimedForOtherPlane(spec.id, hud.acquisition.probe)) return false;

  const isSecondary = viewId !== spec.targetViewId || modality !== spec.targetModality;
  const needsGate = isSecondary || spec.id === 'ar-pht' || spec.id === 'mr-cw' ||
    ACQUIRING_ACTIONS.has(spec.id) || (inPlace && hud.gate);
  if (!needsGate) return true;

  const needsWideA4c =
    spec.id === 'rv-2d' ||
    spec.id === 'ra-area' ||
    (spec.id === 'tapse' && (modality === '2d' || modality === 'color'));
  if (needsWideA4c && viewId === 'a4c') {
    if (hud.acquisition.settings?.sectorDeg === undefined || hud.acquisition.settings.sectorDeg < 100) {
      return false;
    }
  }

  const targetSpecId = STRIP_TARGET_SPEC_ID[spec.id];
  if (targetSpecId) {
    const protocolSpec = specFor(targetSpecId);
    if (!protocolSpec || !hud.gate) return false;
    const gate =
      spec.id === 'lvot-vti' && modality === 'pw' && hud.gate.pwEjection
        ? {
            ...hud.gate,
            structure: hud.gate.pwEjection.structure,
            peakFlowStructure: hud.gate.pwEjection.structure,
          }
        : hud.gate;
    if (gateOnTarget(protocolSpec, gate, modality) !== true) return false;
    if (modality === 'cw' && (!cwRayCompatible(protocolSpec, gate) || !cwPhaseSignalCompatible(protocolSpec, gate))) return false;
    if (spec.id === 'tdi-septal' || spec.id === 'tdi-lateral') {
      // The annulus is common to both protocols. Its dominant moving wall identifies the side.
      const site = gate.peakFlowStructure ?? gate.structure;
      return spec.id === 'tdi-septal'
        ? site === Structure.LvWallSeptal || site === Structure.InteratrialSeptum
        : site === Structure.LvWallLateral;
    }
    // On A3C CW (e.g. HOCM-SAM), an aortic ray can graze the anterior mitral leaflet; never treat an aortic ray as mitral.
    if ((spec.id === 'mitral-mean-gradient' || spec.id === 'mr-cw') && modality === 'cw') {
      const avSpec = specFor('av-vti');
      if (avSpec && gateOnTarget(avSpec, hud.gate, modality) === true) return false;
    }
  }
  return true;
}

/** Reuse only a full strip acquired at the current controls, never the last HUD of a previous study or cursor. */
function readyLiveStrip(spec: AutoMeasureSpec, hud: SimOutput | null, state: ReturnType<typeof useSimStore.getState>): boolean {
  return !state.frozen && !state.presetAnim && state.modality === spec.targetModality &&
    settledStrip(hud, state) && !hud.frozen && !!hud.gate && !!hud.strip.hasCompleteBeat &&
    hud.strip.kind === STRIP_PIPELINES[spec.id]?.expectedKind &&
    matchesAcquisition(spec, hud, true);
}

/** Keep the measured ray and its actual velocity window together across a window survey. */
function savedRay(a: FrameAcquisition | SimStore, targetViewId: string | null): GuidedPlacement {
  const { frequencyMHz, depthCm, sectorDeg } = a.settings;
  return {
    probe: a.probe, targetViewId, cursorThetaRad: a.cursorThetaRad, gateDepthCm: a.gateDepthCm,
    settings: { frequencyMHz, depthCm, sectorDeg }, spectral: { ...a.spectral },
  };
}

function onRay(a: FrameAcquisition | SimStore, ray: { thetaRad: number; rCm: number }): boolean {
  return Math.abs(a.cursorThetaRad - ray.thetaRad) < 1e-4 && Math.abs(a.gateDepthCm - ray.rCm) < 0.02;
}

/** The worker may still be delivering the previous window, even in the same modality. */
function settledStrip(h: SimOutput | null, requested: SimStore): h is AcquiredHud {
  if (!acquiredForStudy(h, requested)) return false;
  const a = h.acquisition;
  return frameOfSession(a, requested) && a.modality === requested.modality &&
    a.stripAcquisitionId != null && h.strip.acquisitionId === a.stripAcquisitionId &&
    patientModelKey(a) === patientModelKey(requested) &&
    a.settings.depthCm === requested.settings.depthCm && a.settings.sectorDeg === requested.settings.sectorDeg &&
    a.gateDepthCm === requested.gateDepthCm && stripAcquisitionKey(a) === stripAcquisitionKey(requested);
}

/** Re-check on freeze and again on the worker reply, before the runner commits the measurement. */
function stripGuard(current: () => boolean, spec?: AutoMeasureSpec): () => boolean {
  const requested = useSimStore.getState();
  const id = useHudStore.getState().hud?.acquisition?.stripAcquisitionId;
  return () => {
    const h = useHudStore.getState().hud;
    const s = useSimStore.getState();
    return current() && !s.presetAnim && settledStrip(h, requested) && settledStrip(h, s) &&
      h.acquisition.stripAcquisitionId === id &&
      (spec?.targetModality !== 'tdi' || matchesAcquisition(spec, h, true));
  };
}

export interface OrchestratorProgress {
  actionId: AutoMeasureActionId;
  phaseLabel: string;
}

export interface OrchestratorResult {
  ok: boolean;
  cancelled?: boolean;
  message: string;
}

export interface OrchestratorDeps {
  runAutoPlax: typeof runAutoPlax;
  runAutoChamberVolume: typeof runAutoChamberVolume;
  runAutoLaVolume: typeof runAutoLaVolume;
  runAutoRaArea: typeof runAutoRaArea;
  runAutoIvc: typeof runAutoIvc;
  runAutoLvotGate: typeof runAutoLvotGate;
  runAutoDopplerTarget: typeof runAutoDopplerTarget;
  runAutoSpectralVti: typeof runAutoSpectralVti;
  runAutoStripMeasure: typeof runAutoStripMeasure;
}

const DEFAULT_DEPS: OrchestratorDeps = {
  runAutoPlax,
  runAutoChamberVolume,
  runAutoLaVolume,
  runAutoRaArea,
  runAutoIvc,
  runAutoLvotGate,
  runAutoDopplerTarget,
  runAutoSpectralVti,
  runAutoStripMeasure,
};

let active = new AbortController();
let activeProgress: OrchestratorProgress | null = null;
const progressListeners = new Set<() => void>();
let unsubGuard: (() => void) | null = null;
let cancelPreset: (() => void) | null = null;

function emitProgress(next: OrchestratorProgress | null): void {
  if (
    activeProgress === next ||
    (activeProgress !== null &&
      next !== null &&
      activeProgress.actionId === next.actionId &&
      activeProgress.phaseLabel === next.phaseLabel)
  ) {
    return;
  }
  activeProgress = next;
  for (const fn of progressListeners) fn();
}

/** Current in-flight 1-click auto-measurement progress snapshot (for `useSyncExternalStore`). */
export function getAutoMeasureProgress(): OrchestratorProgress | null {
  return activeProgress;
}

/** Subscribe to 1-click auto-measurement progress changes (mirrors `pendingSession.subscribe`). */
export function subscribeAutoMeasureProgress(listener: () => void): () => void {
  progressListeners.add(listener);
  return () => {
    progressListeners.delete(listener);
  };
}

/** True while a 1-click guided auto-measurement is actively running. */
export function isGuidedAutoMeasureRunning(): boolean {
  return activeProgress !== null;
}

/** React hook subscribing to active 1-click auto-measurement progress across console tabs. */
export function useAutoMeasureProgress(): OrchestratorProgress | null {
  return useSyncExternalStore(
    subscribeAutoMeasureProgress,
    getAutoMeasureProgress,
    getAutoMeasureProgress,
  );
}

/** Cancel any in-flight 1-click guided auto-measurement immediately. */
export function cancelGuidedAutoMeasure(): void {
  active.abort();
  active = new AbortController();
  unsubGuard?.();
  unsubGuard = null;
  cancelPreset?.();
  cancelPreset = null;
  emitProgress(null);
}

function isCancelled(token: AbortSignal): boolean {
  return token.aborted;
}

/**
 * Whether a pipeline still owns the probe: not cancelled, and in the session and mode it began in, as the measurement's
 * own `current`. A frameBus reply arriving after a new case or session must not place the probe or mark its views.
 */
function ownsSession(token: AbortSignal): () => boolean {
  const { sessionEpoch, mode, examFinished, anatomy } = useSimStore.getState();
  return () => {
    const s = useSimStore.getState();
    return (
      !isCancelled(token) &&
      s.sessionEpoch === sessionEpoch &&
      s.mode === mode &&
      s.examFinished === examFinished &&
      s.anatomy === anatomy &&
      s.ui.screen === 'simulator'
    );
  };
}

/**
 * Cleanly disarm any conflicting manual tools, annotations, playback, or overlays before starting
 * a guided auto-measurement. Safe in every mode (never moves the probe or changes view).
 */
export function prepareCleanAcquisition(): void {
  const st = useSimStore.getState();
  if (st.activeMeasurementId !== null) st.setActiveMeasurement(null);
  if (st.activeTool !== 'none') st.setActiveTool('none');
  if (st.teachingPointerOn) st.setTeachingPointer(false);
  if (st.teachingArrows.length > 0) st.clearTeachingArrows();
  if (st.cinePlaying) st.setCinePlaying(false);
  if (st.ui.reviewMode) st.setUi({ reviewMode: false });
}

/** With a progress mark, a wait ends this many silence limits after it began, whatever the worker delivers. */
const PROGRESS_CEILING = 3;

/**
 * Event-driven wait on HUD + SimStore updates with instant cancellation and hard timeout.
 *
 * `progress` makes the deadline follow the worker instead of the wall clock alone: `timeoutMs` becomes the longest the
 * worker may go without advancing that mark, and the wait still ends `PROGRESS_CEILING` such limits after it began, so
 * a real failure is reported. The simulated clock advances at most 0.1 s per step and stands still while the worker
 * fits a CT heart: under load an acquisition that is plainly advancing outlasted the fixed limits a machine on its own
 * never reaches, and the guided measurement gave up on a cine that was about to be complete.
 */
function waitUntil(
  predicate: () => boolean,
  timeoutMs: number,
  token: AbortSignal,
  progress?: () => unknown,
): Promise<boolean> {
  if (isCancelled(token)) return Promise.resolve(false);
  if (predicate()) return Promise.resolve(true);

  return new Promise<boolean>((resolve) => {
    let settled = false;
    let unsubHud: (() => void) | null = null;
    let unsubSim: (() => void) | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let ceiling: ReturnType<typeof setTimeout> | null = null;
    let mark = progress?.();

    const finish = (ok: boolean) => {
      if (settled) return;
      settled = true;
      token.removeEventListener('abort', onCancel);
      if (timer !== null) clearTimeout(timer);
      if (ceiling !== null) clearTimeout(ceiling);
      unsubHud?.();
      unsubSim?.();
      resolve(ok);
    };

    const onCancel = () => finish(false);
    const expire = () => finish(predicate() && !isCancelled(token));
    const check = () => {
      if (isCancelled(token)) {
        finish(false);
        return;
      }
      if (predicate()) {
        finish(true);
        return;
      }
      if (!progress) return;
      const next = progress();
      if (next === mark) return;
      mark = next;
      if (timer !== null) clearTimeout(timer);
      timer = setTimeout(expire, timeoutMs);
    };

    token.addEventListener('abort', onCancel, { once: true });
    unsubHud = useHudStore.subscribe(check);
    unsubSim = useSimStore.subscribe(check);
    timer = setTimeout(expire, timeoutMs);
    if (progress) ceiling = setTimeout(expire, timeoutMs * PROGRESS_CEILING);
  });
}

type StudyRef = Pick<ReturnType<typeof useSimStore.getState>, 'caseId' | 'sessionEpoch' | 'anatomy'>;
type AcquiredHud = SimOutput & { acquisition: FrameAcquisition };

/**
 * Whether the HUD shows a frame the worker acquired for this case, in this session and with the heart selected for it.
 * After a case switch the last HUD is still the previous patient's, the old core stamps the new session on the frames
 * it forms until the load reaches it, and the new core draws the analytic heart until its CT is fitted: none of them is
 * this study's image. Only a CT that failed to load leaves the analytic heart for good, and then it is the image.
 */
function acquiredForStudy(h: SimOutput | null, study: StudyRef): h is AcquiredHud {
  if (!h?.acquisition) return false;
  return sameAcquisitionStudy(h.acquisition, study);
}

/**
 * Progress mark of a wait: the newest live frame the worker delivered for this case and session, whatever it shows yet.
 * It proves the core alive and working through its inputs; the previous patient's frames prove nothing.
 */
function liveFrameOf(study: StudyRef): () => number | undefined {
  const session = { caseId: study.caseId, sessionEpoch: study.sessionEpoch };
  return () => {
    const h = useHudStore.getState().hud;
    return h?.acquisition && !h.frozen && sameAcquisitionStudy(h.acquisition, session)
      ? h.frameId
      : undefined;
  };
}

/** Progress mark of a wait measured on the simulated clock: the time of the newest live frame. */
function liveTime(): number | undefined {
  const h = useHudStore.getState().hud;
  return h && !h.frozen ? h.timeS : undefined;
}

async function waitNextHudFrames(count: number, token: AbortSignal, timeoutMs = 2500): Promise<boolean> {
  const startId = useHudStore.getState().hud?.frameId ?? 0;
  let seen = 0;
  let lastId = startId;
  return waitUntil(
    () => {
      const h = useHudStore.getState().hud;
      if (!h) return false;
      if (h.frameId !== lastId) {
        lastId = h.frameId;
        seen++;
      }
      return seen >= count;
    },
    timeoutMs,
    token,
  );
}

/**
 * Wait for an entire uninterrupted beat with the controls actually applied to the worker: every frame of it acquired for
 * this study and its heart, with this patient, pose, sector and zoom. The beat is measured on the simulated clock, so
 * its limit is how long the worker may go without adding to it, not how long the beat takes on a loaded machine; frames
 * that do not belong to it (another posture or plane, the heart of a CT still loading) add nothing.
 */
async function acquireFramedBeat(token: AbortSignal, respiration?: 'expiration' | 'inspiration', cycles = 1.05): Promise<boolean> {
  const st = useSimStore.getState();
  const before = useHudStore.getState().hud?.frameId;
  if (st.frozen) st.toggleFreeze();
  const patient = patientModelKey(st);
  let start: number | undefined;
  return waitUntil(() => {
    const h = useHudStore.getState().hud;
    if (!acquiredForStudy(h, st) || h.frozen || h.frameId === before ||
        h.acquisition.sessionEpoch !== st.sessionEpoch || patientModelKey(h.acquisition) !== patient ||
        !sameAcquisitionPose(h.acquisition, st) || h.acquisition.settings.zoom !== st.settings.zoom ||
        (respiration !== undefined && h.acquisition.patient.respiration !== respiration)) {
      start = undefined;
      return false;
    }
    start ??= h.timeS;
    return h.timeS - start >= Math.max(0.55, h.rrS) * cycles;
  }, 7000, token, () => (start === undefined ? undefined : liveTime()));
}

async function measureFramedChamber<T extends { ok: true } | { ok: false; reason: AutoChamberFailureReason; message: string }>(
  measure: () => Promise<T>, token: AbortSignal, emit: (message: string) => void,
): Promise<T | { ok: false; message: string }> {
  const initial = useSimStore.getState();
  const displayed = useHudStore.getState().hud?.acquisition;
  const pending = displayed && (displayed.settings.depthCm !== initial.settings.depthCm ||
    displayed.settings.sectorDeg !== initial.settings.sectorDeg || displayed.settings.zoom !== initial.settings.zoom);
  const incomplete = { ok: false as const, message: 'Adquiere un latido completo con la sonda estable y repite la medición.' };
  let waitedForCycle = false;
  if (pending) {
    emit('Adquiriendo un latido con el encuadre seleccionado…');
    if (!(await acquireFramedBeat(token))) return incomplete;
    waitedForCycle = true;
  }
  while (!isCancelled(token) && useSimStore.getState().sessionEpoch === initial.sessionEpoch) {
    const result = await measure();
    if (result.ok || isCancelled(token)) return result;
    const st = useSimStore.getState();
    if (st.sessionEpoch !== initial.sessionEpoch || st.mode !== initial.mode) break;
    const settings = st.settings;
    const next = { ...settings };
    let label: string;
    switch (result.reason) {
      case 'insufficient-depth':
        next.depthCm = clampSettings({ ...settings, depthCm: settings.depthCm + 2 }).depthCm;
        if (next.depthCm === settings.depthCm) return result;
        label = 'Aumentando profundidad a ' + next.depthCm + ' cm';
        break;
      case 'sector-clipped':
        next.sectorDeg = clampSettings({ ...settings, sectorDeg: settings.sectorDeg + 10 }).sectorDeg;
        if (next.sectorDeg === settings.sectorDeg) return result;
        label = 'Ampliando sector a ' + next.sectorDeg + '°';
        break;
      case 'display-clipped':
        if (settings.zoom === 1) return result;
        next.zoom = 1;
        label = 'Restableciendo zoom a 1×';
        break;
      case 'incomplete-cycle':
        if (waitedForCycle) return result;
        label = 'Completando el cine';
        break;
      default:
        return result;
    }
    st.setSettings({ depthCm: next.depthCm, sectorDeg: next.sectorDeg, zoom: next.zoom });
    emit(label + ' · adquiriendo un latido…');
    if (!(await acquireFramedBeat(token))) return incomplete;
    waitedForCycle = true;
  }
  return { ok: false, message: 'Medición cancelada.' };
}

type OutflowFocus = 'lvot-pw' | 'lvot-pw-intercostal' | 'ar-cw' | 'av-cw' | 'rvot-pw';

async function outflowProbe(token: AbortSignal, viewId: string, focus?: OutflowFocus) {
  const aim = await frameBus.request({ kind: 'canonicalControl', viewId, focus }, token);
  if (aim?.kind !== 'canonicalControl') return null;
  return { probe: clampProbe(aim.control), minDepthCm: aim.minDepthCm };
}

function positionOutflowProbe(viewId: string, probe: ProbeControl, minDepthCm?: number) {
  const state = useSimStore.getState();
  if (minDepthCm && state.settings.depthCm < minDepthCm)
    state.setSettings({ depthCm: Math.min(30, 2 * Math.ceil(minDepthCm / 2)) });
  placeAppProbe(probe, [viewId], viewId);
}

async function acquireAorticCwWindow(
  token: AbortSignal, emit: (label: string) => void, forAr: boolean,
): Promise<GuidedPlacement | null> {
  type Candidate = {
    view: string;
    probe: ProbeControl;
    thetaRad: number;
    rCm: number;
    signal: number;
    diastolicAr: boolean;
  };
  const candidates: Candidate[] = [];
  const current = ownsSession(token);
  const focuses: readonly (OutflowFocus | undefined)[] = forAr
    ? ['ar-cw', 'lvot-pw-intercostal', 'lvot-pw', undefined]
    : ['av-cw', 'lvot-pw-intercostal', undefined];
  for (const view of ['a5c', 'a3c']) {
    let best: Candidate | undefined;
    for (const focus of focuses) {
      const aim = await outflowProbe(token, view, focus);
      if (!aim || !current()) return null;
      positionOutflowProbe(view, aim.probe, aim.minDepthCm);
      emit((forAr ? 'Alineando el chorro aórtico en ' : 'Siguiendo la eyección aórtica en ') + view.toUpperCase() + '…');
      if (!(await acquireFramedBeat(token, 'expiration', 1.4))) continue;
      const read = await frameBus.request({
        kind: 'autoDopplerTarget',
        target: 'av-cw',
        ejectionCine: !forAr,
        forAr,
      }, token);
      if (!current()) return null;
      const result = read?.kind === 'autoDopplerTarget' ? read.result : undefined;
      if (!result?.ok || !result.aorticEjection) continue;
      const { angleDeg, signalMps, diastolicAr } = result.aorticEjection;
      const isDiastolicAr = forAr && diastolicAr !== false;
      const signal = signalMps * Math.cos(angleDeg * Math.PI / 180);
      const beatsBest =
        !best ||
        (forAr && isDiastolicAr !== best.diastolicAr
          ? isDiastolicAr
          : signal > best.signal);
      if (beatsBest)
        best = { view, probe: aim.probe, thetaRad: result.thetaRad, rCm: result.rCm, signal, diastolicAr: isDiastolicAr };
      if (angleDeg <= 20 && (!forAr || isDiastolicAr)) break;
    }
    if (best) candidates.push(best);
  }
  if (!candidates.length || !current()) return null;
  const pipe = STRIP_PIPELINES[forAr ? 'ar-pht' : 'av-vti']!;
  // Continuous wave can collect two jets on the same ray. Compare the received,
  // source-verified spectra before choosing which window to return to the learner.
  let winner: GuidedPlacement | undefined;
  let peak = 0;
  for (const candidate of candidates) {
    if (!current()) return null;
    useSimStore.getState().setModality('cw', {
      probe: candidate.probe, targetViewId: candidate.view,
      cursorThetaRad: candidate.thetaRad, gateDepthCm: candidate.rCm,
    });
    if (!onRay(useSimStore.getState(), candidate)) continue;
    emit(candidate.view.toUpperCase() + ' · comprobando el origen de la envolvente CW…');
    if (!(await waitForCompleteStripBeat('cw', 'spectral', forAr, token))) continue;
    if (await adaptStripForMeasurement(pipe, token, current, emit)) continue;
    const valid = stripGuard(current);
    const acquired = useHudStore.getState().hud?.acquisition;
    if (!valid() || !acquired || !sameCineProbePosition(acquired.probe, candidate.probe, true) ||
        !onRay(acquired, candidate)) return null;
    if (forAr) {
      const ar = await frameBus.request({ kind: 'autoMeasureStrip', target: 'ar-pht', checkScale: true }, token);
      if (!valid()) return null;
      if (ar?.kind === 'autoMeasureStrip' && ar.result.ok && ar.result.target === 'ar-pht') {
        const score = Math.abs(ar.result.vmax.velocityMps) + (ar.result.pht ? 10 : 0);
        if (score > peak) {
          peak = score;
          winner = savedRay(acquired, candidate.view);
        }
      }
    } else {
      const trace = await frameBus.request({ kind: 'autoTraceBeat', outflow: 'aortic' }, token);
      if (!valid()) return null;
      if (trace?.kind === 'autoTraceBeat' && trace.result.ok && trace.result.vmaxMps > peak) {
        peak = trace.result.vmaxMps;
        winner = savedRay(acquired, candidate.view);
      }
    }
  }
  return current() ? winner ?? null : null;
}

async function acquireLvotPwWindow(
  targetViewId: string,
  token: AbortSignal,
  emit: (label: string) => void,
  upstream = false,
  previous?: { probe: ProbeControl; thetaRad: number; rCm: number },
): Promise<AutoLvotGateSuccess | null> {
  const other = targetViewId === 'a3c' ? 'a5c' : 'a3c';
  const windows = [
    [targetViewId, 'lvot-pw-intercostal'],
    [targetViewId, 'lvot-pw'],
    [other, 'lvot-pw-intercostal'],
    [other, 'lvot-pw'],
  ] as const;
  const current = ownsSession(token);
  const dynamic = loadCaseById(useSimStore.getState().caseId).anatomy.mitral.samSeverity > 0;
  let best: { probe: ProbeControl; viewId: string; gate: AutoLvotGateSuccess; cost: number } | undefined;
  const requested = upstream ? windows.slice(0, 2) : dynamic ? windows : windows.slice(0, 3);
  for (const [viewId, focus] of requested) {
    if (!current()) return null;
    const aim = await outflowProbe(token, viewId, focus);
    if (!aim || !current()) return null;
    const { probe } = aim;
    if (best && sameCineProbePosition(best.probe, probe, true)) continue;
    positionOutflowProbe(viewId, probe, aim.minDepthCm);
    emit('Comprobando la posición y el ángulo en ' + viewLabel(viewId) + '…');
    if (!(await acquireFramedBeat(token, 'expiration', dynamic ? 2.2 : 1.4))) continue;
    const excludeGate = previous && sameCineProbePosition(previous.probe, probe, true)
      ? { thetaRad: previous.thetaRad, rCm: previous.rCm }
      : undefined;
    const read = await frameBus.request({ kind: 'autoLvotGate', ejectionCine: true, upstream, excludeGate }, token);
    if (!current()) return null;
    if (read?.kind !== 'autoLvotGate' || !read.result.ok || !read.result.ejection) continue;
    const q = read.result.ejection;
    if (q.viewScore < 35) continue;
    const cost =
      2.5 * Math.max(0, q.angleDeg - 19) +
      0.16 * q.angleDeg +
      0.45 * Math.max(0, 62 - q.viewScore) +
      60 * (q.mitralOverlapCm ?? 0) -
      4 * Math.log(Math.max(0.05, q.signalMps));
    if (!best || cost < best.cost) best = { probe, viewId, gate: read.result, cost };
    if (q.angleDeg <= 18 && q.viewScore >= 65 && !q.mitralOverlapCm) break;
  }
  if (!best || !current()) return null;
  if (probeKey(useSimStore.getState().probe) !== probeKey(best.probe)) {
    placeAppProbe(best.probe, [best.viewId], best.viewId);
    if (!(await acquireFramedBeat(token, 'expiration'))) return null;
  }
  return best.gate;
}

/**
 * Switch cleanly out of any conflicting modality into 2D, adjust patient posture/respiration,
 * animate the probe to `targetViewId`, and wait for either a full cardiac cycle (`needsFullBeat`)
 * or a target cardiac phase (`desiredPhaseBand`) so the subsequent pure-2D detector sees crisp anatomy.
 */
async function ensureViewReady(
  targetViewId: string,
  posture: 'left-lateral' | 'subcostal-supine',
  respiration: 'expiration' | 'inspiration',
  opts: {
    needsFullBeat?: boolean;
    lvotPw?: (gate:AutoLvotGateSuccess) => void;
    aorticCw?: (ray: GuidedPlacement) => void;
    rvotPw?: boolean;
    desiredPhase?: 'ed' | 'mid-systole' | 'early-diastole' | 'any';
    /** The action measuring here: the LA-focused plane a one-click LA volume left is not this view's for the others. */
    actionId?: AutoMeasureActionId;
  },
  token: AbortSignal,
  emit: (phaseLabel: string) => void,
): Promise<boolean> {
  // The study the measurement was asked for. A tile can be clicked while the previous patient's last HUD is still on
  // screen: frame counters and recognition are meaningful only after the worker acquires this case, and the canonical
  // pose only once the case has its own heart. Asked for while the CT was on its way, the worker answered with the
  // analytic heart's plane, and the probe went there to measure a CT heart that arrived during the animation.
  const study = useSimStore.getState();
  const ofStudy = () => acquiredForStudy(useHudStore.getState().hud, study);
  const liveFrame = liveFrameOf(study);
  // Building a case's models, or rebuilding them for another posture, silences the worker briefly.
  const modelMs = 6000;
  if (!ofStudy()) {
    emit('Esperando la imagen del caso…');
    // a frozen image receives nothing of the study still to come
    if (study.frozen) study.toggleFreeze();
    if (!(await waitUntil(ofStudy, modelMs, token, liveFrame))) return false;
  }
  const st0 = useSimStore.getState();
  const hud0 = useHudStore.getState().hud;

  const postureMatches =
    st0.patient.position === posture && st0.patient.respiration === respiration;
  const sufficientOutflowAlignment = (view: NonNullable<typeof hud0>['view']) =>
    targetViewId !== 'a5c' ||
    (view?.planeAngleDeg ?? Infinity) <= Math.min(2, Math.abs(A5C_2D_FRAMING_TILT_DEG) - 0.5);
  // an LA- or RA-focused plane left by one-click atrial measurement is not the view preset for the ventricles
  // (atrial actions re-aim from any plane of their view by themselves)
  const otherPlane =
    opts.actionId !== undefined &&
    aimFocusForAction(opts.actionId) === 'default' &&
    aimedForOtherPlane(opts.actionId, st0.probe);
  const viewMatches =
    acquiredForStudy(hud0, st0) && sameAcquisitionPose(hud0.acquisition, st0) &&
    patientModelKey(hud0.acquisition) === patientModelKey(st0) &&
    hud0.view?.bestViewId === targetViewId &&
    (hud0.view.score ?? 0) >= 65 && sufficientOutflowAlignment(hud0.view) &&
    st0.presetAnim === null && !otherPlane;
  const modalityIs2d = st0.modality === '2d';

  // Fast path: already cleanly on target 2D view with matching posture
  if (!opts.lvotPw && !opts.aorticCw && !opts.rvotPw && postureMatches && viewMatches && modalityIs2d) {
    if (opts.needsFullBeat) {
      const rr = Math.max(0.55, hud0.rrS || 0.85);
      const cineSpan = hud0.cineWindow ? hud0.cineWindow.endS - hud0.cineWindow.startS : 0;
      if (hud0.cineLength >= 16 && cineSpan >= rr * 0.95) {
        return true;
      }
      // Need a bit more live cine on this view
      if (st0.frozen) st0.toggleFreeze();
      emit(`Capturando 1 ciclo en ${viewLabel(targetViewId)}…`);
      const t0 = useHudStore.getState().hud?.timeS ?? hud0.timeS;
      return waitUntil(
        () => {
          const h = useHudStore.getState().hud;
          if (!acquiredForStudy(h, st0) || h.frozen || !sameAcquisitionPose(h.acquisition, st0) ||
              patientModelKey(h.acquisition) !== patientModelKey(st0)) return false;
          const span = h.cineWindow ? h.cineWindow.endS - h.cineWindow.startS : 0;
          return h.timeS - t0 >= Math.max(0.75, rr * 1.05) || (h.cineLength >= 18 && span >= rr * 1.05);
        },
        3800,
        token,
        liveTime,
      );
    }
    return true;
  }

  // Deactivate any conflicting Doppler / M-mode / Color mode and unfreeze cleanly
  emit(`Cambiando a ${viewLabel(targetViewId)}…`);
  if (isCancelled(token)) return false;
  if (st0.modality !== '2d') {
    st0.setModality('2d');
  } else if (st0.frozen) {
    st0.toggleFreeze();
  }

  // Update patient posture/respiration BEFORE canonicalControl so worker rebuilds thorax first
  if (!postureMatches) {
    useSimStore.getState().setPatient({ position: posture, respiration });
    // The frames in flight still show the previous posture, and the worker says nothing while it rebuilds the thorax
    // and refits a CT heart to it: any two frames inside a fixed limit were either the old patient's or too late. Only
    // frames acquired with this patient settle the posture, and the view analysed in it.
    const patient = patientModelKey(useSimStore.getState());
    let seen = 0;
    let lastId: number | undefined;
    const settled = await waitUntil(() => {
      const h = useHudStore.getState().hud;
      if (!acquiredForStudy(h, study) || h.frozen || patientModelKey(h.acquisition) !== patient) return false;
      if (h.frameId !== lastId) {
        lastId = h.frameId;
        seen++;
      }
      return seen >= 2;
    }, modelMs, token, liveFrame);
    if (!settled || isCancelled(token)) return false;
  }

  if (opts.aorticCw) {
    const winner = await acquireAorticCwWindow(token, emit, opts.actionId === 'ar-pht');
    if (!winner) return false;
    opts.aorticCw(winner);
    return true;
  }
  if (opts.lvotPw) {
    const gate = await acquireLvotPwWindow(targetViewId,token,emit);
    if (!gate) return false;
    opts.lvotPw(gate);
    return true;
  }
  if (opts.rvotPw) {
    emit('Alineando el haz con el TSVD y la arteria pulmonar…');
    const aim = await outflowProbe(token, 'psax-av', 'rvot-pw');
    if (isCancelled(token)) return false;
    if (aim) {
      oneClickAim = { pose: { ...aim.probe }, focus: 'rvot' };
      positionOutflowProbe('psax-av', aim.probe, aim.minDepthCm);
      const startFrame = useHudStore.getState().hud?.frameId ?? 0;
      let arrivedTimeS: number | null = null;
      return waitUntil(
        () => {
          const h = useHudStore.getState().hud;
          if (
            !acquiredForStudy(h, study) ||
            h.frozen ||
            h.frameId < startFrame + 3 ||
            !sameCineProbePosition(h.acquisition.probe, aim.probe, true)
          )
            return false;
          if (arrivedTimeS === null) arrivedTimeS = h.timeS;
          const pm = h.acquisition?.phaseMarks ?? useSimStore.getState().phaseMarks;
          const rr = Math.max(0.55, h.rrS || 0.85);
          return (
            isDesiredPhase(opts.desiredPhase, h.phase, pm) ||
            h.timeS - arrivedTimeS >= Math.max(0.9, rr * 1.05)
          );
        },
        3600,
        token,
        liveFrame,
      );
    }
  }

  // Animate probe smoothly to target canonical window if not already centered on it
  const hudAfterPosture = useHudStore.getState().hud;
  const alreadyOnView =
    hudAfterPosture !== null &&
    hudAfterPosture.view?.bestViewId === targetViewId &&
    (hudAfterPosture.view.score ?? 0) >= 72 && sufficientOutflowAlignment(hudAfterPosture.view) &&
    useSimStore.getState().presetAnim === null && !otherPlane;

  if (!alreadyOnView) {
    const startFrameId = hudAfterPosture?.frameId ?? 0;
    // A newly loaded CT can still be fitting its anatomy when the learner selects
    // the tile. Start the animation deadline only after its requested pose arrives.
    if (isCancelled(token)) return false;
    const pose = useSimStore.getState().startPresetView(targetViewId, { aorticOutflow: targetViewId === 'a5c', signal: token });
    const preset = currentPresetToken();
    // Stop only our own glide. Invalidate a pending canonicalControl reply even if
    // the user starts a second request for the same view before the first returns.
    const cancelled = new Promise<void>(resolve => {
      cancelPreset = () => {
        if (preset && preset === currentPresetToken()) {
          cancelPendingPresets();
          if (useSimStore.getState().presetAnim?.viewId === targetViewId)
            useSimStore.setState({ presetAnim: null });
        }
        resolve();
      };
    });
    await Promise.race([pose, cancelled]);
    if (isCancelled(token)) return false;

    const recognized = (h: typeof hud0): h is NonNullable<typeof hud0> => h !== null && !h.frozen &&
      h.view?.bestViewId === targetViewId && h.view.score >= 65 && sufficientOutflowAlignment(h.view);
    // The worker first returns a canonical pose, then the animation can take up to 3.5 s.
    // Give the acquired frames their own settling time after that movement.
    const started = await waitUntil(() => {
      if (useSimStore.getState().presetAnim?.viewId === targetViewId) return true;
      const h = useHudStore.getState().hud;
      return recognized(h) && h.frameId >= startFrameId + 4;
    }, 3600, token);
    if (!started || isCancelled(token)) return false;

    const animation = useSimStore.getState().presetAnim;
    let endFrameId: number | undefined;
    let settledFrames = 0;
    // Until the image has settled where the probe stopped, any frame of the study shows the worker catching up with
    // it; after that only the recognition of the outflow plane is pending, within the limit it always had.
    const catchingUp = () => (settledFrames >= 2 ? 'settled' : liveFrame());
    const arrived = !animation || await waitUntil(() => {
      const state = useSimStore.getState();
      if (state.presetAnim !== null) return false;
      const h = useHudStore.getState().hud;
      // The frames in flight when the probe stops still show the planes it swept through: counted as settled, the
      // beat that follows started on the previous plane. Settling starts at the first frame acquired where it stopped.
      if (!acquiredForStudy(h, study) || h.frozen || !sameCineProbePosition(h.acquisition.probe, state.probe)) {
        endFrameId = undefined;
        settledFrames = 0;
        return false;
      }
      endFrameId ??= h.frameId;
      settledFrames = Math.min(2, h.frameId - endFrameId);
      return settledFrames >= 2 && (targetViewId !== 'a5c' || recognized(h));
    }, animation.durationMs + 2800, token, catchingUp);
    if (!arrived || isCancelled(token)) return false;
    cancelPreset = null;
    oneClickAim = { pose: { ...useSimStore.getState().probe }, focus: 'default' };
  }

  // Wait for 2D cine frames to settle at the new probe pose
  const arrivedHud = useHudStore.getState().hud;
  const arrivedTimeS = arrivedHud?.timeS ?? 0;
  const arrivedFrameId = arrivedHud?.frameId ?? 0;
  const rr = Math.max(0.55, arrivedHud?.rrS || 0.85);

  if (opts.needsFullBeat) {
    emit(`Capturando ciclo cardíaco en ${viewLabel(targetViewId)}…`);
    return acquireFramedBeat(token);
  }

  // Wait for at least 3 settled frames at the target view AND (when requested) the ideal anatomical phase
  let seenDesiredPhase = false;
  return waitUntil(
    () => {
      const h = useHudStore.getState().hud;
      if (!h || h.frozen) return false;
      if (h.frameId < arrivedFrameId + 3) return false;
      const pm = h.acquisition?.phaseMarks ?? useSimStore.getState().phaseMarks;
      if (isDesiredPhase(opts.desiredPhase, h.phase, pm)) seenDesiredPhase = true;
      return seenDesiredPhase || h.timeS - arrivedTimeS >= Math.max(0.9, rr * 1.05);
    },
    2800,
    token,
    liveTime,
  );
}

/** Whether cardiac phase `ph` matches the requested 2D anatomical phase (using `phaseMarks` for early diastole when available). */
export function isDesiredPhase(
  desiredPhase: 'ed' | 'mid-systole' | 'early-diastole' | 'any' | undefined,
  ph: number,
  pm?: Pick<PhaseMarks, 'mitralOpen' | 'eEnd'> & Partial<Pick<PhaseMarks, 'aStart' | 'hasAWave'>> | null,
): boolean {
  switch (desiredPhase) {
    case 'ed':
      return ph <= 0.12 || ph >= 0.88;
    case 'mid-systole':
      return ph >= 0.1 && ph <= 0.34;
    case 'early-diastole':
      if (pm && Number.isFinite(pm.mitralOpen) && Number.isFinite(pm.eEnd)) {
        const aStart =
          pm.hasAWave !== false && Number.isFinite(pm.aStart) && pm.aStart! > pm.mitralOpen
            ? pm.aStart!
            : 1;
        const lo = pm.mitralOpen + 0.03;
        const hi = Math.min(pm.eEnd, aStart, 0.96);
        return hi >= lo
          ? ph >= lo && ph <= hi
          : ph >= pm.mitralOpen && ph <= Math.min(1, Math.max(hi, pm.mitralOpen + 0.08));
      }
      return ph >= 0.44 && ph <= 0.72;
    default:
      return true;
  }
}

/**
 * Wait event-driven until a newly opened live Doppler or M-mode strip has recorded at least ONE
 * complete cardiac cycle covering `[reqMinPhase, reqMaxPhase]` on the same `beatIndex`.
 */
async function waitForCompleteStripBeat(
  expectedModality: ImagingModality,
  expectedKind: 'spectral' | 'm-mode',
  needsDiastole: boolean,
  token: AbortSignal,
  previousAcquisition?: number | null,
  minFillS = 0,
): Promise<boolean> {
  const requested = useSimStore.getState();
  const reqMinPhase = 0.08;
  const reqMaxPhase = needsDiastole ? 0.9 : 0.5;
  let stripAcqId: number | null = null;
  let stripStartTimeS: number | null = null;
  const beatSpan = new Map<number, { minP: number; maxP: number; count: number }>();

  return waitUntil(
    () => {
      const h = useHudStore.getState().hud;
      if (!h || h.frozen || !settledStrip(h, requested) ||
          h.acquisition.modality !== expectedModality || h.strip.kind !== expectedKind) return false;

      const curId = h.acquisition?.stripAcquisitionId ?? 0;
      if (previousAcquisition != null && curId === previousAcquisition) return false;
      if (stripAcqId === null || curId !== stripAcqId) {
        stripAcqId = curId;
        stripStartTimeS = h.timeS;
        beatSpan.clear();
      }
      const b = beatSpan.get(h.beatIndex) ?? { minP: 1, maxP: 0, count: 0 };
      b.minP = Math.min(b.minP, h.phase);
      b.maxP = Math.max(b.maxP, h.phase);
      b.count++;
      beatSpan.set(h.beatIndex, b);

      const rr = Math.max(0.6, h.rrS || 0.85);
      const elapsed = stripStartTimeS !== null ? h.timeS - stripStartTimeS : 0;
      const minElapsed = minFillS > 0 ? Math.max(0.45, Math.min(minFillS, rr * 1.65)) : 0.45;
      if (elapsed < minElapsed) return false;

      for (const sp of beatSpan.values()) {
        if (sp.count >= 6 && sp.minP <= reqMinPhase && sp.maxP >= reqMaxPhase) {
          return true;
        }
      }
      return elapsed >= Math.max(2.1, rr * 2.25);
    },
    5200,
    token,
    liveTime,
  );
}

interface StripPipelineConfig {
  dopplerTarget: DopplerTargetId;
  desired2dPhase: 'ed' | 'mid-systole' | 'early-diastole';
  expectedModality: ImagingModality;
  expectedKind: 'spectral' | 'm-mode';
  needsDiastole: boolean;
  stripAction:
    | { kind: 'vti'; id: 'lvot-vti' | 'av-vti' | 'mr-vti' }
    | { kind: 'strip'; target: AutoStripMeasureTarget; tdiSite?: 'septal' | 'lateral' };
  placingLabel: string;
  capturingLabel: string;
}

const STRIP_PIPELINES: Partial<Record<AutoMeasureActionId, StripPipelineConfig>> = {
  'lvot-vti': {
    dopplerTarget: 'lvot',
    desired2dPhase: 'mid-systole',
    expectedModality: 'pw',
    expectedKind: 'spectral',
    needsDiastole: false,
    stripAction: { kind: 'vti', id: 'lvot-vti' },
    placingLabel: 'Alineando gate PW en TSVI…',
    capturingLabel: 'Capturando espectro PW (1 latido)…',
  },
  'av-vti': {
    dopplerTarget: 'av-cw',
    desired2dPhase: 'mid-systole',
    expectedModality: 'cw',
    expectedKind: 'spectral',
    needsDiastole: false,
    stripAction: { kind: 'vti', id: 'av-vti' },
    placingLabel: 'Alineando CW sobre válvula aórtica…',
    capturingLabel: 'Capturando espectro CW (1 latido)…',
  },
  'ar-pht': {
    dopplerTarget: 'av-cw',
    desired2dPhase: 'early-diastole',
    expectedModality: 'cw',
    expectedKind: 'spectral',
    needsDiastole: true,
    stripAction: { kind: 'strip', target: 'ar-pht' },
    placingLabel: 'Alineando CW sobre el chorro de IAo…',
    capturingLabel: 'Capturando diástole en CW (1 latido)…',
  },
  'mitral-mean-gradient': {
    dopplerTarget: 'mitral-cw', desired2dPhase: 'early-diastole', expectedModality: 'cw',
    expectedKind: 'spectral', needsDiastole: true, stripAction: {kind: 'strip', target: 'mitral-mean-gradient'},
    placingLabel: 'Localizando el llenado mitral en color…', capturingLabel: 'Adquiriendo la diástole en CW…',
  },
  'mr-cw': {
    dopplerTarget: 'mitral-cw', desired2dPhase: 'mid-systole', expectedModality: 'cw',
    // Wait past mitral opening so the holosystolic trace is complete before the first freeze.
    expectedKind: 'spectral', needsDiastole: true, stripAction: { kind: 'vti', id: 'mr-vti' },
    placingLabel: 'Alineando CW sobre el chorro mitral…', capturingLabel: 'Capturando el espectro CW de IM…',
  },
  'mitral-ea': {
    dopplerTarget: 'mitral-inflow',
    desired2dPhase: 'early-diastole',
    expectedModality: 'pw',
    expectedKind: 'spectral',
    needsDiastole: true,
    stripAction: { kind: 'strip', target: 'mitral-inflow' },
    placingLabel: 'Colocando gate PW en puntas mitrales…',
    capturingLabel: 'Capturando llenado mitral PW (1 latido)…',
  },
  'tdi-septal': {
    dopplerTarget: 'tdi-septal',
    desired2dPhase: 'early-diastole',
    expectedModality: 'tdi',
    expectedKind: 'spectral',
    needsDiastole: true,
    stripAction: { kind: 'strip', target: 'tdi-e-prime', tdiSite: 'septal' },
    placingLabel: 'Colocando gate TDI en anillo septal…',
    capturingLabel: 'Capturando TDI septal (1 latido)…',
  },
  'tdi-lateral': {
    dopplerTarget: 'tdi-lateral',
    desired2dPhase: 'early-diastole',
    expectedModality: 'tdi',
    expectedKind: 'spectral',
    needsDiastole: true,
    stripAction: { kind: 'strip', target: 'tdi-e-prime', tdiSite: 'lateral' },
    placingLabel: 'Colocando gate TDI en anillo lateral…',
    capturingLabel: 'Capturando TDI lateral (1 latido)…',
  },
  tapse: {
    dopplerTarget: 'tapse',
    desired2dPhase: 'ed',
    expectedModality: 'm-mode',
    expectedKind: 'm-mode',
    needsDiastole: true,
    stripAction: { kind: 'strip', target: 'tapse' },
    placingLabel: 'Alineando Modo M en anillo tricuspídeo lateral…',
    capturingLabel: 'Capturando excursión Modo M (1 latido)…',
  },
  'rv-s-prime': {
    dopplerTarget: 'rv-s-prime',
    desired2dPhase: 'mid-systole',
    expectedModality: 'tdi',
    expectedKind: 'spectral',
    needsDiastole: false,
    stripAction: { kind: 'strip', target: 'rv-s-prime' },
    placingLabel: 'Colocando gate TDI en anillo tricuspídeo…',
    capturingLabel: 'Capturando onda S′ VD (1 latido)…',
  },
  'lvot-peak-velocity': {
    dopplerTarget: 'av-cw', desired2dPhase: 'mid-systole', expectedModality: 'cw', expectedKind: 'spectral',
    needsDiastole: false, stripAction: {kind: 'strip', target: 'lvot-peak-velocity'},
    placingLabel: 'Localizando la aceleración subaórtica…', capturingLabel: 'Adquiriendo el pico tardío en CW…',
  },
  'tr-vmax': {
    dopplerTarget: 'tr-cw',
    desired2dPhase: 'ed',
    expectedModality: 'cw',
    expectedKind: 'spectral',
    needsDiastole: false,
    stripAction: { kind: 'strip', target: 'tr-vmax' },
    placingLabel: 'Alineando CW sobre válvula tricúspide…',
    capturingLabel: 'Capturando chorro IT CW (1 latido)…',
  },
  'rvot-at': {
    dopplerTarget: 'rvot-pw',
    desired2dPhase: 'mid-systole',
    expectedModality: 'pw',
    expectedKind: 'spectral',
    needsDiastole: false,
    stripAction: { kind: 'strip', target: 'rvot-at' },
    placingLabel: 'Colocando gate PW en TSVD / válvula pulmonar…',
    capturingLabel: 'Capturando flujo pulmonar PW (1 latido)…',
  },
};

function chamberAtFarEdge(hud: SimOutput): boolean {
  if (!hud.polar || !hud.structure?.length) return false;
  const { lines, samples } = hud.polar;
  if (hud.structure.length !== lines * samples) return false;
  const chambers = [
    Structure.LvCavity,
    Structure.RvCavity,
    Structure.LaCavity,
    Structure.RaCavity,
    Structure.Ivc,
  ];
  let hits = 0;
  for (let line = 0; line < lines; line++) {
    if (chambers.includes(hud.structure[(line + 1) * samples - 2]!)) hits++;
  }
  return hits >= Math.max(2, Math.ceil(lines * 0.03));
}

async function frameLinearMeasurement(
  token: AbortSignal,
  current: () => boolean,
  emit: (label: string) => void,
) {
  for (;;) {
    const state = useSimStore.getState();
    const frame = useHudStore.getState().hud;
    if (!current() || !frame) return false;
    if (state.settings.depthCm >= 30 || !chamberAtFarEdge(frame)) return true;
    const depthCm = Math.min(30, state.settings.depthCm + 2);
    emit('Ampliando la profundidad a ' + depthCm + ' cm…');
    state.setSettings({ depthCm });
    if (state.frozen) useSimStore.getState().toggleFreeze();
    if (!(await acquireFramedBeat(token))) return false;
  }
}

const PW_RANGE_WARNING = 'El flujo supera el rango PW sin ambigüedad a esta profundidad. Revisa la muestra y la ventana antes de medir.';

async function adaptStripForMeasurement(
  pipe: StripPipelineConfig,
  token: AbortSignal,
  current: () => boolean,
  emit: (label: string) => void,
  frozenInPlace = false,
): Promise<string | null> {
  const measure = pipe.stripAction;
  // The MR tracer checks clipping on its own holosystolic envelope. A scale for aortic
  // ejection or transmitral filling would judge a different part of this same CW strip.
  if (measure.kind === 'vti' && measure.id === 'mr-vti') return null;
  const target = measure.kind === 'vti' ? (measure.id === 'av-vti' ? 'aortic' : 'lvot') : measure.target;
  for (let attempt = 0; attempt < 3; attempt++) {
    const hud = useHudStore.getState().hud;
    const state = useSimStore.getState();
    if (!hud || hud.strip.kind !== pipe.expectedKind || hud.acquisition?.modality !== pipe.expectedModality)
      return null;
    const oldId = hud.acquisition.stripAcquisitionId;
    const sweep = target === 'tr-vmax' || target === 'lvot-peak-velocity' || hud.rrS > 1.25 ? 25 : hud.rrS < 0.55 ? 100 : 50;
    const disableGhosts =
      pipe.expectedModality === 'pw' &&
      (!!state.spectral.hprf || !!hud.acquisition.spectral?.hprf || !!hud.strip.hprfActive);
    const recommendation =
      target === 'tapse'
        ? null
        : await frameBus.request({
            kind: 'autoStripScale',
            target,
            ...(disableGhosts ? { hprf: false } : {}),
          }, token);
    if (!current() || useHudStore.getState().hud?.acquisition?.stripAcquisitionId !== oldId)
      return 'La adquisición cambió durante el ajuste. Repite la medición.';
    const setup = recommendation?.kind === 'autoStripScale' ? recommendation.setup : null;
    if (!setup && target !== 'tapse') return null;
    if (frozenInPlace) {
      if (state.frozen && (target === 'tapse' || setup?.currentFits)) return null;
      return pipe.expectedModality === 'pw' ? PW_RANGE_WARNING
        : 'La señal alcanza el borde de la escala. Ajusta la escala y adquiere otro latido.';
    }
    // Once a calibrated sweep contains the target envelope, an opposite
    // regurgitant or inflow return on the next beat must not restart the adjustment.
    if (
      (target === 'mitral-mean-gradient' ||
        target === 'aortic' ||
        target === 'ar-pht' ||
        target === 'tr-vmax') &&
      attempt > 0 &&
      setup?.fits &&
      setup.currentFits
    )
      return null;
    const spatialDepth =
      target === 'tapse'
        ? clampSettings({ ...state.settings, depthCm: 2 * Math.ceil((state.gateDepthCm + 2.5) / 2) })
            .depthCm
        : state.settings.depthCm;
    const acquiredWidth = (hud.strip.topValue - hud.strip.bottomValue) / 2;
    const acquiredShift = (hud.strip.topValue + hud.strip.bottomValue) / 2;
    const tight = setup && !setup.currentFits && setup.fits;
    const frozenFits = state.frozen && Boolean(setup?.currentFits);
    // Keep a learner's already-zoomed, fitting frozen TR strip intact instead of unfreezing just
    // to nudge opposite-side diastolic inflow headroom.
    const frozenTrZoomed =
      frozenFits && target === 'tr-vmax' && setup !== null && acquiredWidth <= setup.scaleMps * 1.15;
    const widthChanged =
      !frozenTrZoomed &&
      setup &&
      Math.abs(setup.scaleMps - acquiredWidth) > (tight ? 0.001 : Math.max(0.006, 0.1 * setup.scaleMps));
    const baselineChanged =
      !frozenTrZoomed &&
      setup &&
      Math.abs(setup.baselineShiftMps - acquiredShift) >
        (tight ? 0.001 : Math.max(0.006, 0.08 * setup.scaleMps));
    const preserveFreq = frozenFits || (state.mode === 'exam' && Boolean(setup?.currentFits));
    const freqChanged =
      !preserveFreq &&
      setup &&
      Math.abs(setup.frequencyMHz - hud.acquisition.settings.frequencyMHz) > 0.01;
    const spectralMod: SpectralModality | null =
      pipe.expectedModality === 'pw' || pipe.expectedModality === 'cw' || pipe.expectedModality === 'tdi'
        ? pipe.expectedModality
        : null;
    const targetWf =
      spectralMod && setup?.wallFilterMps !== undefined
        ? adaptSpectralWallFilterMps(
            spectralMod,
            setup.scaleMps,
            hud.acquisition.spectral.wallFilterMps,
            acquiredWidth,
          )
        : undefined;
    // Only restart a live strip for an oversized wall filter (> 2.5 cm/s above the scale-adapted
    // target) so default PW 1.0 / CW 6.0 and already-fitting frozen/exam strips never re-acquire.
    const wfChanged =
      !frozenFits &&
      targetWf !== undefined &&
      hud.acquisition.spectral.wallFilterMps > targetWf + 0.025;
    const change =
      widthChanged ||
      baselineChanged ||
      freqChanged ||
      wfChanged ||
      disableGhosts ||
      spatialDepth !== hud.acquisition.settings.depthCm ||
      sweep !== (hud.strip.sweepSpeedMmPerS ?? state.spectral.sweepSpeedMmPerS);
    if (!change || attempt === 2) {
      if (setup && (!setup.fits || !setup.currentFits))
        return pipe.expectedModality === 'pw'
          ? PW_RANGE_WARNING
          : 'El espectro excede la escala disponible para esta adquisición. Revisa la ventana antes de medir.';
      return null;
    }
    if (state.frozen && (state.cineOffset !== 0 || !sameAcquisitionStudy(hud.acquisition, state) ||
      patientModelKey(hud.acquisition) !== patientModelKey(state) ||
      !sameCineProbePosition(hud.acquisition.probe, state.probe, true) ||
      stripAcquisitionKey(hud.acquisition) !== stripAcquisitionKey(state))) {
      return 'Esta tira corresponde a una adquisición anterior. Vuelve al directo para ajustar la escala y adquirir un nuevo latido.';
    }
    emit('Ajustando la escala y adquiriendo un nuevo latido…');
    if (
      freqChanged ||
      spatialDepth !== state.settings.depthCm ||
      (setup && state.settings.frequencyMHz !== setup.frequencyMHz)
    )
      state.setSettings({
        frequencyMHz: setup?.frequencyMHz ?? state.settings.frequencyMHz,
        depthCm: spatialDepth,
      });
    state.setSpectral({
      sweepSpeedMmPerS: sweep,
      ...(setup
        ? {
            scaleMps: setup.scaleMps,
            baselineShiftMps: setup.baselineShiftMps,
            ...(targetWf !== undefined ? { wallFilterMps: targetWf } : {}),
          }
        : {}),
      ...(disableGhosts ? { hprf: false } : {}),
    });
    if (useSimStore.getState().frozen) useSimStore.getState().toggleFreeze();
    if (
      !(await waitForCompleteStripBeat(
        pipe.expectedModality,
        pipe.expectedKind,
        pipe.needsDiastole,
        token,
        oldId,
        pipe.expectedKind === 'spectral' ? 1.55 : 0,
      )) ||
      !current()
    )
      return 'No se completó un nuevo latido con la escala ajustada. Repite la adquisición.';
  }
  return null;
}

function formatStripSuccess(
  cfg: StripPipelineConfig,
  res: Awaited<ReturnType<typeof runAutoSpectralVti>> | Awaited<ReturnType<typeof runAutoStripMeasure>>,
): string {
  if ('vtiCm' in res && !('target' in res)) {
    if (cfg.stripAction.kind === 'vti' && cfg.stripAction.id === 'mr-vti')
      return `IM: VTI ${res.vtiCm.toFixed(1)} cm · Vmáx ${res.vmaxMps.toFixed(2)} m/s.`;
    return cfg.stripAction.kind === 'vti' && cfg.stripAction.id === 'av-vti'
      ? `VAo: VTI ${res.vtiCm.toFixed(1)} cm · Vmáx ${res.vmaxMps.toFixed(2)} m/s · ΔPm ${res.meanGradientMmHg.toFixed(0)} mmHg.`
      : `VTI TSVI ${res.vtiCm.toFixed(1)} cm (Vmáx ${Math.round(res.vmaxMps * 100)} cm/s).`;
  }
  if (!('target' in res) || !res.ok) return 'Medición completada.';
  switch (res.target) {
    case 'mitral-inflow': {
      const parts = [`E ${Math.abs(res.e.velocityMps).toFixed(2)} m/s`];
      if (res.a) parts.push(`A ${Math.abs(res.a.velocityMps).toFixed(2)} m/s`);
      else parts.push('A sin pico separable');
      if (res.dt) parts.push(`TD ${Math.round(res.dt.dtMs)} ms`);
      return `Llenado mitral: ${parts.join(' · ')}.`;
    }
    case 'tdi-e-prime': {
      const site =
        cfg.stripAction.kind === 'strip' && cfg.stripAction.tdiSite === 'lateral'
          ? 'lateral'
          : 'septal';
      return `e′ ${site}: ${(Math.abs(res.ePrime.velocityMps) * 100).toFixed(1)} cm/s.`;
    }
    case 'rv-s-prime':
      return `S′ VD: ${(Math.abs(res.sPrime.velocityMps) * 100).toFixed(1)} cm/s.`;
    case 'rvot-at':
      return `TAc pulmonar: ${Math.round(res.atMs)} ms${res.atMs < 105 ? ' (<105 ms sugiere HTP)' : ''}.`;
    case 'lvot-peak-velocity':
      return 'Vmáx TSVI ' + Math.abs(res.vmax.velocityMps).toFixed(2) + ' m/s · gradiente pico ' + res.vmax.peakGradientMmHg.toFixed(0) + ' mmHg.';
    case 'tr-vmax': {
      const speed = Math.abs(res.vmax.velocityMps), rap = measuredRap();
      const pressure = rap === null ? 'PSVD pendiente de VCI en espiración e inspiración.' :
        `PSVD ${rvspFromTr(speed,rap).toFixed(0)} mmHg (PAD ${rap} mmHg).`;
      return `Vmáx IT: ${speed.toFixed(2)} m/s (ΔP ${res.vmax.peakGradientMmHg.toFixed(0)} mmHg). ${pressure}`;
    }
    case 'ar-pht': {
      const phtStr = res.pht ? ` · PHT ${Math.round(res.pht.phtMs)} ms` : ' · PHT no valorable. Busca una envolvente diastólica continua';
      return `IAo CW: Vmáx ${Math.abs(res.vmax.velocityMps).toFixed(2)} m/s${phtStr}.`;
    }
    case 'mitral-mean-gradient':
      return 'Gradiente medio transmitral ' + res.meanGradientMmHg.toFixed(1) + ' mmHg · ' + Math.round(60/res.rrS) + ' lpm.';
    case 'mitral-pht': {
      const phtStr = res.pht
        ? ` · PHT ${Math.round(res.pht.phtMs)} ms · AVM ${res.pht.mvaCm2.toFixed(2)} cm²`
        : '';
      const gradient = res.meanGradientMmHg === undefined ? '' : ' · ΔPm ' + res.meanGradientMmHg.toFixed(1) + ' mmHg';
      return `Llenado mitral · E ${Math.abs(res.e.velocityMps).toFixed(2)} m/s${gradient}${phtStr}.`;
    }
    case 'tapse':
      return `TAPSE: ${res.tapseCm.toFixed(2)} cm.`;
  }
}

/**
 * The CW diastole of the mean gradient also gives the PHT, and E in A4C. The runner saves them only across a stenotic
 * valve; elsewhere the gradient stands alone.
 */
async function addMitralPht(deps: OrchestratorDeps, current: () => boolean, message: string): Promise<string> {
  if (!current()) return message;
  const res = await deps.runAutoStripMeasure('mitral-pht', { current });
  if (!res.ok || res.target !== 'mitral-pht' || !res.pht) return message;
  return message.replace(/\.$/, '') + ` · PHT ${Math.round(res.pht.phtMs)} ms · AVM ${res.pht.mvaCm2.toFixed(2)} cm².`;
}

function measuredRap(): number | null {
  const hud = useHudStore.getState().hud;
  return measuredRightAtrialPressure(useSimStore.getState().measurements, hud?.acquisition)?.rapMmHg ?? null;
}

const trWindowNames: Record<TrWindow, string> = { apical: 'Apical', parasternal: 'Paraesternal' };

interface LvotWindowAcquisition {
  ray: GuidedPlacement;
  survey: LvotSurvey;
  peakMps: number | null;
  message: string;
}

/**
 * Initial CW sweep settings for dynamic LVOT obstruction: matches `scaleForRange`'s −0.78×
 * systolic baseline ratio (`[-5.07, +0.63]` m/s) so typical 3.6–4.3 m/s obstructive crests settle
 * on beat 1 without triggering a redundant rescale pass in `adaptStripForMeasurement`.
 */
export const LVOT_DYNAMIC_CW_START = {
  scaleMps: 2.85,
  baselineShiftMps: -2.22,
  wallFilterMps: 0.13,
} as const;

/** Polarity-aware initial CW settings for dynamic LVOT obstruction (respects `spectral.invert`). */
export function lvotDynamicCwStart(invert = false): {
  scaleMps: number;
  baselineShiftMps: number;
  wallFilterMps: number;
} {
  return {
    scaleMps: LVOT_DYNAMIC_CW_START.scaleMps,
    baselineShiftMps: invert
      ? -LVOT_DYNAMIC_CW_START.baselineShiftMps
      : LVOT_DYNAMIC_CW_START.baselineShiftMps,
    wallFilterMps: LVOT_DYNAMIC_CW_START.wallFilterMps,
  };
}

/**
 * Only reacquire an intermediate LVOT PW survey station when the current scale aliases AND a valid
 * non-aliased conventional PW scale exists (`setup.fits`); unachievable subaortic jets (e.g. 4 m/s SAM)
 * are already conclusively aliased without wasting an extra beat.
 */
export function shouldRescaleLvotPwStation(
  setup: { currentFits: boolean; fits: boolean } | null | undefined,
): boolean {
  return Boolean(setup && !setup.currentFits && setup.fits);
}

async function acquireLvotCw(
  ray: GuidedPlacement,
  token: AbortSignal,
  current: () => boolean,
  emit: (s: string) => void,
  minimumSpeed = 0,
  restoring = false,
) {
  if (!current()) return null;
  const state = useSimStore.getState();
  state.setModality('cw', ray);
  const placed = useSimStore.getState();
  if (placed.cursorThetaRad !== ray.cursorThetaRad || placed.gateDepthCm !== ray.gateDepthCm ||
      !(await waitForCompleteStripBeat('cw', 'spectral', false, token)) || !current())
    return null;
  const warning = !restoring && await adaptStripForMeasurement(
    STRIP_PIPELINES['lvot-peak-velocity']!,
    token,
    current,
    emit,
  );
  if (warning || !current()) return null;
  const valid = stripGuard(current);
  const read = async () => {
    const response = await frameBus.request({
      kind: 'autoMeasureStrip',
      target: 'lvot-peak-velocity',
      checkScale: true,
    }, token);
    return valid() && response?.kind === 'autoMeasureStrip'
      ? response.result
      : null;
  };
  // A sweep can start halfway through a beat. Retain the actual frozen strip only after its
  // complete, aligned crest is reproduced. Aortic or mitral contamination is already conclusive.
  for (let attempt = 0; attempt < 3 && current(); attempt++) {
    const result = await read();
    if (
      !result ||
      (!result.ok && (result.reason === 'mixed-lvot' || result.reason === 'no-dynamic-pattern'))
    )
      return result;
    if (result.ok) {
      if (!useSimStore.getState().frozen) state.toggleFreeze();
      if (!(await waitUntil(() => !!useHudStore.getState().hud?.frozen, 2200, token)) || !current())
        return null;
      const confirmed = await read();
      if (
        (confirmed?.ok &&
          confirmed.target === 'lvot-peak-velocity' &&
          Math.abs(confirmed.vmax.velocityMps) >= minimumSpeed) ||
        attempt === 2
      )
        return confirmed;
      if (useSimStore.getState().frozen) state.toggleFreeze();
    } else if (attempt === 2) return result;
    const h = useHudStore.getState().hud;
    if (
      !h ||
      !(await waitUntil(() => (useHudStore.getState().hud?.timeS ?? 0) >= h.timeS + h.rrS, 3500, token))
    )
      return null;
  }
  return null;
}

async function acquireLvotWindow(
  view: LvotView,
  token: AbortSignal,
  current: () => boolean,
  emit: (s: string) => void,
): Promise<LvotWindowAcquisition | null> {
  const state = useSimStore.getState();
  const name = view.toUpperCase();
  state.setModality('2d');
  emit(name + ' · preparando plano 2D…');
  if (!(await waitNextHudFrames(3, token)) || !current()) return null;
  const plan = await frameBus.request({ kind: 'lvotSurvey', view }, token);
  if (plan?.kind !== 'lvotSurvey' || !current()) return null;
  const aim = plan.aim,
    gates = aim.gates;
  const maxDepth = gates[2]!.depthCm + 1.5;
  state.setModality('color', {
    probe: clampProbe(aim.control), targetViewId: null,
    cursorThetaRad: aim.cwGate.thetaRad, gateDepthCm: aim.cwGate.depthCm,
    settings: useSimStore.getState().settings.depthCm < maxDepth
      ? { depthCm: Math.min(30, 2 * Math.ceil(maxDepth / 2)) } : undefined,
    colorBox: {
      boxRMinCm: gates[0]!.depthCm - 1.5, boxRMaxCm: maxDepth,
      boxThetaMinRad: -0.22, boxThetaMaxRad: 0.22,
    },
  });
  emit(name + ' · localizando el flujo subaórtico con color…');
  const colorReady = await waitUntil(
    () => {
      const h = useHudStore.getState().hud;
      return (
        !!h &&
        h.acquisition?.modality === 'color' &&
        sameAcquisitionPose(h.acquisition, useSimStore.getState()) &&
        h.phase >= h.acquisition.phaseMarks.ejectionStart &&
        h.phase <= h.acquisition.phaseMarks.ejectionEnd
      );
    },
    4000,
    token,
  );
  if (!colorReady || !current()) return null;

  const pw: LvotPwSample[] = [];
  const first = gates[0]!;
  state.setModality('pw', {
    probe: clampProbe(aim.pwControl), targetViewId: null,
    cursorThetaRad: first.thetaRad, gateDepthCm: first.depthCm,
    settings: { frequencyMHz: 1.5 },
    spectral: {
      gateLengthCm: 0.22, hprf: false, sweepSpeedMmPerS: 25, scaleMps: 1.0,
      baselineShiftMps: state.spectral.invert ? 0.5 : -0.5, wallFilterMps: 0.06,
    },
  });
  for (const {index:i,gate} of lvotSurveySequence(aim)) {
    if (i === 0 && pw[0]?.speedMps != null && !pw[0].aliased) continue;
    const label = name + ' · PW ' + LVOT_PW_LABELS[i] + ' (' + gate.depthCm.toFixed(1) + ' cm)';
    emit(label);
    if (!current()) return null;
    state.setCursor(gate.thetaRad, gate.depthCm);
    state.setSpectral({ gateLengthCm: 0.22, hprf: false, sweepSpeedMmPerS: 25 });
    const ready = await waitUntil(
      () => {
        const a = useHudStore.getState().hud?.acquisition;
        return (
          a?.modality === 'pw' &&
          Math.abs(a.gateDepthCm - gate.depthCm) < 0.05 &&
          Math.abs(a.cursorThetaRad - gate.thetaRad) < 0.005
        );
      },
      3500,
      token,
    );
    if (!ready || !(await waitForCompleteStripBeat('pw', 'spectral', false, token)) || !current())
      return null;
    const preScale = await frameBus.request({ kind: 'autoStripScale', target: 'lvot' }, token);
    if (!current()) return null;
    let rescaled = false;
    if (preScale?.kind === 'autoStripScale' && shouldRescaleLvotPwStation(preScale.setup)) {
      rescaled = true;
      await adaptStripForMeasurement(STRIP_PIPELINES['lvot-vti']!, token, current, () =>
        emit(label + ' · ajustando escala…'),
      );
      if (!current()) return null;
    }
    const acqId = useHudStore.getState().hud?.acquisition?.stripAcquisitionId;
    const scale = rescaled
      ? await frameBus.request({ kind: 'autoStripScale', target: 'lvot' }, token)
      : preScale;
    const trace = await frameBus.request({ kind: 'autoTraceBeat', outflow: 'lvot' }, token);
    if (
      !current() ||
      useHudStore.getState().hud?.acquisition?.stripAcquisitionId !== acqId ||
      trace?.kind !== 'autoTraceBeat'
    )
      return null;
    const folded =
      (scale?.kind === 'autoStripScale' && scale.setup?.currentFits === false) ||
      (!trace.result.ok && trace.result.reason === 'aliased');
    pw[i] = {
      depthCm: gate.depthCm,
      speedMps: !folded && trace.result.ok ? trace.result.vmaxMps : null,
      aliased: folded,
    };
  }
  emit(name + ' · buscando el pico tardío en CW…');
  const { settings, spectral, spectralByMode } = useSimStore.getState();
  const cw = await acquireLvotCw({
    probe: clampProbe(aim.control), targetViewId: null,
    cursorThetaRad: aim.cwGate.thetaRad, gateDepthCm: aim.cwGate.depthCm,
    settings: { frequencyMHz: Math.max(2.5, settings.frequencyMHz) },
    spectral: {
      sweepSpeedMmPerS: 25,
      ...((spectralByMode.cw?.scaleMps ?? 6) >= 5.5 ? lvotDynamicCwStart(spectral.invert) : {}),
    },
  }, token, current, emit);
  if (!current()) return null;
  const localised = pwShowsSubvalvularRise(pw);
  const peakMps =
    cw?.ok && cw.target === 'lvot-peak-velocity' && localised ? Math.abs(cw.vmax.velocityMps) : null;
  const message =
    peakMps !== null
      ? peakMps.toFixed(2) + ' m/s'
      : cw && !cw.ok
        ? cw.message.replace(/^Gradiente del TSVI no estimable\. /, '')
        : !localised
          ? 'El recorrido PW no localiza una aceleración subaórtica.'
          : 'No se obtuvo un latido CW interpretable.';
  return { ray: savedRay(useSimStore.getState(), null), survey: { view, pw }, peakMps, message };
}

async function compareLvotWindows(
  deps: OrchestratorDeps,
  token: AbortSignal,
  current: () => boolean,
  emit: (s: string) => void,
): Promise<OrchestratorResult> {
  useSimStore.getState().setPatient({ position: 'left-lateral', respiration: 'expiration' });
  const windows = ['a5c', 'a3c'] as const;
  const scans: Partial<Record<LvotView, LvotWindowAcquisition>> = {};
  const peaks: Record<LvotView, number | null> = { a5c: null, a3c: null };
  const observations: string[] = [];
  const cancelled = { ok: false, cancelled: true, message: 'Medición cancelada.' };
  for (const view of windows) {
    const scan = await acquireLvotWindow(view, token, current, emit);
    if (!current()) return cancelled;
    if (scan) scans[view] = scan;
    peaks[view] = scan?.peakMps ?? null;
    observations.push(view.toUpperCase() + ' · ' + (scan?.message ?? 'Adquisición incompleta.'));
  }
  // When the first window wins, its original strip is no longer on screen. Reacquire that
  // window and compare the two measured crests again before placing any caliper.
  let displayed: LvotView = 'a3c';
  for (let attempts = 0; attempts < 4; attempts++) {
    const other: LvotView = displayed === 'a5c' ? 'a3c' : 'a5c';
    const visible = peaks[displayed],
      alternate = peaks[other];
    if (visible !== null && (alternate === null || visible >= alternate)) {
      const survey = { ...scans[displayed]!.survey, windowPeaks: peaks };
      const result = await deps.runAutoStripMeasure('lvot-peak-velocity', {
        current: stripGuard(current),
        lvotSurvey: survey,
      });
      if (!result.ok) return { ok: false, message: result.message };
      return {
        ok: true,
        message:
          displayed.toUpperCase() +
          ' · ' +
          formatStripSuccess(STRIP_PIPELINES['lvot-peak-velocity']!, result),
      };
    }
    if (alternate === null)
      return { ok: false, message: 'Gradiente del TSVI no estimable. ' + observations.join(' ') };
    emit(other.toUpperCase() + ' · recuperando la cresta seleccionada…');
    const peak = await acquireLvotCw(scans[other]!.ray, token, current, emit, visible ?? 0, true);
    if (!current()) return cancelled;
    peaks[other] =
      peak?.ok && peak.target === 'lvot-peak-velocity' ? Math.abs(peak.vmax.velocityMps) : null;
    displayed = other;
  }
  return {
    ok: false,
    message: 'Gradiente del TSVI no estimable. La comparación entre ventanas no fue reproducible.',
  };
}

async function acquireTrWindow(
  window: TrWindow,
  beatsNeeded: number,
  token: AbortSignal,
  current: () => boolean,
  emit: (s: string) => void,
): Promise<TrWindowSeries | null> {
  const state = useSimStore.getState();
  const name = trWindowNames[window];
  emit(name + ' · localizando el chorro con color…');
  if (!current()) return null;
  state.setModality('2d');
  if (useSimStore.getState().frozen) useSimStore.getState().toggleFreeze();
  const fresh = await waitNextHudFrames(3, token, 3500);
  if (!fresh || !current()) return null;
  const plan = await frameBus.request({ kind: 'trWindow', window }, token);
  if (plan?.kind !== 'trWindow' || !current()) return null;
  const { control, depthCm } = plan.aim;
  state.setModality('color', {
    probe: clampProbe(control), targetViewId: null, cursorThetaRad: 0, gateDepthCm: depthCm,
    settings: state.settings.depthCm < depthCm + 1.5
      ? { depthCm: Math.min(30, Math.ceil((depthCm + 1.5) / 2) * 2) } : undefined,
    colorBox: {
      boxRMinCm: Math.max(1, depthCm - 2), boxRMaxCm: depthCm + 2.5,
      boxThetaMinRad: -0.18, boxThetaMaxRad: 0.18,
    },
  });
  const colourReady = await waitUntil(
    () => {
      const h = useHudStore.getState().hud,
        a = h?.acquisition;
      return (
        !!h &&
        a?.modality === 'color' &&
        sameAcquisitionPose(a, useSimStore.getState()) &&
        h.phase >= 0.17 &&
        h.phase <= 0.38
      );
    },
    4000,
    token,
  );
  if (!colourReady || !current()) return null;
  emit(name + ' · adquiriendo CW…');
  if (!current()) return null;
  state.setModality('cw', {
    probe: clampProbe(control), targetViewId: null, cursorThetaRad: 0, gateDepthCm: depthCm,
    spectral: { sweepSpeedMmPerS: 25 },
  });
  return sampleTrBeats(window, beatsNeeded, token, current, emit);
}

async function sampleTrBeats(
  window: TrWindow,
  beatsNeeded: number,
  token: AbortSignal,
  current: () => boolean,
  emit: (s: string) => void,
  restoring = false,
): Promise<TrWindowSeries | null> {
  const name = trWindowNames[window];
  if (!(await waitForCompleteStripBeat('cw', 'spectral', false, token)) || !current()) return null;
  const pipe = STRIP_PIPELINES['tr-vmax']!;
  if ((!restoring && await adaptStripForMeasurement(pipe, token, current, emit)) || !current()) return null;
  const valid = stripGuard(current);
  const start = useHudStore.getState().hud;
  if (!start) return null;
  const rr = Math.max(0.45, start.rrS);
  const beats: TrWindowSeries['beats'] = [];
  let lastTime = start.timeS;
  while (current() && lastTime - start.timeS < (beatsNeeded + 3) * rr) {
    const sample = await frameBus.request({
      kind: 'autoMeasureStrip',
      target: 'tr-vmax',
      checkScale: true,
    }, token);
    if (!valid()) return null;
    if (sample?.kind === 'autoMeasureStrip' && sample.result.ok && sample.result.target === 'tr-vmax') {
      const peak = sample.result;
      if (peak.beatIndex > (beats.at(-1)?.beatIndex ?? -1)) {
        beats.push({ beatIndex: peak.beatIndex, speedMps: Math.abs(peak.vmax.velocityMps) });
        emit(name + ' · ' + beats.length + '/' + beatsNeeded + ' latidos');
        if (beats.length === beatsNeeded) return { window, beats };
      }
    }
    if (!beats.length && lastTime - start.timeS > 2 * rr) break;
    const advanced = await waitUntil(
      () => (useHudStore.getState().hud?.timeS ?? 0) >= lastTime + 0.35 * rr,
      2500,
      token,
    );
    if (!advanced) break;
    lastTime = useHudStore.getState().hud!.timeS;
  }
  return null;
}

async function compareTrWindows(
  deps: OrchestratorDeps,
  token: AbortSignal,
  current: () => boolean,
  emit: (s: string) => void,
): Promise<OrchestratorResult> {
  const cancelled = { ok: false, cancelled: true, message: 'Medición cancelada.' };
  if (measuredRap() === null) await acquireIvc(deps, token, current, emit);
  if (!current()) return cancelled;
  const state = useSimStore.getState();
  state.setPatient({ position: 'left-lateral', respiration: 'expiration' });
  const count = loadCaseById(state.caseId).rhythm.type === 'atrial-fibrillation' ? 5 : 3;
  const means: Record<TrWindow, number | null> = { apical: null, parasternal: null };
  let best: TrWindowSeries | null = null;
  let winningRay: GuidedPlacement | undefined;
  for (const window of ['apical', 'parasternal'] as const) {
    const series = await acquireTrWindow(window, count, token, current, emit);
    if (!current()) return cancelled;
    if (!series) continue;
    const mean = series.beats.reduce((sum, b) => sum + b.speedMps, 0) / series.beats.length;
    means[window] = mean;
    if (!best || mean > means[best.window]!) {
      best = series;
      winningRay = savedRay(useSimStore.getState(), null);
    }
  }
  const label = (window: TrWindow) =>
    trWindowNames[window] +
    ' ' +
    (means[window] === null ? 'no estimable' : means[window]!.toFixed(2) + ' m/s');
  const summary = label('apical') + ' · ' + label('parasternal') + '.';
  if (!best || !winningRay) return { ok: false, message: 'PSVD no estimable. ' + summary };
  if (best.window === 'apical') {
    emit('Recuperando la cresta en la ventana apical…');
    if (!current()) return cancelled;
    state.setModality('cw', winningRay);
    if (!(await sampleTrBeats('apical', 1, token, current, emit, true)))
      return current() ? { ok: false, message: 'No se pudo reproducir la cresta en la ventana apical. ' + summary } : cancelled;
  }
  if (!current()) return cancelled;
  const result = await deps.runAutoStripMeasure('tr-vmax', {
    current: stripGuard(current),
    trComparison: { ...best, windows: means },
  });
  if (!result.ok) return { ok: false, message: result.message };
  const speed = means[best.window]!,
    rap = measuredRap();
  const pressure =
    rap === null
      ? 'PSVD pendiente de VCI espiratoria e inspiratoria.'
      : 'PSVD ' + rvspFromTr(speed, rap).toFixed(0) + ' mmHg (PAD ' + rap + ' mmHg).';
  return {
    ok: true,
    message:
      summary +
      ' Vmáx IT ' +
      speed.toFixed(2) +
      ' m/s (' +
      trWindowNames[best.window].toLowerCase() +
      ', media de ' +
      count +
      ' latidos). ' +
      pressure,
  };
}

async function acquireIvc(
  deps: OrchestratorDeps, token: AbortSignal, current: () => boolean, emit: (message: string) => void,
): Promise<OrchestratorResult> {
  const readyExp = await ensureViewReady(
    'subcostal-ivc',
    'subcostal-supine',
    'expiration',
    { needsFullBeat: false, desiredPhase: 'any' },
    token,
    emit,
  );
  if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
  if (!readyExp) {
    return { ok: false, message: 'No se pudo estabilizar la vista subcostal VCI en espiración.' };
  }

  if (!(await frameLinearMeasurement(token, current, emit))) return {ok:false, message:'No se pudo completar la adquisición de la vena cava.'};
  emit('Midiendo el diámetro espiratorio en cine…');
  if (!(await acquireFramedBeat(token, 'expiration')) || !current())
    return { ok: false, message: 'No se completó el cine de la VCI en espiración.' };
  const expRes = await deps.runAutoIvc(true, current);
  if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
  if (!expRes.ok) return { ok: false, message: expRes.message };

  // Switch live to inspiratory sniff so IVC collapses, wait a few frames, and measure again
  emit('Simulando olfateo (inspiración)…');
  const cur = useSimStore.getState();
  if (cur.frozen) cur.toggleFreeze();
  useSimStore.getState().setPatient({ position: 'subcostal-supine', respiration: 'inspiration' });
  const inspSettled = await acquireFramedBeat(token, 'inspiration');
  if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
  if (!inspSettled) {
    return {
      ok: true,
      message: `VCI espiración: ${expRes.valueCm.toFixed(2)} cm (no se completó inspiración).`,
    };
  }

  emit('Midiendo colapso inspiratorio…');
  const inspRes = await deps.runAutoIvc(true, current);
  if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
  if (!inspRes.ok) {
    return {
      ok: true,
      message: `VCI espiración: ${expRes.valueCm.toFixed(2)} cm (${inspRes.message})`,
    };
  }

  const collapsePct =
    expRes.valueCm > 0 ? Math.max(0, (1 - inspRes.valueCm / expRes.valueCm) * 100) : 0;
  return {
    ok: true,
    message: `VCI: ${expRes.valueCm.toFixed(2)} → ${inspRes.valueCm.toFixed(2)} cm (colapso ${collapsePct.toFixed(0)} %).`,
  };
}

/**
 * Execute ANY clinical auto-measurement in 1 click:
 * - Cleanly deactivates conflicting tools, modes, and overlays.
 * - In Practice / Guided mode (`presetsEnabled`): switches posture, moves smoothly to the canonical
 *   window, activates the exact Doppler/M-mode modality when required, waits event-driven for 1 full
 *   cardiac cycle, freezes, and runs the pure-signal measurement engine.
 * - In Exam mode (`!presetsEnabled`): NEVER moves the probe, NEVER changes view/posture/modality —
 *   measures strictly over whatever the student manually acquired.
 */
export async function runGuidedAutoMeasure(
  actionId: AutoMeasureActionId,
  onProgress?: (p: OrchestratorProgress | null) => void,
  deps: OrchestratorDeps = DEFAULT_DEPS,
  source: AutoMeasureSource = 'preset',
): Promise<OrchestratorResult> {
  const st0 = useSimStore.getState();
  if (examClosed(st0)) {
    return { ok: false, message: 'El examen ha finalizado.' };
  }
  if (st0.ui.screen !== 'simulator') {
    return { ok: false, cancelled: true, message: 'Medición cancelada.' };
  }

  const spec = AUTO_MEASURE_SPECS[actionId];
  const presetsEnabled = modePolicy(st0.mode).presetsEnabled;
  const hud0 = useHudStore.getState().hud;
  const reuseLive = presetsEnabled && source === 'preset' && readyLiveStrip(spec, hud0, st0);
  const blindVti = showsExamNotice(st0) && isAutoVtiAction(actionId);
  // ExamAutoRow operates on the learner's strip. Keep its sweep and scale even if
  // auto-scale recommends a different one, without matching any recognised view.
  const frozenInPlace = source === 'frozen-in-place' || reuseLive || (blindVti && st0.frozen);
  if (source === 'frozen-in-place' &&
      (!presetsEnabled || !st0.frozen || !acquiredForStudy(hud0, st0) || !hud0.frozen ||
       !matchesAcquisition(spec, hud0, true))) {
    return { ok: false, message: 'La imagen congelada no corresponde a esta medición.' };
  }

  cancelGuidedAutoMeasure();
  const token = active.signal;
  const emit = (phaseLabel: string) => {
    if (!isCancelled(token)) {
      const next: OrchestratorProgress = { actionId, phaseLabel: blindVti ? 'Analizando la tira…' : phaseLabel };
      emitProgress(next);
      onProgress?.(next);
    }
  };

  prepareCleanAcquisition();
  let heldFrame = hud0;
  const current = () => {
    const st = useSimStore.getState();
    const hud = useHudStore.getState().hud;
    return (
      !isCancelled(token) &&
      (!frozenInPlace || (st.frozen && !!hud?.frozen && hud.frameId === heldFrame?.frameId &&
        hud.strip.acquisitionId === heldFrame.strip.acquisitionId && hud.strip.headTimeS === heldFrame.strip.headTimeS)) &&
      st.sessionEpoch === st0.sessionEpoch &&
      st.mode === st0.mode &&
      st.examFinished === st0.examFinished &&
      st.anatomy === st0.anatomy &&
      st.ui.screen === 'simulator'
    );
  };

  try {
    unsubGuard = useSimStore.subscribe((st) => {
      if (
        !isCancelled(token) &&
        (st.sessionEpoch !== st0.sessionEpoch ||
          st.mode !== st0.mode ||
          st.examFinished !== st0.examFinished ||
          st.anatomy !== st0.anatomy ||
          st.ui.screen !== 'simulator')
      ) {
        cancelGuidedAutoMeasure();
      }
    });
    emit(`Preparando ${spec.shortLabel}…`);
    if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
    if (reuseLive) {
      st0.toggleFreeze();
      const settled = await waitUntil(() => !!useHudStore.getState().hud?.frozen, 3000, token);
      heldFrame = useHudStore.getState().hud;
      if (!settled || !current() || !acquiredForStudy(heldFrame, st0) ||
          heldFrame.strip.acquisitionId !== hud0?.strip.acquisitionId || !matchesAcquisition(spec, heldFrame, true))
        return { ok: false, cancelled: isCancelled(token), message: 'La tira cambió al congelar. Repite la medición.' };
    }
    const borderHint = (...frames: { borderContrast?: { qualityHint: string | null } | null }[]) => {
      if (st0.mode === 'exam') return '';
      const hint = frames.find(frame => frame?.borderContrast?.qualityHint)?.borderContrast?.qualityHint;
      return hint ? ' ' + hint : '';
    };
    // Exam mode, or the learner's own image: measure the acquired frame/strip — zero navigation or auto-gating.
    if (!presetsEnabled || source !== 'preset' || reuseLive) {
      emit('Analizando imagen actual…');
      if (actionId === 'plax-all') {
        const res = await deps.runAutoPlax(current);
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        return res.ok
          ? { ok: true, message: `PLAX: ${res.calipers.length} dimensiones medidas.${pendingPlaxDimensions(res)}` }
          : { ok: false, message: res.message };
      }
      if (actionId === 'lv-a4c' || actionId === 'lv-a2c') {
        const res = await deps.runAutoChamberVolume('lv', current, actionId === 'lv-a2c' ? 'a2c' : undefined);
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        return res.ok
          ? { ok: true, message: `VI trazado (FEVI ${res.efPct.toFixed(0)} %).` + borderHint(res.ed, res.es) }
          : { ok: false, message: examChamberWarning(res.reason, res.message) };
      }
      if (actionId === 'la-a4c' || actionId === 'la-a2c') {
        const res = await deps.runAutoLaVolume(current);
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        return res.ok
          ? { ok: true, message: `AI: ${formatAtrialSize(res.areaCm2, res.volumeMl)}.` + borderHint(res) }
          : { ok: false, message: examChamberWarning(res.reason, res.message) };
      }
      if (actionId === 'ra-area') {
        const res = await deps.runAutoRaArea(current);
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        return res.ok ? { ok: true, message: `Área AD ${res.areaCm2.toFixed(1)} cm².` + borderHint(res) }
          : { ok: false, message: examChamberWarning(res.reason, res.message) };
      }
      if (actionId === 'rv-2d') {
        const res = await deps.runAutoChamberVolume('rv', current);
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        return res.ok
          ? { ok: true, message: rvAreaSummary(res) + borderHint(res.ed, res.es) }
          : { ok: false, message: examChamberWarning(res.reason, res.message) };
      }
      if (actionId === 'ivc-full') {
        const res = await deps.runAutoIvc(false, current);
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        return res.ok
          ? { ok: true, message: `VCI medida: ${res.valueCm.toFixed(2)} cm.` }
          : { ok: false, message: res.message };
      }
      const pipe = STRIP_PIPELINES[actionId]!;
      if (actionId === 'lvot-peak-velocity' || actionId === 'mitral-mean-gradient') {
        const r = await deps.runAutoStripMeasure(actionId, { current });
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        if (!r.ok) return {ok:false, message:r.message};
        const message = formatStripSuccess(pipe, r);
        const finalMessage = actionId === 'mitral-mean-gradient' ? await addMitralPht(deps, current, message) : message;
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        return { ok: true, message: finalMessage };
      }
      const live = useSimStore.getState();
      if (live.modality === pipe.expectedModality && !live.frozen) {
        await waitForCompleteStripBeat(pipe.expectedModality, pipe.expectedKind, pipe.needsDiastole, token);
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
      }
      const warning = await adaptStripForMeasurement(pipe, token, current, emit, frozenInPlace);
      if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
      if (!current()) return { ok: false, message: 'La adquisición cambió. Repite la medición.' };
      if (warning) return {ok:false, message:warning};
      if (pipe.stripAction.kind === 'vti') {
        const res = await deps.runAutoSpectralVti(pipe.stripAction.id, current);
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        return res.ok
          ? { ok: true, message: formatStripSuccess(pipe, res) }
          : { ok: false, message: res.message };
      }
      const siteCurrent = () => current() && (!presetsEnabled || pipe.expectedModality !== 'tdi' ||
        matchesAcquisition(spec, useHudStore.getState().hud, true));
      if (!siteCurrent()) return { ok: false, message: 'La muestra adquirida no corresponde al sitio solicitado.' };
      const res = await deps.runAutoStripMeasure(
        pipe.stripAction.target,
        { ...(pipe.stripAction.tdiSite ? { tdiSite: pipe.stripAction.tdiSite } : {}), current: siteCurrent },
      );
      if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
      return res.ok
        ? { ok: true, message: formatStripSuccess(pipe, res) }
        : { ok: false, message: res.message };
    }

    // ---- Practice / Guided 1-click pipelines ----

    // 1. Subcostal IVC full expiratory + inspiratory sniff collapse workflow
    if (actionId === 'ivc-full') return await acquireIvc(deps, token, current, emit);
    if (actionId === 'lvot-peak-velocity') return await compareLvotWindows(deps, token, current, emit);
    if (actionId === 'tr-vmax') return await compareTrWindows(deps, token, current, emit);

    // 2. Pure-2D full-beat pipelines (PLAX, LV Simpson, LA Volume, RV 2D + basal)
    if (
      actionId === 'plax-all' ||
      actionId === 'lv-a4c' ||
      actionId === 'lv-a2c' ||
      actionId === 'la-a4c' ||
      actionId === 'la-a2c' ||
      actionId === 'ra-area' || actionId === 'rv-2d'
    ) {
      const ready = await ensureViewReady(
        spec.targetViewId,
        spec.posture,
        'expiration',
        { needsFullBeat: true, actionId },
        token,
        emit,
      );
      if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
      if (!ready) {
        return {
          ok: false,
          message: `No se pudo estabilizar ${viewLabel(spec.targetViewId)} en 2D.`,
        };
      }

      emit(`Midiendo ${spec.shortLabel}…`);
      if (actionId === 'plax-all') {
        if (!(await frameLinearMeasurement(token, current, emit))) return {ok:false, message:'No se completó el cine para medir en PLAX.'};
        const canWiden = useSimStore.getState().settings.sectorDeg < 100;
        const preview = () => deps.runAutoPlax(current, 'preview');
        let res = await preview();
        if (!res.ok && res.reason === 'incomplete-cycle' && current()) {
          emit('Adquiriendo TD y TS del mismo latido en PLAX…');
          if (await acquireFramedBeat(token, undefined, 1.7) && current()) res = await preview();
        }
        if (res.ok && res.aorticRootClipped && canWiden && current()) {
          emit('Ampliando el sector para incluir las paredes de la raíz aórtica…');
          useSimStore.getState().setSettings({ sectorDeg: 100 });
          if (!(await acquireFramedBeat(token, undefined, 1.7)) || !current()) {
            return { ok: false, message: 'Adquiere un latido con las dos paredes de la raíz visibles y repite la medición.' };
          }
          res = await preview();
        }
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        if (!res.ok) return { ok: false, message: res.message };
        if (res.aorticRootClipSide) {
          const framed = await recoverGuidedPlaxRoot(res, current, () => acquireFramedBeat(token, undefined, 1.7), preview, emit);
          if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
          if (!framed || !current()) return { ok: false, message: 'La sonda se movió durante el encuadre de PLAX.' };
          if (!framed.ok) return { ok: false, message: framed.message };
          res = framed;
        }
        const peers = await acquireGuidedPlaxSweep(res, current, () => acquireFramedBeat(token, undefined, 2.2), preview, emit);
        if (!current() || !peers) return {ok:false, message:'El barrido PLAX se interrumpió. Repite con la sonda estable.'};
        res = await deps.runAutoPlax(current, {peers});
        if (!res.ok) return {ok:false, message:res.message};
        const byId = new Map(res.calipers.map((c) => [c.measurementId, c.valueCm]));
        const parts: string[] = [];
        if (byId.has('lv-edd')) parts.push(`DTDVI ${byId.get('lv-edd')!.toFixed(1)}`);
        if (byId.has('lv-esd')) parts.push(`DTSVI ${byId.get('lv-esd')!.toFixed(1)}`);
        if (byId.has('lvot-diameter')) parts.push(`TSVI ${byId.get('lvot-diameter')!.toFixed(2)} cm`);
        return {
          ok: true,
          message: `PLAX: ${res.calipers.length} medidas${parts.length ? ' (' + parts.join(' · ') + ')' : ''}.${pendingPlaxDimensions(res)}`,
        };
      }
      if (actionId === 'lv-a4c' || actionId === 'lv-a2c') {
        const view = actionId === 'lv-a4c' ? 'a4c' : 'a2c';
        const res = await measureFramedChamber(() => deps.runAutoChamberVolume('lv', current, view), token, emit);
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        if (!res.ok) return { ok: false, message: res.message };
        return {
          ok: true,
          message: `VI ${actionId === 'lv-a4c' ? 'A4C' : 'A2C'}: FEVI ${res.efPct.toFixed(0)} % (VTD ${res.ed.volumeMl.toFixed(0)} / VTS ${res.es.volumeMl.toFixed(0)} mL).` + borderHint(res.ed, res.es),
        };
      }
      if (actionId === 'la-a4c' || actionId === 'la-a2c') {
        // The LV presets foreshorten the LA (biplane LAVI 8–25 % low): measure in an LA-focused plane of the same view.
        // Without a frame bus to aim it (unit tests), the plane held is measured.
        const aim = await frameBus.request({ kind: 'canonicalControl', viewId: spec.targetViewId, focus: 'la' }, token);
        if (!current()) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        const focused = aim?.kind === 'canonicalControl' ? clampProbe(aim.control) : null;
        if (focused) oneClickAim = { pose: focused, focus: 'la' };
        if (focused && !sameCineProbePosition(useSimStore.getState().probe, focused, true)) {
          placeAppProbe(focused, [spec.targetViewId]);
          emit('Adquiriendo un latido enfocado en la AI…');
          if (!(await acquireFramedBeat(token)) || !current()) return { ok: false, message: 'Adquiere otro latido con la sonda estable.' };
        }
        const res = await measureFramedChamber(() => deps.runAutoLaVolume(current), token, emit);
        if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        if (!res.ok) return { ok: false, message: res.message };
        return {
          ok: true,
          message: `AI ${actionId === 'la-a4c' ? 'A4C' : 'A2C'}: ${formatAtrialSize(res.areaCm2, res.volumeMl)}.` + borderHint(res),
        };
      }
      if (actionId === 'ra-area') {
        const aim = await frameBus.request({ kind: 'canonicalControl', viewId: 'rv-focused', focus: 'ra' }, token);
        if (aim?.kind !== 'canonicalControl' || !current()) return { ok: false, message: 'No se pudo enfocar la AD.' };
        const focused = clampProbe(aim.control);
        oneClickAim = { pose: focused, focus: 'ra' };
        placeAppProbe(focused, ['rv-focused']);
        emit('Adquiriendo un latido enfocado en la AD…');
        if (!(await acquireFramedBeat(token)) || !current()) return { ok: false, message: 'Adquiere otro latido con la sonda estable.' };
        const res = await measureFramedChamber(() => deps.runAutoRaArea(current), token, emit);
        return res.ok ? { ok: true, message: `Área AD ${res.areaCm2.toFixed(1)} cm².` + borderHint(res) } : { ok: false, message: res.message };
      }
      const res = await measureFramedChamber(() => deps.runAutoChamberVolume('rv', current, 'rv-focused'), token, emit);
      if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
      if (!res.ok) return { ok: false, message: res.message };
      return {
        ok: true,
        message: rvAreaSummary(res) + borderHint(res.ed, res.es),
      };
    }

    // 3. Doppler & M-mode 1-click pipelines: 2D target view -> auto gate/cursor + modality -> 1 full beat -> auto measure
    const pipe = STRIP_PIPELINES[actionId]!;
    if (pipe.expectedModality === 'm-mode' && !st0.frozen && st0.anatomicalMmode.enabled) {
      st0.setAnatomicalMmode({ enabled: false });
    }
    let viewId = spec.targetViewId;
    if (actionId === 'mitral-mean-gradient') {
      // An A3C preset moves asynchronously. The last HUD can still show the previous
      // patient or an intermediate plane while the user has already opened Medir.
      if (st0.frozen) st0.toggleFreeze();
      let stableFrom: number | undefined;
      const settled = await waitUntil(() => {
        const state = useSimStore.getState(), h = useHudStore.getState().hud;
        const a = h?.acquisition;
        if (!h || h.frozen || !a || a.caseId !== st0.caseId || a.sessionEpoch !== st0.sessionEpoch ||
            state.presetAnim || !sameCineProbePosition(a.probe, state.probe) ||
            (h.view?.probe && !sameCineProbePosition(h.view.probe, state.probe))) {
          stableFrom = undefined;
          return false;
        }
        stableFrom ??= h.frameId;
        return h.frameId >= stableFrom + 3;
      }, 8500, token);
      if (!settled || !current()) return { ok: false, message: 'Espera a que se estabilice la ventana apical.' };
      const acquiredView = useHudStore.getState().hud?.view?.bestViewId;
      if (acquiredView === 'a3c' || (acquiredView !== 'a4c' && st0.targetViewId === 'a3c')) viewId = 'a3c';
    }
    let selectedPwGate: AutoLvotGateSuccess | undefined;
    let selectedCw: GuidedPlacement | undefined;
    const ready2d = await ensureViewReady(
      viewId,
      spec.posture,
      'expiration',
      {
        aorticCw: actionId === 'ar-pht' || actionId === 'av-vti' ? ray => { selectedCw = ray; } : undefined,
        rvotPw: actionId === 'rvot-at',
        lvotPw: actionId === 'lvot-vti' ? gate => { selectedPwGate = gate; } : undefined,
        needsFullBeat: ['mitral-ea', 'tdi-septal', 'tdi-lateral', 'rv-s-prime', 'tapse'].includes(actionId),
        desiredPhase: pipe.desired2dPhase, actionId,
      },
      token,
      emit,
    );
    if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
    if (!ready2d) {
      return {
        ok: false,
        message: actionId === 'lvot-vti' ? 'No se identificó una muestra subaórtica estable en el cine de A5C ni de A3C. Revisa la ventana y la profundidad.' : actionId === 'av-vti' || actionId === 'ar-pht' ? 'No se identificó una eyección transaórtica alineada en A5C ni A3C.' : `No se pudo estabilizar ${viewLabel(viewId)} para colocar el cursor.`,
      };
    }

    emit(pipe.placingLabel);
    if (!current()) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
    if (pipe.expectedModality === 'm-mode' && useSimStore.getState().anatomicalMmode.enabled) {
      useSimStore.getState().setAnatomicalMmode({ enabled: false });
    }
    if (actionId === 'mitral-mean-gradient') {
      const st = useSimStore.getState();
      // Centre the colour box on the anatomical tips. Only the subsequent colour survey selects a CW line.
      const planned = await frameBus.request({kind: 'autoDopplerTarget', target: 'mitral-inflow'}, token);
      if (!current()) return {ok: false, cancelled: true, message: 'Medición cancelada.'};
      if (planned?.kind !== 'autoDopplerTarget' || !planned.result.ok)
        return {ok: false, message: planned?.kind === 'autoDopplerTarget' && !planned.result.ok ? planned.result.message : 'No se identificó el plano mitral en 2D. Repite en A4C.'};
      const {thetaRad, rCm} = planned.result;
      st.setModality('color', {
        cursorThetaRad: thetaRad, gateDepthCm: rCm,
        colorBox: {
          boxRMinCm: Math.max(1, rCm - 3), boxRMaxCm: rCm + 2,
          boxThetaMinRad: thetaRad - 0.18, boxThetaMaxRad: thetaRad + 0.18,
        },
      });
      const colorReady = await waitUntil(() => {
        const h = useHudStore.getState().hud, a = h?.acquisition;
        return !!h && h.view?.bestViewId === viewId && a?.modality === 'color' && sameAcquisitionPose(a, useSimStore.getState()) &&
          h.phase >= a.phaseMarks.mitralOpen && h.phase < a.phaseMarks.eEnd;
      }, 5000, token);
      if (!colorReady || !current()) return {ok:false, message:'Falta una toma en color del llenado mitral.'};
    }
    const place = async () => {
      if (selectedCw?.probe) {
        // Solving again on another beat can change the gate even on the same plane.
        oneClickAim = { pose: selectedCw.probe, focus: aimFocusForAction(actionId) };
        useSimStore.getState().setModality('cw', selectedCw);
        return { ok: true, thetaRad: selectedCw.cursorThetaRad, rCm: selectedCw.gateDepthCm } as const;
      }
      // The diastolic mitral target deliberately avoids reverse flow. Use the scanner's
      // existing A4C mitral CW ray here and let the strip alone confirm the systolic jet.
      if (actionId === 'mr-cw') {
        const preset = await frameBus.request({ kind: 'canonicalControl', viewId }, token);
        if (!current() || preset?.kind !== 'canonicalControl')
          return { ok: false, reason: 'no-frame', message: 'No se identificó el plano mitral en 2D. Repite en A4C.' } as const;
        const probe = clampProbe(preset.mitralCw?.control ?? preset.control);
        const st = useSimStore.getState();
        const ray = preset.mitralCw ?? a4cCwValveCursor('mitral', st.settings.depthCm);
        oneClickAim = { pose: probe, focus: 'mr' };
        st.setModality('cw', {
          probe, targetViewId: viewId, cursorThetaRad: ray.cursorThetaRad, gateDepthCm: ray.gateDepthCm,
          spectral: {
            scaleMps: 5, baselineShiftMps: st.spectral.invert ? 2.5 : -2.5,
            wallFilterMps: 0.2, sweepSpeedMmPerS: 50,
          },
        });
        return { ok: true, thetaRad: ray.cursorThetaRad, rCm: ray.gateDepthCm } as const;
      }
      return pipe.dopplerTarget === 'lvot'
        ? deps.runAutoLvotGate(true, false, selectedPwGate, current, token)
        : deps.runAutoDopplerTarget(pipe.dopplerTarget, false, false, current, token);
    };
    let gateRes = await place();
    while (
      !gateRes.ok &&
      ['lvot-not-visible', 'structure-not-visible'].includes(gateRes.reason) &&
      current()
    ) {
      const s = useSimStore.getState();
      // Avoid chasing an off-axis target. A deeper acquisition helps when the current view ends in a chamber.
      const frame = useHudStore.getState().hud;
      if (!frame || !chamberAtFarEdge(frame) || s.settings.depthCm >= 30) break;
      const depthCm = Math.min(30, s.settings.depthCm + 2);
      emit('Ampliando la profundidad a ' + depthCm + ' cm para localizar la muestra…');
      s.setSettings({ depthCm });
      if (s.frozen) useSimStore.getState().toggleFreeze();
      if (!(await acquireFramedBeat(token)) || !current()) break;
      gateRes = await place();
    }
    if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
    if (!gateRes.ok) return { ok: false, message: gateRes.message };

    const changed = { ok: false, message: 'La muestra adquirida no corresponde al sitio solicitado. Repite la medición.' } as const;
    let requested = useSimStore.getState();
    if (requested.modality !== pipe.expectedModality || !onRay(requested, gateRes)) return changed;
    emit(pipe.capturingLabel);
    const beatReady = await waitForCompleteStripBeat(
      pipe.expectedModality,
      pipe.expectedKind,
      pipe.needsDiastole,
      token,
    );
    if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
    if (!beatReady) {
      return { ok: false, message: 'No se completó un latido en la tira. Intenta de nuevo.' };
    }

    if (!settledStrip(useHudStore.getState().hud, requested) || !stripGuard(current, spec)()) return changed;
    // The winning CW window has already been calibrated on its verified spectrum.
    let warning = selectedCw ? null : await adaptStripForMeasurement(pipe, token, current, emit);
    const action = pipe.stripAction;
    const measure = async () => {
      const valid = stripGuard(current, spec);
      const a = useHudStore.getState().hud?.acquisition;
      if (!valid() || !a || !sameCineProbePosition(a.probe, requested.probe, true) ||
          !onRay(a, { thetaRad: requested.cursorThetaRad, rCm: requested.gateDepthCm }))
        return { ...changed, reason: 'no-frame' } as const;
      return action.kind === 'vti'
        ? deps.runAutoSpectralVti(action.id, valid)
        : deps.runAutoStripMeasure(action.target, { tdiSite: action.tdiSite, current: valid });
    };
    const capture = async () => {
      emit(`Midiendo ${spec.shortLabel}…`);
      return measure();
    };
    let mRes = warning ? null : await capture();
    if (
      actionId === 'lvot-vti' &&
      current() &&
      (warning === PW_RANGE_WARNING || (mRes && !mRes.ok && mRes.reason === 'aliased'))
    ) {
      // A folded distal spectrum in an obstructed tract cannot supply a VTI. Pull back
      // only after observing it, re-image the same plane and acquire a new PW beat.
      emit('El PW presenta aliasing. Buscando una muestra más proximal…');
      const distal = useSimStore.getState();
      const distalView = distal.targetViewId === 'a3c' ? 'a3c' : 'a5c';
      const otherView = distalView === 'a5c' ? 'a3c' : 'a5c';
      const obstructed = loadCaseById(distal.caseId).anatomy.mitral.samSeverity > 0;
      const previous = { probe: distal.probe, thetaRad: distal.cursorThetaRad, rCm: distal.gateDepthCm };
      let sampledProximal = false;
      for (const view of [distalView, otherView]) {
        useSimStore.getState().setModality('2d');
        let nextGate: AutoLvotGateSuccess | undefined;
        if (obstructed || view === otherView) {
          nextGate = (await acquireLvotPwWindow(view, token, emit, true, previous)) ?? undefined;
        } else if (!(await acquireFramedBeat(token, 'expiration', 1.4))) break;
        if (!current()) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        if ((obstructed || view === otherView) && !nextGate) continue;
        const proximal = await deps.runAutoLvotGate(true, true, nextGate, current, token);
        if (!current()) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
        if (!proximal.ok) continue;
        requested = useSimStore.getState();
        if (!onRay(requested, proximal)) return changed;
        sampledProximal = true;
        selectedPwGate = proximal;
        if (!(await waitForCompleteStripBeat('pw', 'spectral', false, token)) || !current())
          return { ok: false, message: 'No se completó el latido con la muestra proximal.' };
        warning = await adaptStripForMeasurement(pipe, token, current, emit);
        mRes = warning ? null : await capture();
        if (warning !== PW_RANGE_WARNING && !(mRes && !mRes.ok && mRes.reason === 'aliased')) break;
      }
      if (!current()) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
      if (!sampledProximal || useSimStore.getState().modality === '2d') {
        distal.setModality('pw', savedRay(distal, distalView));
        return {
          ok: false,
          message:
            'PW con aliasing. No se obtuvo una muestra proximal interpretable en las ventanas apicales.',
        };
      }
    }
    if (warning || !mRes) return { ok: false, message: warning ?? 'No se obtuvo un espectro medible.' };
    // The sweep head can divide the last beat even when the HUD saw both endpoints.
    // Reacquire once so the strip detector gets a contiguous beat on one side of the head.
    if (!mRes.ok && mRes.reason === 'incomplete-beat' && current()) {
      const live = useSimStore.getState();
      if (live.frozen) live.toggleFreeze();
      emit(pipe.capturingLabel);
      if (await waitForCompleteStripBeat(pipe.expectedModality, pipe.expectedKind, pipe.needsDiastole, token) && current())
        mRes = await measure();
    }
    if (isCancelled(token)) return { ok: false, cancelled: true, message: 'Medición cancelada.' };
    if (!mRes.ok) return { ok: false, message: mRes.message };
    const site = selectedPwGate
      ? ' Muestra de 3 mm a ' +
        selectedPwGate.distToAvCm.toLocaleString('es', { maximumFractionDigits: 1 }) +
        ' cm bajo el anillo aórtico' +
        (selectedPwGate.ejection?.beforeObstruction ? ', antes de la aceleración subaórtica.' :
          selectedPwGate.distToAvCm > 1.02 ? ' tras retirar la muestra por aliasing.' : '.')
      : '';
    const message = formatStripSuccess(pipe, mRes) + site;
    return { ok: true, message: actionId === 'mitral-mean-gradient' ? await addMitralPht(deps, current, message) : message };
  } catch (e: unknown) {
    return {
      ok: false,
      message: e instanceof Error ? e.message : 'Error durante la automedición.',
    };
  } finally {
    if (!isCancelled(token)) {
      cancelPreset?.();
      cancelPreset = null;
      unsubGuard?.();
      unsubGuard = null;
      emitProgress(null);
      onProgress?.(null);
    }
  }
}
