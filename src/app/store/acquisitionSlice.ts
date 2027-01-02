import { PISA, PISA_TARGETS, pisaDirection, pisaEligible, pisaTargetFor, type PisaTarget } from '@/clinical/pisa';
/**
 * Anatomical 2D A5C framing tilt offset (degrees from canonical +9.5°/+11° outflow A5C): keeps a wide,
 * continuous LVOT -> aortic valve -> proximal ascending aorta corridor while framing RA, RV, and LA cleanly.
 */
export const A5C_2D_FRAMING_TILT_DEG = -3.0;
/** A short anterior fan from canonical keeps the accelerating LVOT and proximal ascending aorta together. */
export const A5C_COLOR_FRAMING_TILT_DEG = 1.25;

import {
  clearResidualSteering,
  manipulateProbe,
  nudgedControl,
  ROCK_LIMIT_DEG,
  framePlaxOutflow,
  plaxSurveyOffsetDeg,
  steerSectorInPlane,
  stepProbe,
  TILT_LIMIT_DEG,
} from '@/simulator/probe/pose';
import { acquisitionLimits, constrainAcquisition } from '@/simulator/core/acquisitionInput';
import { resolveFrozenColorSettings } from '@/simulator/core/acquisitionKeys';
import type { ProbeControl } from '@/simulator/probe/pose';
import { probeAngleDifferences } from '@/simulator/probe/poseComparison';
import { DEFAULT_ACQUISITION, type ImagingModality } from '@/simulator/renderer/types';
import {
  colorBoxForView,
  DEFAULT_COLOR,
  type ColorBoxBounds,
  type ColorSettings,
} from '@/simulator/doppler/color/colorSettings';
import {
  DEFAULT_SPECTRAL,
  MITRAL_INFLOW_GATE_CM,
  RVOT_GATE_CM,
  SPECTRAL_MODE_DEFAULTS,
  spectralDefaultsFor,
  TR_CW_SETUP,
  spectralVelocitySetup,
  type SpectralModality,
  type SpectralVelocitySetup,
} from '@/simulator/doppler/spectral/spectralSettings';
import { DEFAULT_QUALITY, type SimOutput } from '@/simulator/core/protocol';
import {
  clampAnatomicalMmode,
  DEFAULT_ANATOMICAL_MMODE,
} from '@/simulator/core/anatomicalMmode';
import { easeInOut, lerpControl, presetGlideMs } from '@/simulator/probe/interpolate';
import { isSpectralModality } from '@/simulator/renderer/modality';
import { loadCaseById } from '@/cases';
import { isWindowDifficulty } from '@/simulator/anatomy/windowDifficulty';
import { effusionPosteriorShiftCm } from '@/simulator/anatomy/anatomyConstants';
import { getViewTarget } from '@/simulator/windows/viewDefinitions';
import { windowFromSkin } from '@/simulator/windows/skinWindow';
import { frameBus } from '../frameBus';
import { examClosed, modePolicy } from '../modePolicy';
import {
  DEFAULT_PATIENT,
  START_PROBE,
  START_VIEW_ID,
  atStartProbe,
  cancelPendingPresets,
  clampProbe,
  clampSettings,
  currentPresetToken,
  nextPresetToken,
  restorePresetFrequency,
  reviewableCineFirst,
} from './helpers';
import { useHudStore } from './uiSlice';
import type {
  AcquisitionSlice,
  CursorModality,
  CursorPosition,
  SimSliceCreator,
  SimStore,
} from './types';

function usePresetFrequency(s: SimStore, viewId: string, pose: ProbeControl) {
  if (s.modality !== '2d' || s.settings.frequencyMHz !== DEFAULT_ACQUISITION.frequencyMHz) return {};
  // The subcostal path crosses the liver, and hypertrophic myocardium (IVSd >= 1.35 cm: HOCM,
  // severe AS, HFpEF) causes diffuse attenuation across apical 4C/5C/RV-focused views; dilated
  // hearts in subcostal-ivc also cross deep hepatic parenchyma. Both benefit clinically from 2 MHz.
  const anat = loadCaseById(s.caseId).anatomy;
  const lvhApical =
    (viewId === 'a4c' || viewId === 'rv-focused' || viewId === 'a5c') &&
    anat.lv.ivsdCm >= 1.35;
  const deepIvc =
    viewId === 'subcostal-ivc' && (anat.lv.eddCm >= 6.0 || anat.la.volumeMl >= 80);
  if (viewId !== 'subcostal-4c' && !lvhApical && !deepIvc) return {};
  return {
    settings: { ...s.settings, frequencyMHz: 2 },
    presetFrequency: { viewId, pose },
  } satisfies Partial<SimStore>;
}

function moveProbe(s: SimStore, control: ProbeControl) {
  return placeProbe(s, manipulateProbe(s.probe, clampProbe(control, s.probe)));
}

/** One 100 mm sweep contains the four-second breath. Other modes share
 * this setting, so release the temporary default on either kind of exit. */
function presetSweep(s: SimStore, viewId: string | null | undefined) {
  if (s.sweepManual || s.mode === 'exam' || s.ui.reviewMode) return {};
  const sweepSpeedMmPerS = s.modality === 'm-mode' && viewId === 'subcostal-ivc'
    ? 25 : DEFAULT_SPECTRAL.sweepSpeedMmPerS;
  return sweepSpeedMmPerS === s.spectral.sweepSpeedMmPerS
    ? {} : { spectral: { ...s.spectral, sweepSpeedMmPerS } };
}

/** Include the dilated RA roof or the distal outflow and posterior SAM jet in the survey. */
function deepColorSurvey(s: SimStore, viewId: string, anatomy: ReturnType<typeof loadCaseById>['anatomy']) {
  const dilatedRV = viewId === 'rv-focused' && anatomy.rv.basalDiameterCm > 4.1;
  const sam = (viewId === 'a3c' || viewId === 'a5c') && anatomy.mitral.samSeverity > 0 &&
    !s.colorBoxCustom && s.mode !== 'exam' && !s.ui.reviewMode;
  return (dilatedRV || sam) && !s.activeMeasurementId && s.settings.zoom === 1;
}

/** Keep a live PLAX preset on its reference rays as the sector turns or changes size. */
function plaxColorPatch(s: SimStore, probe: ProbeControl, settings = s.settings) {
  if (s.modality !== 'color' || s.colorBoxCustom || s.frozen || s.mode === 'exam' || s.ui.reviewMode) return {};
  if ((s.targetViewId ?? useHudStore.getState().hud?.view?.bestViewId) !== 'plax') return {};
  const oldShift = plaxSurveyOffsetDeg(s.presetAnim?.to ?? s.probe);
  const shift = plaxSurveyOffsetDeg(probe);
  if (oldShift === shift && settings.depthCm === s.settings.depthCm && settings.sectorDeg === s.settings.sectorDeg) return {};
  const sector = settings.sectorDeg * Math.PI / 180;
  const box = colorBoxForView('plax', settings.depthCm, sector, shift);
  // Preserve any automatic widening for an eccentric jet within the new aperture.
  const old = colorBoxForView('plax', s.settings.depthCm, s.settings.sectorDeg * Math.PI / 180, oldShift);
  const half = sector / 2 - 0.04;
  box.boxThetaMinRad = Math.max(-half, box.boxThetaMinRad + Math.min(0, s.color.boxThetaMinRad - old.boxThetaMinRad));
  box.boxThetaMaxRad = Math.min(half, box.boxThetaMaxRad + Math.max(0, s.color.boxThetaMaxRad - old.boxThetaMaxRad));
  return { color: { ...s.color, ...box } };
}

/** The probe moved by hand, as the hand now holds it (`manipulateProbe`, `stepProbe`). */
function placeProbe(s: SimStore, probe: ProbeControl, keepColorBox = false) {
  cancelPendingPresets();
  probe = clearResidualSteering(probe, s.probe);
  const prevWin = windowFromSkin(s.probe.u, s.probe.v);
  const nextWin = windowFromSkin(probe.u, probe.v);
  let patientPatch: { patient: SimStore['patient']; respirationSource?: SimStore['respirationSource'] } | undefined;
  if (prevWin !== nextWin) {
    if (nextWin === 'subcostal' && s.patient.position !== 'subcostal-supine') {
      patientPatch = { patient: { ...s.patient, position: 'subcostal-supine' } };
    } else if (
      prevWin === 'subcostal' &&
      (s.patient.position === 'subcostal-supine' || s.patient.respiration === 'inspiration')
    ) {
      patientPatch = {
        patient: {
          ...s.patient,
          position: s.patient.position === 'subcostal-supine' ? 'left-lateral' : s.patient.position,
          respiration: s.patient.respiration === 'inspiration' || s.respirationSource === 'ivc'
            ? 'expiration' : s.patient.respiration,
        },
        respirationSource: s.patient.respiration === 'inspiration' || s.respirationSource === 'ivc'
          ? 'default' : s.respirationSource,
      };
    }
  }
  const anchor = s.presetFrequency?.pose;
  let releaseFrequency = false;
  if (anchor) {
    const angle = probeAngleDifferences(anchor, probe);
    // Keep the setting while fine-tuning the view, and release it when the
    // learner slides to a new window or turns back toward the long axis.
    releaseFrequency = Math.hypot(anchor.u - probe.u, anchor.v - probe.v) > 1.5 ||
      Math.hypot(angle.twist, angle.fan, angle.rock) > 25;
  }
  return {
    probe, presetAnim: null, a5cFramedPreset: null, trCwPreset: null, pwAlignPreset: null,
    ...patientPatch,
    // On-image alignment keeps even the automatic PLAX box fixed under the pointer.
    ...(releaseFrequency ? restorePresetFrequency(s) : keepColorBox ? {} : plaxColorPatch(s, probe)),
    ...(prevWin === 'subcostal' && nextWin !== prevWin ? presetSweep(s, null) : {}),
  };
}

/** True when `current` is still on the untouched preset pose `anchor` (no manual slide or angulation). */
export function isUntouchedPresetPose(anchor: ProbeControl, current: ProbeControl): boolean {
  if (Math.hypot(anchor.u - current.u, anchor.v - current.v) > 0.05) return false;
  const diff = probeAngleDifferences(anchor, current);
  return Math.abs(diff.twist) < 0.5 && Math.abs(diff.fan) < 0.5 && Math.abs(diff.rock) < 0.5;
}

function constrainWithCursor(s: SimStore): SimStore {
  const next = constrainAcquisition(s);
  // A recalled cursor must point at the same site the console actually acquired after clipping.
  const { modality, cursorThetaRad, gateDepthCm } = next;
  if (isCursorModality(modality) && next.cursorByMode[modality] &&
      (cursorThetaRad !== s.cursorThetaRad || gateDepthCm !== s.gateDepthCm)) {
    next.cursorByMode = { ...next.cursorByMode, [modality]: { cursorThetaRad, gateDepthCm } };
  }
  return next;
}

function constrainWithAmm(s: SimStore): SimStore {
  const next = constrainWithCursor(s);
  const sectorRad = (next.settings.sectorDeg * Math.PI) / 180;
  const clamped = clampAnatomicalMmode(next.anatomicalMmode, next.settings.depthCm, sectorRad);
  if (
    clamped.xCm === next.anatomicalMmode.xCm &&
    clamped.yCm === next.anatomicalMmode.yCm &&
    clamped.angleDeg === next.anatomicalMmode.angleDeg &&
    clamped.lengthCm === next.anatomicalMmode.lengthCm
  ) {
    return next;
  }
  return { ...next, anatomicalMmode: clamped };
}

export { DEFAULT_PATIENT };

export const PISA_TARGET_VA_MPS = PISA.mr.va;
export const PISA_VA_MIN_CMPS = 25;
export const PISA_VA_MAX_CMPS = 45;

/**
 * Color Doppler baseline shift (m/s) placing regurgitant PISA aliasing velocity near
 * `targetVaMps` (~0.38 m/s, ASE 35–40 cm/s), respecting `invert` and strictly clamped to ±0.8·scaleMps.
 */
export function pisaBaselineShiftMps(
  scaleMps: number,
  invert = false,
  targetVaMps: number = PISA_TARGET_VA_MPS,
  direction: 1 | -1 = -1,
): number {
  const safeScale = Math.max(0.05, scaleMps);
  const maxShift = Math.floor(safeScale * 80 + 1e-9) / 100;
  const desired = Math.round((safeScale - targetVaMps) * 100) / 100;
  const clamped = Math.max(-maxShift, Math.min(maxShift, desired));
  const signed = direction * (invert ? clamped : -clamped);
  return signed === 0 ? 0 : signed;
}

/**
 * Ensure a live PISA view's Color ROI box covers the canonical valve plane preset without
 * shrinking or jumping an already adequate box. Returns null when no bound needs widening.
 */
export function pisaLiveBoxPatch(
  color: ColorSettings,
  viewId: string | null | undefined,
  depthCm: number,
  sectorDeg: number,
  plaxOffsetDeg = 0,
  target: PisaTarget = 'mr',
  rvBasalDiameterCm?: number,
): Partial<ColorBoxBounds> | null {
  if (!pisaEligible(target, viewId)) return null;
  const preset = colorBoxForView(viewId, depthCm, (sectorDeg * Math.PI) / 180, plaxOffsetDeg, rvBasalDiameterCm);
  // The basal short-axis AV preset can cut off the more lateral tricuspid inlet.
  if (target === 'tr' && viewId === 'psax-av') {
    preset.boxThetaMinRad = Math.min(preset.boxThetaMinRad, Math.max(0.04 - sectorDeg * Math.PI / 360, -0.61));
  }
  const patch: Partial<ColorBoxBounds> = {};
  if (color.boxRMinCm > preset.boxRMinCm + 0.25) patch.boxRMinCm = preset.boxRMinCm;
  if (color.boxRMaxCm < preset.boxRMaxCm - 0.25) patch.boxRMaxCm = preset.boxRMaxCm;
  if (color.boxThetaMinRad > preset.boxThetaMinRad + 0.05) patch.boxThetaMinRad = preset.boxThetaMinRad;
  if (color.boxThetaMaxRad < preset.boxThetaMaxRad - 0.05) patch.boxThetaMaxRad = preset.boxThetaMaxRad;
  return Object.keys(patch).length > 0 ? patch : null;
}

/**
 * Pure store transition for «Preparar PISA»:
 * - Disabled in exam mode (`!modePolicy(mode).showViewFeedback`) or closed exams.
 * - Live: widens clipped ROI edges to cover the valve plane and shifts baseline to the selected Va.
 * - Frozen: adjusts ONLY postprocess `baselineShiftMps` against the frozen frame's effective scale
 *   without touching acquired box geometry or depth.
 */
export function preparePisaState(
  s: SimStore,
  hud: Pick<SimOutput, 'frozen' | 'acquisition' | 'view'> | null | undefined,
  requested?: PisaTarget,
): SimStore | null {
  if (examClosed(s) || !modePolicy(s.mode).showViewFeedback) return null;
  const frozenAcq = s.frozen && hud?.frozen ? hud.acquisition : undefined;
  const effectiveModality = frozenAcq ? frozenAcq.modality : s.modality;
  if (effectiveModality !== 'color') return null;
  const viewId = (!s.presetAnim ? hud?.view?.bestViewId : null) ?? s.targetViewId ?? null;
  const target = requested ?? pisaTargetFor(s.activeMeasurementId)
    ?? (s.pisaTarget && pisaEligible(s.pisaTarget, viewId) ? s.pisaTarget : null)
    ?? PISA_TARGETS.find(t => pisaEligible(t, viewId)) ?? 'mr';
  if (viewId && !pisaEligible(target, viewId)) return null;
  const shift = (scale: number, invert: boolean) =>
    pisaBaselineShiftMps(scale, invert, PISA[target].va, pisaDirection(target, viewId));
  if (s.frozen) {
    const effective = frozenAcq?.color
      ? resolveFrozenColorSettings(frozenAcq.color, s.color)
      : { ...s.color, scaleMps: acquisitionLimits(s).color.scaleMps };
    const baselineShiftMps = shift(effective.scaleMps, effective.invert);
    return {
      ...s,
      color: { ...s.color, baselineShiftMps },
      pisaTarget: target, pisaPrepared: true,
    };
  }
  const boxPatch = pisaLiveBoxPatch(s.color, viewId, s.settings.depthCm, s.settings.sectorDeg,
    plaxSurveyOffsetDeg(s.presetAnim?.to ?? s.probe), target,
    target === 'tr' ? loadCaseById(s.caseId).anatomy.rv.basalDiameterCm : undefined);
  const nextColor = boxPatch ? { ...s.color, ...boxPatch } : s.color;
  const limits = acquisitionLimits({ ...s, color: nextColor });
  const baselineShiftMps = shift(limits.color.scaleMps, nextColor.invert);
  return constrainAcquisition({
    ...s,
    color: { ...nextColor, baselineShiftMps },
    pisaTarget: target, pisaPrepared: true,
  });
}

/** Whether an imaging modality uses the polar cursor line / sample-volume gate. */
export function isCursorModality(m: ImagingModality): m is CursorModality {
  return m === 'pw' || m === 'cw' || m === 'tdi' || m === 'm-mode' || m === 'cmm';
}

/** Recover the active in-plane electronic steering angle (deg) from a probe's unrotated `(at0, at90)` steering vector. */
export function inPlaneSteerDeg(probe: ProbeControl): number {
  const st = probe.grip?.steering;
  if (!st) return 0;
  const rotRad = (probe.rotationDeg * Math.PI) / 180;
  const deg = st.at0 * Math.cos(rotRad) + st.at90 * Math.sin(rotRad);
  return Number.isFinite(deg) ? deg : 0;
}

/** Canonical A4C mitral annular TDI gate position for septal or lateral e′ acquisition (compensating in-plane steering). */
export function a4cTdiAnnulusCursor(
  side: 'septal' | 'lateral',
  depthCm = 16,
  sectorRad = (80 * Math.PI) / 180,
  steerDeg = 0,
): { cursorThetaRad: number; gateDepthCm: number } {
  const half = Math.max(0, sectorRad / 2 - 0.04);
  const clampTheta = (th: number) => Math.max(-half, Math.min(half, th));
  const clampDepth = (r: number) => Math.max(2, Math.min(Math.max(2, depthCm - 1), r));
  const steerRad = Number.isFinite(steerDeg) ? (steerDeg * Math.PI) / 180 : 0;
  if (side === 'lateral') {
    return { cursorThetaRad: clampTheta(0.22 - steerRad), gateDepthCm: clampDepth(10.6) };
  }
  return { cursorThetaRad: clampTheta(-0.22 - steerRad), gateDepthCm: clampDepth(10.9) };
}

/** Which mitral annular side (septal vs lateral) the current A4C TDI cursor is closer to. */
export function activeA4cTdiSide(cursorThetaRad: number, steerDeg = 0): 'septal' | 'lateral' {
  const steerRad = Number.isFinite(steerDeg) ? (steerDeg * Math.PI) / 180 : 0;
  const unsteered = cursorThetaRad + steerRad;
  return unsteered >= 0 ? 'lateral' : 'septal';
}

export type A4cCwValve = 'mitral' | 'tricuspid';

/** Default A4C CW target valve based on the case's primary mitral pathology (mitral stenosis or significant MR -> VM; otherwise VT). */
export function defaultA4cCwValveForCase(caseId: string | null | undefined): A4cCwValve {
  if (!caseId) return 'tricuspid';
  const def = loadCaseById(caseId);
  const mitralStenosis = def.anatomy.mitral.maxOpeningDeg < 50;
  const significantMr = (def.hemodynamics.regurgitation?.mr?.eroaCm2 ?? 0) >= 0.2;
  return mitralStenosis || significantMr ? 'mitral' : 'tricuspid';
}

/** Canonical A4C CW cursor position for mitral (MS/MR) or tricuspid (TR/PASP) interrogation, compensating in-plane steering. */
export function a4cCwValveCursor(
  valve: A4cCwValve,
  depthCm = 16,
  sectorRad = (80 * Math.PI) / 180,
  steerDeg = 0,
): { cursorThetaRad: number; gateDepthCm: number } {
  const half = Math.max(0, sectorRad / 2 - 0.04);
  const clampTheta = (th: number) => Math.max(-half, Math.min(half, th));
  const clampDepth = (r: number) => Math.max(2, Math.min(Math.max(2, depthCm - 1), r));
  const steerRad = Number.isFinite(steerDeg) ? (steerDeg * Math.PI) / 180 : 0;
  if (valve === 'mitral') {
    return { cursorThetaRad: clampTheta(0.0 - steerRad), gateDepthCm: clampDepth(9.8) };
  }
  return { cursorThetaRad: clampTheta(-0.48 - steerRad), gateDepthCm: clampDepth(11.4) };
}

/** Which atrioventricular valve (mitral vs tricuspid) the current A4C CW cursor is closer to. */
export function activeA4cCwValve(cursorThetaRad: number, steerDeg = 0): A4cCwValve {
  const steerRad = Number.isFinite(steerDeg) ? (steerDeg * Math.PI) / 180 : 0;
  const unsteered = cursorThetaRad + steerRad;
  return unsteered >= -0.24 ? 'mitral' : 'tricuspid';
}

/** Default spectral Doppler / M-mode cursor angle & sample-volume depth per view when not positioned manually. */
export function spectralCursorForView(
  modality: ImagingModality,
  viewId: string | null | undefined,
  depthCm = 16,
  sectorRad = (80 * Math.PI) / 180,
  steerDeg = 0,
  caseId?: string | null,
): { cursorThetaRad: number; gateDepthCm: number } {
  const half = Math.max(0, sectorRad / 2 - 0.04);
  const clampTheta = (th: number) => Math.max(-half, Math.min(half, th));
  const clampDepth = (r: number) => Math.max(2, Math.min(Math.max(2, depthCm - 1), r));
  const steerRad = Number.isFinite(steerDeg) ? (steerDeg * Math.PI) / 180 : 0;
  if (modality === 'pw' && viewId === 'suprasternal-arch') {
    // Interrogate both limbs of high-volume AR just beyond the arch branches.
    // Keep full duplex PRF but move away from the slower wall layer
    // (0.76 radii at 0.188 rad), which hid the end-diastolic return.
    if (caseId && (loadCaseById(caseId).hemodynamics.regurgitation?.ar?.eroaCm2 ?? 0) >= 0.15) {
      return { cursorThetaRad: clampTheta(0.26 - steerRad), gateDepthCm: clampDepth(8.6) };
    }
    // Distal aortic arch / proximal descending thoracic aorta lumen in SSN across cases (avoids central wall/RPA).
    return { cursorThetaRad: clampTheta(0.22), gateDepthCm: clampDepth(9.5) };
  }
  if (modality === 'pw' && viewId === 'a4c') {
    // Mitral leaflet tips in A4C for E/A diastolic inflow, compensating overview steering (-6° -> +0.105 rad).
    return { cursorThetaRad: clampTheta(0.0 - steerRad), gateDepthCm: clampDepth(9.4) };
  }
  if (modality === 'pw' && viewId === 'a5c') {
    // Before the guided intercostal solution arrives, keep the normal gate
    // 7–9 mm proximal on both canonical and framed A5C. Allow for a longer LV
    // (apex ~2.7 cm deep, less the subannular offset) in dilated hearts.
    const depth = caseId ? Math.max(10.6, 2 + loadCaseById(caseId).anatomy.lv.lengthEdCm) : 10.9;
    return { cursorThetaRad: clampTheta(-0.06 - steerRad), gateDepthCm: clampDepth(depth) };
  }
  if (modality === 'pw' && viewId === 'psax-av') {
    // Initial PSAX cursor on the ventricular side of the pulmonary hinge.
    // The worker then refines both the intercostal alignment and depth.
    const c = caseId ? loadCaseById(caseId) : undefined;
    const depth = 5.57 + ((c?.bodyHabitus.chestWallThicknessCm ?? 2) - 2)
      + effusionPosteriorShiftCm(c?.anatomy.pericardium.effusionCm ?? 0);
    return { cursorThetaRad: clampTheta(0.26 - steerRad), gateDepthCm: clampDepth(depth) };
  }
  if (modality === 'cw' && viewId === 'a5c') {
    // Aortic valve / LVOT jet centerline in A5C (focusAvCw & canonical), compensating electronic steering.
    return { cursorThetaRad: clampTheta(-0.06 - steerRad), gateDepthCm: clampDepth(12.5) };
  }
  if (modality === 'cw' && viewId === 'a4c') {
    // Mitral valve (MS/MR) or tricuspid valve (TR/PASP) centerline in A4C, compensating overview steering (-6°).
    return a4cCwValveCursor(defaultA4cCwValveForCase(caseId), depthCm, sectorRad, steerDeg);
  }
  if (modality === 'cw' && viewId === 'rv-focused') {
    // Tricuspid regurgitation jet centerline in RV-focused apical view.
    return { cursorThetaRad: clampTheta(-0.18 - steerRad), gateDepthCm: clampDepth(11.4) };
  }
  if (modality === 'tdi' && viewId === 'a4c') {
    // Typical septal mitral annulus in A4C, compensating electronic overview steering (-6° -> -0.115 rad; 0° -> -0.22 rad).
    return a4cTdiAnnulusCursor('septal', depthCm, sectorRad, steerDeg);
  }
  if (modality === 'tdi' && viewId === 'rv-focused') {
    // Typical lateral tricuspid annulus in RV-focused apical view for immediate RV S′ acquisition.
    return { cursorThetaRad: clampTheta(-0.33 - steerRad), gateDepthCm: clampDepth(12.0) };
  }
  if ((modality === 'pw' || modality === 'cw') && viewId === 'a3c') {
    // Keep default A3C outflow cursor aligned when 2D A3C is steered in-plane (-6° -> +0.105 rad shift).
    return { cursorThetaRad: clampTheta(0.05 - steerRad), gateDepthCm: clampDepth(9) };
  }
  if (modality === 'm-mode' && viewId === 'a4c') {
    // Lateral tricuspid annulus in A4C for TAPSE (-6° overview -> -0.475 rad).
    return { cursorThetaRad: clampTheta(-0.58 - steerRad), gateDepthCm: clampDepth(12.6) };
  }
  if (modality === 'm-mode' && viewId === 'rv-focused') {
    // Lateral tricuspid annulus in RV-focused view for TAPSE.
    return { cursorThetaRad: clampTheta(-0.31 - steerRad), gateDepthCm: clampDepth(12.6) };
  }
  if (modality === 'm-mode' && viewId === 'plax') {
    // Place PLAX M-mode immediately apical to the mitral leaflet tips for ASE 2015 LV cavity
    // dimensions (-0.04 rad, avoiding basal oblique overestimation and leaflet grazing), while
    // targeting the mitral leaflet level (+0.12 rad) on SAM (HOCM) and severe mitral stenosis.
    const mitralFocus = (() => {
      if (!caseId) return false;
      const def = loadCaseById(caseId);
      return def.hemodynamics.lvotPeakGradientMmHg >= 30 || def.anatomy.mitral.maxOpeningDeg < 50;
    })();
    // The 2D outflow survey can already be steered when switching to M-mode.
    return { cursorThetaRad: clampTheta((mitralFocus ? 0.12 : -0.04) - steerRad), gateDepthCm: clampDepth(8.0) };
  }
  if (modality === 'm-mode' && viewId === 'subcostal-ivc') {
    // IVC lumen ~1.5 cm proximal to RA ostium (clear of hepatic vein and RA wall).
    return { cursorThetaRad: clampTheta(0.0), gateDepthCm: clampDepth(10.5) };
  }
  return { cursorThetaRad: clampTheta(0.05), gateDepthCm: clampDepth(9) };
}

/**
 * View- and case-aware initial spectral velocity window (scale, baseline shift, wall filter) so
 * 1-click PW/CW never aliases a normal LVOT/RVOT or clips a severe MR/AS/AR/TR jet while filling
 * ~70–80% of the strip. Returns `SPECTRAL_MODE_DEFAULTS[modality]` when no view is active.
 */
export function spectralDefaultForView(
  modality: SpectralModality,
  viewId: string | null | undefined,
  caseId?: string | null,
  a4cValve?: A4cCwValve,
): SpectralVelocitySetup {
  if (!viewId || modality === 'tdi') return SPECTRAL_MODE_DEFAULTS[modality];
  const def = caseId ? loadCaseById(caseId) : null;
  if (modality === 'pw') {
    if (viewId === 'a5c' || viewId === 'a3c') {
      // Leave room below the subannular peak and its velocity spread even
      // when duplex timing caps Nyquist at ~0.95 m/s at the guided A5C gate.
      return { scaleMps: 0.95, baselineShiftMps: -0.55, wallFilterMps: 0.07, gainDb: 0 };
    }
    if (viewId === 'psax-av') {
      // PH RVOT runs slower (~0.5–0.65 m/s) and benefits from ±0.65 m/s framing for flying-W notch detail;
      // non-PH RVOT reaches ~0.95–1.05 m/s so ±0.75 m/s (baseline -0.35 -> [-1.10, +0.40 m/s]) prevents tip aliasing.
      const hasPh = (def?.hemodynamics.paspMmHg ?? 25) >= 40;
      return hasPh
        ? { gateLengthCm: RVOT_GATE_CM, scaleMps: 0.65, baselineShiftMps: -0.3, wallFilterMps: 0.06, gainDb: 0 }
        : { gateLengthCm: RVOT_GATE_CM, scaleMps: 0.75, baselineShiftMps: -0.35, wallFilterMps: 0.06, gainDb: 0 };
    }
    if (viewId === 'a4c') {
      // Give brisk E waves room for beat variability and the deceleration skirt.
      const briskInflow = (def?.physiology.ePeakMps ?? 0) >= 1;
      return { gateLengthCm: MITRAL_INFLOW_GATE_CM, scaleMps: 1.0, baselineShiftMps: briskInflow ? 0.55 : 0.3, wallFilterMps: 0.08, gainDb: 0 };
    }
    if (viewId === 'suprasternal-arch') {
      // Descending aortic systole downward (-1.2 m/s) + AR diastolic reversal upward (+0.5 m/s) -> [+0.75, -1.45 m/s].
      return { scaleMps: 1.1, baselineShiftMps: -0.35, wallFilterMps: 0.08, gainDb: 0 };
    }
    return SPECTRAL_MODE_DEFAULTS.pw;
  }
  // CW framing
  if (viewId === 'a4c') {
    const valve = a4cValve ?? defaultA4cCwValveForCase(caseId);
    if (valve === 'tricuspid') return TR_CW_SETUP;
    const isMs = (def?.anatomy.mitral.maxOpeningDeg ?? 65) < 50;
    const hasSignificantMr = (def?.hemodynamics.regurgitation?.mr?.eroaCm2 ?? 0) >= 0.2;
    if (isMs && !hasSignificantMr) {
      // Keep mitral stenosis at high vertical resolution with a margin above E.
      return { scaleMps: 2.0, baselineShiftMps: 0.9, wallFilterMps: 0.09, gainDb: 0 };
    }
    // Leave additional headroom for the late eccentric prolapse jet.
    if (caseId === 'mvp-primary-mr')
      return { scaleMps: 5, baselineShiftMps: -2.5, wallFilterMps: 0.2, gainDb: 0 };
    // Keep 5.5 m/s MR clear of the ECG and retain positive transmitral inflow.
    return { scaleMps: 4.5, baselineShiftMps: -2.2, wallFilterMps: 0.2, gainDb: 0 };
  }
  if (viewId === 'rv-focused') return TR_CW_SETUP;
  if (viewId === 'a5c' || viewId === 'a3c') {
    const hasSignificantAr = (def?.hemodynamics.regurgitation?.ar?.eroaCm2 ?? 0) >= 0.15;
    const hasSignificantAs = (def?.hemodynamics.avEffectiveAreaCm2 ?? 3) < 1.5;
    if (hasSignificantAr && hasSignificantAs) {
      // Combined AS + AR: symmetric ±5.5 m/s window fits both systolic AS and diastolic AR jets.
      return { scaleMps: 5.5, baselineShiftMps: 0, wallFilterMps: 0.2, gainDb: 0 };
    }
    if (hasSignificantAr) {
      // Diastolic AR jet upward (+4.2–4.8 m/s) + systolic outflow downward (-1.7 m/s) -> [+5.5, -3.5 m/s].
      return { scaleMps: 4.5, baselineShiftMps: 1.0, wallFilterMps: 0.2, gainDb: 0 };
    }
    // Systolic AS/HOCM/LVOT outflow downward (-1.2 to -5.0 m/s) -> [+3.0, -6.0 m/s].
    return { scaleMps: 4.5, baselineShiftMps: -1.5, wallFilterMps: 0.2, gainDb: 0 };
  }
  return SPECTRAL_MODE_DEFAULTS.cw;
}

/** Default PW cursor angle & sample-volume depth per canonical view when the learner has not dragged it manually. */
export function pwCursorForView(
  viewId: string | null | undefined,
  depthCm = 16,
  sectorRad = (80 * Math.PI) / 180,
): { cursorThetaRad: number; gateDepthCm: number } {
  return spectralCursorForView('pw', viewId, depthCm, sectorRad);
}

export const createAcquisitionSlice: SimSliceCreator<AcquisitionSlice> = (set, get) => ({
  probe: { ...START_PROBE },
  patient: { ...DEFAULT_PATIENT },
  windowDifficulty: 'case',
  respirationSource: 'default',
  settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
  presetFrequency: null,
  presetDepthCm: null,
  a5cFramedPreset: null,
  trCwPreset: null,
  pwAlignPreset: null,
  modality: '2d',
  frozen: false,
  cineOffset: 0,
  cinePlaying: false,
  cineSpeed: 1,
  color: { ...DEFAULT_COLOR },
  colorBoxCustom: false,
  pisaTarget: null, pisaPrepared: false,
  spectral: { ...DEFAULT_SPECTRAL },
  sweepManual: false,
  spectralByMode: {},
  cursorThetaRad: 0.05,
  gateDepthCm: 9,
  cursorCustom: false,
  cursorByMode: {},
  anatomicalMmode: { ...DEFAULT_ANATOMICAL_MMODE },
  quality: DEFAULT_QUALITY,
  rendererBackend: 'atlas',
  anatomy: 'analytic',
  imageFormation: 'lattice',
  artifactLab: null,
  presetAnim: null,

  // a frozen image holds the probe, as the navigator does: a move would go unseen and jump the view on resume. Presets and
  // a resumed PW sample unfreeze in the same update; the guided PLAX sweep runs only live
  setProbe: (p) =>
    set((s) => {
      if (s.frozen || examClosed(s)) return s;
      // a dial read again past its limit (`stepProbe`) shows at the limit: a slider input there turns the probe by what
      // the slider moved, from the value it shows, and never snaps the dial into range
      const { tiltDeg, rockDeg, ...rest } = p;
      const turn: { tiltDeg?: number; rockDeg?: number } = {};
      const absolute = { ...rest } as typeof p;
      for (const [k, v, lim] of [['tiltDeg', tiltDeg, TILT_LIMIT_DEG], ['rockDeg', rockDeg, ROCK_LIMIT_DEG]] as const) {
        if (v === undefined) continue;
        if (Math.abs(s.probe[k]) > lim) turn[k] = v - Math.max(-lim, Math.min(lim, s.probe[k]));
        else absolute[k] = v;
      }
      if (turn.tiltDeg === undefined && turn.rockDeg === undefined) return moveProbe(s, { ...s.probe, ...p });
      const moved = Object.keys(absolute).length
        ? manipulateProbe(s.probe, clampProbe({ ...s.probe, ...absolute }, s.probe))
        : s.probe;
      return placeProbe(s, stepProbe(moved, turn));
    }),
  nudgeProbe: (p, options) =>
    set((s) => {
      if (s.frozen || examClosed(s)) return s;
      const { rotationDeg, tiltDeg, rockDeg, ...slide } = p;
      const n = { ...s.probe };
      for (const k of Object.keys(slide) as (keyof typeof slide)[]) n[k] = n[k] + (slide[k] ?? 0);
      // Release residual electronic steering before stepping angles if the slide crossed >1.5 cm or changed window.
      const slid = clearResidualSteering(clampProbe(n, s.probe), s.probe);
      // the angles turn the probe as held: a dial limit holds the real angle, not a drifted dial sum
      return placeProbe(s, stepProbe(slid, { rotationDeg, tiltDeg, rockDeg }), options?.keepColorBox);
    }),
  setPatient: (p) =>
    set((s) => {
      if (examClosed(s)) return s;
      return {
        patient: { ...s.patient, ...p },
        ...(p.respiration !== undefined ? { respirationSource: 'manual' as const } : {}),
        ...(p.position !== undefined && p.position !== s.patient.position
          ? { ...restorePresetFrequency(s), a5cFramedPreset: null, trCwPreset: null, pwAlignPreset: null }
          : {}),
      };
    }),
  setWindowDifficulty: (windowDifficulty) =>
    set((s) => {
      if (s.mode === 'exam' || s.frozen || s.windowDifficulty === windowDifficulty ||
          !isWindowDifficulty(windowDifficulty)) return s;
      // The current probe stays in the learner's hand. A solved alignment from
      // the previous chest wall would steer the next modality at the wrong depth.
      cancelPendingPresets();
      return {
        windowDifficulty, presetAnim: null, a5cFramedPreset: null, trCwPreset: null, pwAlignPreset: null,
      };
    }),
  setSettings: (st) =>
    set((s) => {
      if (examClosed(s)) return s;
      const settings = clampSettings({ ...s.settings, ...st });
      return constrainWithAmm({
        ...s,
        settings,
        ...plaxColorPatch(s, s.presetAnim?.to ?? s.probe, settings),
        ...(st.frequencyMHz === undefined ? {} : { presetFrequency: null }),
        ...(st.depthCm === undefined ? {} : { presetDepthCm: null }),
      });
    }),
  setTgc: (band, db) =>
    set((s) => {
      if (examClosed(s)) return s;
      const tgc = [...s.settings.tgcDb];
      tgc[band] = Math.max(-15, Math.min(15, db));
      return { settings: { ...s.settings, tgcDb: tgc } };
    }),
  resetTgc: () =>
    set((s) => {
      if (examClosed(s)) return s;
      return {
        settings: { ...s.settings, tgcDb: [0, 0, 0, 0, 0, 0, 0, 0] },
      };
    }),
  autoOptimize: () => {
    const start = get();
    if (examClosed(start)) return;
    const epoch = start.sessionEpoch;
    void frameBus
      .request({ kind: 'autoOpt' })
      .then((res) => {
        const now = get();
        if (res && res.kind === 'autoOpt' && !examClosed(now) &&
            now.sessionEpoch === epoch && now.windowDifficulty === start.windowDifficulty) {
          now.setSettings({ gainDb: res.gainDb, tgcDb: res.tgcDb });
        }
      })
      .catch((e: unknown) => {
        console.warn('autoOpt request failed', e instanceof Error ? e.message : e);
      });
  },
  setModality: (m, placement) => {
    type PendingPwAlign = {
      viewId: 'a5c' | 'psax-av';
      focus: 'lvot-pw-intercostal' | 'rvot-pw';
      base: ProbeControl;
      epoch: number;
    };
    const pendingPwAlign: { value: PendingPwAlign | null } = { value: null };
    type PendingTapseAlign = {
      epoch: number;
      windowDifficulty: AcquisitionSlice['windowDifficulty'];
      caseId: string;
      viewId: 'a4c' | 'rv-focused';
      probe: ProbeControl;
      expectedTheta: number;
      expectedDepth: number;
    };
    const pendingTapseAlign: { value: PendingTapseAlign | null } = {
      value: null,
    };
    set((s) => {
      // a modality acquires live: a finished exam keeps the frozen image it was finished on
      if (examClosed(s) || (placement && s.mode === 'exam')) return s;
      const out: Partial<SimStore> = {
        ...(m === '2d' ? {} : restorePresetFrequency(s)),
        modality: m,
        ...(m !== 'color' ? { pisaTarget: null, pisaPrepared: false } : {}),
        frozen: false,
        cineOffset: 0,
        cinePlaying: false,
        teachingPointerOn: false,
        teachingArrows: [],
      };
      // Leave the untouched Color plane through its paired survey pose, so
      // transitions to PW/CW still use the ordinary spectral alignment path.
      const active = s.presetAnim?.to ?? s.probe;
      const pair = s.a5cFramedPreset;
      const leaveColor = !placement && s.modality === 'color' && m !== 'color' && s.mode !== 'exam' &&
        !s.ui.reviewMode && pair?.color && isUntouchedPresetPose(pair.color, active);
      const activePoseForResolve = leaveColor ? pair.framed : active;
      if (leaveColor) {
        if (s.presetAnim) out.presetAnim = { ...s.presetAnim, to: pair.framed };
        else out.probe = pair.framed;
      }
      const untouchedPresetViewId = (() => {
        if (s.mode === 'exam') return null;
        if (
          s.a5cFramedPreset &&
          (isUntouchedPresetPose(
            s.a5cFramedPreset.active ? s.a5cFramedPreset.outflow : s.a5cFramedPreset.framed,
            activePoseForResolve,
          ) ||
            Boolean(
              (s.a5cFramedPreset.viewId ?? 'a5c') === 'a5c' &&
                s.pwAlignPreset?.viewId === 'a5c' &&
                s.pwAlignPreset.aligned &&
                isUntouchedPresetPose(s.pwAlignPreset.aligned, activePoseForResolve),
            ))
        ) {
          return s.a5cFramedPreset.viewId ?? 'a5c';
        }
        if (
          s.trCwPreset &&
          isUntouchedPresetPose(
            s.trCwPreset.alignedForTr
              ? s.trCwPreset.trAligned
              : s.trCwPreset.alignedForMitral && s.trCwPreset.mitralCw
                ? s.trCwPreset.mitralCw.control
                : s.trCwPreset.base,
            activePoseForResolve,
          )
        ) {
          return s.trCwPreset.viewId;
        }
        if (
          s.pwAlignPreset &&
          isUntouchedPresetPose(
            s.pwAlignPreset.active && s.pwAlignPreset.aligned
              ? s.pwAlignPreset.aligned
              : s.pwAlignPreset.base,
            activePoseForResolve,
          )
        ) {
          return s.pwAlignPreset.viewId;
        }
        return null;
      })();
      const hudState = !s.presetAnim ? useHudStore.getState().hud : undefined;
      const hudView = hudState?.view;
      const hudProbe = hudView?.probe;
      const hudMatchesPose = Boolean(
        hudView &&
          (!hudState?.acquisition?.caseId || hudState.acquisition.caseId === s.caseId) &&
          (!hudProbe ||
            (Math.hypot(hudProbe.u - s.probe.u, hudProbe.v - s.probe.v) <= 0.6 &&
              (() => {
                const ang = probeAngleDifferences(hudProbe, s.probe);
                return Math.hypot(ang.twist, ang.fan, ang.rock) <= 15;
              })())),
      );
      const resolvedViewId = placement?.targetViewId !== undefined ? placement.targetViewId :
        untouchedPresetViewId ?? (hudMatchesPose ? hudView!.bestViewId : (s.targetViewId ?? null));
      // each spectral mode opens with its own velocity window, or with the one the learner left it with (decision 230)
      const from = isSpectralModality(s.modality) ? (s.modality as SpectralModality) : null;
      const to = isSpectralModality(m) ? (m as SpectralModality) : null;
      if (from && from !== to)
        out.spectralByMode = { ...s.spectralByMode, [from]: spectralVelocitySetup(s.spectral) };
      if (to && to !== from) {
        const memory = (out.spectralByMode ?? s.spectralByMode)[to];
        const a4cCwValve =
          to === 'cw' && (resolvedViewId === 'a4c' || s.trCwPreset?.viewId === 'a4c')
            ? (s.trCwPreset?.preferredValve ?? defaultA4cCwValveForCase(s.caseId))
            : undefined;
        const freshDefault =
          s.mode === 'exam'
            ? SPECTRAL_MODE_DEFAULTS[to]
            : spectralDefaultForView(to, resolvedViewId, s.caseId, a4cCwValve);
        // A fresh TDI sample spans 5 mm. Keep a manually resized myocardial
        // gate independent of the narrower PW blood sample and vice versa.
        out.spectral = {
          ...s.spectral,
          gateLengthCm: spectralDefaultsFor(to).gateLengthCm,
          ...(memory ?? freshDefault),
        };
      }
      // A preset can precede its first frame. After a manual move or reset only
      // a matching frame identifies the view, even if the IVC breath continues.
      const sweepView = currentPresetToken()?.viewId === s.targetViewId
        ? s.targetViewId : hudMatchesPose ? resolvedViewId : null;
      Object.assign(out, presetSweep({ ...s, ...out }, sweepView));
      // Remember the outgoing cursor before a guided target can replace it.
      const fromCursor = isCursorModality(s.modality) ? s.modality : null;
      const toCursor = isCursorModality(m) ? m : null;
      let nextCursorByMode = s.cursorByMode ?? {};
      if (fromCursor && fromCursor !== toCursor && s.cursorCustom) {
        nextCursorByMode = {
          ...nextCursorByMode,
          [fromCursor]: { cursorThetaRad: s.cursorThetaRad, gateDepthCm: s.gateDepthCm },
        };
        out.cursorByMode = nextCursorByMode;
      }
      if (placement) {
        // Publish one input to the worker. Never expose a new pose with the previous
        // window's ray, or queue a preset alignment behind an explicit placement.
        cancelPendingPresets();
        const next = constrainWithAmm({
          ...s, ...out,
          ...(placement.probe && {
            probe: placement.probe, a5cFramedPreset: null, trCwPreset: null, pwAlignPreset: null,
          }),
          ...(placement.targetViewId !== undefined && { targetViewId: placement.targetViewId }),
          ...(placement.settings && {
            settings: clampSettings({ ...(out.settings ?? s.settings), ...placement.settings }),
            presetFrequency: null, presetDepthCm: null,
          }),
          ...(placement.colorBox && { color: { ...s.color, ...placement.colorBox }, colorBoxCustom: true }),
          ...(placement.spectral && { spectral: { ...(out.spectral ?? s.spectral), ...placement.spectral } }),
          presetAnim: null,
          cursorThetaRad: placement.cursorThetaRad,
          gateDepthCm: placement.gateDepthCm,
          cursorCustom: true,
        });
        if (toCursor) next.cursorByMode = {
          ...nextCursorByMode,
          [toCursor]: { cursorThetaRad: next.cursorThetaRad, gateDepthCm: next.gateDepthCm },
        };
        return next;
      }
      // Frame the Color ROI over the active view's anatomical structures unless the learner positioned it manually
      // (skipped in exam mode so auto-framing never hints the recognised view).
      if (m === 'color' && s.modality !== 'color' && !s.colorBoxCustom && s.mode !== 'exam' && !s.ui.reviewMode) {
        const viewId = s.targetViewId ?? useHudStore.getState().hud?.view?.bestViewId ?? null;
        if (viewId) {
          const anatomy = loadCaseById(s.caseId).anatomy;
          if (s.settings.depthCm === DEFAULT_ACQUISITION.depthCm &&
              deepColorSurvey(s, viewId, anatomy)) {
            out.settings = { ...s.settings, depthCm: 18 };
            out.presetDepthCm = 18;
          }
          const box = colorBoxForView(
            viewId,
            out.settings?.depthCm ?? s.settings.depthCm,
            (s.settings.sectorDeg * Math.PI) / 180,
            plaxSurveyOffsetDeg(s.presetAnim?.to ?? s.probe),
            anatomy.rv.basalDiameterCm,
          );
          out.color = { ...s.color, ...box };
        }
      }
      // Entering PW from an untouched analytic A5C (LVOT) or PSAX-AV (RVOT) preset aligns the beam
      // within <20° ASE on demand; exiting PW (except A5C PW -> CW) restores the clean 2D pose.
      let pwAlignCursorOverride: { cursorThetaRad: number; gateDepthCm: number } | null = null;
      if (s.mode !== 'exam' && s.pwAlignPreset) {
        const pw = s.pwAlignPreset;
        const activePose = activePoseForResolve;
        if (
          m === 'pw' &&
          s.modality !== 'pw' &&
          !s.frozen &&
          !pw.active &&
          isUntouchedPresetPose(pw.base, activePose)
        ) {
          const legacyGlobalDrag = s.cursorCustom && Object.keys(s.cursorByMode ?? {}).length === 0;
          if (pw.aligned && !legacyGlobalDrag) {
            if (s.presetAnim && s.presetAnim.viewId === pw.viewId) {
              out.presetAnim = { ...s.presetAnim, to: pw.aligned };
            } else {
              out.probe = pw.aligned;
            }
            out.pwAlignPreset = { ...pw, active: true };
            if (pw.cursorThetaRad !== undefined && pw.gateDepthCm !== undefined) {
              const half = Math.max(0, (s.settings.sectorDeg * Math.PI) / 360 - 0.04);
              pwAlignCursorOverride = {
                cursorThetaRad: Math.max(-half, Math.min(half, pw.cursorThetaRad)),
                gateDepthCm: Math.max(2, Math.min(Math.max(2, s.settings.depthCm - 1), pw.gateDepthCm)),
              };
            }
          } else if (!pw.aligned && !legacyGlobalDrag) {
            pendingPwAlign.value = {
              viewId: pw.viewId,
              focus: pw.viewId === 'a5c' ? 'lvot-pw-intercostal' : 'rvot-pw',
              base: pw.base,
              epoch: s.sessionEpoch,
            };
          }
        } else if (
          m !== 'pw' &&
          s.modality === 'pw' &&
          pw.active &&
          pw.aligned &&
          isUntouchedPresetPose(pw.aligned, activePose)
        ) {
          if (!(m === 'cw' && pw.viewId === 'a5c' && s.a5cFramedPreset)) {
            if (s.presetAnim && s.presetAnim.viewId === pw.viewId) {
              out.presetAnim = { ...s.presetAnim, to: pw.base };
            } else {
              out.probe = pw.base;
            }
          }
          out.pwAlignPreset = { ...pw, active: false };
        }
      }
      // Entering CW from the untouched analytic A5C 2D framing pose (or its aligned PW pose) steps
      // onto the outflow CW plane so the continuous-wave beam intersects the aortic / LVOT / AR jet core;
      // manual probe placement and exam mode are never touched.
      let a5cCwCursorOverride: { cursorThetaRad: number; gateDepthCm: number } | null = null;
      if (s.mode !== 'exam' && s.a5cFramedPreset) {
        const activePose = activePoseForResolve;
        const framedViewId = s.a5cFramedPreset.viewId ?? 'a5c';
        if (m === 'color' && s.modality !== 'color' && !s.ui.reviewMode && pair?.color &&
            isUntouchedPresetPose(pair.framed, out.presetAnim?.to ?? out.probe ?? activePose)) {
          if (s.presetAnim) out.presetAnim = { ...s.presetAnim, to: pair.color };
          else out.probe = pair.color;
        } else if (m === 'cw' && s.modality !== 'cw' && !s.a5cFramedPreset.active) {
          const untouchedFromA5c =
            isUntouchedPresetPose(s.a5cFramedPreset.framed, activePose) ||
            Boolean(
              framedViewId === 'a5c' &&
                s.pwAlignPreset?.viewId === 'a5c' &&
                s.pwAlignPreset.aligned &&
                isUntouchedPresetPose(s.pwAlignPreset.aligned, activePose),
            );
          if (untouchedFromA5c) {
            if (s.presetAnim && s.presetAnim.viewId === framedViewId) {
              out.presetAnim = { ...s.presetAnim, to: s.a5cFramedPreset.outflow };
            } else {
              out.probe = s.a5cFramedPreset.outflow;
            }
            if (
              s.a5cFramedPreset.cursorThetaRad !== undefined &&
              s.a5cFramedPreset.gateDepthCm !== undefined
            ) {
              const half = Math.max(0, (s.settings.sectorDeg * Math.PI) / 360 - 0.04);
              a5cCwCursorOverride = {
                cursorThetaRad: Math.max(-half, Math.min(half, s.a5cFramedPreset.cursorThetaRad)),
                gateDepthCm: Math.max(
                  2,
                  Math.min(Math.max(2, s.settings.depthCm - 1), s.a5cFramedPreset.gateDepthCm),
                ),
              };
            }
            // Keep A3C reversible across CW -> 2D -> CW so 2D recovers its -6° clean framing and
            // re-entering CW recovers the AR/AV aligned cursor; A5C keeps legacy one-shot clear.
            out.a5cFramedPreset =
              framedViewId === 'a3c' ? { ...s.a5cFramedPreset, active: true } : null;
            if (framedViewId === 'a5c' && s.pwAlignPreset?.viewId === 'a5c') out.pwAlignPreset = null;
          }
        } else if (
          m !== 'cw' &&
          s.modality === 'cw' &&
          framedViewId === 'a3c' &&
          s.a5cFramedPreset.active &&
          isUntouchedPresetPose(s.a5cFramedPreset.outflow, activePose)
        ) {
          if (s.presetAnim && s.presetAnim.viewId === 'a3c') {
            out.presetAnim = { ...s.presetAnim, to: s.a5cFramedPreset.framed };
          } else {
            out.probe = s.a5cFramedPreset.framed;
          }
          out.a5cFramedPreset = { ...s.a5cFramedPreset, active: false };
        }
      }
      // Entering CW from an untouched analytic A4C (when VT is active/preferred) or RV-focused preset
      // steps onto the worker's <20° TR-aligned intercostal pose; exiting CW restores the clean 2D pose.
      // Preserving `preferredValve` across CW -> 2D -> CW guarantees any saved CW cursor always lands
      // back on the exact probe pose it was captured on.
      let trCwCursorOverride: { cursorThetaRad: number; gateDepthCm: number } | null = null;
      if (s.mode !== 'exam' && s.trCwPreset) {
        const tr = s.trCwPreset;
        const activePose = s.presetAnim ? s.presetAnim.to : s.probe;
        const wantTr =
          tr.viewId === 'rv-focused' ||
          (tr.preferredValve ?? defaultA4cCwValveForCase(s.caseId)) === 'tricuspid';
        const wantMitralAligned = !wantTr && Boolean(tr.mitralCw);
        const half = Math.max(0, (s.settings.sectorDeg * Math.PI) / 360 - 0.04);
        const clampTh = (th: number) => Math.max(-half, Math.min(half, th));
        const clampDp = (r: number) => Math.max(2, Math.min(Math.max(2, s.settings.depthCm - 1), r));
        if (
          m === 'cw' &&
          s.modality !== 'cw' &&
          wantTr &&
          !tr.alignedForTr &&
          isUntouchedPresetPose(tr.base, activePose)
        ) {
          if (s.presetAnim && s.presetAnim.viewId === tr.viewId) {
            out.presetAnim = { ...s.presetAnim, to: tr.trAligned };
          } else {
            out.probe = tr.trAligned;
          }
          out.trCwPreset = { ...tr, alignedForTr: true, alignedForMitral: false };
          trCwCursorOverride = {
            cursorThetaRad: clampTh(tr.cursorThetaRad),
            gateDepthCm: clampDp(tr.gateDepthCm),
          };
        } else if (
          m === 'cw' &&
          s.modality !== 'cw' &&
          wantMitralAligned &&
          tr.mitralCw &&
          !tr.alignedForMitral &&
          isUntouchedPresetPose(tr.base, activePose)
        ) {
          if (s.presetAnim && s.presetAnim.viewId === tr.viewId) {
            out.presetAnim = { ...s.presetAnim, to: tr.mitralCw.control };
          } else {
            out.probe = tr.mitralCw.control;
          }
          out.trCwPreset = { ...tr, alignedForTr: false, alignedForMitral: true };
          trCwCursorOverride = {
            cursorThetaRad: clampTh(tr.mitralCw.cursorThetaRad),
            gateDepthCm: clampDp(tr.mitralCw.gateDepthCm),
          };
        } else if (
          m !== 'cw' &&
          s.modality === 'cw' &&
          ((tr.alignedForTr && isUntouchedPresetPose(tr.trAligned, activePose)) ||
            (tr.alignedForMitral && tr.mitralCw && isUntouchedPresetPose(tr.mitralCw.control, activePose)))
        ) {
          if (s.presetAnim && s.presetAnim.viewId === tr.viewId) {
            out.presetAnim = { ...s.presetAnim, to: tr.base };
          } else {
            out.probe = tr.base;
          }
          out.trCwPreset = { ...tr, alignedForTr: false, alignedForMitral: false };
        }
      }
      let rvTdiCursorOverride: { cursorThetaRad: number; gateDepthCm: number } | null = null;
      const tdiPreset =
        s.trCwPreset?.viewId === 'rv-focused'
          ? s.trCwPreset.rvTdi
          : s.trCwPreset?.viewId === 'a4c'
            ? s.trCwPreset.a4cTdi?.septal
            : undefined;
      if (m === 'tdi' && s.modality !== 'tdi' && s.mode !== 'exam' && s.trCwPreset && tdiPreset) {
        const tr = s.trCwPreset;
        const poseAfterCw = out.presetAnim
          ? out.presetAnim.to
          : (out.probe ?? (s.presetAnim ? s.presetAnim.to : s.probe));
        if (isUntouchedPresetPose(tr.base, poseAfterCw)) {
          const half = Math.max(0, (s.settings.sectorDeg * Math.PI) / 360 - 0.04);
          // `a4cTdi` is solved in canonical (unsteered) A4C coordinates; compensate any in-plane
          // electronic sector steering (e.g. -6° A4C overview) so the ray hits the exact same 3D wall.
          const steerCompRad =
            tr.viewId === 'a4c' ? (inPlaneSteerDeg(poseAfterCw) * Math.PI) / 180 : 0;
          rvTdiCursorOverride = {
            cursorThetaRad: Math.max(-half, Math.min(half, tdiPreset.cursorThetaRad - steerCompRad)),
            gateDepthCm: Math.max(2, Math.min(Math.max(2, s.settings.depthCm - 1), tdiPreset.gateDepthCm)),
          };
        }
      }
      // Remember each cursor modality's manually placed cursor independently (like spectralByMode):
      // returning to PW/CW/TDI/M-mode restores where the clinician left it, while switching to an unvisited
      // modality places its view-specific clinical default (strictly skipped in exam mode).
      if (toCursor && s.modality !== m) {
        const savedCursor = nextCursorByMode[toCursor];
        if (savedCursor) {
          out.cursorThetaRad = savedCursor.cursorThetaRad;
          out.gateDepthCm = savedCursor.gateDepthCm;
          out.cursorCustom = true;
        } else if (s.mode === 'exam') {
          out.cursorCustom = false;
        } else {
          const legacyGlobalDrag = s.cursorCustom && Object.keys(nextCursorByMode).length === 0;
          if (!legacyGlobalDrag) {
            const activeProbeForSteer = out.presetAnim
              ? out.presetAnim.to
              : (out.probe ?? (s.presetAnim ? s.presetAnim.to : s.probe));
            const cur =
              pwAlignCursorOverride ??
              a5cCwCursorOverride ??
              trCwCursorOverride ??
              rvTdiCursorOverride ??
              (m === 'm-mode' ? s.presetAnim?.tapse : undefined) ??
              spectralCursorForView(
                m,
                resolvedViewId,
                s.settings.depthCm,
                (s.settings.sectorDeg * Math.PI) / 180,
                resolvedViewId === 'plax' ? plaxSurveyOffsetDeg(activeProbeForSteer) : inPlaneSteerDeg(activeProbeForSteer),
                s.caseId,
              );
            out.cursorThetaRad = cur.cursorThetaRad;
            out.gateDepthCm = cur.gateDepthCm;
            out.cursorCustom = false;
            if (
              m === 'm-mode' &&
              !s.frozen &&
              !s.presetAnim &&
              !out.probe &&
              !out.presetAnim &&
              (resolvedViewId === 'a4c' || resolvedViewId === 'rv-focused')
            ) {
              pendingTapseAlign.value = {
                epoch: s.sessionEpoch,
                windowDifficulty: s.windowDifficulty,
                caseId: s.caseId,
                viewId: resolvedViewId,
                probe: activeProbeForSteer,
                expectedTheta: cur.cursorThetaRad,
                expectedDepth: cur.gateDepthCm,
              };
            }
          }
        }
      }
      return constrainWithAmm({ ...s, ...out });
    });
    const tapseReq = pendingTapseAlign.value;
    if (tapseReq) {
      void frameBus
        .request({ kind: 'autoDopplerTarget', target: 'tapse' })
        .then((res) => {
          if (!res || res.kind !== 'autoDopplerTarget' || !res.result.ok) return;
          const { thetaRad, rCm } = res.result;
          set((now) => {
            if (
              now.sessionEpoch !== tapseReq.epoch ||
              now.windowDifficulty !== tapseReq.windowDifficulty ||
              now.caseId !== tapseReq.caseId ||
              now.modality !== 'm-mode' ||
              now.frozen ||
              now.cursorCustom ||
              now.mode === 'exam' ||
              now.presetAnim !== null ||
              (now.targetViewId && now.targetViewId !== tapseReq.viewId) ||
              !isUntouchedPresetPose(tapseReq.probe, now.probe) ||
              Math.abs(now.cursorThetaRad - tapseReq.expectedTheta) > 1e-4 ||
              Math.abs(now.gateDepthCm - tapseReq.expectedDepth) > 1e-4
            ) {
              return now;
            }
            const half = Math.max(0, (now.settings.sectorDeg * Math.PI) / 360 - 0.04);
            return constrainWithAmm({
              ...now,
              cursorThetaRad: Math.max(-half, Math.min(half, thetaRad)),
              gateDepthCm: Math.max(2, Math.min(Math.max(2, now.settings.depthCm - 1), rCm)),
            });
          });
        })
        .catch(() => {});
    }
    const req = pendingPwAlign.value;
    if (req) {
      void frameBus
        .request({ kind: 'canonicalControl', viewId: req.viewId, focus: req.focus })
        .then((res) => {
          if (!res || res.kind !== 'canonicalControl') return;
          const aligned = clampProbe(res.control);
          set((now) => {
            const curPw = now.pwAlignPreset;
            if (
              now.sessionEpoch !== req.epoch ||
              now.modality !== 'pw' ||
              now.frozen ||
              now.cursorCustom ||
              now.mode === 'exam' ||
              !curPw ||
              curPw.viewId !== req.viewId ||
              curPw.active
            ) {
              return now;
            }
            const curActive = now.presetAnim ? now.presetAnim.to : now.probe;
            if (!isUntouchedPresetPose(req.base, curActive)) return now;
            const half = Math.max(0, (now.settings.sectorDeg * Math.PI) / 360 - 0.04);
            const cursorPatch =
              res.cursorThetaRad !== undefined && res.gateDepthCm !== undefined
                ? {
                    cursorThetaRad: Math.max(-half, Math.min(half, res.cursorThetaRad)),
                    gateDepthCm: Math.max(2, Math.min(Math.max(2, now.settings.depthCm - 1), res.gateDepthCm)),
                  }
                : {};
            return constrainWithAmm({
              ...now,
              ...(now.presetAnim && now.presetAnim.viewId === req.viewId
                ? { presetAnim: { ...now.presetAnim, to: aligned } }
                : { probe: aligned }),
              pwAlignPreset: {
                ...curPw,
                aligned,
                cursorThetaRad: res.cursorThetaRad,
                gateDepthCm: res.gateDepthCm,
                active: true,
              },
              ...cursorPatch,
            });
          });
        })
        .catch(() => {});
    }
  },
  resumePwSample: (measurement) => {
    const s = get();
    const a = measurement.acquisition;
    if (s.mode === 'exam' || measurement.measurementId !== 'lvot-vti' || a?.modality !== 'pw' ||
        a.caseId !== s.caseId || a.sessionEpoch !== s.sessionEpoch ||
        !s.measurements.some(m => m.id === measurement.id && m.acquisition === a)) return false;
    cancelPendingPresets();
    const memory = { ...s.spectralByMode };
    if (isSpectralModality(s.modality)) memory[s.modality as SpectralModality] = spectralVelocitySetup(s.spectral);
    memory.pw = spectralVelocitySetup(a.spectral);
    set(constrainWithAmm({ ...s, modality: 'pw', pisaTarget: null, pisaPrepared: false, anatomy: 'analytic',
      windowDifficulty: a.windowDifficulty ?? 'case',
      probe: a.probe, patient: a.patient, respirationSource: 'manual', settings: a.settings, presetFrequency: null, presetDepthCm: null, a5cFramedPreset: null, trCwPreset: null, pwAlignPreset: null,
      color: a.color, spectral: a.spectral, sweepManual: true,
      spectralByMode: memory,
      cursorThetaRad: a.cursorThetaRad, gateDepthCm: a.gateDepthCm, cursorCustom: true,
      cursorByMode: { pw: { cursorThetaRad: a.cursorThetaRad, gateDepthCm: a.gateDepthCm } },
      ui: { ...s.ui, screen: 'simulator', consoleTab: 'medir', measureSection: 'medir' },
      targetViewId: measurement.sourceViewId, presetAnim: null, frozen: false, cineOffset: 0, cinePlaying: false,
      activeTool: 'none', activeMeasurementId: null, teachingPointerOn: false, teachingArrows: [] }));
    return true;
  },
  toggleFreeze: () =>
    set((s) => {
      if (examClosed(s)) return s;
      const nextFrozen = !s.frozen;
      return {
        frozen: nextFrozen,
        cineOffset: 0,
        cinePlaying: false,
        ...(!nextFrozen ? { teachingPointerOn: false, teachingArrows: [] } : {}),
      };
    }),
  setCineOffset: (o) =>
    set(() => ({
      cineOffset: Math.min(0, Math.max(reviewableCineFirst(useHudStore.getState().hud), o)),
      cinePlaying: false,
    })),
  stepCine: () =>
    set((s) => {
      const hud = useHudStore.getState().hud;
      // R wave to R wave when the cine holds a whole beat, as a scanner loops a clip; else the frames reviewable
      const first = hud?.cineLoop?.first ?? reviewableCineFirst(hud);
      const last = hud?.cineLoop?.last ?? 0;
      return { cineOffset: s.cineOffset >= last || s.cineOffset < first ? first : s.cineOffset + 1 };
    }),
  setCinePlaying: (p) => set({ cinePlaying: p }),
  setCineSpeed: (sp) => set({ cineSpeed: sp }),
  jumpCinePhase: (target, frameId, exact) => {
    set({ cinePlaying: false });
    const session = get().sessionEpoch;
    void frameBus
      .request({ kind: 'cinePhaseJump', target, ...(frameId !== undefined ? { frameId, exact } : {}) })
      .then((res) => {
        if (res && res.kind === 'cinePhaseJump' && get().sessionEpoch === session) {
          get().setCineOffset(res.offset);
        }
      })
      .catch((e: unknown) => {
        console.warn('cinePhaseJump request failed', e instanceof Error ? e.message : e);
      });
  },
  setColor: (c) =>
    set((s) => {
      if (examClosed(s)) return s;
      const touchesBox =
        c.boxThetaMinRad !== undefined ||
        c.boxThetaMaxRad !== undefined ||
        c.boxRMinCm !== undefined ||
        c.boxRMaxCm !== undefined;
      const resetsBaseline =
        c.baselineShiftMps !== undefined && Math.abs(c.baselineShiftMps) < 1e-4;
      return constrainAcquisition({
        ...s,
        color: { ...s.color, ...c },
        ...(touchesBox ? { colorBoxCustom: true } : {}),
        ...(resetsBaseline ? { pisaTarget: null, pisaPrepared: false } : {}),
      });
    }),
  fitPresetColorBox: (angles) =>
    set((s) => {
      if (s.modality !== 'color' || s.colorBoxCustom || s.frozen || s.presetAnim || s.mode === 'exam' || s.ui.reviewMode) return s;
      return constrainAcquisition({ ...s, color: { ...s.color, ...angles } });
    }),
  resetColorBox: () =>
    set((s) => {
      if (examClosed(s)) return s;
      const viewId =
        s.mode === 'exam'
          ? null
          : (s.targetViewId ?? useHudStore.getState().hud?.view?.bestViewId ?? null);
      const box = colorBoxForView(
        viewId,
        s.settings.depthCm,
        (s.settings.sectorDeg * Math.PI) / 180,
        plaxSurveyOffsetDeg(s.presetAnim?.to ?? s.probe),
        loadCaseById(s.caseId).anatomy.rv.basalDiameterCm,
      );
      return constrainAcquisition({
        ...s,
        color: { ...s.color, ...box },
        colorBoxCustom: false,
      });
    }),
  preparePisa: (hud, target) => {
    const next = preparePisaState(get(), hud === undefined ? useHudStore.getState().hud : hud, target);
    if (!next) return false;
    set(next);
    return true;
  },
  setSpectral: (sp) =>
    set((s) => {
      if (examClosed(s)) return s;
      return constrainAcquisition({
        ...s, spectral: { ...s.spectral, ...sp },
        sweepManual: s.sweepManual || sp.sweepSpeedMmPerS !== undefined,
      });
    }),
  setCursor: (theta, depth) =>
    set((s) => {
      if (examClosed(s)) return s;
      const gateDepthCm = depth ?? s.gateDepthCm;
      const trCwPreset =
        s.modality === 'cw' && s.trCwPreset?.viewId === 'a4c'
          ? { ...s.trCwPreset, preferredValve: s.trCwPreset.alignedForTr ? ('tricuspid' as const) : ('mitral' as const) }
          : s.trCwPreset;
      return constrainWithCursor({
        ...s,
        trCwPreset,
        cursorThetaRad: theta,
        gateDepthCm,
        cursorCustom: true,
        ...(isCursorModality(s.modality)
          ? { cursorByMode: { ...(s.cursorByMode ?? {}), [s.modality]: { cursorThetaRad: theta, gateDepthCm } } }
          : {}),
      });
    }),
  selectA4cCwValve: (valve) =>
    set((s) => {
      if (examClosed(s) || s.mode === 'exam' || s.modality !== 'cw') return s;
      const sectorRad = (s.settings.sectorDeg * Math.PI) / 180;
      const half = Math.max(0, sectorRad / 2 - 0.04);
      const clampTh = (th: number) => Math.max(-half, Math.min(half, th));
      const clampDp = (r: number) => Math.max(2, Math.min(Math.max(2, s.settings.depthCm - 1), r));
      const tr = s.trCwPreset?.viewId === 'a4c' ? s.trCwPreset : null;
      const activePose = s.presetAnim ? s.presetAnim.to : s.probe;
      const currentAlignedPose = tr
        ? tr.alignedForTr
          ? tr.trAligned
          : tr.alignedForMitral && tr.mitralCw
            ? tr.mitralCw.control
            : tr.base
        : activePose;
      const canAlignProbe = !s.frozen && tr !== null && isUntouchedPresetPose(currentAlignedPose, activePose);
      const out: Partial<SimStore> = {};
      let nextCur: { cursorThetaRad: number; gateDepthCm: number };
      if (canAlignProbe && tr) {
        const wantTr = valve === 'tricuspid';
        const useMitralAligned = !wantTr && Boolean(tr.mitralCw);
        const targetPose = wantTr
          ? tr.trAligned
          : useMitralAligned && tr.mitralCw
            ? tr.mitralCw.control
            : tr.base;
        if (s.presetAnim && s.presetAnim.viewId === 'a4c') {
          out.presetAnim = { ...s.presetAnim, to: targetPose };
        } else {
          out.probe = targetPose;
        }
        out.trCwPreset = { ...tr, alignedForTr: wantTr, alignedForMitral: useMitralAligned, preferredValve: valve };
        nextCur = wantTr
          ? { cursorThetaRad: clampTh(tr.cursorThetaRad), gateDepthCm: clampDp(tr.gateDepthCm) }
          : useMitralAligned && tr.mitralCw
            ? { cursorThetaRad: clampTh(tr.mitralCw.cursorThetaRad), gateDepthCm: clampDp(tr.mitralCw.gateDepthCm) }
            : a4cCwValveCursor('mitral', s.settings.depthCm, sectorRad, inPlaneSteerDeg(tr.base));
      } else {
        nextCur = a4cCwValveCursor(valve, s.settings.depthCm, sectorRad, inPlaneSteerDeg(activePose));
      }
      const otherValve: A4cCwValve = valve === 'tricuspid' ? 'mitral' : 'tricuspid';
      const prevDef = spectralDefaultForView('cw', 'a4c', s.caseId, otherValve);
      const nextDef = spectralDefaultForView('cw', 'a4c', s.caseId, valve);
      const onOtherDefault =
        Math.abs(s.spectral.scaleMps - prevDef.scaleMps) < 1e-3 &&
        Math.abs(s.spectral.baselineShiftMps - prevDef.baselineShiftMps) < 1e-3;
      const trWouldClip =
        valve === 'tricuspid' && s.spectral.scaleMps - s.spectral.baselineShiftMps < 4.0;
      if (onOtherDefault || trWouldClip) {
        out.spectral = { ...s.spectral, ...nextDef, gainDb: s.spectral.gainDb };
      }
      return constrainWithAmm({
        ...s,
        ...out,
        ...nextCur,
        cursorCustom: true,
        cursorByMode: { ...(s.cursorByMode ?? {}), cw: nextCur },
      });
    }),
  selectA4cTdiSide: (side) =>
    set((s) => {
      if (examClosed(s) || s.mode === 'exam' || s.modality !== 'tdi') return s;
      const sectorRad = (s.settings.sectorDeg * Math.PI) / 180;
      const half = Math.max(0, sectorRad / 2 - 0.04);
      const clampTh = (th: number) => Math.max(-half, Math.min(half, th));
      const clampDp = (r: number) => Math.max(2, Math.min(Math.max(2, s.settings.depthCm - 1), r));
      const tr = s.trCwPreset?.viewId === 'a4c' ? s.trCwPreset : null;
      const activePose = s.presetAnim ? s.presetAnim.to : s.probe;
      const dyn =
        tr && tr.a4cTdi?.[side] && isUntouchedPresetPose(tr.base, activePose) ? tr.a4cTdi[side] : null;
      const steerRad = (inPlaneSteerDeg(activePose) * Math.PI) / 180;
      const nextCur = dyn
        ? { cursorThetaRad: clampTh(dyn.cursorThetaRad - steerRad), gateDepthCm: clampDp(dyn.gateDepthCm) }
        : a4cTdiAnnulusCursor(side, s.settings.depthCm, sectorRad, inPlaneSteerDeg(activePose));
      return constrainWithAmm({
        ...s,
        ...nextCur,
        cursorCustom: true,
        cursorByMode: { ...(s.cursorByMode ?? {}), tdi: nextCur },
      });
    }),
  setAnatomicalMmode: (patch) =>
    set((s) => {
      if (s.frozen || examClosed(s)) return s;
      const sectorRad = (s.settings.sectorDeg * Math.PI) / 180;
      return {
        anatomicalMmode: clampAnatomicalMmode(
          { ...s.anatomicalMmode, ...patch },
          s.settings.depthCm,
          sectorRad,
        ),
      };
    }),
  resetAnatomicalMmode: () =>
    set((s) => {
      if (s.frozen || examClosed(s)) return s;
      const sectorRad = (s.settings.sectorDeg * Math.PI) / 180;
      return {
        anatomicalMmode: clampAnatomicalMmode(
          {
            ...DEFAULT_ANATOMICAL_MMODE,
            enabled: s.anatomicalMmode.enabled,
            yCm: Math.min(DEFAULT_ANATOMICAL_MMODE.yCm, Math.max(2, s.settings.depthCm * 0.47)),
          },
          s.settings.depthCm,
          sectorRad,
        ),
      };
    }),
  setQuality: (q) => set({ quality: q }),
  setBackend: (b) => set({ rendererBackend: b }),
  setAnatomy: (a) => {
    const s = get();
    // Exam mode locks anatomy strictly to the standardized analytic baseline (Ronda 75).
    if (s.mode === 'exam' || s.anatomy === a) return;
    cancelPendingPresets();
    set({
      anatomy: a,
      aiReport: null,
      presetAnim: null,
      a5cFramedPreset: null,
      trCwPreset: null,
      pwAlignPreset: null,
      activeTool: 'none',
      activeMeasurementId: null,
    });
  },
  setImageFormation: (f) => set({ imageFormation: f }),
  setArtifactLab: (v) => set({ artifactLab: v }),

  startPresetView: (viewId, opts) => {
    if (get().mode === 'exam' || opts?.signal?.aborted) return;
    const prevViewId = get().targetViewId;
    const token = nextPresetToken(viewId);
    // Recording targetViewId synchronously prevents an in-flight caseReady -> openOnStartView() from overriding
    // a preset view the learner just clicked immediately after switching cases.
    let postureChanged = false;
    if (!opts?.instant) {
      const isSubcostal = viewId.startsWith('subcostal-');
      const curPos = get().patient.position;
      const nextPos = isSubcostal
        ? 'subcostal-supine'
        : curPos === 'subcostal-supine'
          ? 'left-lateral'
          : curPos;
      postureChanged = nextPos !== curPos;
      // Start a breath only for an untouched resting case. A learner's own
      // respiration setting survives changing windows, except a subcostal sniff.
      const breathe = viewId === 'subcostal-ivc' && get().respirationSource === 'default' &&
        get().patient.respiration === 'expiration';
      const endSniff =
        viewId !== 'subcostal-ivc' &&
        (get().respirationSource === 'ivc' ||
          (curPos === 'subcostal-supine' && get().patient.respiration === 'inspiration'));
      set((s) => ({
        targetViewId: viewId,
        ...presetSweep(s, viewId),
        pisaTarget: null, pisaPrepared: false,
        a5cFramedPreset: null,
        trCwPreset: null,
        pwAlignPreset: null,
        ...(viewId !== prevViewId ? { spectralByMode: {} } : {}),
        ...(viewId === s.presetFrequency?.viewId ? {} : restorePresetFrequency(s)),
        ...(postureChanged || endSniff || breathe
          ? {
              patient: { ...s.patient, position: nextPos,
                respiration: breathe ? 'free-breathing' : endSniff ? 'expiration' : s.patient.respiration },
              respirationSource: breathe ? 'ivc' : endSniff ? 'default' : s.respirationSource,
            }
          : {}),
      }));
    }
    type CwOutflowTarget = { control: ProbeControl; cursorThetaRad?: number; gateDepthCm?: number };
    type TrCwTarget = {
      control: ProbeControl;
      cursorThetaRad: number;
      gateDepthCm: number;
      mitralCw?: { control: ProbeControl; cursorThetaRad: number; gateDepthCm: number };
      rvTdi?: { cursorThetaRad: number; gateDepthCm: number };
      a4cTdi?: {
        septal?: { cursorThetaRad: number; gateDepthCm: number };
        lateral?: { cursorThetaRad: number; gateDepthCm: number };
      };
    };
    type PwAlignTarget = { control: ProbeControl; cursorThetaRad?: number; gateDepthCm?: number };
    const begin = (
      canonical: ProbeControl,
      cwOutflow?: CwOutflowTarget,
      trCw?: TrCwTarget,
      pwAligned?: PwAlignTarget,
      lateralHinge?: CursorPosition,
      a5c2d?: ProbeControl,
    ) =>
      set((s) => {
        // the pose arrives asynchronously: a session started or a preset cancelled meanwhile does not get it, even if it
        // went back to practice by then
        if (token !== currentPresetToken() || s.mode === 'exam') return s;
        if (viewId !== s.presetFrequency?.viewId) s = { ...s, ...restorePresetFrequency(s) };
        const anatomy = loadCaseById(s.caseId).anatomy;
        const presetSectorDegs = new Set([DEFAULT_ACQUISITION.sectorDeg, 78, 84, 86, 88, 90, 92, 94, 96, 98, 100]);
        const overview = viewId === 'a4c' && (s.modality === '2d' || s.modality === 'color') && !s.activeMeasurementId &&
          presetSectorDegs.has(s.settings.sectorDeg) &&
          s.settings.zoom === 1;
        // Steer cleanly in-plane (zero plane obliquity!) so RV free wall, LV apex, and RV crescent stay unclipped.
        let to = canonical;
        const clean2d =
          s.modality === '2d' &&
          !s.activeMeasurementId &&
          s.settings.zoom === 1 &&
          s.anatomy === 'analytic';
        const arA4cClear = overview && s.anatomy === 'analytic' && anatomy.aorta.sinusCm >= 3.8;
        if (overview) to = steerSectorInPlane(arA4cClear ? nudgedControl(canonical, -2.5, 0) : canonical, -6);
        else if (clean2d && viewId === 'psax-pm') to = steerSectorInPlane(canonical, opts?.byLearner === true ? -11.5 : -8.5);
        else if (clean2d && viewId === 'psax-mv') to = steerSectorInPlane(canonical, -2.5);
        else if (clean2d && viewId === 'psax-av') {
          // Dilated AR roots (sinusCm >= 3.8, MAPSE 1.5 cm) descend sharply in systole so -1.5°
          // keeps FIN SIST aortic cusps cleanly in plane; significant effusions use -0.8° to keep
          // the LA unflattened; dry non-calcified normal roots use +0.35° to clear ED cusp bellies.
          const avTilt =
            opts?.byLearner !== true
              ? 0
              : anatomy.aorta.sinusCm >= 3.8
                ? -1.5
                : anatomy.pericardium.effusionCm >= 0.8
                  ? -0.8
                  : anatomy.aorticValve.calcification < 0.3
                    ? 0.35
                    : 0;
          to = steerSectorInPlane(avTilt ? nudgedControl(canonical, avTilt, 0) : canonical, 3.0);
        }
        else if (clean2d && viewId === 'rv-focused') to = steerSectorInPlane(canonical, -5.0);
        else if (clean2d && viewId === 'a3c') to = canonical;
        else if (clean2d && viewId === 'subcostal-4c') to = steerSectorInPlane(canonical, 3.5);
        // Steer the 2D survey within the selected sector, leaving measurement presets on axis.
        const plaxOverview = viewId === 'plax' && s.anatomy === 'analytic' && s.modality === '2d' &&
          !s.activeMeasurementId && s.settings.zoom === 1 &&
          (s.settings.sectorDeg === DEFAULT_ACQUISITION.sectorDeg || s.settings.sectorDeg === 100);
        if (plaxOverview) to = framePlaxOutflow(canonical, s.settings.sectorDeg);
        const baseTo = to;
        const pairA5c =
          viewId === 'a5c' &&
          !opts?.aorticOutflow &&
          s.modality !== 'cw';
        const frameA3cFor2d =
          viewId === 'a3c' &&
          !opts?.aorticOutflow &&
          s.modality !== 'cw' &&
          Boolean(cwOutflow);
        const useA5cCwAligned =
          (viewId === 'a5c' || viewId === 'a3c') &&
          !opts?.aorticOutflow &&
          s.modality === 'cw' &&
          Boolean(cwOutflow);
        const useTrCwAligned =
          (viewId === 'a4c' || viewId === 'rv-focused') &&
          s.modality === 'cw' &&
          Boolean(trCw) &&
          (viewId === 'rv-focused' || defaultA4cCwValveForCase(s.caseId) === 'tricuspid');
        const useMitralCwAligned =
          viewId === 'a4c' &&
          s.modality === 'cw' &&
          !useTrCwAligned &&
          Boolean(trCw?.mitralCw);
        const usePwAligned =
          (viewId === 'a5c' || viewId === 'psax-av') &&
          s.modality === 'pw' &&
          Boolean(pwAligned);
        const framedA5cPose = pairA5c
          ? (a5c2d ?? steerSectorInPlane(nudgedControl(canonical, -2.5, 3.0), -2.5))
          : baseTo;
        const colorA5cPose = pairA5c && s.anatomy === 'analytic'
          ? nudgedControl(canonical, A5C_COLOR_FRAMING_TILT_DEG, 0)
          : undefined;
        if (usePwAligned && pwAligned) to = pwAligned.control;
        else if (pairA5c) to = s.modality === 'color' ? colorA5cPose ?? canonical : framedA5cPose;
        else if (useA5cCwAligned && cwOutflow) to = cwOutflow.control;
        else if (useTrCwAligned && trCw) to = trCw.control;
        else if (useMitralCwAligned && trCw?.mitralCw) to = trCw.mitralCw.control;
        const a5cFramedPreset =
          pairA5c || frameA3cFor2d || (viewId === 'a3c' && useA5cCwAligned)
            ? {
                ...(viewId === 'a3c' ? { viewId: 'a3c' as const, active: useA5cCwAligned } : {}),
                framed: framedA5cPose,
                ...(colorA5cPose ? { color: colorA5cPose } : {}),
                outflow: cwOutflow?.control ?? canonical,
                ...(cwOutflow?.cursorThetaRad !== undefined && cwOutflow?.gateDepthCm !== undefined
                  ? { cursorThetaRad: cwOutflow.cursorThetaRad, gateDepthCm: cwOutflow.gateDepthCm }
                  : {}),
              }
            : null;
        const trCwPreset =
          (viewId === 'a4c' || viewId === 'rv-focused') && trCw
            ? {
                viewId: viewId as 'a4c' | 'rv-focused',
                base: baseTo,
                trAligned: trCw.control,
                cursorThetaRad: trCw.cursorThetaRad,
                gateDepthCm: trCw.gateDepthCm,
                alignedForTr: useTrCwAligned,
                ...(trCw.mitralCw ? { mitralCw: trCw.mitralCw, alignedForMitral: useMitralCwAligned } : {}),
                ...(trCw.rvTdi ? { rvTdi: trCw.rvTdi } : {}),
                ...(trCw.a4cTdi ? { a4cTdi: trCw.a4cTdi } : {}),
              }
            : null;
        const pwAlignPreset =
          (viewId === 'a5c' || viewId === 'psax-av') && !opts?.aorticOutflow
            ? {
                viewId: viewId as 'a5c' | 'psax-av',
                base: viewId === 'a5c' ? framedA5cPose : baseTo,
                aligned: pwAligned?.control ?? null,
                cursorThetaRad: pwAligned?.cursorThetaRad,
                gateDepthCm: pwAligned?.gateDepthCm,
                active: usePwAligned,
              }
            : null;
        const hasEffusion = anatomy.pericardium.effusionCm >= 1.0;
        const dilatedHeart =
          anatomy.aorta.sinusCm >= 3.8 ||
          anatomy.lv.eddCm >= 6.0 ||
          anatomy.la.volumeMl >= 80 ||
          anatomy.rv.basalDiameterCm >= 4.5;
        const dilatedSurvey =
          opts?.byLearner === true &&
          s.modality === '2d' &&
          !s.activeMeasurementId &&
          s.anatomy === 'analytic' &&
          (dilatedHeart || hasEffusion) &&
          (viewId === 'plax' || viewId === 'a2c' || viewId === 'a3c' || viewId === 'a5c' || viewId === 'rv-focused');
        const dilatedPlax = (viewId === 'plax' && hasEffusion) || dilatedSurvey;
        const deepSurvey = overview || dilatedPlax ||
          (s.modality === 'color' && deepColorSurvey(s, viewId, anatomy));
        // Leaving a significant-effusion PLAX whose 18 cm depth was preset-set resets programmatic
        // jumps (e.g. autoMeasureOrchestrator -> psax-av/psax-pm) back to the target view's range,
        // while preserving manual learner depths (presetDepthCm === null) and non-effusion retries.
        const leavingEffusionPlax =
          prevViewId === 'plax' && viewId !== 'plax' && hasEffusion && s.settings.depthCm === s.presetDepthCm;
        // A depth the learner did not choose: the default, or, for a preset the learner pressed, one a preset set.
        const presetDepth = s.settings.depthCm === DEFAULT_ACQUISITION.depthCm ||
          (opts?.byLearner === true && s.settings.depthCm === s.presetDepthCm) ||
          leavingEffusionPlax;
        // Leave room for the atrial roofs as they fill, including the dilated heart, and for the
        // descending aorta behind a significant posterior pericardial effusion in PLAX.
        const subcostalDeep =
          opts?.byLearner === true &&
          viewId === 'subcostal-4c' &&
          s.modality === '2d' &&
          !s.activeMeasurementId &&
          s.anatomy === 'analytic';
        const a5cFraming =
          opts?.byLearner === true &&
          viewId === 'a5c' &&
          s.modality === '2d' &&
          !s.activeMeasurementId &&
          s.anatomy === 'analytic';
        const a3cDeep =
          opts?.byLearner === true &&
          viewId === 'a3c' &&
          s.modality === '2d' &&
          !s.activeMeasurementId &&
          s.anatomy === 'analytic';
        const a5cDepth =
          anatomy.lv.eddCm >= 6.0 && anatomy.la.volumeMl >= 80
            ? 18
            : hasEffusion
              ? 17
              : anatomy.la.volumeMl >= 80
                ? 16
                : 15;
        let depthCm = subcostalDeep && presetDepth
          ? (dilatedHeart ? 19 : 18)
          : a5cFraming && presetDepth
            ? a5cDepth
            : a3cDeep && presetDepth && !dilatedHeart && !hasEffusion
              ? 17
              : deepSurvey && presetDepth
                ? 18
                : leavingEffusionPlax
                  ? (() => {
                      const [lo, hi] = getViewTarget(viewId).recommendedDepthRangeCm;
                      return Math.max(lo, Math.min(hi, DEFAULT_ACQUISITION.depthCm));
                    })()
                  : s.settings.depthCm;
        if (opts?.byLearner && presetDepth) {
          const [lo, hi] = getViewTarget(viewId).recommendedDepthRangeCm;
          const desired = subcostalDeep
            ? (dilatedHeart ? 19 : 18)
            : a5cFraming
              ? a5cDepth
              : a3cDeep && !dilatedHeart && !hasEffusion
                ? 17
                : deepSurvey
                  ? 18
                  : DEFAULT_ACQUISITION.depthCm;
          depthCm = Math.max(lo, Math.min(hi, desired));
        }
        const autoWidePresetSectors = new Set([78, 84, 86, 88, 90, 92, 94, 96, 98]);
        const wide2dSectorDeg =
          overview
            ? 100
            : opts?.byLearner === true && s.modality === '2d' && !s.activeMeasurementId && s.anatomy === 'analytic' && s.settings.zoom === 1
              ? viewId === 'rv-focused'
                ? 96
                : viewId === 'a5c'
                  ? 92
                  : viewId === 'subcostal-4c' && (dilatedHeart || hasEffusion)
                    ? 94
                    : viewId === 'psax-mv'
                      ? 90
                      : viewId === 'subcostal-ivc' && (dilatedHeart || hasEffusion)
                        ? 88
                        : viewId === 'psax-pm'
                          ? 96
                          : viewId === 'psax-av'
                            ? 94
                            : viewId === 'a3c'
                              ? (dilatedHeart || hasEffusion ? 88 : 84)
                              : viewId === 'a2c' && (dilatedHeart || hasEffusion)
                                ? 90
                                : autoWidePresetSectors.has(s.settings.sectorDeg)
                                  ? DEFAULT_ACQUISITION.sectorDeg
                                  : null
              : null;
        const settings = wide2dSectorDeg !== null || depthCm !== s.settings.depthCm ? {
          ...s.settings,
          ...(wide2dSectorDeg !== null ? { sectorDeg: wide2dSectorDeg } : {}),
          depthCm,
          focusCm: Math.min(s.settings.focusCm, depthCm),
        } : s.settings;
        const depthSet = settings.depthCm !== s.settings.depthCm ? { presetDepthCm: settings.depthCm } : {};
        const box = colorBoxForView(
          viewId,
          settings.depthCm,
          (settings.sectorDeg * Math.PI) / 180,
          plaxSurveyOffsetDeg(to),
          anatomy.rv.basalDiameterCm,
        );
        const sectorRad = (settings.sectorDeg * Math.PI) / 180;
        const halfSector = Math.max(0, sectorRad / 2 - 0.04);
        const tapse = lateralHinge && (viewId === 'rv-focused' || viewId === 'a4c') && s.anatomy === 'analytic'
          ? {
              // The worker measured on the canonical plane. A4C overview
              // may already have electronically steered this same plane.
              cursorThetaRad: Math.max(-halfSector, Math.min(halfSector,
                lateralHinge.cursorThetaRad - (inPlaneSteerDeg(baseTo) - inPlaneSteerDeg(canonical)) * Math.PI / 180)),
              gateDepthCm: Math.max(2, Math.min(settings.depthCm - 1, lateralHinge.gateDepthCm)),
            }
          : undefined;
        const pwCur =
          s.modality === 'm-mode' && tapse ? tapse
          : usePwAligned && pwAligned && pwAligned.cursorThetaRad !== undefined && pwAligned.gateDepthCm !== undefined
            ? {
                cursorThetaRad: Math.max(-halfSector, Math.min(halfSector, pwAligned.cursorThetaRad)),
                gateDepthCm: Math.max(2, Math.min(Math.max(2, settings.depthCm - 1), pwAligned.gateDepthCm)),
              }
            : useA5cCwAligned && cwOutflow && cwOutflow.cursorThetaRad !== undefined && cwOutflow.gateDepthCm !== undefined
              ? {
                  cursorThetaRad: Math.max(-halfSector, Math.min(halfSector, cwOutflow.cursorThetaRad)),
                  gateDepthCm: Math.max(2, Math.min(Math.max(2, settings.depthCm - 1), cwOutflow.gateDepthCm)),
                }
            : useTrCwAligned && trCw
              ? {
                  cursorThetaRad: Math.max(-halfSector, Math.min(halfSector, trCw.cursorThetaRad)),
                  gateDepthCm: Math.max(2, Math.min(Math.max(2, settings.depthCm - 1), trCw.gateDepthCm)),
                }
            : useMitralCwAligned && trCw?.mitralCw
              ? {
                  cursorThetaRad: Math.max(-halfSector, Math.min(halfSector, trCw.mitralCw.cursorThetaRad)),
                  gateDepthCm: Math.max(2, Math.min(Math.max(2, settings.depthCm - 1), trCw.mitralCw.gateDepthCm)),
                }
            : viewId === 'rv-focused' && s.modality === 'tdi' && trCw?.rvTdi
              ? {
                  cursorThetaRad: Math.max(-halfSector, Math.min(halfSector, trCw.rvTdi.cursorThetaRad)),
                  gateDepthCm: Math.max(2, Math.min(Math.max(2, settings.depthCm - 1), trCw.rvTdi.gateDepthCm)),
                }
            : viewId === 'a4c' && s.modality === 'tdi' && trCw?.a4cTdi?.septal
              ? {
                  cursorThetaRad: Math.max(
                    -halfSector,
                    Math.min(halfSector, trCw.a4cTdi.septal.cursorThetaRad - (inPlaneSteerDeg(to) * Math.PI) / 180),
                  ),
                  gateDepthCm: Math.max(2, Math.min(Math.max(2, settings.depthCm - 1), trCw.a4cTdi.septal.gateDepthCm)),
                }
              : spectralCursorForView(
                  s.modality,
                  viewId,
                  settings.depthCm,
                  sectorRad,
                  viewId === 'plax' ? plaxSurveyOffsetDeg(to) : inPlaneSteerDeg(to),
                  s.caseId,
                );
        const spectralRefresh =
          viewId !== prevViewId && isSpectralModality(s.modality)
            ? {
                spectral: {
                  ...s.spectral,
                  ...(s.modality === 'pw' && { gateLengthCm: spectralDefaultsFor('pw').gateLengthCm }),
                  ...spectralDefaultForView(s.modality as SpectralModality, viewId, s.caseId),
                  gainDb: s.spectral.gainDb,
                },
              }
            : {};
        // the opening jump (decision 343) yields to a probe moved while its pose was on the way
        if (opts?.instant)
          return atStartProbe(s.probe)
            ? constrainWithAmm({
                ...s,
                ...spectralRefresh,
                ...presetSweep({ ...s, ...spectralRefresh }, viewId),
                settings,
                ...depthSet,
                ...usePresetFrequency(s, viewId, to),
                probe: to,
                presetAnim: null,
                a5cFramedPreset,
                trCwPreset,
                pwAlignPreset,
                targetViewId: viewId,
                pisaTarget: null, pisaPrepared: false,
                frozen: false,
                ...(!s.colorBoxCustom ? { color: { ...s.color, ...box } } : {}),
                ...(!s.cursorCustom ? pwCur : {}),
              })
            : s;
        const from = { ...s.probe };
        return constrainWithAmm({
          ...s,
          ...spectralRefresh,
          settings,
          ...depthSet,
          presetAnim: {
            from,
            to,
            startMs: performance.now(),
            durationMs: presetGlideMs(from, to, opts?.byLearner === true),
            viewId,
            ...(tapse ? { tapse } : {}),
          },
          targetViewId: viewId,
          a5cFramedPreset,
          trCwPreset,
          pwAlignPreset,
          pisaTarget: null, pisaPrepared: false,
          frozen: false,
          teachingPointerOn: false,
          teachingArrows: [],
          color: { ...s.color, ...box },
          colorBoxCustom: false,
          ...pwCur,
          cursorCustom: false,
          cursorByMode: {},
        });
      });
    // When switching posture (e.g. left-lateral <-> subcostal-supine), yield 2 animation frames so
    // the simulator worker receives the rebuilt thorax before computing the canonical probe pose.
    const waitPosture =
      postureChanged && typeof requestAnimationFrame === 'function'
        ? new Promise<void>((resolve) =>
            requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
          )
        : Promise.resolve();
    // the pose comes from the worker's own models — the ones the image is traced from (audit B7); without a
    // worker (tests, inline mode) the main-thread copies answer, as they did before
    return waitPosture
      .then(() => {
        if (token !== currentPresetToken() || get().mode === 'exam') return null;
        const measure = get().activeMeasurementId;
        const plaxDilatedClean =
          viewId === 'plax' &&
          !measure &&
          get().modality === '2d' &&
          get().anatomy === 'analytic' &&
          loadCaseById(get().caseId).anatomy.aorta.sinusCm >= 3.8;
        const focus = measure && ['mr-vena-contracta', 'mr-pisa-radius', 'mr-vmax', 'mr-vti'].includes(measure)
          ? 'mr'
          : plaxDilatedClean
            ? ('plax-own-space' as const)
            : undefined;
        const needA5cCw = (viewId === 'a5c' || viewId === 'a3c') && !opts?.aorticOutflow && !focus;
        const needDirectPwAlign =
          (viewId === 'a5c' || viewId === 'psax-av') &&
          !opts?.aorticOutflow &&
          get().modality === 'pw';
        if (!needA5cCw && !needDirectPwAlign) {
          return frameBus
            .request({ kind: 'canonicalControl', viewId, focus }, opts?.signal)
            .then((base) => ({ base, cw: null as typeof base, pw: null as typeof base }));
        }
        const a5cCwFocus =
          (loadCaseById(get().caseId).hemodynamics.regurgitation?.ar?.eroaCm2 ?? 0) >= 0.15
            ? ('ar-cw' as const)
            : ('av-cw' as const);
        return Promise.all([
          frameBus.request({ kind: 'canonicalControl', viewId, focus }, opts?.signal),
          needA5cCw
            ? frameBus.request({ kind: 'canonicalControl', viewId, focus: a5cCwFocus }, opts?.signal).catch(() => null)
            : Promise.resolve(null),
          needDirectPwAlign
            ? frameBus
                .request({
                  kind: 'canonicalControl',
                  viewId,
                  focus: viewId === 'a5c' ? 'lvot-pw-intercostal' : 'rvot-pw',
                }, opts?.signal)
                .catch(() => null)
            : Promise.resolve(null),
        ]).then(([base, cw, pw]) => ({ base, cw, pw }));
      })
      .then((pair) => {
        if (token !== currentPresetToken() || get().mode === 'exam' || !pair) return;
        const { base: res, cw, pw } = pair;
        const cwTarget: CwOutflowTarget | undefined =
          cw && cw.kind === 'canonicalControl'
            ? {
                control: clampProbe(cw.control),
                cursorThetaRad: cw.cursorThetaRad,
                gateDepthCm: cw.gateDepthCm,
              }
            : undefined;
        const trCwTarget: TrCwTarget | undefined =
          res && res.kind === 'canonicalControl' && res.trCw
            ? {
                control: clampProbe(res.trCw.control),
                cursorThetaRad: res.trCw.cursorThetaRad,
                gateDepthCm: res.trCw.gateDepthCm,
                ...(res.mitralCw
                  ? {
                      mitralCw: {
                        control: clampProbe(res.mitralCw.control),
                        cursorThetaRad: res.mitralCw.cursorThetaRad,
                        gateDepthCm: res.mitralCw.gateDepthCm,
                      },
                    }
                  : {}),
                ...(res.rvTdi ? { rvTdi: res.rvTdi } : {}),
                ...(res.a4cTdi ? { a4cTdi: res.a4cTdi } : {}),
              }
            : undefined;
        const pwTarget: PwAlignTarget | undefined =
          pw && pw.kind === 'canonicalControl'
            ? { control: clampProbe(pw.control), cursorThetaRad: pw.cursorThetaRad, gateDepthCm: pw.gateDepthCm }
            : undefined;
        if (res && res.kind === 'canonicalControl') {
          const tapse = res.cursorThetaRad !== undefined && res.gateDepthCm !== undefined
            ? { cursorThetaRad: res.cursorThetaRad, gateDepthCm: res.gateDepthCm } : undefined;
          const a5c2d = res.a5c2d ? clampProbe(res.a5c2d) : undefined;
          begin(clampProbe(res.control), cwTarget, trCwTarget, pwTarget, tapse, a5c2d);
          // Handle race: learner switched into PW while a 2D A5C / PSAX-AV preset request was still in flight.
          const afterBegin = get();
          const curPw = afterBegin.pwAlignPreset;
          if (
            curPw &&
            !curPw.aligned &&
            !curPw.active &&
            afterBegin.modality === 'pw' &&
            !afterBegin.frozen &&
            !afterBegin.cursorCustom &&
            afterBegin.mode !== 'exam'
          ) {
            const epoch = afterBegin.sessionEpoch;
            const focusPw = curPw.viewId === 'a5c' ? ('lvot-pw-intercostal' as const) : ('rvot-pw' as const);
            void frameBus
              .request({ kind: 'canonicalControl', viewId: curPw.viewId, focus: focusPw })
              .then((pwRes) => {
                if (!pwRes || pwRes.kind !== 'canonicalControl') return;
                const aligned = clampProbe(pwRes.control);
                set((now) => {
                  const p = now.pwAlignPreset;
                  if (
                    now.sessionEpoch !== epoch ||
                    now.modality !== 'pw' ||
                    now.frozen ||
                    now.cursorCustom ||
                    now.mode === 'exam' ||
                    !p ||
                    p.viewId !== curPw.viewId ||
                    p.active
                  ) {
                    return now;
                  }
                  const curActive = now.presetAnim ? now.presetAnim.to : now.probe;
                  if (!isUntouchedPresetPose(curPw.base, curActive)) return now;
                  const half = Math.max(0, (now.settings.sectorDeg * Math.PI) / 360 - 0.04);
                  const cursorPatch =
                    pwRes.cursorThetaRad !== undefined && pwRes.gateDepthCm !== undefined
                      ? {
                          cursorThetaRad: Math.max(-half, Math.min(half, pwRes.cursorThetaRad)),
                          gateDepthCm: Math.max(2, Math.min(Math.max(2, now.settings.depthCm - 1), pwRes.gateDepthCm)),
                        }
                      : {};
                  return constrainWithAmm({
                    ...now,
                    ...(now.presetAnim && now.presetAnim.viewId === curPw.viewId
                      ? { presetAnim: { ...now.presetAnim, to: aligned } }
                      : { probe: aligned }),
                    pwAlignPreset: {
                      ...p,
                      aligned,
                      cursorThetaRad: pwRes.cursorThetaRad,
                      gateDepthCm: pwRes.gateDepthCm,
                      active: true,
                    },
                    ...cursorPatch,
                  });
                });
              })
              .catch(() => {});
          }
          return;
        }
        // no worker answered (tests, inline mode): the main-thread copies compute it, loaded on demand so the
        // anatomy engine stays out of the entry chunk
        return Promise.all([
          import('../caseModels'),
          import('@/simulator/windows/viewTargets'),
        ]).then(async ([cm, vt]) => {
          const { heart, thorax, tables } = cm.getCaseModels(get().caseId, get().patient, get().windowDifficulty);
          let control = vt.canonicalControl(vt.getViewTarget(viewId), heart, thorax);
          if ((viewId === 'rv-focused' || viewId === 'a4c' || viewId === 'a5c' || viewId === 'subcostal-4c') && get().anatomy === 'analytic') {
            const { focusAnalyticApicalFiveChamber, focusAnalyticRightVentricle, focusAnalyticSubcostalFourChamber, rvTapsePresetCursor } = await import('@/simulator/windows/rightAtrialFocus');
            if (viewId === 'subcostal-4c') {
              control = focusAnalyticSubcostalFourChamber(control, heart, thorax, tables);
              return begin(clampProbe(control), cwTarget, trCwTarget);
            }
            if (viewId === 'a5c') {
              const a5c2d = focusAnalyticApicalFiveChamber(control, heart, thorax, tables);
              return begin(clampProbe(control), cwTarget, trCwTarget, pwTarget, undefined, clampProbe(a5c2d));
            }
            if (viewId === 'rv-focused') control = focusAnalyticRightVentricle(control, heart, thorax, tables);
            const tapse = rvTapsePresetCursor(control, heart, thorax, tables);
            return begin(clampProbe(control), cwTarget, trCwTarget, pwTarget, tapse);
          }
          begin(clampProbe(control), cwTarget, trCwTarget);
        });
      })
      .catch((e: unknown) => {
        if (token === currentPresetToken()) cancelPendingPresets();
        console.warn('preset view request failed', e instanceof Error ? e.message : e);
      });
  },
  tickPresetAnimation: (nowMs) =>
    set((s) => {
      const a = s.presetAnim;
      if (!a) return s;
      const t = (nowMs - a.startMs) / a.durationMs;
      const probe = lerpControl(a.from, a.to, easeInOut(t));
      return t >= 1
        ? { probe: a.to, presetAnim: null, ...usePresetFrequency(s, a.viewId, a.to) }
        : { probe };
    }),
  resetProbe: () => {
    const cur = get();
    if (cur.frozen || examClosed(cur)) return;
    // a preset pose still on its way does not undo the reset.
    cancelPendingPresets();
    set((s) => {
      if (s.frozen || examClosed(s)) return s;
      return {
        ...restorePresetFrequency(s),
        ...presetSweep(s, null),
        probe: { ...START_PROBE },
        presetAnim: null,
        a5cFramedPreset: null,
        trCwPreset: null,
        pwAlignPreset: null,
      };
    });
  },
  openOnStartView: () => {
    const s = get();
    if (s.mode !== 'sandbox' || s.presetAnim || s.targetViewId) return;
    if (atStartProbe(s.probe)) s.startPresetView(START_VIEW_ID, { instant: true });
  },
});
