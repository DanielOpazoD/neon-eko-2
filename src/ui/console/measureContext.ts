import { pisaEligible, type PisaTarget } from '@/clinical/pisa';
import {
  fractionalAreaChange,
  fractionalShorteningPct,
  lvMassDevereuxG,
  relativeWallThickness,
} from '@/clinical/formulas';
import { currentStudy, hasInvalidTechnique } from '@/education/multiBeat';
import { measuredRightAtrialPressure } from '@/education/report';
import { CW_MITRAL_CORE_MIN_MPS, gateOnTarget, type GateContext } from '@/education/technique';
import { rvAreaStudy, rvVolumeStudy } from '@/education/rvVolumeStudy';
import { biplaneVolume, lvAxisNote, lvSimpsonStudy, type SimpsonPlane } from '@/education/simpsonStudy';
import { Structure } from '@/simulator/anatomy/tissue';
import type { GateInfo, SimOutput } from '@/simulator/core/protocol';
import { sameAcquisitionStudy } from '@/simulator/measurements/acquisitionPose';
import { inPhaseWindow, inWindow, type PhaseMarks } from '@/simulator/measurements/phaseWindow';
import {
  getMeasurementSpec,
  MEASUREMENT_SPECS,
  type MeasurementSpec,
  type MeasurementTool,
  type PhaseRequirement,
} from '@/simulator/measurements/protocol';
import { isTruncatedAutoVolume, type Measurement } from '@/simulator/measurements/types';
import { isSpectralModality, isStripModality } from '@/simulator/renderer/modality';
import type { ImagingModality } from '@/simulator/renderer/types';
import { reprojectStripGeometry } from '../display/measurementPlacement';

/** Compact Spanish clinical label for a required cardiac phase, or null when phase-agnostic. */
export function phaseTag(phase: PhaseRequirement): string | null {
  switch (phase) {
    case 'ed':
      return 'TD';
    case 'es':
      return 'TS';
    case 'mid-systole':
      return 'Mesosíst.';
    case 'mid-diastole':
      return 'Mesodiást.';
    case 'early-diastole':
      return 'Diást. temp.';
    case 'late-diastole':
      return 'Diást. tard.';
    case 'systole':
      return 'Sístole';
    case 'diastole':
      return 'Diástole';
    case 'any':
      return null;
  }
}

/** Whether a free measurement tool can meaningfully capture on the active imaging modality. */
export function isFreeToolCompatible(
  tool: MeasurementTool | 'none',
  modality: ImagingModality,
): boolean {
  switch (tool) {
    case 'caliper':
      return modality === '2d' || modality === 'color' || modality === 'm-mode' || modality === 'cmm';
    case 'area':
    case 'simpson':
      return modality === '2d' || modality === 'color';
    case 'velocity':
    case 'vti':
    case 'auto-vti':
    case 'slope':
      return isSpectralModality(modality);
    case 'tapse':
      return modality === 'm-mode' || modality === 'cmm';
    case 'time':
      return isStripModality(modality);
    default:
      return true;
  }
}

/** Recommended modality to switch to when a free tool is armed on an incompatible modality. */
export function defaultModalityForTool(tool: MeasurementTool): ImagingModality {
  switch (tool) {
    case 'caliper':
    case 'area':
    case 'simpson':
      return '2d';
    case 'tapse':
      return 'm-mode';
    case 'velocity':
    case 'vti':
    case 'auto-vti':
    case 'slope':
    case 'time':
      return 'pw';
  }
}

/**
 * Compatibility of an armed capture session (protocol spec or free tool) with the current modality.
 * Returns `ok: true` when ready, or `ok: false` with the best target modality to switch to in 1 click.
 */
export function captureModalityCheck(
  spec: MeasurementSpec | undefined,
  activeTool: MeasurementTool | 'none',
  modality: ImagingModality,
): { ok: boolean; suggestedModality: ImagingModality | null } {
  if (spec) {
    if (spec.modalities.includes(modality)) return { ok: true, suggestedModality: null };
    return { ok: false, suggestedModality: spec.modalities[0] ?? '2d' };
  }
  if (activeTool === 'none') return { ok: true, suggestedModality: null };
  if (isFreeToolCompatible(activeTool, modality)) return { ok: true, suggestedModality: null };
  return { ok: false, suggestedModality: defaultModalityForTool(activeTool) };
}

/**
 * Protocol measurements clinically applicable to the currently recognized view, ordered with
 * required measurements first, then measurements matching the active modality, then other
 * modalities on the same view. LVOT diameter is offered only in PLAX.
 */
export function specsForView(
  viewId: string | null,
  modality: ImagingModality,
  requiredIds: readonly string[],
): MeasurementSpec[] {
  if (!viewId) return [];
  const reqSet = new Set(requiredIds);
  const matching = MEASUREMENT_SPECS.filter((spec) => spec.views.includes(viewId));
  return matching.sort((a, b) => {
    const aMod = a.modalities.includes(modality) ? 0 : 1;
    const bMod = b.modalities.includes(modality) ? 0 : 1;
    if (aMod !== bMod) return aMod - bMod;
    const aReq = reqSet.has(a.id) ? 0 : 1;
    const bReq = reqSet.has(b.id) ? 0 : 1;
    if (aReq !== bReq) return aReq - bReq;
    return 0;
  });
}

/**
 * Labelled measurements taken one after the other on the same frozen image, in the order an echocardiographer takes
 * them. A spec belongs to one sequence at most. PLAX goes from the end-diastolic calipers to the end-systolic ones; the
 * learner chooses the frame (TD/TS) between them.
 */
export const MEASURE_CHAINS: readonly (readonly string[])[] = [
  ['ivsd', 'lv-edd', 'lvpwd', 'aortic-root', 'lv-esd', 'la-ap'],
  ['lv-edv-simpson', 'lv-esv-simpson', 'la-volume'],
  ['rv-edv', 'rv-esv'],
  ['mitral-e', 'mitral-a', 'mitral-dt'],
  ['pv-s', 'pv-d', 'pv-ar', 'pv-ar-duration'],
  ['hv-s', 'hv-d', 'hv-ar'],
  ['av-vti', 'av-vmax'],
  ['ar-vmax', 'ar-pht'],
  ['mr-vmax', 'mr-vti'],
];

/** The spec measures on this modality and, when a view is given, on this view. */
function fitsImage(spec: MeasurementSpec, viewId: string | null, modality: ImagingModality): boolean {
  return spec.modalities.includes(modality) && (viewId === null || spec.views.includes(viewId));
}

/**
 * Whether a measurement was taken on the frozen image on screen: on the beats of the frozen strip for a strip
 * measurement (the strip history outlives a freeze: frozen again later, its acquisition id is the same but the sweep
 * has written other beats over the measured columns), on its cine loop for a sector one (the rule the frozen phase bar
 * uses).
 */
export function measuredOnImage(
  m: Measurement,
  hud: Pick<SimOutput, 'acquisition' | 'strip' | 'frameId' | 'cineWindow'>,
): boolean {
  if (!m.measurementId || !sameAcquisitionStudy(m.acquisition, hud.acquisition)) return false;
  if (m.captureStrip) {
    return (
      m.captureStrip.acquisitionId !== undefined &&
      m.captureStrip.acquisitionId === hud.strip.acquisitionId &&
      reprojectStripGeometry(m.geometry, m.captureStrip, hud.strip) !== null
    );
  }
  return m.frameId === hud.frameId || isTimeInCineWindow(m.timeS, hud.cineWindow);
}

/**
 * The labelled measurement to arm after `specId` was taken: the next one of its sequence that fits the modality (and
 * the view, when the mode shows it) and is not among `onImage`, the measurements already on this image. Null puts the
 * tool down. When that next one is on another phase, an earlier member of the phase just measured comes first: the
 * required DTDVI chip went DTDVI > PPd > Ao > DTSVI and left SIVd for another chip and another TD/TS jump (18 of 70
 * case × view flows; with the step back chip clicks 124 -> 105, phase switches 142 -> 123). E/A/DT, Simpson and the
 * Doppler pairs keep their order.
 */
export function nextChainSpecId(
  specId: string,
  modality: ImagingModality,
  onImage: readonly Measurement[],
  viewId: string | null,
): string | null {
  const chain = MEASURE_CHAINS.find((c) => c.includes(specId));
  if (!chain) return null;
  const taken = new Set(onImage.map((m) => m.measurementId));
  const open = (id: string) => {
    const spec = getMeasurementSpec(id);
    return spec !== undefined && !taken.has(id) && fitsImage(spec, viewId, modality);
  };
  const at = chain.indexOf(specId);
  const next = chain.slice(at + 1).find(open) ?? null;
  const phase = getMeasurementSpec(specId)?.phase;
  if (next !== null && getMeasurementSpec(next)?.phase !== phase) {
    const back = chain.slice(0, at).find((id) => open(id) && getMeasurementSpec(id)?.phase === phase);
    if (back) return back;
  }
  return next;
}

export type ContextualGate = GateContext & {
  phaseAngleDeg?: GateInfo['phaseAngleDeg'];
};

export interface FrozenContextEvidence {
  /** False in blind exam mode — strictly disables all neck, phase, PISA, and signal-based filtering. */
  showViewFeedback?: boolean;
  effusionVisible?: boolean;
  /** Visible systolic MR jet neck on a frozen Color frame (`null` = evaluated & absent, `undefined` = unknown). */
  mitralNeck?: SimOutput['mitralNeck'];
  /** Visible diastolic AR jet neck on a frozen Color frame (`null` = evaluated & absent, `undefined` = unknown). */
  aorticNeck?: SimOutput['aorticNeck'];
  /** Frozen frame cardiac phase (0..1) and beat phase marks, for phase-congruent Color suggestions. */
  phase?: number;
  phaseMarks?: PhaseMarks | null;
  tricuspidNeck?: SimOutput['tricuspidNeck'];
  pisaTarget?: PisaTarget | null;
  /** Previous MR-only sessions. */
  pisaPrepared?: boolean;
  /** Visible velocity bounds of a frozen spectral strip, used to suppress clipped-side CW chips. */
  stripRange?: { topValue: number; bottomValue: number; invert?: boolean } | null;
  /** True when frozen M-mode was acquired in Anatomical M-mode (off-axis; TAPSE is radial-only). */
  anatomicalMmode?: boolean;
}

const COLOR_AR_IDS: ReadonlySet<string> = new Set(['ar-vena-contracta', 'ar-pisa-radius']);
const COLOR_MR_PRIORITY = ['mr-pisa-radius', 'mr-vena-contracta'] as const;

/**
 * Whether `spec` matches the frozen cardiac phase using the same windows `evaluateTechnique` grades:
 * `la-volume` and `ra-area` peak in the 10 % RR window immediately preceding AV-valve opening,
 * whereas all other 2D specs follow `inPhaseWindow(spec.phase, phase, marks)`.
 */
function specMatchesFramePhase(spec: MeasurementSpec, phase: number, marks: PhaseMarks): boolean {
  if (!Number.isFinite(phase)) return false;
  if (spec.id === 'la-volume' || spec.id === 'la-ap') return inWindow(phase, marks.mitralOpen - 0.1, marks.mitralOpen);
  if (spec.id === 'ra-area') {
    const tvOpen = marks.tricuspidOpen ?? marks.mitralOpen;
    return inWindow(phase, tvOpen - 0.1, tvOpen);
  }
  return inPhaseWindow(spec.phase, phase, marks) === true;
}

const CW_AORTIC_OUTFLOW_IDS: ReadonlySet<string> = new Set([
  'av-vti',
  'av-vmax',
  'ar-vmax',
  'ar-pht',
  'ar-vti',
  'lvot-peak-velocity',
]);
const CW_MR_IDS: ReadonlySet<string> = new Set(['mr-vmax', 'mr-vti']);
const CW_MITRAL_INFLOW_IDS: ReadonlySet<string> = new Set(['mitral-e', 'mitral-vti', 'mitral-pht']);
const CW_DIASTOLIC_IDS: ReadonlySet<string> = new Set([
  'ar-vmax',
  'ar-pht',
  'ar-vti',
  'mitral-e',
  'mitral-vti',
  'mitral-pht',
  'ivrt',
]);
const CW_SYSTOLIC_IDS: ReadonlySet<string> = new Set([
  'av-vti',
  'av-vmax',
  'lvot-peak-velocity',
  'mr-vmax',
  'mr-vti',
  'tr-vmax',
  'tr-vti',
]);
const APICAL_CW_VIEWS: ReadonlySet<string> = new Set(['a4c', 'a5c', 'a3c', 'rv-focused']);
const CW_ONE_SIDED_MAJOR_MPS = 2.5;
const CW_ONE_SIDED_MINOR_CLIP_MPS = 1.1;
const AORTIC_OUTFLOW_STRUCTURES: ReadonlySet<number> = new Set([
  Structure.AorticValve,
  Structure.AorticRoot,
  Structure.AscendingAorta,
  Structure.Lvot,
]);
const AORTIC_VALVE_ROOT_STRUCTURES: ReadonlySet<number> = new Set([
  Structure.AorticValve,
  Structure.AorticRoot,
  Structure.AscendingAorta,
]);
const MITRAL_STRUCTURES: ReadonlySet<number> = new Set([
  Structure.MitralAnterior,
  Structure.MitralPosterior,
  Structure.MitralAnnulus,
]);

/**
 * Anatomical CW ray compatibility: keeps aortic/outflow rays disjoint from mitral rays on A3C/A5C
 * (where `LvCavity` or a grazed anterior mitral leaflet otherwise matched unrelated targets).
 */
export function cwRayCompatible(spec: MeasurementSpec, gate: ContextualGate): boolean {
  if (gateOnTarget(spec, gate, 'cw') === false) return false;
  const line = gate.lineStructures;
  if (line.length === 0) return true;
  const hasAorticRay = line.some((s) => AORTIC_OUTFLOW_STRUCTURES.has(s));
  const hasAorticValveOrRoot = line.some((s) => AORTIC_VALVE_ROOT_STRUCTURES.has(s));
  const hasLa = line.includes(Structure.LaCavity);
  const hasMitral = line.some((s) => MITRAL_STRUCTURES.has(s));

  if (CW_AORTIC_OUTFLOW_IDS.has(spec.id) && !hasAorticRay) return false;
  if (CW_MR_IDS.has(spec.id)) {
    if (hasAorticValveOrRoot && !hasLa) return false;
    if (!hasLa && !hasMitral) return false;
  }
  if (CW_MITRAL_INFLOW_IDS.has(spec.id)) {
    if (hasAorticValveOrRoot && !hasLa) return false;
    if (gate.cwMitralCoreMps !== undefined && gate.cwMitralCoreMps < CW_MITRAL_CORE_MIN_MPS) {
      return false;
    }
  }
  if (spec.id === 'ivrt' && (!hasAorticRay || !hasMitral)) return false;
  return true;
}

/** Whether the CW ray carries spectral flow in the cardiac half required by `spec`. */
export function cwPhaseSignalCompatible(spec: MeasurementSpec, gate: ContextualGate): boolean {
  const pa = gate.phaseAngleDeg;
  if (!pa) return true;
  if (CW_DIASTOLIC_IDS.has(spec.id) && pa.diastole === null) return false;
  if (CW_SYSTOLIC_IDS.has(spec.id) && pa.systole === null) return false;
  return true;
}

/**
 * At most three labelled measurements to offer on a frozen image: clinically congruent with the
 * acquired view, modality, Doppler ray/signal, and (on Color outside exam mode) visible regurgitant
 * neck / cardiac phase / PISA state, leaving out those already on the image (`onImage`). Never pads
 * with unrelated targets when fewer are pertinent; once all pertinent targets are taken, offers them
 * again for another beat.
 */
export function contextualSpecs(
  viewId: string | null,
  modality: ImagingModality,
  onImage: readonly Measurement[],
  gate: ContextualGate | null = null,
  requiredIds: readonly string[] = [],
  context?: FrozenContextEvidence,
): MeasurementSpec[] {
  if (!viewId) return [];
  const allowClinicalContext = context?.showViewFeedback !== false;
  const chained = MEASURE_CHAINS.flat()
    .map((id) => getMeasurementSpec(id))
    .filter((spec): spec is MeasurementSpec => spec !== undefined && fitsImage(spec, viewId, modality));
  // Keep the effusion shortcut specific to a visible effusion or an explicit case objective.
  const effusion = allowClinicalContext && (context?.effusionVisible || requiredIds.includes('pericardial-effusion'));
  const rest = specsForView(viewId, modality, []).filter(
    (spec) => spec.modalities.includes(modality) && (spec.group !== 'pericardium' || effusion) && spec.id !== 'lv-basal-a4c',
  );
  let ordered = [...new Set([...chained, ...rest])];

  if (gate) {
    // Drop measurements missed by the gate/ray (unless nothing matches); on CW outside exam mode,
    // also separate aortic vs mitral rays and drop targets lacking flow in their cardiac half.
    const onTarget =
      modality === 'cw' && allowClinicalContext
        ? ordered.filter((spec) => cwRayCompatible(spec, gate))
        : ordered.filter((spec) => gateOnTarget(spec, gate, modality) !== false);
    // A caval sample in a subcostal plane is neither hepatic nor aortic PW.
    if (onTarget.length > 0 || (modality === 'pw' && viewId.startsWith('subcostal-'))) ordered = onTarget;
    if (modality === 'cw' && allowClinicalContext && gate.phaseAngleDeg) {
      const phaseMatched = ordered.filter((spec) => cwPhaseSignalCompatible(spec, gate));
      if (phaseMatched.length > 0) ordered = phaseMatched;
    }
  }

  if (modality === 'cw' && allowClinicalContext && context?.stripRange && APICAL_CW_VIEWS.has(viewId)) {
    // On strongly one-sided apical CW strips (e.g. AR-centered [-0.5, +5.0] m/s or AS/TR-centered
    // [-5.0, +0.6] m/s), omit targets from the clipped opposite side so FrozenMeasureStrip does
    // not offer systolic AV/LVOT chips on an AR strip (or diastolic AR chips on an AS strip).
    const { topValue, bottomValue, invert } = context.stripRange;
    if (Number.isFinite(topValue) && Number.isFinite(bottomValue)) {
      const sysCap = invert ? topValue : -bottomValue;
      const diaCap = invert ? -bottomValue : topValue;
      if (diaCap >= CW_ONE_SIDED_MAJOR_MPS && sysCap < CW_ONE_SIDED_MINOR_CLIP_MPS) {
        const diaFit = ordered.filter((spec) => !CW_SYSTOLIC_IDS.has(spec.id));
        if (diaFit.length > 0) ordered = diaFit;
      } else if (sysCap >= CW_ONE_SIDED_MAJOR_MPS && diaCap < CW_ONE_SIDED_MINOR_CLIP_MPS) {
        const sysFit = ordered.filter((spec) => !CW_DIASTOLIC_IDS.has(spec.id));
        if (sysFit.length > 0) ordered = sysFit;
      }
    }
  }

  if (modality === 'm-mode' && allowClinicalContext && context?.anatomicalMmode) {
    // ASE/EACVI annular longitudinal excursions (TAPSE / MAPSE, tool === 'tapse') require a radial
    // apical M-line; omit them on off-axis Anatomical M-mode while preserving linear calipers.
    ordered = ordered.filter((spec) => spec.tool !== 'tapse');
  }

  if (allowClinicalContext && requiredIds.length > 0) {
    const required = new Set(requiredIds);
    ordered = [...ordered.filter((spec) => required.has(spec.id)), ...ordered.filter((spec) => !required.has(spec.id))];
  }

  if (modality === '2d' && allowClinicalContext && context?.phase !== undefined && context.phaseMarks) {
    // Promote 2D measurements whose graded cardiac phase window matches the frozen frame (e.g.
    // DTSVI/AI AP on ES PLAX, TSVI ⌀ in mid-systole, VTS Simpson/Vol AI/Área AD in ES/pre-opening).
    const marks = context.phaseMarks;
    const ph = context.phase;
    ordered = [
      ...ordered.filter((spec) => specMatchesFramePhase(spec, ph, marks)),
      ...ordered.filter((spec) => !specMatchesFramePhase(spec, ph, marks)),
    ];
  }

  if (effusion) ordered.sort((a, b) => Number(b.group === 'pericardium') - Number(a.group === 'pericardium'));

  if (modality === 'color') {
    const isColorOnly = (spec: MeasurementSpec) =>
      spec.modalities.length === 1 && spec.modalities[0] === 'color';
    ordered = [
      ...ordered.filter(isColorOnly),
      ...ordered.filter((spec) => !isColorOnly(spec)),
    ];

    if (allowClinicalContext && context) {
      const hasMitralNeck = Boolean(context.mitralNeck);
      const hasAorticNeck = Boolean(context.aorticNeck);
      const prepared = context.pisaTarget ?? (context.pisaPrepared ? 'mr' : null);
      const selected = prepared && pisaEligible(prepared, viewId) ? prepared : null;
      const marks = context.phaseMarks ?? null;
      const inSystole =
        context.phase !== undefined && marks
          ? inPhaseWindow('systole', context.phase, marks)
          : null;
      const inDiastole =
        context.phase !== undefined && marks
          ? inPhaseWindow('diastole', context.phase, marks)
          : null;

      const ar = hasAorticNeck && (inDiastole === true || inSystole !== true);
      const tr = context.tricuspidNeck && (inSystole === true || inDiastole !== true);
      // Keep a deliberately prepared valve available during cine scrubbing.
      // In unprepared frames, prefer visible necks and preserve a second visible systolic jet.
      if (selected === 'ar' || (!selected && ar)) {
        const aortic = ordered.filter(spec => COLOR_AR_IDS.has(spec.id));
        if (aortic.length) ordered = aortic;
      } else if (selected === 'tr' || (!selected && tr && !hasMitralNeck)) {
        const tricuspid = ordered.filter(spec => spec.id === 'tr-pisa-radius');
        if (tricuspid.length) ordered = tricuspid;
      } else if (selected === 'mr' || (hasMitralNeck && (inSystole === true || inDiastole !== true))) {
        const ids = tr && !selected ? [...COLOR_MR_PRIORITY, 'tr-pisa-radius'] : COLOR_MR_PRIORITY;
        const mitral = ids.map(id => ordered.find(spec => spec.id === id))
          .filter((spec): spec is MeasurementSpec => spec !== undefined);
        if (mitral.length) ordered = mitral;
      } else {
        // When no aortic regurgitant neck is visible on an evaluated frame, suppress VC IAo in
        // systole (and in diastole when not required) so non-AR systolic/diastolic Color frames do
        // not advertise AR vena contracta; in diastole without mitralNeck, suppress VC IM while
        // keeping PISA IM available so FrozenMeasureStrip can show off-phase PISA guidance.
        const reqSet = new Set(requiredIds);
        if (context.aorticNeck === null && ((inSystole === true && inDiastole !== true) || (inDiastole === true && !reqSet.has('ar-vena-contracta')))) {
          const withoutAr = ordered.filter((spec) => !COLOR_AR_IDS.has(spec.id));
          if (withoutAr.length > 0) ordered = withoutAr;
        }
        if (context.mitralNeck === null && inDiastole === true && inSystole !== true) {
          const withoutVcIm = ordered.filter((spec) => spec.id !== 'mr-vena-contracta');
          if (withoutVcIm.length > 0) ordered = withoutVcIm;
        }
        if (context.phase !== undefined && marks) {
          ordered = [
            ...ordered.filter((spec) => inPhaseWindow(spec.phase, context.phase!, marks) === true),
            ...ordered.filter((spec) => inPhaseWindow(spec.phase, context.phase!, marks) !== true),
          ];
        }
      }
    }
  }

  const taken = new Set(onImage.map((m) => m.measurementId));
  const pending = ordered.filter((spec) => !taken.has(spec.id));
  return (pending.length > 0 ? pending : ordered).slice(0, 3);
}

/** The chips over a frozen image: none in the exam, where they would name the view or hint pathology (decision 154). */
export function frozenImageSpecs(
  measurements: readonly Measurement[],
  hud: SimOutput | null,
  showViewFeedback: boolean,
  requiredIds: readonly string[] = [],
  options?: { pisaPrepared?: boolean; pisaTarget?: PisaTarget | null },
): MeasurementSpec[] {
  if (!showViewFeedback || !hud?.frozen || !hud.acquisition) return [];
  const onImage = measurements.filter((m) => measuredOnImage(m, hud));
  return contextualSpecs(
    hud.view?.bestViewId ?? null,
    hud.acquisition.modality,
    onImage,
    hud.gate ?? null,
    requiredIds,
    {
      showViewFeedback,
      effusionVisible: hud.structure?.includes(Structure.PericardialEffusion),
      mitralNeck: hud.mitralNeck,
      tricuspidNeck: hud.tricuspidNeck,
      pisaTarget: options?.pisaTarget,
      aorticNeck: hud.aorticNeck,
      phase: hud.phase,
      phaseMarks: hud.acquisition.phaseMarks ?? null,
      pisaPrepared: options?.pisaPrepared ?? false,
      stripRange:
        hud.strip.kind === 'spectral'
          ? {
              topValue: hud.strip.topValue,
              bottomValue: hud.strip.bottomValue,
              invert: Boolean(hud.acquisition.spectral?.invert),
            }
          : null,
      anatomicalMmode: Boolean(hud.strip.anatomical || hud.acquisition.anatomicalMmode?.enabled),
    },
  );
}

export interface AutoEfChamberSummary {
  hasResult: boolean;
  edvMl: number | null;
  esvMl: number | null;
  svMl: number | null;
  efPct: number | null;
  edFrameId: number | null;
  esFrameId: number | null;
  edTimeS: number | null;
  esTimeS: number | null;
  /** Ready on the current 2D apical view (always null in exam mode so view identity stays hidden). */
  viewReady: boolean | null;
}

/** Whether a captured measurement's timestamp still lies within the active rolling cine buffer. */
export function isTimeInCineWindow(
  timeS: number | null | undefined,
  cineWindow: { startS: number; endS: number } | null,
): boolean {
  if (timeS == null || !cineWindow) return false;
  if (!(cineWindow.endS >= cineWindow.startS)) return false;
  return timeS >= cineWindow.startS - 0.02 && timeS <= cineWindow.endS + 0.02;
}

/** The views the LVOT PW is recorded from (ASE): apical five-chamber and apical long axis. */
const LVOT_PW_VIEWS: ReadonlySet<string> = new Set(['a5c', 'a3c']);

/**
 * Whether «Medir en esta muestra» (the LVOT VTI on the current PW sample) applies: the frozen or live gate is in the
 * LVOT (the measurement's placement target; by its structure, peak-flow structure or ejection structure), or the image
 * is recognised as A5C/A3C. A mitral or other default gate in A4C, A2C, RV, PSAX or subcostal views only gave an error
 * line; the PSAX-AV default gate sits in the aortic root and fails too. A gate in the LVOT keeps it in a view
 * recognised as something else (a poor A5C), and the subaortic acceleration coaching, set only on an LVOT ejection.
 */
export function showsMeasureAtSample(
  modality: ImagingModality,
  gate: Pick<GateInfo, 'structure' | 'peakFlowStructure' | 'pwEjection'> | null | undefined,
  viewId: string | null | undefined,
): boolean {
  if (modality !== 'pw') return false;
  if (viewId && LVOT_PW_VIEWS.has(viewId)) return true;
  if (!gate) return false;
  return [gate.structure, gate.peakFlowStructure, gate.pwEjection?.structure].includes(Structure.Lvot);
}

export interface PlaneSimpsonSummary {
  ed: Measurement;
  es: Measurement;
  edvMl: number;
  esvMl: number;
  efPct: number;
  edLengthCm: number | null;
  esLengthCm: number | null;
  edFrameId: number;
  esFrameId: number;
  edTimeS: number;
  esTimeS: number;
}

export interface PlaneLaSummary {
  volumeMl: number;
  areaCm2: number | null;
  longAxisCm: number | null;
  frameId: number;
  timeS: number;
}

export interface AutoLaSummary {
  hasResult: boolean;
  volumeMl: number | null;
  biplane: boolean;
  a4cDone: boolean;
  a2cDone: boolean;
  a4c: PlaneLaSummary | null;
  a2c: PlaneLaSummary | null;
  /** True when A4C and A2C LA long axes differ by > 0.5 cm (ASE/EACVI 2015 guideline). */
  lengthMismatch: boolean;
  esFrameId: number | null;
  esTimeS: number | null;
  /** Ready on the current 2D apical view (always null in exam mode so view identity stays hidden). */
  viewReady: boolean | null;
}

export interface AutoPlaxSummary {
  hasResult: boolean;
  ivsdCm: number | null;
  lvEddCm: number | null;
  lvpwdCm: number | null;
  lvEsdCm: number | null;
  lvotCm: number | null;
  aoRootCm: number | null;
  laApCm: number | null;
  laApFrameId: number | null;
  fsPct: number | null;
  rwt: number | null;
  massG: number | null;
  edFrameId: number | null;
  edTimeS: number | null;
  midSysFrameId: number | null;
  midSysTimeS: number | null;
  esFrameId: number | null;
  esTimeS: number | null;
  /** Ready on the current 2D PLAX view (always null in exam mode so view identity stays hidden). */
  viewReady: boolean | null;
}

export interface AutoIvcSummary {
  hasResult: boolean;
  expCm: number | null;
  inspCm: number | null;
  collapsePct: number | null;
  rapMmHg: number | null;
  expFrameId: number | null;
  expTimeS: number | null;
  inspFrameId: number | null;
  inspTimeS: number | null;
  /** Ready on the current 2D subcostal IVC view (always null in exam mode so view identity stays hidden). */
  viewReady: boolean | null;
}

export interface AutoEfPanelState {
  is2dReady: boolean;
  plax: AutoPlaxSummary;
  lv: AutoEfChamberSummary & {
    a4cDone: boolean;
    a2cDone: boolean;
    biplane: boolean;
    a4c: PlaneSimpsonSummary | null;
    a2c: PlaneSimpsonSummary | null;
    singleView: SimpsonPlane['view'] | null;
    needsPair: boolean;
    /** Differences between the two long axes are checked independently at ED and ES. */
    lengthMismatch: boolean;
    axisNotes: string[];
    poseNote: string | undefined;
  };
  la: AutoLaSummary;
  rv: AutoEfChamberSummary & {
    ed: Measurement | null;
    es: Measurement | null;
    facPct: number | null;
    edAreaCm2: number | null;
    esAreaCm2: number | null;
    /** FAC needs both areas from one beat and acquisition. */
    needsPair: boolean;
    pairNote: string | undefined;
    basalCm: number | null;
    basalFrameId: number | null;
    basalTimeS: number | null;
  };
  ivc: AutoIvcSummary;
}

export function latestByMeasurementId(ms: readonly Measurement[], id: string): Measurement | null {
  for (let i = ms.length - 1; i >= 0; i--) {
    if (ms[i]!.measurementId === id && !isTruncatedAutoVolume(ms[i]!)) return ms[i]!;
  }
  return null;
}

function latestByIdAndView(
  ms: readonly Measurement[],
  id: string,
  view: string,
): Measurement | null {
  for (let i = ms.length - 1; i >= 0; i--) {
    const m = ms[i]!;
    if (m.measurementId === id && m.sourceViewId === view && !isTruncatedAutoVolume(m)) return m;
  }
  return null;
}

function planeSimpsonSummary(pair: SimpsonPlane | null): PlaneSimpsonSummary | null {
  if (!pair) return null;
  const { ed, es, efPct } = pair;
  return {
    ed, es,
    edvMl: ed.value,
    esvMl: es.value,
    efPct,
    edLengthCm: ed.derived?.longAxisCm ?? null,
    esLengthCm: es.derived?.longAxisCm ?? null,
    edFrameId: ed.frameId,
    esFrameId: es.frameId,
    edTimeS: ed.timeS,
    esTimeS: es.timeS,
  };
}

function planeLaSummary(
  ms: readonly Measurement[],
  view: 'a4c' | 'a2c',
): PlaneLaSummary | null {
  const m = latestByIdAndView(ms, 'la-volume', view);
  if (!m || !(m.value > 0)) return null;
  return {
    volumeMl: m.value,
    areaCm2: m.derived?.areaCm2 ?? null,
    longAxisCm: m.derived?.longAxisCm ?? null,
    frameId: m.frameId,
    timeS: m.timeS,
  };
}

/** Structured summary for the 2D automatic measurements workspace (PLAX, LV, LA, RV), respecting exam privacy when `showViewFeedback` is false. */
export function summarizeAutoEf(
  measurements: readonly Measurement[],
  currentViewId: string | null,
  modality: ImagingModality,
  showViewFeedback: boolean,
): AutoEfPanelState {
  const is2dReady = modality === '2d' || modality === 'color';

  const ivsdM = latestByMeasurementId(measurements, 'ivsd');
  const lvEddM = latestByMeasurementId(measurements, 'lv-edd');
  const lvpwdM = latestByMeasurementId(measurements, 'lvpwd');
  const lvEsdM = latestByMeasurementId(measurements, 'lv-esd');
  const storedDiameter = latestByMeasurementId(measurements, 'lvot-diameter');
  const aoRootM = latestByMeasurementId(measurements, 'aortic-root');
  const laApM = latestByMeasurementId(measurements, 'la-ap');
  // One automatic batch shares its creation time. A withheld chord has no new systolic caliper to show or jump to.
  const previousDiameter = storedDiameter?.lvotDiameterPlane && [lvEddM, ivsdM, lvpwdM, aoRootM, lvEsdM, laApM]
    .some(m => m?.userAssisted && m.createdAt > storedDiameter.createdAt);
  const lvotM = previousDiameter ? null : storedDiameter;
  const plaxEdM = lvEddM ?? ivsdM ?? lvpwdM ?? aoRootM;
  const plaxEsM = lvEsdM ?? laApM;
  const fsPct =
    lvEddM && lvEsdM && lvEddM.value > 0
      ? fractionalShorteningPct(lvEddM.value, lvEsdM.value)
      : null;
  const rwt =
    lvEddM && lvpwdM && lvEddM.value > 0
      ? relativeWallThickness(lvEddM.value, lvpwdM.value)
      : null;
  const massG =
    lvEddM && ivsdM && lvpwdM && lvEddM.value > 0 && ivsdM.value > 0 && lvpwdM.value > 0
      ? lvMassDevereuxG(lvEddM.value, ivsdM.value, lvpwdM.value)
      : null;
  const plaxHasResult = Boolean(
    ivsdM || lvEddM || lvpwdM || lvEsdM || lvotM || aoRootM || laApM,
  );

  const lv = lvSimpsonStudy(measurements);
  const lvEdv = lv.biplane?.edvMl ?? lv.single?.ed.value ?? null;
  const lvEsv = lv.biplane?.esvMl ?? lv.single?.es.value ?? null;
  const lvEf = lv.biplane?.efPct ?? lv.single?.efPct ?? null;
  const a4c = planeSimpsonSummary(lv.a4c);
  const a2c = planeSimpsonSummary(lv.a2c);
  const axisNotes = showViewFeedback ? [
    lvAxisNote(lv.edBiplane, 'telediástole'),
    lvAxisNote(lv.esBiplane, 'telesístole'),
  ].filter((note): note is string => note !== undefined) : [];
  const reviewPlane = (currentViewId === 'a4c' ? lv.a4c : currentViewId === 'a2c' ? lv.a2c : null) ?? lv.single;

  const laLatest = latestByMeasurementId(measurements, 'la-volume');
  const laBi = biplaneVolume(measurements, 'la-volume');
  const laBiplane = Boolean(laBi && laBi.volumeMl > 0);
  const laVolMl = laBiplane ? laBi!.volumeMl : (laLatest?.value ?? null);
  const laA4c = planeLaSummary(measurements, 'a4c');
  const laA2c = planeLaSummary(measurements, 'a2c');
  const laLengthMismatch = Boolean(
    laBi && Math.abs(laBi.a4cLongAxisCm - laBi.a2cLongAxisCm) > 0.5,
  );

  const rv = rvAreaStudy(measurements);
  const rvBasalM = latestByMeasurementId(measurements, 'rv-basal');
  const rvEdArea = rv.ed?.value ?? null;
  const rvEsArea = rv.es?.value ?? null;
  const rvFac = rv.pair ? fractionalAreaChange(rv.pair.ed.value, rv.pair.es.value) : null;
  // Backward-compatible summary fields for stored RV volume captures. The
  // clinical panel displays the measured areas and FAC, never these estimates.
  const legacy = rvVolumeStudy(measurements);
  const rvEdv = legacy.ed && legacy.ed.id === rv.ed?.id ? legacy.ed.value : null;
  const rvEsv = legacy.es && legacy.es.id === rv.es?.id ? legacy.es.value : null;
  const rvSv = rv.pair && rvEdv !== null && rvEsv !== null ? rvEdv - rvEsv : null;

  const studyMs = currentStudy(measurements);
  const latestValidIvc = (id: 'ivc-diameter' | 'ivc-diameter-inspiration') => {
    for (let i = studyMs.length - 1; i >= 0; i--) {
      const m = studyMs[i]!;
      if (m.measurementId === id && !hasInvalidTechnique(m) && !isTruncatedAutoVolume(m)) return m;
    }
    return null;
  };
  const ivcExpM = latestValidIvc('ivc-diameter');
  const ivcInspM = latestValidIvc('ivc-diameter-inspiration');
  const ivcExp = ivcExpM?.value ?? null;
  const ivcInsp = ivcInspM?.value ?? null;
  const compatibleRap = measuredRightAtrialPressure(measurements);
  const ivcCollapsePct =
    compatibleRap && ivcExp !== null && ivcExp > 0 && ivcInsp !== null
      ? Math.max(0, (1 - ivcInsp / ivcExp) * 100)
      : null;
  const ivcRapMmHg = compatibleRap?.rapMmHg ?? null;

  const plaxViewReady = showViewFeedback ? is2dReady && currentViewId === 'plax' : null;
  const lvViewReady = showViewFeedback
    ? is2dReady && (currentViewId === 'a4c' || currentViewId === 'a2c')
    : null;
  const laViewReady = showViewFeedback
    ? is2dReady && (currentViewId === 'a4c' || currentViewId === 'a2c')
    : null;
  const rvViewReady = showViewFeedback
    ? is2dReady && (currentViewId === 'rv-focused' || currentViewId === 'a4c')
    : null;
  const ivcViewReady = showViewFeedback ? is2dReady && currentViewId === 'subcostal-ivc' : null;

  return {
    is2dReady,
    plax: {
      hasResult: plaxHasResult,
      ivsdCm: ivsdM?.value ?? null,
      lvEddCm: lvEddM?.value ?? null,
      lvpwdCm: lvpwdM?.value ?? null,
      lvEsdCm: lvEsdM?.value ?? null,
      lvotCm: lvotM?.value ?? null,
      aoRootCm: aoRootM?.value ?? null,
      laApCm: laApM?.value ?? null,
      laApFrameId: laApM?.frameId ?? null,
      fsPct,
      rwt,
      massG,
      edFrameId: plaxEdM?.frameId ?? null,
      edTimeS: plaxEdM?.timeS ?? null,
      midSysFrameId: lvotM?.frameId ?? null,
      midSysTimeS: lvotM?.timeS ?? null,
      esFrameId: plaxEsM?.frameId ?? null,
      esTimeS: plaxEsM?.timeS ?? null,
      viewReady: plaxViewReady,
    },
    lv: {
      hasResult: lvEf !== null && lvEdv !== null && lvEsv !== null,
      edvMl: lvEdv,
      esvMl: lvEsv,
      svMl: lvEdv !== null && lvEsv !== null ? lvEdv - lvEsv : null,
      efPct: lvEf,
      edFrameId: reviewPlane?.ed.frameId ?? null,
      esFrameId: reviewPlane?.es.frameId ?? null,
      edTimeS: reviewPlane?.ed.timeS ?? null,
      esTimeS: reviewPlane?.es.timeS ?? null,
      viewReady: lvViewReady,
      a4cDone: a4c !== null,
      a2cDone: a2c !== null,
      biplane: lv.biplane !== null,
      singleView: lv.biplane ? null : lv.single?.view ?? null,
      needsPair: lv.started && lv.single === null && lv.biplane === null,
      a4c,
      a2c,
      lengthMismatch: axisNotes.length > 0,
      axisNotes,
      poseNote: showViewFeedback ? lv.poseNote : undefined,
    },
    la: {
      hasResult: laVolMl !== null && laVolMl > 0,
      volumeMl: laVolMl,
      biplane: laBiplane,
      a4cDone: laA4c !== null,
      a2cDone: laA2c !== null,
      a4c: laA4c,
      a2c: laA2c,
      lengthMismatch: laLengthMismatch,
      esFrameId: laLatest?.frameId ?? null,
      esTimeS: laLatest?.timeS ?? null,
      viewReady: laViewReady,
    },
    rv: {
      hasResult: rvFac !== null || rvBasalM !== null,
      edvMl: rvEdv,
      esvMl: rvEsv,
      svMl: rvSv,
      efPct: rvSv !== null && rvEdv !== null && rvEdv > 0 ? (rvSv / rvEdv) * 100 : null,
      edFrameId: rv.ed?.frameId ?? rvBasalM?.frameId ?? null,
      esFrameId: rv.es?.frameId ?? null,
      edTimeS: rv.ed?.timeS ?? rvBasalM?.timeS ?? null,
      esTimeS: rv.es?.timeS ?? null,
      viewReady: rvViewReady,
      facPct: rvFac,
      ed: rv.ed, es: rv.es,
      edAreaCm2: rvEdArea,
      esAreaCm2: rvEsArea,
      needsPair: rv.started && !rv.pair,
      pairNote: showViewFeedback ? rv.note : undefined,
      basalCm: rvBasalM?.value ?? null,
      basalFrameId: rvBasalM?.frameId ?? null,
      basalTimeS: rvBasalM?.timeS ?? null,
    },
    ivc: {
      hasResult: ivcExp !== null || ivcInsp !== null,
      expCm: ivcExp,
      inspCm: ivcInsp,
      collapsePct: ivcCollapsePct,
      rapMmHg: ivcRapMmHg,
      expFrameId: ivcExpM?.frameId ?? null,
      expTimeS: ivcExpM?.timeS ?? null,
      inspFrameId: ivcInspM?.frameId ?? null,
      inspTimeS: ivcInspM?.timeS ?? null,
      viewReady: ivcViewReady,
    },
  };
}

export interface QuickStudyStep {
  id: 'plax' | 'lv-ef' | 'diastole' | 'lvot' | 'rv';
  label: string;
  targetViewId: string;
  status: 'pending' | 'partial' | 'done';
  /** Compact progress tag when partially complete (e.g. "1/2" when only A4C of biplane is done). */
  detail: string | null;
  active: boolean;
  tip: string;
}

const PLAX_LV_LINEAR_IDS = ['ivsd', 'lv-edd', 'lvpwd', 'lv-esd'] as const;
const LVOT_MEASUREMENT_IDS = new Set(['lvot-vti', 'av-vti', 'av-vmax', 'lvot-peak-velocity']);
const RV_SINGLE_MEASUREMENT_IDS = new Set(['tapse', 'tr-vmax', 'rv-basal', 'rv-s-prime']);

/**
 * Derive the 5-step «Estudio rápido» clinical workflow checklist purely from captured measurements
 * (zero extra store state): 1. PLAX -> 2. VI FE (A4C+A2C) -> 3. E/e′ (A4C) -> 4. TSVI (A5C) -> 5. VD.
 */
export function computeQuickStudySteps(
  measurements: readonly Measurement[],
  currentViewId: string | null,
): { steps: QuickStudyStep[]; completedCount: number } {
  const ids = new Set<string>();
  for (const m of measurements) {
    if (m.measurementId) ids.add(m.measurementId);
  }
  const hasAny = (set: Set<string>) => {
    for (const id of set) if (ids.has(id)) return true;
    return false;
  };

  // the LV linear set the report needs: LV mass (IVSd + LVIDd + LVPWd), RWT (LVPWd + LVIDd) and FS (LVIDd + LVIDs),
  // ASE/EACVI 2015. Any PLAX caliper turned the pill green: a lone DTDVI read done with all three blank in the report
  const plaxCount = PLAX_LV_LINEAR_IDS.filter((id) => ids.has(id)).length;
  const plaxStatus: QuickStudyStep['status'] =
    plaxCount === PLAX_LV_LINEAR_IDS.length ? 'done' : plaxCount > 0 ? 'partial' : 'pending';

  const lv = lvSimpsonStudy(measurements);
  const completeViews = Number(lv.a4c !== null) + Number(lv.a2c !== null);
  const lvEfStatus: QuickStudyStep['status'] = lv.biplane ? 'done' : lv.started ? 'partial' : 'pending';
  const lvEfTarget = lv.a4c && !lv.a2c ? 'a2c' : 'a4c';

  // Mitral E and the septal and lateral e′ are in every standard study (ASE/EACVI 2016 averages the two sites for E/e′;
  // BSE minimum dataset). With four pillars the strip read 4/4 while 6 of the 10 cases still required mitral E (mean
  // score 56 at exact model values, 73 with E/e′). A is not asked for: atrial fibrillation has none. In stenosis E comes
  // from CW and still counts.
  const diastoleCount = Number(ids.has('mitral-e')) + Number(ids.has('e-prime-septal')) + Number(ids.has('e-prime-lateral'));
  const diastoleStatus: QuickStudyStep['status'] = diastoleCount === 3 ? 'done' : diastoleCount > 0 ? 'partial' : 'pending';

  const lvotDone = hasAny(LVOT_MEASUREMENT_IDS);

  // Two RV traces count for FAC only when they are a verified TD/TS pair.
  const rv = rvAreaStudy(measurements);
  const rvDone = rv.pair !== null || hasAny(RV_SINGLE_MEASUREMENT_IDS);
  const rvStatus: QuickStudyStep['status'] = rvDone ? 'done' : rv.started ? 'partial' : 'pending';

  const steps: QuickStudyStep[] = [
    {
      id: 'plax',
      label: '1. PLAX',
      targetViewId: 'plax',
      status: plaxStatus,
      detail: plaxStatus === 'partial' ? `${plaxCount}/${PLAX_LV_LINEAR_IDS.length}` : null,
      active: currentViewId === 'plax',
      tip: 'PLAX: SIVd, DTDVI, PPd y DTSVI (Auto-PLAX)',
    },
    {
      id: 'lv-ef',
      label: '2. VI FE',
      targetViewId: lvEfTarget,
      status: lvEfStatus,
      detail: lvEfStatus === 'partial' ? (completeViews === 2 ? 'Revisar contornos' : `${completeViews}/2`) : null,
      active: currentViewId === 'a4c' || currentViewId === 'a2c',
      tip:
        lvEfStatus === 'partial' && lvEfTarget === 'a2c'
          ? 'A4C listo · salta a A2C para completar Simpson biplano del VI'
          : 'Apical A4C + A2C: Simpson biplano del VI (Auto-FE VI)',
    },
    {
      id: 'diastole',
      label: '3. E/e′',
      targetViewId: 'a4c',
      status: diastoleStatus,
      detail: diastoleStatus === 'partial' ? `${diastoleCount}/3` : null,
      active: currentViewId === 'a4c',
      tip: 'A4C: E/A/TD mitral y e′ septal y lateral (TDI)',
    },
    {
      id: 'lvot',
      label: '4. TSVI',
      targetViewId: 'a5c',
      status: lvotDone ? 'done' : 'pending',
      detail: null,
      active: currentViewId === 'a5c' || currentViewId === 'a3c',
      tip: 'A5C: Gate TSVI + Auto-VTI en Doppler pulsado',
    },
    {
      id: 'rv',
      label: '5. VD',
      targetViewId: 'rv-focused',
      status: rvStatus,
      detail: rvStatus === 'partial' ? (rv.ed && rv.es ? 'Revisar pareja' : '1/2') : null,
      active: currentViewId === 'rv-focused',
      tip: 'Apical enfocada en VD: FAC del VD, TAPSE o Vmax IT',
    },
  ];
  const completedCount = steps.filter((s) => s.status === 'done').length;
  return { steps, completedCount };
}
