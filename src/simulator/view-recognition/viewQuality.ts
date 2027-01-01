import { windowFromSkin } from '@/simulator/windows/skinWindow';
export { windowFromSkin } from '@/simulator/windows/skinWindow';
import type { Vec3 } from '@/core/vec3';
import { add, dot, normalize, radToDeg, sub, v3 } from '@/core/vec3';
import type { HeartModel, HeartPose } from '@/simulator/anatomy/heartModel';
import {
  anchorsCached,
  heartDirToTorso,
  heartLandmarks,
  heartRootAxis,
  heartToTorso,
} from '@/simulator/anatomy/heartModel';
import type { PatientState, ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import type { BeamFrame, ProbeControl } from '@/simulator/probe/pose';
import {
  beamFrameFromPose,
  contactQuality,
  plaxSurveyOffsetDeg,
  poseFromControl,
  steerSectorInPlane,
  stepProbe,
} from '@/simulator/probe/pose';
import {
  canonicalBeam,
  canonicalControl,
  canonicalPlane,
  plaxOwnSpaceControl,
  VIEW_TARGETS,
  type ViewTarget,
  type WindowId,
  landmarkReachCm,
} from '@/simulator/windows/viewTargets';
import { apexForeshortened, FORESHORTENING_REMEDY, SHADOW_CAUSE_FRACTION } from '@/simulator/windows/viewDefinitions';
import {
  DEFAULT_ACQUISITION,
  polarSpecFor,
  type AcquisitionSettings,
  type ImagingModality,
  type PolarFrame,
} from '@/simulator/renderer/types';
import { makeSample, Structure, Tissue, type TissueSample } from '@/simulator/anatomy/tissue';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { CAMUS_GOOD } from '@/clinical/reference-values/camusImageStats';
import {
  ATTEN_NP_PER_DB,
  attenuationFrequencyMHz,
  mineralAttenNp,
  CHEST_WALL_ATTEN_DB,
  pathAttenuationDb,
  contactCoupling,
  refractionEdgeLossNp,
  REFRACT_COMP_SUPPRESS,
  REFRACT_DECAY_NP_PER_CM,
  REFRACT_MAX_TOTAL_NP,
  softTissueTransmission,
  TRANSMISSION_FLOOR,
} from '@/simulator/renderer/acoustic/acoustics';
import { beamWindowHalfLines } from '@/simulator/renderer/procedural/beamMarch';
import { bmodeEchoGain, clampPowerDb } from '@/simulator/renderer/acoustic/acousticOutput';
import { isSpectralModality } from '@/simulator/renderer/modality';
import {
  DR_PIVOT_DB,
  dynamicRangeOffsetDb,
  grayMapByte,
  softKneeCompress,
  tgcAtDepth,
} from '@/simulator/renderer/postprocess/consolePipeline';
import {
  AUTO_OPT_MIN_MYOCARDIUM_SHARE,
  autoOptLines,
  inverseGrayMap,
} from '@/simulator/renderer/postprocess/autoOpt';
import { lv16FromCode } from '@/simulator/anatomy/lvSegments';
import { hiddenSegmentCodes, segmentCoverage, type SegmentCoverage } from './segmentCoverage';

/**
 * Gain check against clinical optimal-window images (decision 73). The reference is the median grey of the LV cavity
 * and of the LV myocardium in CAMUS apical images rated Good, over the four view/phase conditions: inside their
 * interquartile range the gain is right, and the hint appears once the image is further out than the brightest (or
 * darkest) tenth of those images. It replaced a check calibrated on textbook "anechoic blood" (blood mean above 22%
 * of white was overgain), which flagged half of the clinical optimal-window images — and the calibrated default — as
 * overgained.
 *
 * Above the shadow fraction at which the tutor names a shadow (`SHADOW_CAUSE_FRACTION`), the gain is judged on the
 * myocardium and blood the beam reaches: gain cannot bring back echo a rib or the lung stopped, and the shadow has its
 * own hint and score. Read with the shadow, rib-shadowed poses were told «Sube la ganancia» at the default gain (118 of
 * 400 poses of 10 cases × 5 views, probe moved 1-1.5 cm, one frame each at the high tier; 10 now). Below the threshold
 * the diffuse loss of the far walls, which the CAMUS medians include, stays in the check.
 */
const GOOD = Object.values(CAMUS_GOOD);
const BLOOD_OK = Math.max(...GOOD.map((q) => q.cavityGrey.p75)) / 255;
const BLOOD_HINT = Math.max(...GOOD.map((q) => q.cavityGrey.p90)) / 255;
const MYO_OK = Math.min(...GOOD.map((q) => q.myocardiumGrey.p25)) / 255;
const MYO_HINT = Math.min(...GOOD.map((q) => q.myocardiumGrey.p10)) / 255;
/** Floor (0..1) below which myocardium always warns regardless of aggressive low-DR/high-contrast curves. */
const MYO_HINT_FLOOR = 48 / 255;
/** Diffuse LV self-shadow share above which LV myocardium brightness is read on lit LV samples (prevents systolic ES false undergain). */
const DIFFUSE_LV_MYO_SHADOW_SHARE = 0.15;
const CLINICAL_INV = inverseGrayMap('clinical');
/** CAMUS Good myocardial brightness fences were calibrated on `clinical` at 70 dB DR. */
const DEFAULT_DR = 70;
const MYO_OK_DB = DR_PIVOT_DB + (CLINICAL_INV[Math.round(MYO_OK * 255)]! - 0.5) * DEFAULT_DR;
const MYO_HINT_DB = DR_PIVOT_DB + (CLINICAL_INV[Math.round(MYO_HINT * 255)]! - 0.5) * DEFAULT_DR;

/**
 * Maps the CAMUS Good myocardial brightness fences (`MYO_OK`, `MYO_HINT`, calibrated on `clinical` at 70 dB DR)
 * through the active console dynamic range and grey map. Returns the exact baseline fences on default settings
 * (`clinical`, 70 dB) so default scoring is bit-identical, while preventing narrow-DR / high-contrast presets
 * (`Endocardio`, `DR 30`) from falsely flagging «Ganancia insuficiente» on well-gained myocardium.
 */
export function consoleMyocardiumFences(
  settings: Pick<AcquisitionSettings, 'dynamicRangeDb' | 'grayMap'>,
): { myoOk: number; myoHint: number } {
  const dr = Number.isFinite(settings.dynamicRangeDb) ? Math.max(20, settings.dynamicRangeDb) : DEFAULT_DR;
  if (settings.grayMap === 'clinical' && dr === DEFAULT_DR) {
    return { myoOk: MYO_OK, myoHint: MYO_HINT };
  }
  const offset = dynamicRangeOffsetDb(dr);
  const mapDb = (db: number) =>
    grayMapByte(softKneeCompress((db + offset) / dr), settings.grayMap) / 255;
  const rawHint = Math.max(MYO_HINT_FLOOR, Math.min(MYO_HINT, mapDb(MYO_HINT_DB)));
  const rawOk = Math.max(rawHint + 8 / 255, Math.min(MYO_OK, mapDb(MYO_OK_DB)));
  return { myoOk: rawOk, myoHint: rawHint };
}
/**
 * Contrast collapse under reduced transmit power: when receiver noise lifts the cavity to at least the CAMUS Good
 * cavity median (`BLOOD_NOISE_FLOOR`, 56/255) and wall-to-cavity contrast collapses below `CONTRAST_NOISE_HINT`
 * (18/255), raising gain further only amplifies noise and only raising power restores endocardial separation.
 */
const BLOOD_NOISE_FLOOR = CAMUS_GOOD['4CH-ED'].cavityGrey.median / 255;
const CONTRAST_NOISE_OK = 24 / 255;
const CONTRAST_NOISE_HINT = 18 / 255;
/** Score lost at the p10/p90 fence: 0.3 puts the gain component at the 0.7 below which the hint is shown. */
const GAIN_PENALTY_AT_FENCE = 0.3;
/**
 * Fewer LV samples than this means a view without the LV (PSAX-AV, subcostal IVC). Blood is the same tissue in every
 * chamber, so overgain falls back to all cardiac blood; the myocardium there is thin atrial or right-heart wall, not
 * the LV myocardium the reference measured, so undergain is not judged (it flagged the subcostal IVC at −6 dB).
 */
const MIN_LV_SAMPLES = 30;
/**
 * A sample is in shadow below this share of the transmission expected through soft tissue at its depth
 * (`expectedTransmission`): the landmark test, the shadow fraction and Auto-Opt read the same line.
 */
export const SHADOW_TRANSMISSION_SHARE = 0.2;

/**
 * Least echo loss (dB) of a power cut that the tutor names as a cause of a dark image. A smaller cut barely changes the
 * image, and a lower gain or TGC explains the darkness better (a 1 dB cut beside a −20 dB gain was blamed for it).
 */
const POWER_CAUSE_MIN_LOSS_DB = 3;
/** Slack of the dB comparisons: a cut of exactly 3 dB of echo (fundamental imaging at −3 dB) counts. */
const DB_SLACK = 1e-9;

/**
 * How far the console's amplification sits below 0 dB (dB, ≥ 0): the overall gain plus the TGC curve as the console
 * applies it (`tgcAtDepth`), its shortfall averaged over the image depth, where the myocardium of every view lies. The
 * default console (−3 dB, TGC flat) falls 3 dB short. It darkens echo and noise alike.
 */
export function amplificationShortfallDb(settings: AcquisitionSettings): number {
  const n = 64;
  let sum = 0;
  for (let k = 0; k < n; k++) {
    const r = ((k + 0.5) / n) * settings.depthCm;
    sum += Math.max(0, -(settings.gainDb + tgcAtDepth(settings, r)));
  }
  return sum / n;
}

/**
 * The console's transmit power (dB) when its echo loss explains a dark image at least in part, else null. The loss is
 * the echo factor the console pipeline and the GPU apply (`bmodeEchoGain`), in dB: none at full power, nor where the
 * output limits already hold the full drive below what the cut asks (a low frequency with a mid focus), where the image
 * is the full-power one. It must be a meaningful part of the deficit: POWER_CAUSE_MIN_LOSS_DB at least, and comparable
 * to the gain and TGC shortfall below 0 dB (`amplificationShortfallDb`), at least half of it, a third of the darkening
 * or more; otherwise the dark image is the gain's.
 */
export function echoWeakeningPowerDb(settings: AcquisitionSettings): number | null {
  const db = clampPowerDb(settings.powerDb);
  if (!(db < 0)) return null;
  const lossDb = -20 * Math.log10(bmodeEchoGain(settings));
  const meaningful =
    lossDb >= POWER_CAUSE_MIN_LOSS_DB - DB_SLACK && lossDb >= amplificationShortfallDb(settings) / 2 - DB_SLACK;
  return meaningful ? db : null;
}

/** A transmit power as the console prints it («−6 dB»), with the decimal comma of the tutor's prose. */
export function powerDbText(db: number): string {
  const v = Math.round(Math.abs(db) * 10) / 10;
  return `${v === 0 ? '0' : `−${String(v).replace('.', ',')}`} dB`;
}

/** Above this gain (dB) THI alone does not clear a bright cavity: HFrEF A4C with THI on passes the check at +3 dB (0.96). */
const THI_CLEARS_GAIN_DB = 3;
/** Least TGC cut (dB) over the LV myocardium that the gain hint names. */
const TGC_HINT_MIN_CUT_DB = 3;

/** A transmit frequency as the tutor's prose writes it («3,5 MHz»). */
export function frequencyText(mhz: number): string {
  return `${String(Math.round(mhz * 100) / 100).replace('.', ',')} MHz`;
}

/**
 * The hint of an image whose gain check failed. With the power lowered (`reducedPowerDb`), a dark myocardium is the
 * weaker echo: gain amplifies echo and noise alike, so ALARA raises the gain first and the power only if the myocardium
 * stays near the noise. A bright cavity as well means the noise already fills it, and only the power separates the
 * walls from it. At full power the hints are the gain's alone. In PW, TDI and CW the power that darkens the 2D is the
 * slider «Potencia 2D» (the HUD's «Pot 2D»), beside the Doppler beam's own: the hint names it so.
 *
 * With `acquisition`, the hint names the console setting behind the greys. THI off fills the cavity with fundamental
 * clutter at any gain (HFrEF A4C: overgain from 0 to −6 dB, a gain check of 1.00 with THI on at −3 dB). Above the
 * default frequency the myocardium darkens by attenuation and the mid-field stays noise-limited at any gain (normal
 * A4C, myocardium against blood at 6-8 cm: AUC 0.74 at 3.5 MHz, 0.96 at 2.5 MHz): «Penetración» is the remedy.
 * In 2D, TGC bands lowered over the LV (`lvTgcDb`, the mean TGC on its myocardium), by at least as much as the gain sits
 * below the default, are the TGC's: more gain brightens every depth and leaves the image uneven (HFrEF A2C, near TGC −12 and
 * +6 dB of gain: near and far LV myocardium 0.28 and 0.52).
 */
export function gainHint(
  overgain: boolean,
  darkMyocardium: boolean,
  reducedPowerDb: number | null | undefined,
  modality?: ImagingModality,
  acquisition?: Pick<AcquisitionSettings, 'harmonics' | 'frequencyMHz' | 'gainDb'>,
  lvTgcDb?: number,
  noiseLimitedPower = false,
  lvBloodTgcDb?: number,
  clutterLimitedFundamental = false,
): string {
  const power = darkMyocardium || noiseLimitedPower ? reducedPowerDb : null;
  if (power !== null && power !== undefined) {
    const twoD = modality !== undefined && isSpectralModality(modality) ? ' 2D' : '';
    return overgain || noiseLimitedPower
      ? `Potencia${twoD} reducida (${powerDbText(power)}): el eco del miocardio está cerca del ruido y la ganancia aclara la sangre hacia el gris del miocardio. Sube la potencia${twoD} y luego baja la ganancia.`
      : `Potencia${twoD} reducida (${powerDbText(power)}): el miocardio se ve oscuro. Sube primero la ganancia o la TGC (ALARA); si sigue cerca del ruido, sube la potencia${twoD}.`;
  }
  if (overgain) {
    if (acquisition && !acquisition.harmonics)
      return `Sin armónicos, el clutter aclara la cavidad: activa THI${acquisition.gainDb > THI_CLEARS_GAIN_DB ? ' y baja la ganancia' : ''}.`;
    if (
      acquisition &&
      (modality === undefined || modality === '2d') &&
      lvBloodTgcDb !== undefined &&
      lvBloodTgcDb >= TGC_HINT_MIN_CUT_DB &&
      lvBloodTgcDb >= acquisition.gainDb - DEFAULT_ACQUISITION.gainDb
    )
      return 'Sobreganancia por profundidad: la TGC está subida en la cavidad. Baja esas bandas o pulsa Reset en TGC.';
    return 'Exceso de ganancia: la sangre se aclara hacia el gris del miocardio. Baja la ganancia o ajusta TGC.';
  }
  if (clutterLimitedFundamental && (!acquisition || !acquisition.harmonics))
    return 'Sin armónicos, el clutter limita el contraste entre miocardio y cavidad: activa THI en lugar de subir la ganancia.';
  if (acquisition && acquisition.frequencyMHz > DEFAULT_ACQUISITION.frequencyMHz)
    return `Miocardio oscuro: a ${frequencyText(acquisition.frequencyMHz)} el haz se atenúa más. Usa Penetración (frecuencia más baja).`;
  // the TGC bands and their «Reset» are on the 2D console only
  if (
    acquisition &&
    (modality === undefined || modality === '2d') &&
    lvTgcDb !== undefined &&
    lvTgcDb <= -TGC_HINT_MIN_CUT_DB &&
    -lvTgcDb >= DEFAULT_ACQUISITION.gainDb - acquisition.gainDb
  )
    return 'Miocardio oscuro: la TGC está bajada a esa profundidad. Sube esas bandas o pulsa Reset en TGC.';
  return 'Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.';
}

/** Median grey of a histogram whose upper 256 bins count the shadowed samples, read with or without them. */
function histogramMedian(h: Uint32Array, n: number, withShadow: boolean): number {
  let acc = 0;
  for (let g = 0; g < 256; g++) {
    acc += h[g]! + (withShadow ? h[g + 256]! : 0);
    if (acc * 2 >= n) return g / 255;
  }
  return 0;
}

/**
 * ViewQualityEngine (spec 5.11, 28.1, 52). Scores are 0–100 with explicit components; landmark
 * presence is tested geometrically against the SAME model that renders the image (plane distance,
 * sector, depth, and shadowing from the frame's transmission map). Hints are deterministic rules,
 * never a classifier. The view never "snaps": this only measures.
 */
export interface ViewComponentScores {
  plane: number; // 0..1 geometric similarity of the imaging plane
  landmarks: number; // 0..1 weighted presence of required landmarks minus penalties
  geometry: number; // 0..1 foreshortening / truncation
  centering: number;
  depth: number;
  gain: number;
  artifacts: number;
}

export interface ViewAnalysis {
  window: WindowId | 'none';
  bestViewId: string | null;
  bestViewName: string;
  score: number; // 0..100
  components: ViewComponentScores;
  visibleLandmarks: string[];
  missingLandmarks: string[];
  /** The names of the visible and missing landmarks, by id, for the «Detalles» list and the tutor's causes. Absent on analyses from saved reports. */
  landmarkLabels?: Record<string, string>;
  penaltyLandmarksPresent: string[];
  foreshorteningDeg: number;
  planeAngleDeg: number;
  inPlaneRotationDeg: number;
  offsetCm: number;
  hints: string[];
  perView: { id: string; score: number }[];
  heartCoverage: number; // fraction of sector samples that hit cardiac tissue
  shadowFraction: number; // fraction of cardiac samples with poor transmission
  /**
   * LV segments of the drawn plane (decision 152), from the tissue the beam crosses: the anatomical AHA 17 model and
   * the 16-segment wall-motion model, whose apical segments include the cap.
   */
  segments: { aha17: SegmentCoverage[]; lv16: SegmentCoverage[] };
  /**
   * The probe pose the analysis was made at. The simulator analyses one frame in five and attaches the analysis to the
   * frames between, which may already show another pose: whether a score was reached by the learner is judged on this
   * pose, not on the frame's. Absent on analyses from saved reports.
   */
  probe?: ProbeControl;
  /**
   * What the gain check read on the displayed image: the cavity brighter than in the clinical optimal-window images
   * (`overgain`), the LV myocardium darker (`darkMyocardium`). The tutor explains the image, not the console's gain: with
   * the transmit power lowered the echo is darker at any gain. Absent on analyses from saved reports.
   */
  overgain?: boolean;
  darkMyocardium?: boolean;
  /**
   * The console's transmit power (dB) when it weakened the 2D echo of the analysed image enough to explain a dark
   * myocardium, at least in part (`echoWeakeningPowerDb`). The hint and the tutor's causes read it here, so both speak
   * of the same frame. Absent at full power, where the output limits absorb the cut, where it costs the echo too little
   * beside the gain and the TGC, and on analyses from saved reports.
   */
  reducedPowerDb?: number;
  /**
   * Reduced transmit power whose myocardium-to-cavity contrast collapsed into lifted receiver noise
   * (`bloodMedian >= 56/255`, `myoMedian - bloodMedian < 18/255`): raising gain only amplifies noise, so the hint and
   * cause tell the learner to raise power before lowering gain. Absent otherwise and on analyses from saved reports.
   */
  noiseLimitedPower?: boolean;
  /**
   * Fundamental imaging (`!settings.harmonics`) whose myocardium is dark while cavity clutter keeps blood bright and
   * collapses wall-to-cavity contrast (`bloodMedian >= BLOOD_NOISE_FLOOR - 6/255`, `contrast < CONTRAST_NOISE_OK`):
   * raising gain only brightens clutter, so the tutor directs the learner to enable THI instead.
   */
  clutterLimitedFundamental?: boolean;
  /**
   * The probe pressed too lightly to couple fully (`contactQuality` below 1, pressure under 0.35): every line loses echo
   * alike, which the analysis reads as shadow and dark myocardium. The hint and the tutor's causes name the contact in
   * their place. Absent with full contact and on analyses from saved reports.
   */
  poorContact?: boolean;
  /**
   * The shadow is diffuse loss, not an obstacle: under 15 % of the shadowed cardiac samples have bone, cartilage, lung,
   * calcium or spine in front of them on their line (± 2 lines). Myocardium and chest-wall muscle attenuate more than the
   * soft-tissue baseline of the shadow test, the more so at higher frequency: HOCM A4C at the defaults reads 27 % in
   * shadow with 2 % of it behind an obstacle, the normal A4C 22-27 % at 3.5-5 MHz (1-3 %), and «Penetración» clears it.
   * Real obstacles read 0.6-1.00 (ribs, the sternum, costal cartilage), the lung edge of the A3C 0.23-0.36 (3 cases ×
   * 5 views, the probe moved and the frequency raised). The hints name it only in DLI and expiration (`shadowHint`).
   * Absent when the shadow has an obstacle, and on analyses from saved reports.
   */
  diffuseShadow?: boolean;
  /**
   * The missing landmarks the tutor names (the first three), when a sector narrowed below the default leaves every one of
   * them out of the fan only: in the plane, within the depth, beside the narrow sector and inside the default 80°
   * (`sectorCutLandmarks`). The hint and the cause then name the sector. Absent otherwise and on saved reports.
   */
  sectorLimitedLandmarks?: string[];
  /**
   * Mean TGC (dB) over the LV myocardium samples read by the gain check: lets «Por qué» align with `hints` when lowered
   * TGC bands darken the myocardium. Absent without display samples or on analyses from saved reports.
   */
  lvTgcDb?: number;
  /**
   * Mean TGC (dB) over the cardiac blood samples read by the gain check (LV cavity, falling back to all cardiac blood):
   * lets `gainHint` and «Por qué» diagnose focal TGC overgain instead of blaming global gain. Absent without display
   * samples or on analyses from saved reports.
   */
  lvBloodTgcDb?: number;
}

/**
 * The tissues that cast a focal shadow (`ViewAnalysis.diffuseShadow`). Not the valves: the normal mitral and tricuspid
 * leaflets lie in front of the atria in A4C. Calcified leaflets attenuate without a Calcium label in the frame, but their
 * shadow was at most 4 % of the shadowed samples at the aortic stenosis presets.
 */
const SHADOW_OBSTACLE = new Uint8Array(256);
for (const t of [Tissue.Bone, Tissue.Cartilage, Tissue.Lung, Tissue.Calcium, Tissue.Spine]) SHADOW_OBSTACLE[t] = 1;
/** A vessel landmark is seen by this many lit lumen samples (stride 3) within this reach of its centre in the slice. */
const VESSEL_REACH_CM = 3;
const VESSEL_MIN_SAMPLES = 10;
/**
 * Parasternal basal landmarks (`rv-basal`, `wall-inferolateral-basal`) in PSAX-MV: the mitral short axis is slightly
 * oblique from the sternal edge so the single landmark point can sit just outside the 80° sector edge or ~1.2–1.9 cm
 * off the plane while the illuminated basal RV cavity and basal inferolateral wall (segment 5) are plainly in the cut.
 */
const RV_BASAL_REACH_CM = 2.5;
const RV_BASAL_MAX_ELEV_CM = 1.8;
const RV_BASAL_MIN_SAMPLES = 10;
const WALL_INFEROLATERAL_BASAL_MIN_SAMPLES = 6;
/** Below this share of obstacle-backed shadow the shadow is diffuse (pure diffuse 0.01-0.07, the A3C lung edge 0.23+). */
const DIFFUSE_SHADOW_SHARE = 0.15;

const WEIGHTS: Record<keyof ViewComponentScores, number> = {
  plane: 0.2,
  landmarks: 0.3,
  geometry: 0.15,
  centering: 0.1,
  depth: 0.1,
  gain: 0.1,
  artifacts: 0.05,
};

interface LandmarkTest {
  id: string;
  visible: boolean;
  planeDistCm: number;
  inSector: boolean;
  transmission: number;
}

/**
 * Two-way transmission expected through average soft tissue (plus the patient's uniform superficial
 * chest-wall habitus attenuation when supplied) at depth r for the acquisition: focal rib, lung, or
 * calcium shadows drop far below this baseline, whereas diffuse chest-wall obesity does not falsely
 * trigger focal-shadowing penalties or rib/lung hints.
 */
export function expectedTransmission(
  rCm: number,
  frequencyMHz: number,
  harmonics: boolean,
  windowAttenuation = 0,
  chestWallCm = 0,
): number {
  const base = softTissueTransmission(rCm, frequencyMHz, harmonics);
  if (!(windowAttenuation > 0) || !(chestWallCm > 0)) return base;
  const wallDepthCm = Math.min(rCm, chestWallCm);
  const wallLoss = Math.exp(
    -ATTEN_NP_PER_DB *
      CHEST_WALL_ATTEN_DB *
      windowAttenuation *
      attenuationFrequencyMHz(frequencyMHz, harmonics) *
      wallDepthCm,
  );
  return base * wallLoss;
}

/**
 * 1 on the samples of a frame in shadow (`SHADOW_TRANSMISSION_SHARE` of `expectedTransmission`), 0 elsewhere: the
 * samples Auto-Opt leaves out, as the gain check does once a shadow is named.
 */
export function shadowMask(
  frame: Pick<PolarFrame, 'spec' | 'transmission'>,
  frequencyMHz: number,
  harmonics: boolean,
  windowAttenuation = 0,
  chestWallCm = 0,
  out?: Uint8Array,
): Uint8Array {
  const { lines, samples, depthCm } = frame.spec;
  const floor = new Float64Array(samples);
  for (let si = 0; si < samples; si++) {
    const r = ((si + 0.5) * depthCm) / samples;
    floor[si] = SHADOW_TRANSMISSION_SHARE * expectedTransmission(r, frequencyMHz, harmonics, windowAttenuation, chestWallCm);
  }
  const n = lines * samples;
  const mask = out && out.length === n ? out : new Uint8Array(n);
  for (let i = 0; i < n; i++) mask[i] = (frame.transmission[i] ?? 0) < floor[i % samples]! ? 1 : 0;
  return mask;
}

function testLandmark(
  p: Vec3,
  radius: number,
  beam: BeamFrame,
  frame: PolarFrame,
  frequencyMHz: number,
  harmonics: boolean,
  windowAttenuation: number,
  chestWallCm: number,
): LandmarkTest & { thetaRad: number; rCm: number } {
  const d = sub(p, beam.origin);
  const depth = dot(d, beam.forward);
  const lateral = dot(d, beam.lateral);
  const elev = dot(d, beam.normal);
  const r = Math.hypot(depth, lateral);
  const theta = Math.atan2(lateral, depth);
  const { lines, samples, sectorRad, depthCm } = frame.spec;
  const inSector = depth > 0.4 && Math.abs(theta) < sectorRad / 2 - 0.02 && r < depthCm - 0.3;
  let transmission = 0;
  if (inSector) {
    const li = Math.min(
      lines - 1,
      Math.max(0, Math.floor(((theta + sectorRad / 2) / sectorRad) * lines)),
    );
    const si = Math.min(samples - 1, Math.max(0, Math.floor((r / depthCm) * samples)));
    transmission = frame.transmission[li * samples + si] ?? 0;
  }
  const planeDist = Math.abs(elev);
  const tol = landmarkReachCm(radius);
  // shadow test is relative to the expected soft-tissue + habitus chest-wall attenuation at this depth
  const expected = expectedTransmission(r, frequencyMHz, harmonics, windowAttenuation, chestWallCm);
  const lit = transmission > SHADOW_TRANSMISSION_SHARE * expected;
  return {
    id: '',
    visible: inSector && planeDist < tol && lit,
    planeDistCm: planeDist,
    inSector,
    transmission: lit ? 1 : 0,
    thetaRad: theta,
    rCm: r,
  };
}

export interface AnalyzeInput {
  heart: HeartModel;
  /**
   * The patient's thorax at rest, as `buildCaseModels` made it with the heart: the reference poses (the canonical plane
   * and beam, the manipulation hints) are resolved against it. Whatever the breath does to the image reaches the
   * analysis through `frame` (its transmission, tissue and structure), not through this thorax.
   */
  thorax: ThoraxModel;
  control: ProbeControl;
  beam: BeamFrame;
  frame: PolarFrame;
  display: Uint8ClampedArray | null; // post-console polar intensities for gain checks
  settings: AcquisitionSettings;
  /**
   * The modality the frame was acquired in: in PW, TDI and CW the 2D has a power control of its own, «Potencia 2D», and
   * the hints name it so. Absent, the hints speak of the one «Potencia» of 2D, M-mode and colour.
   */
  modality?: ImagingModality;
  /** Heart pose of the frame: with it, the LV segments the lung hides count as in the plane (decision 152). */
  heartPose?: HeartPose;
  /** Active scene chest-wall habitus attenuation (0..1) from `scenePhysicsFor`. */
  windowAttenuation?: number;
  /**
   * A view whose preset on this patient is not its canonical pose, and that pose (a control on `thorax`): the view is
   * scored and hinted against it. The simulator passes the RV-focused preset of the analytic heart, turned from the
   * canonical plane toward the RV (`focusAnalyticRightVentricle`), once the router has aimed it.
   */
  presetReference?: { viewId: string; control: ProbeControl };
  /**
   * The view the manipulation hints lead to (`SimInput.hintViewId`, guided mode's target). Hinted against the view the
   * image still looks like, a learner turning A4C toward A2C was told to turn back until A2C won the recognition (26 of
   * 30 such poses over 10 cases; PLAX toward PSAX 22/22, SC4C toward the cava 30/30). In another window it gets no
   * manipulation hint: the target's own window hint says where to go. Scores and recognition do not change.
   */
  hintViewId?: string | null;
  /**
   * A view whose LA-focused plane the probe holds, as the router aimed it for the one-click LA volume
   * (`focusLeftAtrium`). That plane lies off the view's reference on purpose (A2C 6-8°, A4C up to 5° over the 10 cases),
   * so its manipulation hints are left out, unless the learner is guided to another view. The score does not change.
   */
  heldAimViewId?: string;
  /**
   * The patient's posture and breath on this frame: the parasternal and apical shadow hint ends on the remedy the
   * patient still lacks (DLI when supine, expiration when breathing in). Absent, it names both moves, as it did.
   */
  patient?: PatientState;
  /**
   * Active frame scene (`heart`, `heartPose`, `thorax`, optional `heartClassifier`) used lazily ONLY when
   * `settings.sectorDeg < 80` and missing landmarks pass the geometric sector-cut check, to verify whether widening back
   * to 80° actually illuminates them (`litAtDefaultSector`). Zero overhead at `sectorDeg >= 80`.
   */
  scene?: Parameters<typeof sceneClassifier>[0];
  /** Optional point classifier overriding `scene` for the narrowed-sector illumination check (useful in unit tests). */
  classifyAt?: (px: number, py: number, pz: number, q: TissueSample) => number;
}

export function analyzeView(input: AnalyzeInput): ViewAnalysis {
  const { heart, control, beam, frame, settings } = input;
  const windowAtten = input.windowAttenuation ?? 0;
  const chestWallCm = input.thorax.chestWall;
  const window = windowFromSkin(control.u, control.v);
  const landmarks = heartLandmarks(heart);
  const lmTorso = new Map<string, { p: Vec3; radius: number }>();
  for (const l of landmarks) {
    lmTorso.set(l.id, { p: heartToTorso(heart.frame, l.p), radius: l.radius });
  }
  const lmTests = new Map<string, ReturnType<typeof testLandmark>>();
  for (const [id, l] of lmTorso) {
    const t = testLandmark(
      l.p,
      l.radius,
      beam,
      frame,
      settings.frequencyMHz,
      settings.harmonics,
      windowAtten,
      chestWallCm,
    );
    t.id = id;
    lmTests.set(id, t);
  }
  // frame statistics: coverage & shadowing & gain
  const { lines, samples } = frame.spec;
  let cardiac = 0,
    shadowed = 0,
    obstacleShadowed = 0,
    outflowSamples = 0,
    outflowRadialSum = 0,
    tricuspidSamples = 0;
  let rightAtrialRadialSum = 0;
  // grey histograms of the post-console display: LV cavity and LV walls, as CAMUS labels them, and all cardiac
  // blood for views without the LV. Shadowed samples count in the upper 256 bins, the lit ones in the lower; the
  // counts and the TGC on the LV myocardium are kept as [lit, shadowed]
  const hLvBlood = new Uint32Array(512),
    hLvMyo = new Uint32Array(512),
    hBlood = new Uint32Array(512);
  // A bright near field can hide a distal TGC cut in the whole-LV median (and vice versa).
  // Use the same nearest-knot bands as Auto-Opt, only when the TGC varies enough to matter.
  const minTgc = Math.min(...settings.tgcDb);
  const myoBands = input.display && minTgc <= -TGC_HINT_MIN_CUT_DB &&
    Math.max(...settings.tgcDb) - minTgc >= TGC_HINT_MIN_CUT_DB
    ? settings.tgcDb.map(() => ({ grey: new Uint32Array(256), n: 0, tgc: 0 }))
    : null;
  const lvBloodN = [0, 0],
    lvMyoN = [0, 0],
    bloodN = [0, 0],
    lvMyoTgc = [0, 0],
    lvBloodTgc = [0, 0],
    bloodTgc = [0, 0];
  // lit myocardium on the lines Auto-Opt reads
  let litMyocardium = 0;
  const [readFrom, readTo] = autoOptLines(lines);
  const n = lines * samples;
  const dr = frame.spec.depthCm / samples;
  // the first obstacle sample of each line, then the nearest of the line and its two neighbours on either side
  const firstObstacle = new Int32Array(lines).fill(samples);
  for (let li = 0; li < lines; li++)
    for (let si = 0, o = li * samples; si < samples; si++)
      if (SHADOW_OBSTACLE[frame.tissue[o + si] ?? 0]) {
        firstObstacle[li] = si;
        break;
      }
  const nearObstacle = new Int32Array(lines);
  for (let li = 0; li < lines; li++) {
    let m = samples;
    for (let k = Math.max(0, li - 2); k <= Math.min(lines - 1, li + 2); k++) m = Math.min(m, firstObstacle[k]!);
    nearObstacle[li] = m;
  }
  // A papillary muscle can cross a short-axis slice several millimetres away from its landmark
  // centre, particularly in a dilated LV. Attribute illuminated papillary tissue in the acquired
  // slice to the nearest projected head; require repeated samples to exclude an isolated pixel.
  const papillaryHeads = window === 'parasternal' ? ['pap-al', 'pap-pm'].map((id) => {
    const landmark = lmTests.get(id)!;
    return { landmark, x: landmark.rCm * Math.sin(landmark.thetaRad),
      y: landmark.rCm * Math.cos(landmark.thetaRad), samples: 0 };
  }) : [];
  const rvBasalLm = window === 'parasternal' ? lmTests.get('rv-basal') : undefined;
  const rvBasal =
    rvBasalLm && !rvBasalLm.visible && rvBasalLm.planeDistCm < RV_BASAL_MAX_ELEV_CM
      ? {
          landmark: rvBasalLm,
          x: rvBasalLm.rCm * Math.sin(rvBasalLm.thetaRad),
          y: rvBasalLm.rCm * Math.cos(rvBasalLm.thetaRad),
          samples: 0,
        }
      : null;
  const wallInferolateralBasalLm =
    window === 'parasternal' ? lmTests.get('wall-inferolateral-basal') : undefined;
  const wallInferolateralBasal =
    wallInferolateralBasalLm && !wallInferolateralBasalLm.visible
      ? { landmark: wallInferolateralBasalLm, samples: 0 }
      : null;
  // A vessel landmark is the centre of a lumen: its one sample sits near the shadow line behind 5-7 cm of liver (subcostal
  // IVC) or beside the limb the image draws (the arch's descending limb, in lung at the SSN preset). Its lit lumen near
  // it shows it as the image does; the elevation test still gates it.
  const vesselLandmarks = (['ivc', 'arch-descending-junction', 'aortic-arch-crest'] as const).flatMap((id) => {
    const landmark = lmTests.get(id);
    return landmark?.inSector ? [{ id, landmark, x: landmark.rCm * Math.sin(landmark.thetaRad),
      y: landmark.rCm * Math.cos(landmark.thetaRad), samples: 0 }] : [];
  });
  let iasSamples = 0;
  for (let i = 0; i < n; i += 3) {
    const t = frame.tissue[i];
    const st = frame.structure[i] ?? 0;
    if (
      (st !== 0 && st < 25) ||
      (st >= Structure.AscendingAorta && st <= Structure.LeftSubclavian)
    ) {
      cardiac++;
      const si = i % samples;
      const r = (si + 0.5) * dr;
      if (st === Structure.RaCavity) rightAtrialRadialSum += r;
      const shadow =
        (frame.transmission[i] ?? 0) <
        SHADOW_TRANSMISSION_SHARE *
          expectedTransmission(r, settings.frequencyMHz, settings.harmonics, windowAtten, chestWallCm);
      if (shadow) {
        shadowed++;
        if (nearObstacle[(i - si) / samples]! < si) obstacleShadowed++;
      } else if (st === Structure.Lvot || st === Structure.AorticValve) {
        outflowSamples++;
        outflowRadialSum += r;
      } else if (st === Structure.TricuspidValve) tricuspidSamples++;
      else if (st === Structure.InteratrialSeptum) iasSamples++;
      else if (st === Structure.PapillaryMuscle && papillaryHeads.length) {
        const theta = frame.spec.sectorRad * ((Math.floor(i / samples) + 0.5) / lines - 0.5);
        const x = r * Math.sin(theta);
        const y = r * Math.cos(theta);
        const [al, pm] = papillaryHeads;
        const da = (al!.x - x) ** 2 + (al!.y - y) ** 2;
        const dp = (pm!.x - x) ** 2 + (pm!.y - y) ** 2;
        (da < dp ? al! : pm!).samples++;
      } else if (vesselLandmarks.length && (st === Structure.Ivc || st === Structure.AorticArch || st === Structure.DescendingAorta)) {
        const theta = frame.spec.sectorRad * ((Math.floor(i / samples) + 0.5) / lines - 0.5);
        const x = r * Math.sin(theta);
        const y = r * Math.cos(theta);
        for (const v of vesselLandmarks)
          if ((v.id === 'ivc') === (st === Structure.Ivc) && (v.x - x) ** 2 + (v.y - y) ** 2 < VESSEL_REACH_CM ** 2) v.samples++;
      } else if (rvBasal && st === Structure.RvCavity) {
        const theta = frame.spec.sectorRad * ((Math.floor(i / samples) + 0.5) / lines - 0.5);
        const x = r * Math.sin(theta);
        const y = r * Math.cos(theta);
        if ((rvBasal.x - x) ** 2 + (rvBasal.y - y) ** 2 < RV_BASAL_REACH_CM ** 2) rvBasal.samples++;
      } else if (wallInferolateralBasal && lv16FromCode(frame.segment[i] ?? 0) === 5) {
        wallInferolateralBasal.samples++;
      }
      const li = (i - si) / samples;
      if (t === Tissue.Myocardium && !shadow && li >= readFrom && li < readTo) litMyocardium++;
      if (input.display) {
        const k = shadow ? 1 : 0;
        const g = (input.display[i] ?? 0) + 256 * k;
        if (t === Tissue.Blood) {
          const tgc = tgcAtDepth(settings, r);
          hBlood[g]!++;
          bloodN[k]!++;
          bloodTgc[k]! += tgc;
          if (st === Structure.LvCavity) {
            hLvBlood[g]!++;
            lvBloodN[k]!++;
            lvBloodTgc[k]! += tgc;
          }
        } else if (t === Tissue.Myocardium) {
          if (st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
            hLvMyo[g]!++;
            lvMyoN[k]!++;
            const tgc = tgcAtDepth(settings, r);
            lvMyoTgc[k]! += tgc;
            if (myoBands && !shadow) {
              const band = myoBands[Math.round(((si + 0.5) / samples) * (myoBands.length - 1))]!;
              band.grey[g]!++;
              band.n++;
              band.tgc += tgc;
            }
          }
        }
      }
    }
  }
  for (const head of papillaryHeads) {
    if (head.samples >= 3) head.landmark.visible = true;
  }
  if (rvBasal && rvBasal.samples >= RV_BASAL_MIN_SAMPLES) rvBasal.landmark.visible = true;
  if (wallInferolateralBasal && wallInferolateralBasal.samples >= WALL_INFEROLATERAL_BASAL_MIN_SAMPLES)
    wallInferolateralBasal.landmark.visible = true;
  for (const v of vesselLandmarks)
    if (v.samples >= VESSEL_MIN_SAMPLES && v.landmark.planeDistCm < landmarkReachCm(lmTorso.get(v.id)!.radius))
      v.landmark.visible = true;
  // An apical section can image the closing leaflets away from the annular centre.
  // Their presence supports a right-heart view and distinguishes it from A2C.
  const tricuspid = lmTests.get('tv');
  if ((window === 'apical' || window === 'parasternal') && tricuspid?.inSector && tricuspidSamples < 3) {
    // A thin leaflet can cross entire scanlines between stride-three samples.
    // Require returns from three separate beams on a native-resolution pass.
    let litLines = 0;
    for (let i = frame.structure.indexOf(Structure.TricuspidValve); i >= 0;
      i = frame.structure.indexOf(Structure.TricuspidValve, i + 1)) {
      const si = i % samples;
      const expected = expectedTransmission((si + 0.5) * dr, settings.frequencyMHz, settings.harmonics, windowAtten, chestWallCm);
      if (frame.transmission[i]! < SHADOW_TRANSMISSION_SHARE * expected) continue;
      if (++litLines >= 3) break;
      i += samples - si - 1;
    }
    tricuspidSamples = Math.max(tricuspidSamples, litLines);
  }
  if ((window === 'apical' || window === 'parasternal') && tricuspid && tricuspidSamples >= 3) tricuspid.visible = true;
  const iasLm = lmTests.get('ias');
  if ((window === 'apical' || window === 'subcostal') && iasLm?.inSector && iasSamples < 3) {
    let litLines = 0;
    for (let i = frame.structure.indexOf(Structure.InteratrialSeptum); i >= 0;
      i = frame.structure.indexOf(Structure.InteratrialSeptum, i + 1)) {
      const si = i % samples;
      const expected = expectedTransmission((si + 0.5) * dr, settings.frequencyMHz, settings.harmonics, windowAtten, chestWallCm);
      if (frame.transmission[i]! < SHADOW_TRANSMISSION_SHARE * expected) continue;
      if (++litLines >= 3) break;
      i += samples - si - 1;
    }
    iasSamples = Math.max(iasSamples, litLines);
  }
  if ((window === 'apical' || window === 'subcostal') && iasLm?.inSector && iasSamples >= 3) iasLm.visible = true;
  const heartCoverage = cardiac / (n / 3);
  const shadowFraction = cardiac ? shadowed / cardiac : 1;
  const diffuseShadow = shadowed > 0 && obstacleShadowed / shadowed < DIFFUSE_SHADOW_SHARE;
  // where a shadow is named, the gain is judged on the samples the beam reaches
  const withShadow = shadowFraction <= SHADOW_CAUSE_FRACTION;
  const count = (c: number[], all = withShadow): number => c[0]! + (all ? c[1]! : 0);
  const bloodMedianOf = (all: boolean): number =>
    count(lvBloodN, all) >= MIN_LV_SAMPLES
      ? histogramMedian(hLvBlood, count(lvBloodN, all), all)
      : count(bloodN, all)
        ? histogramMedian(hBlood, count(bloodN, all), all)
        : 0;
  const bloodMedian = bloodMedianOf(withShadow);
  // nor where so little myocardium is lit that Auto-Opt asks for nothing: the shadow hint says to move first (normal
  // A4C one space up, 88 % in shadow: «Sube la ganancia» while a press of Auto-Opt changed nothing). Also require an LV
  // cavity outside the suprasternal arch so far-field LV myocardium grazing the bottom of SSN (or PSAX-AV) never flags
  // «Ganancia insuficiente».
  const judgeMyocardium =
    window !== 'suprasternal' &&
    count(lvBloodN) >= MIN_LV_SAMPLES &&
    count(lvMyoN) >= MIN_LV_SAMPLES &&
    (withShadow || litMyocardium >= (AUTO_OPT_MIN_MYOCARDIUM_SHARE * (readTo - readFrom) * samples) / 3);
  const totalLvMyo = lvMyoN[0]! + lvMyoN[1]!;
  // Under diffuse systolic self-shadowing (e.g. thickened walls in A2C/A4C ES) that dims >= 15% of LV myocardium
  // while total cardiac shadow stays below SHADOW_CAUSE_FRACTION, read LV myocardium brightness on the lit LV samples
  // ONLY when console frequency, gain, transmit power, and shadowed distal TGC are not themselves darkened (so 3.5 MHz
  // attenuation, lowered gain/power, and lowered distal TGC bands are never masked).
  const shadowedTgcLowered = lvMyoN[1]! > 0 && lvMyoTgc[1]! / lvMyoN[1]! <= -TGC_HINT_MIN_CUT_DB;
  const neutralConsoleDrive =
    settings.frequencyMHz <= DEFAULT_ACQUISITION.frequencyMHz &&
    settings.gainDb >= DEFAULT_ACQUISITION.gainDb - 1 &&
    !(clampPowerDb(settings.powerDb) < 0) &&
    !shadowedTgcLowered;
  const myoWithShadow =
    withShadow &&
    !(
      neutralConsoleDrive &&
      diffuseShadow &&
      lvMyoN[0]! >= MIN_LV_SAMPLES &&
      lvMyoN[1]! >= DIFFUSE_LV_MYO_SHADOW_SHARE * totalLvMyo
    );
  let myoMedian = judgeMyocardium ? histogramMedian(hLvMyo, count(lvMyoN, myoWithShadow), myoWithShadow) : 1;
  const { myoOk, myoHint } = consoleMyocardiumFences(settings);
  /** Mean TGC (dB) on the LV myocardium the gain check read: the hint and causes name lowered bands (`gainHint`). */
  let lvTgcDb = count(lvMyoN, myoWithShadow)
    ? count(lvMyoTgc, myoWithShadow) / count(lvMyoN, myoWithShadow)
    : undefined;
  // Only a well-sampled, lit wall with genuinely low grey levels can identify a regional
  // deficit. Report the actual interpolated TGC at that wall with its brightness.
  if (judgeMyocardium && myoBands) {
    for (const band of myoBands) {
      if (band.n < MIN_LV_SAMPLES || band.tgc / band.n > -TGC_HINT_MIN_CUT_DB) continue;
      const median = histogramMedian(band.grey, band.n, false);
      if (median < myoOk && median < myoMedian) {
        myoMedian = median;
        lvTgcDb = band.tgc / band.n;
      }
    }
  }
  /** Mean TGC (dB) on the blood cavity the gain check read: the hint and causes name raised bands (`gainHint`). */
  const lvBloodTgcDb =
    count(lvBloodN) >= MIN_LV_SAMPLES
      ? count(lvBloodTgc) / count(lvBloodN)
      : count(bloodN)
        ? count(bloodTgc) / count(bloodN)
        : undefined;
  let gainScore = 1;
  const overgain = bloodMedian > BLOOD_OK;
  const darkMyocardium = myoMedian < myoOk;
  // the power is no part of the score: it only tells the hint why an image reads dark
  const reducedPowerDb = echoWeakeningPowerDb(settings);
  // A light probe dims every line alike (contactQuality, as poor coupling on a phased array), read below as shadow and
  // dark myocardium. At the 40 presets of PLAX, PSAX-PM, A4C and SC4C over 10 cases, pressure 0.15 (four presses of S)
  // took the rib or lung hint from 2 to 23 and «Sube la ganancia» from 6 to 29, and nothing named the contact.
  const poorContact = contactQuality(control.pressure) < 1;
  const contrast = myoMedian - bloodMedian;
  const noiseLimitedPower =
    reducedPowerDb !== null &&
    judgeMyocardium &&
    !poorContact &&
    bloodMedian >= BLOOD_NOISE_FLOOR &&
    contrast < CONTRAST_NOISE_HINT &&
    (settings.harmonics || darkMyocardium);
  const clutterLimitedFundamental =
    !settings.harmonics &&
    judgeMyocardium &&
    darkMyocardium &&
    !overgain &&
    !poorContact &&
    reducedPowerDb === null &&
    bloodMedian >= BLOOD_NOISE_FLOOR - 6 / 255 &&
    contrast < CONTRAST_NOISE_OK;
  const imageRecord = {
    ...(reducedPowerDb !== null ? { reducedPowerDb } : {}),
    ...(noiseLimitedPower ? { noiseLimitedPower } : {}),
    ...(clutterLimitedFundamental ? { clutterLimitedFundamental } : {}),
    ...(poorContact ? { poorContact } : {}),
    ...(diffuseShadow ? { diffuseShadow } : {}),
    ...(lvTgcDb !== undefined ? { lvTgcDb } : {}),
    ...(lvBloodTgcDb !== undefined ? { lvBloodTgcDb } : {}),
  };
  if (overgain)
    gainScore -= Math.min(
      0.7,
      (GAIN_PENALTY_AT_FENCE * (bloodMedian - BLOOD_OK)) / (BLOOD_HINT - BLOOD_OK),
    );
  if (darkMyocardium)
    gainScore -= Math.min(
      0.7,
      (GAIN_PENALTY_AT_FENCE * (myoOk - myoMedian)) / (myoOk - myoHint),
    );
  if (noiseLimitedPower)
    gainScore -= Math.min(
      0.7,
      (GAIN_PENALTY_AT_FENCE * (CONTRAST_NOISE_OK - contrast)) /
        (CONTRAST_NOISE_OK - CONTRAST_NOISE_HINT),
    );
  gainScore = Math.max(0, gainScore);
  const artifactsScore = Math.max(0, 1 - shadowFraction * 1.6);

  // candidate views in this window
  const candidates = VIEW_TARGETS.filter((v) => v.window === window);
  const preset = input.presetReference;
  const presetBeam =
    preset && candidates.some((v) => v.id === preset.viewId)
      ? beamFrameFromPose(poseFromControl(input.thorax, preset.control))
      : null;
  /** The pose a view is scored and hinted against: its preset's when it has its own, else the canonical beam. */
  const referenceBeam = (view: ViewTarget): BeamFrame => {
    if (presetBeam && view.id === preset?.viewId) return presetBeam;
    // Match the electronic survey aperture, not a hand rotation. Both
    // PLAX presets share the same shaft. Evaluate the actual sector against
    // its own centre and retain all landmark, shadow and geometry penalties.
    if (view.id === 'plax' && control.grip?.steering?.plaxSurveyRotationDeg !== undefined) {
      const bases = heart.anatomy.aorta.sinusCm >= 3.8
        ? [canonicalControl(view, heart, input.thorax), plaxOwnSpaceControl(heart, input.thorax)]
        : [canonicalControl(view, heart, input.thorax)];
      const s = control.grip.steering;
      for (const base of bases) {
        // A change of aperture leaves the sector centre where it was set.
        const target = base.grip?.steering;
        if (target && Math.hypot(
          s.at0 - plaxSurveyOffsetDeg(control, 0) - target.at0,
          s.at90 - plaxSurveyOffsetDeg(control, 90) - target.at90,
        ) < 0.01) {
          const survey = steerSectorInPlane(base, plaxSurveyOffsetDeg(control, base.rotationDeg));
          return beamFrameFromPose(poseFromControl(input.thorax, survey));
        }
      }
    }
    return canonicalBeam(view, heart, input.thorax);
  };
  const outflowCm2 = (outflowRadialSum * 3 * dr * frame.spec.sectorRad) / lines;
  const perView: {
    id: string;
    score: number;
    analysis: Partial<ViewAnalysis> & { components: ViewComponentScores };
  }[] = [];
  for (const view of candidates) {
    const plane = canonicalPlane(view, heart, input.thorax);
    // similarity is measured against the pose an expert can actually reach from this window in this
    // synthetic thorax (canonical beam); obliquity vs the ideal anatomical plane is reported separately
    const canon = referenceBeam(view);
    const planeAngle = radToDeg(Math.acos(Math.min(1, Math.abs(dot(canon.normal, beam.normal)))));
    // in-plane rotation: compare the lateral axis with the canonical pose's lateral axis projected on the current plane
    const rightProj = normalize(
      sub(canon.lateral, scaleV(beam.normal, dot(canon.lateral, beam.normal))),
    );
    const inPlane = radToDeg(Math.acos(Math.min(1, Math.max(-1, dot(rightProj, beam.lateral)))));
    // offset: distance of the view's centre from the beam centre line
    const d = sub(viewCentre(plane.target, canon), beam.origin);
    const along = dot(d, beam.forward);
    const off = Math.hypot(dot(d, beam.lateral), dot(d, beam.normal));
    const tol = view.tolerance;
    const planeScore =
      clamp01(1 - planeAngle / (tol.planeAngleDeg * 2)) *
      clamp01(1 - inPlane / (tol.inPlaneRotationDeg * 2.5));
    // landmarks
    let got = 0,
      total = 0;
    const visible: string[] = [];
    const missing: string[] = [];
    for (const req of view.requiredLandmarks) {
      const t = lmTests.get(req.landmarkId);
      total += req.weight;
      if (t?.visible) {
        got += req.weight;
        visible.push(req.landmarkId);
      } else if (t && t.inSector && t.planeDistCm < 1.6 && t.transmission > 0.5) {
        got += req.weight * 0.4; // partially in the slice
        missing.push(req.landmarkId);
      } else missing.push(req.landmarkId);
    }
    const penaltyPresent: string[] = [];
    let penalty = 0;
    for (const pen of view.penaltyLandmarks) {
      const t = lmTests.get(pen.landmarkId);
      if (t?.visible) {
        penalty += pen.weight * 0.12;
        penaltyPresent.push(pen.landmarkId);
      }
    }
    const landmarkScore = clamp01(total ? got / total - penalty : 0);
    // geometry: foreshortening for apical views = angle between plane and LV long axis + apex plane distance
    const lvAxis = heartDirToTorso(heart.frame, v3(0, 0, 1));
    const axisPlaneAngle = radToDeg(Math.asin(Math.min(1, Math.abs(dot(lvAxis, beam.normal)))));
    const apexT = lmTests.get('lv-apex');
    let geometryScore = 1;
    let foreshorteningDeg = axisPlaneAngle;
    if (view.window === 'apical') {
      const apexDist = apexT ? apexT.planeDistCm : 5;
      foreshorteningDeg = axisPlaneAngle + apexDist * 12;
      geometryScore = clamp01(1 - foreshorteningDeg / 40);
    } else if (view.id === 'plax' || view.id === 'subcostal-4c') {
      // long-axis views: the plane should hold the LV long axis. The subcostal four-chamber view fell in the short-axis
      // branch, which read a plane holding the axis as 90° oblique and scored its geometry 0 (decision 167)
      geometryScore = clamp01(1 - axisPlaneAngle / 35);
    } else if (view.window === 'suprasternal') {
      // This is a vascular long-axis acquisition, not an LV short-axis view.
      const vascularAxis = plane.right;
      const vascularAngle = radToDeg(
        Math.asin(Math.min(1, Math.abs(dot(vascularAxis, beam.normal)))),
      );
      geometryScore = clamp01(1 - vascularAngle / 35);
      foreshorteningDeg = vascularAngle;
    } else if (view.id === 'subcostal-ivc') {
      // the long axis of the cava is what this view holds (decision 131)
      const A = anchorsCached(heart);
      const ivcAxis = heartDirToTorso(heart.frame, normalize(sub(A.ivcB, A.ivcA)));
      const ivcPlaneAngle = radToDeg(Math.asin(Math.min(1, Math.abs(dot(ivcAxis, beam.normal)))));
      geometryScore = clamp01(1 - ivcPlaneAngle / 35);
      foreshorteningDeg = ivcPlaneAngle;
    } else {
      // short axis: obliquity = deviation from perpendicular to the reference axis (LV long axis, or the
      // aortic root axis for the AV level); mild penalty because some obliquity is normal
      const refAxis =
        view.id === 'psax-av' ? heartDirToTorso(heart.frame, heartRootAxis(heart)) : lvAxis;
      const refAngle = radToDeg(Math.asin(Math.min(1, Math.abs(dot(refAxis, beam.normal)))));
      const obliquity = 90 - refAngle;
      geometryScore = clamp01(1 - Math.max(0, obliquity - 12) / 50);
      foreshorteningDeg = obliquity;
    }
    const centeringScore = clamp01(1 - off / 3.5) * (along > 0 ? 1 : 0);
    const [dLo, dHi] = view.recommendedDepthRangeCm;
    const depthScore =
      settings.depthCm < dLo
        ? clamp01(1 - (dLo - settings.depthCm) / 5)
        : settings.depthCm > dHi
          ? clamp01(1 - (settings.depthCm - dHi) / 8)
          : 1;
    const comps: ViewComponentScores = {
      plane: planeScore,
      landmarks: landmarkScore,
      geometry: geometryScore,
      centering: centeringScore,
      depth: depthScore,
      gain: gainScore,
      artifacts: artifactsScore,
    };
    let score = 0;
    for (const k of Object.keys(WEIGHTS) as (keyof ViewComponentScores)[])
      score += WEIGHTS[k] * comps[k];
    // gates: a wrong plane cannot be rescued by landmarks that happen to be shared between views,
    // and a pose cannot score high with < 40% of its landmarks
    score *= 0.35 + 0.65 * planeScore;
    // Both long-axis outflow views run through the LVOT and aortic valve. A heart's
    // nominal landmarks can lie near a tangential RV cut with neither in the image.
    // Let a well aligned plane survive a brief valve dropout in a true A3C or A5C.
    const lacksOutflow = (view.id === 'a5c' || view.id === 'a3c') && outflowSamples < 3;
    const seesTricuspidInTwoChamber = view.id === 'a2c' && tricuspidSamples >= 3;
    if (lacksOutflow || seesTricuspidInTwoChamber)
      score *= planeScore;
    // Symmetric gate on physical LVOT/AV cross-section area (cm²), invariant to quality tier and sector width:
    // continuous ramp from 0% at 0.25 cm² up to 28% at 0.95 cm² so the A5C preset wins across all 10 cases
    // without touching true A4C cuts (0 cm² in 10/10 cases) or creating a cliff on slight anterior tilt.
    if (view.id === 'a4c' && outflowCm2 > 0.25)
      score *= 1 - Math.min(0.28, (outflowCm2 - 0.25) * 0.4);
    if (landmarkScore < 0.4) score *= 0.5 + landmarkScore;
    perView.push({
      id: view.id,
      score: Math.round(score * 100),
      analysis: {
        components: comps,
        visibleLandmarks: visible,
        missingLandmarks: missing,
        penaltyLandmarksPresent: penaltyPresent,
        foreshorteningDeg,
        planeAngleDeg: planeAngle,
        inPlaneRotationDeg: inPlane,
        offsetCm: off,
      },
    });
  }
  // Both apical acquisitions can contain the same four chambers. When this
  // beam is closer to the RV plane and centres its target, that framing
  // distinguishes it even while the tricuspid leaflets close. The right
  // atrial cross-section is integrated on the polar grid. The acquisition
  // must also contain a cardiac field with appreciable transmission.
  const rightAtrialCm2 = rightAtrialRadialSum * 3 * dr * frame.spec.sectorRad / lines;
  if (window === 'apical' && rightAtrialCm2 >= 0.5 && shadowFraction < 0.85) {
    const focused = perView.find(v => v.id === 'rv-focused')!.analysis.components;
    const four = perView.find(v => v.id === 'a4c')!;
    const framing = focused.centering - four.analysis.components.centering;
    if (framing > 0 && focused.plane >= four.analysis.components.plane)
      four.score = Math.round(four.score * (1 - 0.5 * framing));
  }
  perView.sort((a, b) => b.score - a.score);
  let best = perView[0];
  let reversedMatch = false;
  if (best && best.score < 50) {
    const bestPlane = best.analysis.planeAngleDeg ?? 180;
    const bestInPlane = best.analysis.inPlaneRotationDeg ?? 180;
    const apicalTie = window === 'apical' && best.score === perView[1]?.score;
    const bestUprightOnPlane = bestInPlane < 90 && bestPlane < 25;
    // Never let a spurious reversed-marker match on another view (e.g. rv-focused vs A3C, 136.7° apart)
    // hijack an already upright on-plane winner. When tied/uncertain, a reversed candidate must still beat
    // every upright on-plane candidate in both planeAngle and 180°-flipped poseError.
    if (!bestUprightOnPlane || apicalTie) {
      const uprightCandidates = perView
        .map((entry) => {
          const vt = VIEW_TARGETS.find((v) => v.id === entry.id)!;
          return {
            entry,
            vt,
            planeAngle: entry.analysis.planeAngleDeg ?? 180,
            inPlane: entry.analysis.inPlaneRotationDeg ?? 180,
          };
        })
        .filter((c) => c.inPlane < 90 && c.planeAngle < 25)
        .map((c) => ({
          ...c,
          err: poseError(c.vt, heart, input.thorax, control, referenceBeam(c.vt)),
        }));
      const flippedControl = stepProbe(control, { rotationDeg: 180 });
      const reversed = perView
        .map((entry) => {
          const vt = VIEW_TARGETS.find((v) => v.id === entry.id)!;
          const canon = referenceBeam(vt);
          return { entry, vt, canon, planeAngle: entry.analysis.planeAngleDeg ?? 180 };
        })
        .filter(({ entry, vt, canon, planeAngle }) => {
          if (
            !isReversedMarker(
              vt,
              heart,
              input.thorax,
              control,
              beam,
              planeAngle,
              entry.analysis.inPlaneRotationDeg ?? 0,
              canon,
            )
          ) {
            return false;
          }
          if (uprightCandidates.length) {
            const err180 = poseError(vt, heart, input.thorax, flippedControl, canon);
            return uprightCandidates.every((u) => planeAngle < u.planeAngle && err180 < u.err);
          }
          return true;
        });
      if (reversed.length) {
        const minPlane = Math.min(...reversed.map((r) => r.planeAngle));
        const nearMin = reversed.filter((r) => r.planeAngle <= minPlane + 0.5);
        let chosen = nearMin[0]!;
        for (let i = 1; i < nearMin.length; i++) {
          const cand = nearMin[i]!;
          if (
            cand.entry.score > chosen.entry.score ||
            (cand.entry.score === chosen.entry.score && cand.planeAngle < chosen.planeAngle)
          ) {
            chosen = cand;
          }
        }
        best = chosen.entry;
        reversedMatch = true;
      }
    }
  }
  const view = best ? VIEW_TARGETS.find((v) => v.id === best.id)! : null;
  // Below the teaching score of 50, a tie has no anatomical winner. In a
  // shadowed apical cut the declaration order used to present A2C as certain.
  const uncertainApical =
    !reversedMatch && window === 'apical' && best && best.score < 50 && best.score === perView[1]?.score;
  const hints: string[] = [];
  // whatever the view, the segments come from the tissue in the frame; their border visibility from the displayed image
  const shown =
    input.display && count(bloodN, true) > 0
      ? { grey: input.display, cavityGrey: Math.round((withShadow ? bloodMedian : bloodMedianOf(true)) * 255) }
      : undefined;
  const hidden = input.heartPose
    ? hiddenSegmentCodes(frame, heart, input.heartPose, beam)
    : undefined;
  const segments = {
    aha17: segmentCoverage(frame, 'LV_AHA17', shown, hidden),
    lv16: segmentCoverage(frame, 'LV_16', shown, hidden),
  };
  if (!best || !view || uncertainApical) {
    if (uncertainApical) {
      const guided = input.hintViewId ? perView.find((p) => p.id === input.hintViewId) : undefined;
      const guidedView = guided ? VIEW_TARGETS.find((v) => v.id === guided.id) : undefined;
      if (poorContact) hints.push('Poco contacto: apoya la sonda con más presión (W).');
      const guidedHints =
        guided && guidedView
          ? poseHints(
              guidedView,
              heart,
              input.thorax,
              control,
              guided.analysis.planeAngleDeg ?? 0,
              guided.analysis.inPlaneRotationDeg ?? 0,
              guided.analysis.offsetCm ?? 0,
              referenceBeam(guidedView),
              true,
            )
          : [];
      if (guidedHints.length) hints.push(...guidedHints);
      let shadowAdded = false;
      let penetrationHint = false;
      if (shadowFraction > 0.35 && !poorContact) {
        const hint = shadowHint(window, settings.frequencyMHz <= PENETRATION_MHZ, input.patient, diffuseShadow);
        if (hint) {
          hints.push(hint);
          shadowAdded = true;
        }
        penetrationHint = hint === DIFFUSE_SHADOW_HINT;
      }
      if (guidedHints.length === 0 && !poorContact && !shadowAdded) {
        hints.push(
          'Dos planos apicales tienen la misma puntuación baja. Abanica la sonda hasta distinguir sus válvulas y cámaras.',
        );
      }
      const reducedPowerDark =
        (darkMyocardium || noiseLimitedPower) && reducedPowerDb !== null && reducedPowerDb !== undefined;
      if (
        gainScore < 0.7 &&
        !(poorContact && !overgain && !reducedPowerDark) &&
        !(penetrationHint && !overgain && !reducedPowerDark)
      ) {
        hints.push(
          gainHint(
            overgain,
            darkMyocardium,
            reducedPowerDb,
            input.modality,
            settings,
            lvTgcDb,
            noiseLimitedPower,
            lvBloodTgcDb,
            clutterLimitedFundamental,
          ),
        );
      }
    } else {
      hints.push(
        window === 'none'
          ? 'Sonda fuera de una ventana acústica útil: acércate al borde esternal izquierdo o al ápex.'
          : 'Ventana sin vistas definidas en esta versión.',
      );
    }
    return {
      window,
      bestViewId: null,
      bestViewName: uncertainApical ? 'Apical indeterminada' : '—',
      score: best?.score ?? 0,
      components: {
        plane: 0,
        landmarks: 0,
        geometry: 0,
        centering: 0,
        depth: 0,
        gain: gainScore,
        artifacts: artifactsScore,
      },
      visibleLandmarks: [],
      missingLandmarks: [],
      penaltyLandmarksPresent: [],
      foreshorteningDeg: 0,
      planeAngleDeg: 0,
      inPlaneRotationDeg: 0,
      offsetCm: 0,
      hints,
      perView: perView.map((p) => ({ id: p.id, score: p.score })),
      heartCoverage,
      shadowFraction,
      segments,
      overgain,
      darkMyocardium,
      ...imageRecord,
    };
  }
  const a = best.analysis;
  let lazyClassify: ((px: number, py: number, pz: number, q: TissueSample) => number) | null | undefined;
  const getClassifyAt = () => {
    if (lazyClassify !== undefined) return lazyClassify;
    lazyClassify = input.classifyAt ?? (input.scene ? sceneClassifier(input.scene) : null);
    return lazyClassify;
  };
  const sectorCut = (missing?: string[]): string[] | null =>
    sectorCutLandmarks(
      missing?.slice(0, 3) ?? [],
      lmTests,
      lmTorso,
      frame.spec,
      settings,
      beam,
      window,
      windowAtten,
      chestWallCm,
      getClassifyAt,
    );
  const sectorLimited = sectorCut(a.missingLandmarks);
  // the contact first, in place of the shadow and the dark myocardium it causes (an overgain is still the gain's)
  if (poorContact) hints.push('Poco contacto: apoya la sonda con más presión (W).');
  // the view the hints lead to: the target when it is another view of this window, none when it is in another window
  const guided = input.hintViewId && input.hintViewId !== best.id
    ? perView.find((p) => p.id === input.hintViewId)
    : best;
  const guidedView = guided && VIEW_TARGETS.find((v) => v.id === guided.id);
  const g = guided?.analysis;
  const holdsAim =
    input.heldAimViewId !== undefined && (!input.hintViewId || input.hintViewId === input.heldAimViewId);
  if (g && guidedView && !holdsAim) {
    hints.push(
      ...poseHints(
        guidedView,
        heart,
        input.thorax,
        control,
        g.planeAngleDeg ?? 0,
        g.inPlaneRotationDeg ?? 0,
        g.offsetCm ?? 0,
        referenceBeam(guidedView),
        guided.id !== best.id,
      ),
    );
  }
  // a diffuse loss between the ribs ends on «Penetración», which also answers the dark myocardium: one line, not two
  let penetrationHint = false;
  if (shadowFraction > 0.35 && !poorContact) {
    const hint = shadowHint(window, settings.frequencyMHz <= PENETRATION_MHZ, input.patient, diffuseShadow);
    if (hint) hints.push(hint);
    penetrationHint = hint === DIFFUSE_SHADOW_HINT;
  }
  if (heartCoverage < 0.08)
    hints.push('Casi no hay tejido cardíaco en el sector: reposiciona la sonda sobre la ventana.');
  // the landmarks still missing from the view the hints lead to, once they cost the view (the «Por qué» threshold): at the
  // presets the list named optional landmarks off the plane or required ones lost to the beat in 84 % of analyses
  if (
    g &&
    (g.missingLandmarks?.length ?? 0) > 0 &&
    (g.planeAngleDeg ?? 0) < 12 &&
    g.components.landmarks < 0.6
  ) {
    const labelOf = (id: string) => landmarks.find((l) => l.id === id)?.label ?? id;
    const recoverable = g === a ? sectorLimited : sectorCut(g.missingLandmarks);
    if (recoverable?.length) {
      const recoverableNames = recoverable.map(labelOf);
      hints.push(`Sector estrecho: amplíalo para incluir ${recoverableNames.join(', ')}.`);
    } else {
      const names = g.missingLandmarks!.slice(0, 3).map(labelOf);
      hints.push(`Faltan referencias: ${names.join(', ')}.`);
    }
  }
  if (apexForeshortened(window, a.foreshorteningDeg ?? 0)) hints.push(`El ápex está acortado. ${FORESHORTENING_REMEDY}`);
  if (settings.depthCm > view.recommendedDepthRangeCm[1])
    hints.push(
      'Demasiada profundidad para esta vista: reduce la profundidad para ganar resolución y frame rate.',
    );
  if (settings.depthCm < view.recommendedDepthRangeCm[0])
    hints.push('Profundidad insuficiente: las estructuras posteriores quedan fuera del sector.');
  // poor contact explains a dark image, but not a transmit power the learner lowered: that hint stays, as its cause does
  const reducedPowerDark =
    (darkMyocardium || noiseLimitedPower) && reducedPowerDb !== null && reducedPowerDb !== undefined;
  if (
    gainScore < 0.7 &&
    !(poorContact && !overgain && !reducedPowerDark) &&
    !(penetrationHint && !overgain && !reducedPowerDark)
  )
    hints.push(
      gainHint(
        overgain,
        darkMyocardium,
        reducedPowerDb,
        input.modality,
        settings,
        lvTgcDb,
        noiseLimitedPower,
        lvBloodTgcDb,
        clutterLimitedFundamental,
      ),
    );
  return {
    window,
    bestViewId: view.id,
    bestViewName: view.name,
    score: best.score,
    components: a.components,
    visibleLandmarks: a.visibleLandmarks ?? [],
    missingLandmarks: a.missingLandmarks ?? [],
    landmarkLabels: Object.fromEntries(
      [...(a.visibleLandmarks ?? []), ...(a.missingLandmarks ?? [])].map((id) => [
        id,
        landmarks.find((l) => l.id === id)?.label ?? id,
      ]),
    ),
    penaltyLandmarksPresent: a.penaltyLandmarksPresent ?? [],
    foreshorteningDeg: a.foreshorteningDeg ?? 0,
    planeAngleDeg: a.planeAngleDeg ?? 0,
    inPlaneRotationDeg: a.inPlaneRotationDeg ?? 0,
    offsetCm: a.offsetCm ?? 0,
    hints,
    perView: perView.map((p) => ({ id: p.id, score: p.score })),
    heartCoverage,
    shadowFraction,
    segments,
    overgain,
    darkMyocardium,
    ...imageRecord,
    ...(sectorLimited ? { sectorLimitedLandmarks: sectorLimited } : {}),
  };
}

function defaultSectorLines(spec: PolarFrame['spec'], settings: AcquisitionSettings): number {
  const defaultSettings = { ...settings, sectorDeg: DEFAULT_ACQUISITION.sectorDeg };
  for (const tier of ['low', 'medium', 'high'] as const) {
    const cur = polarSpecFor(settings, tier);
    if (cur.lines === spec.lines && cur.samples === spec.samples) {
      return polarSpecFor(defaultSettings, tier).lines;
    }
  }
  return Math.max(
    32,
    Math.min(320, Math.round((spec.lines * DEFAULT_ACQUISITION.sectorDeg) / Math.max(1, settings.sectorDeg))),
  );
}

/**
 * Whether a landmark at `(theta, rCm)` outside a narrowed sector would actually be illuminated (not shadowed by a rib,
 * lung, calcium, or poor contact) if the sector were widened back to the default 80°. Matches `beamMarch.ts`'s local
 * aperture march, `refractionEdgeLossNp`, and center `Tissue.Lung` guard over only the local aperture strip around the
 * landmark. Called ONLY when `settings.sectorDeg < 80` and geometric sector-cut passes (`0 ms` overhead at `>= 80°`).
 */
export function litAtDefaultSector(
  theta: number,
  rCm: number,
  beam: BeamFrame,
  spec: PolarFrame['spec'],
  settings: AcquisitionSettings,
  windowAttenuation: number,
  chestWallCm: number,
  classifyAt: (px: number, py: number, pz: number, q: TissueSample) => number,
  /** Optional apical tricuspid-leaflet check matching `analyzeView`'s `tricuspidSamples >= 3` rule at 80°. */
  checkApicalTricuspid = false,
): boolean {
  const defaultSectorRad = (DEFAULT_ACQUISITION.sectorDeg * Math.PI) / 180;
  const defaultLines = defaultSectorLines(spec, settings);
  const dTheta = defaultSectorRad / defaultLines;
  const samples = spec.samples;
  const dr = spec.depthCm / samples;
  const siTarget = Math.min(samples - 1, Math.max(0, Math.floor((rCm / spec.depthCm) * samples)));
  const rTarget = (siTarget + 0.5) * dr;
  const liCenter = Math.min(
    defaultLines - 1,
    Math.max(0, Math.floor(((theta + defaultSectorRad / 2) / defaultSectorRad) * defaultLines)),
  );
  const spatialCompound = Math.max(0, Math.min(1, settings.spatialCompound ?? 0));
  const fAtten = attenuationFrequencyMHz(settings.frequencyMHz, settings.harmonics);
  const drop = contactCoupling(beam.contact);
  const ox = beam.origin.x,
    oy = beam.origin.y,
    oz = beam.origin.z;

  const marchStrip = (
    evalA: number,
    evalB: number,
    siLo: number,
    siHi: number,
    recordStructure: boolean,
  ) => {
    // Beam half-width in lines is widest at either end of [siLo..siHi] (narrowest near focusCm, widening both
    // shallower and deeper past focus). Take the max of both endpoints so the aperture strip is never truncated.
    const kMax = Math.max(
      beamWindowHalfLines((siLo + 0.5) * dr, spec.focusCm, dTheta, spatialCompound),
      beamWindowHalfLines((siHi + 0.5) * dr, spec.focusCm, dTheta, spatialCompound),
    );
    const winA = Math.max(0, evalA - kMax);
    const winB = Math.min(defaultLines - 1, evalB + kMax);
    const padA = Math.max(0, winA - 1);
    const padB = Math.min(defaultLines - 1, winB + 1);
    const nLines = padB - padA + 1;
    const nSteps = siHi + 1;

    const tisGrid = new Uint8Array(nLines * nSteps);
    const stGrid = recordStructure ? new Uint8Array(nLines * nSteps) : null;
    const attenGrid = new Float32Array(nLines * nSteps);
    const q = makeSample();

    for (let j = 0; j < nLines; j++) {
      const li = padA + j;
      const th = -defaultSectorRad / 2 + (defaultSectorRad * (li + 0.5)) / defaultLines;
      const ct = Math.cos(th),
        sn = Math.sin(th);
      const dx = beam.forward.x * ct + beam.lateral.x * sn;
      const dy = beam.forward.y * ct + beam.lateral.y * sn;
      const dz = beam.forward.z * ct + beam.lateral.z * sn;
      const base = j * nSteps;
      for (let si = 0; si < nSteps; si++) {
        const r = (si + 0.5) * dr;
        const kind = classifyAt(ox + dx * r, oy + dy * r, oz + dz * r, q);
        const idx = base + si;
        if (kind === 0) {
          tisGrid[idx] = Tissue.None;
          continue;
        }
        const tis = q.tissue;
        tisGrid[idx] = tis;
        if (stGrid) stGrid[idx] = q.structure;
        if (tis === Tissue.Lung) {
          tisGrid.fill(Tissue.Lung, idx, base + nSteps);
          break;
        }
        const loss = pathAttenuationDb(tis, q.structure, kind === 2, windowAttenuation);
        attenGrid[idx] =
          ATTEN_NP_PER_DB * loss * fAtten * dr +
          mineralAttenNp(q.mineralFraction * dr, fAtten);
      }
    }

    const comp = Math.max(0, Math.min(1, spatialCompound));
    const refCap = REFRACT_MAX_TOTAL_NP * (1 - REFRACT_COMP_SUPPRESS * comp);
    // Pencil transmission for lines [winA..winB]
    const nWin = winB - winA + 1;
    const pencil = new Float32Array(nWin * nSteps);
    for (let li = winA; li <= winB; li++) {
      const j = li - padA;
      const base = j * nSteps;
      const baseL = (li > 0 ? j - 1 : j) * nSteps;
      const baseR = (li < defaultLines - 1 ? j + 1 : j) * nSteps;
      const pBase = (li - winA) * nSteps;
      let t = 1;
      let refAcc = 0;
      for (let si = 0; si < nSteps; si++) {
        const tis = tisGrid[base + si]!;
        if (tis === Tissue.None || tis === Tissue.Lung) continue;
        pencil[pBase + si] = t;
        const refNp = refractionEdgeLossNp(
          tis,
          tisGrid[baseL + si]!,
          tisGrid[baseR + si]!,
          dr,
          spatialCompound,
        );
        let refStep = 0;
        if (refNp > 0) {
          refStep = Math.min(refNp, Math.max(0, refCap - refAcc));
          refAcc += refStep;
        } else if (refAcc > 0) {
          refAcc = Math.max(0, refAcc - REFRACT_DECAY_NP_PER_CM * dr);
        }
        t *= Math.exp(-(attenGrid[base + si]! + refStep));
        if (t < TRANSMISSION_FLOOR) t = TRANSMISSION_FLOOR;
      }
    }

    const transmissionAt = (li: number, si: number): number => {
      const tis = tisGrid[(li - padA) * nSteps + si]!;
      // Center Tissue.Lung guard: behind the pleura, beamMarch zeros transmission regardless of adjacent open lines.
      if (tis === Tissue.Lung || tis === Tissue.None) return 0;
      const K = beamWindowHalfLines((si + 0.5) * dr, spec.focusCm, dTheta, spatialCompound);
      const a = Math.max(winA, li - K);
      const b = Math.min(winB, li + K);
      let acc = 0;
      let nBody = 0;
      for (let l = a; l <= b; l++) {
        const lt = tisGrid[(l - padA) * nSteps + si]!;
        if (lt === Tissue.None) continue;
        nBody++;
        if (lt !== Tissue.Lung) acc += pencil[(l - winA) * nSteps + si]!;
      }
      if (nBody === 0) return 0;
      return Math.max(TRANSMISSION_FLOOR, drop * (acc / nBody));
    };

    return { padA, nSteps, tisGrid, stGrid, transmissionAt };
  };

  // 1. Primary landmark point check (bit-exact with beamMarch at 80°).
  const center = marchStrip(liCenter, liCenter, siTarget, siTarget, false);
  const tr = center.transmissionAt(liCenter, siTarget);
  const expected = expectedTransmission(
    rCm,
    settings.frequencyMHz,
    settings.harmonics,
    windowAttenuation,
    chestWallCm,
  );
  if (tr > SHADOW_TRANSMISSION_SHARE * expected) return true;

  // 2. Apical tricuspid valve mirrors `analyzeView`: three lit stride samples or three distinct lit lines.
  if (!checkApicalTricuspid) return false;
  const lineReach = Math.ceil(2.5 / Math.max(0.2, rTarget * dTheta));
  const sampleReach = Math.ceil(2.0 / dr);
  const evalA = Math.max(0, liCenter - lineReach);
  const evalB = Math.min(defaultLines - 1, liCenter + lineReach);
  const siLo = Math.max(0, siTarget - sampleReach);
  const siHi = Math.min(samples - 1, siTarget + sampleReach);
  const patch = marchStrip(evalA, evalB, siLo, siHi, true);
  let litTv = 0, litLines = 0, lastLitLine = -1;
  for (let li = evalA; li <= evalB; li++) {
    const base = (li - patch.padA) * patch.nSteps;
    for (let si = siLo; si <= siHi; si++) {
      if (patch.stGrid![base + si] !== Structure.TricuspidValve) continue;
      const rr = (si + 0.5) * dr;
      const exp = expectedTransmission(
        rr,
        settings.frequencyMHz,
        settings.harmonics,
        windowAttenuation,
        chestWallCm,
      );
      if (patch.transmissionAt(li, si) >= SHADOW_TRANSMISSION_SHARE * exp) {
        if ((li * samples + si) % 3 === 0 && ++litTv >= 3) return true;
        if (li !== lastLitLine && ++litLines >= 3) return true;
        lastLitLine = li;
      }
    }
  }
  return false;
}

/**
 * The subset of `ids` recoverable by widening a narrowed sector back to the default 80°: all `ids` must pass the
 * geometric sector-cut check (in the plane within reach, inside the depth, beside the narrow fan and inside the default
 * 80°), and when a classifier is supplied, each landmark is further verified to be illuminated at 80°
 * (`litAtDefaultSector`) so «Sector estrecho» never promises landmarks still hidden behind ribs or lung. At the default
 * sector (`>= 80°`), returns null immediately with zero overhead.
 */
function sectorCutLandmarks(
  ids: string[],
  tests: Map<string, { planeDistCm: number; thetaRad: number; rCm: number }>,
  landmarks: Map<string, { radius: number }>,
  spec: PolarFrame['spec'],
  settings: AcquisitionSettings,
  beam: BeamFrame,
  window: WindowId | 'none',
  windowAttenuation: number,
  chestWallCm: number,
  getClassifyAt: () => ((px: number, py: number, pz: number, q: TissueSample) => number) | null,
): string[] | null {
  if (!(settings.sectorDeg < DEFAULT_ACQUISITION.sectorDeg) || !ids.length) return null;
  const defaultHalfRad = (DEFAULT_ACQUISITION.sectorDeg * Math.PI) / 360 - 0.02;
  const cut = ids.every((id) => {
    const t = tests.get(id);
    const l = landmarks.get(id);
    const th = Math.abs(t?.thetaRad ?? Infinity);
    return !!t && !!l && t.planeDistCm < landmarkReachCm(l.radius) && t.rCm < spec.depthCm - 0.3 &&
      th >= spec.sectorRad / 2 - 0.02 && th < defaultHalfRad;
  });
  if (!cut) return null;
  const classifyAt = getClassifyAt();
  if (!classifyAt) return ids;
  const recoverable = ids.filter((id) => {
    const t = tests.get(id)!;
    return litAtDefaultSector(
      t.thetaRad,
      t.rCm,
      beam,
      spec,
      settings,
      windowAttenuation,
      chestWallCm,
      classifyAt,
      id === 'tv' && window === 'apical',
    );
  });
  return recoverable.length ? recoverable : null;
}

/**
 * The point a view is centred on: its target, brought onto the centre line of the canonical beam. The beam of most views
 * is aimed at the target, which stays where it is; the apical planes turned about the LV long axis (decision 215) run
 * their centre line down the axis, 1.2 cm from the four-chamber target, and scored their own preset 0.67 for centring.
 */
function viewCentre(target: Vec3, canon: BeamFrame): Vec3 {
  return add(canon.origin, scaleV(canon.forward, dot(sub(target, canon.origin), canon.forward)));
}

/** The «Penetración» preset's transmit frequency (causes.ts keeps the same value). */
const PENETRATION_MHZ = 1.75;
const DIFFUSE_SHADOW_HINT =
  'Gran parte del corazón está en sombra: la profundidad y el miocardio atenúan el haz. Usa Penetración (frecuencia más baja).';

/**
 * The hint of a sector mostly in shadow, as its window makes it: ribs and lung only between the ribs. Below the xiphoid
 * and above the sternum the loss is diffuse (depth and liver; neck and mediastinal tissue): «Penetración» clears most of
 * it subcostally, less at the arch (measured in the tutor's shadow cause, `causes.ts`).
 *
 * Between the ribs it ends on the remedy the patient lacks. Over the 10 cases (6 parasternal/apical presets solved in
 * DLI-expiration, the probe held), turning a supine patient back to DLI took the view from 27 to 93 where expiration
 * gave 26 (the patient already in it) and the next space 16; in supine inspiration DLI gave 72, expiration 37. The hint
 * asked for expiration in every one of them and never named DLI; it no longer asks for it once the patient is in it.
 * A `diffuse` shadow there has no rib or lung in its path: the depth and the myocardium absorb the beam, as subcostally.
 * It is named so only in DLI: supine, the shadow follows the posture (the normal A4C supine reads 37 % in shadow with 4 %
 * of it behind a labelled obstacle, 12 % once in DLI) and DLI comes first. The breath does not change it (HOCM A4C 25, 26
 * and 27 % in expiration, free breathing and inspiration, all diffuse). Without the patient the old wording stays.
 */
function shadowHint(
  window: WindowId | 'none',
  penetrating: boolean,
  patient?: PatientState,
  diffuse = false,
): string | null {
  // already at the penetration frequency, the subcostal hint has nothing left to suggest
  if (window === 'subcostal')
    return penetrating
      ? null
      : 'Gran parte del corazón está en sombra: aquí no hay costillas, la profundidad atenúa el haz. Usa Penetración (frecuencia más baja).';
  if (window === 'suprasternal')
    return `Gran parte del arco está en sombra: el cuello, el mediastino o el pulmón atenúan el haz. Reajusta el apoyo en la escotadura${penetrating ? '' : ' o prueba Penetración'}.`;
  if (patient && patient.position !== 'left-lateral')
    // DLI is the move supine lacks, but not the only obstacle: a PLAX slid onto the sternum stays 71-100 % in shadow
    // once turned to DLI, so the intercostal move stays next to it
    return 'Gran parte del corazón está en sombra: gira al paciente a DLI o desplaza la sonda al espacio intercostal.';
  const breathing = !patient || patient.respiration === 'inspiration' || patient.respiration === 'free-breathing';
  if (diffuse && patient) return penetrating ? null : DIFFUSE_SHADOW_HINT;
  return `Gran parte del corazón está en sombra: probablemente hay costilla o pulmón en el trayecto. Desplaza la sonda al espacio intercostal${breathing ? ' o pide espiración' : ''}.`;
}

function scaleV(v: Vec3, s: number): Vec3 {
  return v3(v.x * s, v.y * s, v.z * s);
}
const clamp01 = (x: number): number => (x < 0 ? 0 : x > 1 ? 1 : x);

/**
 * Pose error used for hints (radians/cm mix): plane normal angle (signed: a reversed marker is the farthest pose) +
 * lateral angle + probe distance from the reference skin point.
 */
function poseError(
  view: ViewTarget,
  heart: HeartModel,
  thorax: ThoraxModel,
  c: ProbeControl,
  canon: BeamFrame,
): number {
  const beam = beamFrameFromPose(poseFromControl(thorax, c));
  // signed: a plane turned 180° (marker reversed) is the farthest pose, not the same one
  const e1 = Math.acos(Math.min(1, Math.max(-1, dot(canon.normal, beam.normal))));
  const e2 = Math.acos(Math.min(1, Math.max(-1, dot(canon.lateral, beam.lateral))));
  // where the probe sits, not where the beam points: a slide and a re-aim no longer cancel
  const off = Math.hypot(beam.origin.x - canon.origin.x, beam.origin.y - canon.origin.y, beam.origin.z - canon.origin.z);
  return e1 * 1.2 + e2 * 0.8 + off * 0.25;
}

/**
 * Where a tilt of `d` degrees sweeps the beam, named as each view is taught (ASE 2019: by the structure brought into
 * view). Tilt turns the beam about the marker axis, so it never sweeps toward the marker (2.2 % at most over 220
 * trials): «hacia el marcador/arriba» named a direction that does not exist, and from PLAX, where +tilt sweeps toward
 * the feet, «arriba» was the wrong way in 22 of them (PLAX and A3C 10 each, the arch 2). The word is the sign of the
 * measured sweep of the beam axis along the axis each view sweeps across, which carries 0.67-1.00 of it from the left-lateral
 * expiratory presets of the 10 cases (0.36 and up off the short-axis presets in supine or inspiration):
 * short axes base or apex; A4C, A5C, RV-focused and SC4C anterior or posterior; A2C and A3C septum or lateral wall;
 * PLAX right hip (RV inflow) or left shoulder (RV outflow). Elsewhere, the torso's dominant axis: patient right or left
 * for the cava and the arch.
 */
function tiltDestination(view: ViewTarget, heart: HeartModel, thorax: ThoraxModel, c: ProbeControl, d: number): string {
  const from = beamFrameFromPose(poseFromControl(thorax, c)).forward;
  const sweep = sub(beamFrameFromPose(poseFromControl(thorax, stepProbe(c, { tiltDeg: d }))).forward, from);
  // A view's word only where its axis carries at least half the sweep. Guided from another pose it can carry none: from
  // the PLAX toward a short axis 0.00-0.01 of the sweep lies on the LV axis, and the same key read «hacia el ápex» in 9
  // cases and «hacia la base» in 1, the sign of rounding. There the sweep is named from where it is made: the PLAX words
  // when it runs along the right hip-left shoulder line, else the torso's dominant axis.
  const size = Math.hypot(sweep.x, sweep.y, sweep.z);
  const named = (axis: Vec3, share: number, plus: string, minus: string): string | null => {
    const a = dot(sweep, axis);
    return Math.abs(a) >= share * size ? (a > 0 ? plus : minus) : null;
  };
  const H = (x: number, y: number, z: number) => heartDirToTorso(heart.frame, v3(x, y, z));
  // torso frame: +x the patient's left, +y the head, +z anterior
  const hip = v3(-Math.SQRT1_2, -Math.SQRT1_2, 0);
  if (view.id === 'plax') {
    const word = named(hip, 0.5, 'la cadera derecha', 'el hombro izquierdo');
    if (word) return word;
  }
  const axis: [Vec3, string, string] | null = view.id.startsWith('psax')
    ? [H(0, 0, 1), 'el ápex', 'la base']
    : view.id === 'a4c' || view.id === 'a5c' || view.id === 'rv-focused' || view.id === 'subcostal-4c'
      ? [H(0, 1, 0), 'anterior', 'posterior']
      : view.id === 'a2c' || view.id === 'a3c'
        ? [H(1, 0, 0), 'la pared lateral', 'el septo']
        : null;
  if (axis) {
    // the short axes keep their word down to 0.35: off the PSAX-AV preset in supine or in inspiration the base-apex axis
    // carries 0.36-0.44 of a ±12° sweep, and the same key read «los pies» there and «el ápex» a step away
    const own = named(axis[0], view.id.startsWith('psax') ? 0.35 : 0.5, axis[1], axis[2]);
    // the PLAX words only from the parasternal window, where that sweep is made
    const word = own ?? (view.window === 'parasternal' ? named(hip, 0.85, 'la cadera derecha', 'el hombro izquierdo') : null);
    if (word) return word;
  }
  const axes: [number, string, string][] = [
    [sweep.x, 'la izquierda del paciente', 'la derecha del paciente'],
    [sweep.y, 'la cabeza', 'los pies'],
    [sweep.z, 'anterior', 'posterior'],
  ];
  const [s, plus, minus] = axes.reduce((a, b) => (Math.abs(b[0]) > Math.abs(a[0]) ? b : a));
  return s > 0 ? plus : minus;
}

/** Whether `c` sits on the plane of `view` with its index marker turned ~180° the wrong way. */
function isReversedMarker(
  view: ViewTarget,
  heart: HeartModel,
  thorax: ThoraxModel,
  c: ProbeControl,
  beam: BeamFrame,
  planeAngleDeg: number,
  inPlaneDeg: number,
  canon: BeamFrame,
): boolean {
  // the plane is right and the image mirrored: the marker points the other way (only within ~25° of a half turn)
  if (inPlaneDeg >= 135 && planeAngleDeg < 25) return true;
  // even when tilted or rocked past 25°, a pure ~180° twist about the beam axis is a reversed marker
  const df = dot(canon.forward, beam.forward);
  if (df > 0.5) {
    const cosTwist = (dot(canon.lateral, beam.lateral) + dot(canon.normal, beam.normal)) / (1 + df);
    if (cosTwist <= -0.819) {
      const base = poseError(view, heart, thorax, c, canon);
      if (poseError(view, heart, thorax, stepProbe(c, { rotationDeg: 180 }), canon) < base - 0.5) {
        return true;
      }
    }
  }
  return false;
}

/** Deterministic manipulation hints: try small moves, report the ones that reduce the pose error most. */
export function poseHints(
  view: ViewTarget,
  heart: HeartModel,
  thorax: ThoraxModel,
  c: ProbeControl,
  planeAngleDeg: number,
  inPlaneDeg: number,
  offsetCm: number,
  canon = canonicalBeam(view, heart, thorax),
  switchingView = false,
): string[] {
  const hints: string[] = [];
  // Silent once the plane is within 5°. At 8° the tutor went quiet on poses that still lost their landmarks (PSAX-PM
  // tilted 7° loses both papillary muscles, 52): over 10 cases × 9 views at ±6-7° of tilt or rotation, the hint this
  // gate adds took the median score from 74 to 88 (439 of 449 poses better, 2 worse). The presets stay silent: the A5C
  // one is tilted 4.25° and the A4C overview steered 6° in plane, 1.11 cm off, inside the other two gates.
  // While transitioning toward a different target view (`switchingView`), tighten the deadband so guidance does not go
  // quiet while the image still reads as the previous view (e.g. psax-pm → psax-apex).
  if (
    switchingView
      ? planeAngleDeg < 2 && inPlaneDeg < 4 && offsetCm < 0.4
      : planeAngleDeg < 5 && inPlaneDeg < 10 && offsetCm < 1.2
  )
    return hints;
  const beam = beamFrameFromPose(poseFromControl(thorax, c));
  if (isReversedMarker(view, heart, thorax, c, beam, planeAngleDeg, inPlaneDeg, canon)) {
    return ['Marcador al revés: rota la sonda 180° (Shift+Q/E).'];
  }
  const base = poseError(view, heart, thorax, c, canon);
  // A slide up or down changes the intercostal space only between the ribs, and only there is the sternum to the
  // patient's right: below the xiphoid it is cranial and at the notch caudal («hacia el esternón» in 100 of 540 poses
  // around the subcostal and suprasternal presets over 10 cases)
  const betweenRibs = view.window === 'parasternal' || view.window === 'apical';
  const space = betweenRibs ? ' (otro espacio intercostal)' : '';
  const clampSlide = (x: number, d: number, lo: number, hi: number): number =>
    d > 0 ? Math.max(x, Math.min(hi, x + d)) : Math.min(x, Math.max(lo, x + d));
  const moves: {
    label: (d: number) => string;
    apply: (d: number) => ProbeControl;
    step: number;
  }[] = [
    {
      // with its key, as the tilt (Q/E turn −/+, Alt+←/→ rock −/+)
      label: (d) => `Rota ${Math.abs(d)}° en sentido ${d > 0 ? 'horario (E)' : 'antihorario (Q)'}`,
      apply: (d) => stepProbe(c, { rotationDeg: d }),
      step: 10,
    },
    {
      label: (d) =>
        `Abanica el haz ${Math.abs(d)}° hacia ${tiltDestination(view, heart, thorax, c, d)} (Alt+${d > 0 ? '↑' : '↓'})`,
      apply: (d) => stepProbe(c, { tiltDeg: d }),
      step: 8,
    },
    {
      label: (d) =>
        `Rockea ${Math.abs(d)}° ${d > 0 ? 'hacia el lado del marcador (Alt+→)' : 'en contra del marcador (Alt+←)'}`,
      apply: (d) => stepProbe(c, { rockDeg: d }),
      step: 8,
    },
    {
      label: (d) =>
        `Desliza ${Math.abs(d).toFixed(1)} cm hacia ${d > 0 ? 'la izquierda del paciente' : betweenRibs ? 'el esternón' : 'la derecha del paciente'}`,
      apply: (d) => ({ ...c, u: clampSlide(c.u, d, -14, 14) }),
      step: 1,
    },
    {
      label: (d) =>
        // half a centimetre does not reach the next space
        `Desliza ${Math.abs(d).toFixed(1)} cm ${d > 0 ? 'hacia la cabeza' : 'hacia los pies'}${
          Math.abs(d) >= 1 ? space : ''
        }`,
      apply: (d) => ({ ...c, v: clampSlide(c.v, d, -12, 11) }),
      step: 1,
    },
  ];
  const results: { gain: number; text: string }[] = [];
  for (const scale of [1, 0.5]) {
    for (const m of moves) {
      for (const sgn of [1, -1]) {
        const d = sgn * m.step * scale;
        const e = poseError(view, heart, thorax, m.apply(d), canon);
        if (e < base - 0.01) results.push({ gain: base - e, text: m.label(d) });
      }
    }
    if (results.length) break;
  }
  results.sort((a, b) => b.gain - a.gain);
  for (const r of results.slice(0, 2)) hints.push(r.text + '.');
  return hints;
}
