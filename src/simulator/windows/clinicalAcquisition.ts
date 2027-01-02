import type { AnatomyConfig } from '@/cases/schema';
import type { HeartModel } from '@/simulator/anatomy/heartModel';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleState';
import { gripAt, nudgedControl, steerSectorInPlane, type ProbeControl, type ProbeGrip } from '@/simulator/probe/pose';
import { DEFAULT_ACQUISITION, type ImagingModality } from '@/simulator/renderer/types';
import {
  apicalFiveChamberSurvey,
  focusAnalyticApicalFiveChamber,
  focusAnalyticRightVentricle,
  focusAnalyticSubcostalFourChamber,
  SUBCOSTAL_FOUR_CHAMBER_FAN,
} from './rightAtrialFocus';
import { canonicalControl, getViewTarget, plaxOwnSpaceControl } from './viewTargets';

export interface ClinicalOptions {
  /** Omit for a freshly selected analytic 2D preset. */
  byLearner?: boolean;
  modality?: ImagingModality;
  analytic?: boolean;
  measuring?: boolean;
  zoom?: number;
  sectorDeg?: number;
  /** A manual depth takes precedence over the preset range. */
  depthCm?: number;
  frequencyMHz?: number;
  deepColor?: boolean;
}

const surveySectors = new Set([78, 84, 86, 88, 90, 92, 94, 96, 98]);

/** Shared by the console (which can already have a worker pose) and standalone acquisitions. */
export function clinicalFraming(viewId: string, a: AnatomyConfig, opts: ClinicalOptions = {}) {
  const {
    byLearner = true, analytic = true, modality = '2d', measuring = false, zoom = 1,
    sectorDeg: previousSector = DEFAULT_ACQUISITION.sectorDeg,
    frequencyMHz: previousFrequency = DEFAULT_ACQUISITION.frequencyMHz,
  } = opts;
  const survey = analytic && modality === '2d' && !measuring;
  const clean = survey && zoom === 1;
  const overview = viewId === 'a4c' && (modality === '2d' || modality === 'color') &&
    !measuring && zoom === 1 && (surveySectors.has(previousSector) ||
      previousSector === DEFAULT_ACQUISITION.sectorDeg || previousSector === 100);
  const largeRoot = a.aorta.sinusCm >= 3.8;
  const dilated = largeRoot || a.lv.eddCm >= 6 || a.la.volumeMl >= 80 || a.rv.basalDiameterCm >= 4.5;
  const effusion = a.pericardium.effusionCm >= 1;
  const deep = dilated || effusion;
  const widePlax = viewId === 'plax' && a.lv.eddCm >= 5.6;
  const anteriorRv = viewId === 'a3c' && !effusion && !largeRoot && a.lv.eddCm < 5.6;
  const wideSubcostal = deep || a.lv.eddCm >= 5 || a.lv.ivsdCm >= 1.2 || a.la.volumeMl >= 60;
  const effusionAv = viewId === 'psax-av' && !largeRoot && a.pericardium.effusionCm >= 0.8;
  const a5c = apicalFiveChamberSurvey(a);
  const [lo, hi] = getViewTarget(viewId).recommendedDepthRangeCm;
  let depth = DEFAULT_ACQUISITION.depthCm;
  if (overview || (viewId === 'plax' && effusion) || opts.deepColor) depth = 18;
  if (byLearner && survey) {
    if (viewId === 'subcostal-4c') depth = dilated ? 19 : 18;
    // The superior reflection leaves the descending junction clear even with an effusion.
    if (viewId === 'suprasternal-arch') depth = 16;
    if (widePlax) depth = 18;
    if (viewId === 'a5c') depth = a5c.depthCm;
    if (viewId === 'a3c') depth = deep ? 18 : 17;
    if (deep && ['plax', 'a2c', 'rv-focused'].includes(viewId)) depth = 18;
    // The un-tilted plane restores the ED commissures. Bring the posterior LA into
    // the working field without tilting back through the bellies of the cusps.
    if (effusionAv) depth = 14;
  }
  const depthCm = opts.depthCm ?? (byLearner ? Math.max(lo, Math.min(hi, depth)) : depth);
  let sectorDeg = previousSector;
  if (overview) sectorDeg = 100;
  else if (byLearner && clean) {
    const sectors: Record<string, number> = {
      'rv-focused': 98, 'psax-apex': 100,
      ...(widePlax ? { plax: 100 } : {}),
      ...(wideSubcostal ? { 'subcostal-4c': SUBCOSTAL_FOUR_CHAMBER_FAN.sectorDeg } : {}),
      a5c: a5c.sectorDeg, a3c: 96, 'psax-mv': 90, 'psax-pm': 96, 'psax-av': effusionAv ? 90 : 94,
      ...(deep ? { 'subcostal-ivc': 88, a2c: 90 } : {}),
    };
    sectorDeg = sectors[viewId] ?? (surveySectors.has(previousSector) ? DEFAULT_ACQUISITION.sectorDeg : previousSector);
  }

  let steerDeg = 0;
  let tiltDeg = 0, turnDeg = 0, slideU = 0, slideV = 0;
  if (overview) {
    steerDeg = -6;
    if (analytic && largeRoot) tiltDeg = -2.5;
  } else if (clean) {
    switch (viewId) {
      case 'plax':
        if (byLearner && widePlax) {
          // Slide along the long axis before steering. This buys room at
          // the sinuses without sweeping the near edge across the LV apex.
          slideU = -0.6;
          slideV = 1;
          // Leave about 2° beyond the apical wall. The rest of the fan goes to
          // the ascending limb, which otherwise ends at the right border.
          steerDeg = largeRoot ? -5.5 : -5 - 7 * Math.min(1, Math.max(0, a.lv.eddCm - 5.6));
        } else if (sectorDeg === DEFAULT_ACQUISITION.sectorDeg || sectorDeg === 100) steerDeg = 60 - sectorDeg / 2;
        break;
      case 'suprasternal-arch':
        // Keep the landmark plane, which holds the whole cane. A short rotation lets the proximal
        // ascending limb leave through the lateral border instead of closing where the root turns away.
        if (byLearner) steerDeg = effusion ? 3 : 4.5;
        break;
      case 'psax-apex':
        // A more lateral footprint lets us square the slice to the LV axis
        // without falling back through the papillary heads.
        if (byLearner) {
          const long = a.lv.eddCm >= 6.5;
          const wideRv = a.rv.basalDiameterCm >= 4.5;
          const small = a.lv.eddCm < 4.7;
          // Keep the near rays in the interspace. On a short axis a
          // cranial slide and less tilt avoid the lateral rib shadow.
          if (effusion) {
            slideU = 0.6; slideV = -0.25; tiltDeg = 5.6; turnDeg = -12; steerDeg = -2;
          } else if (long) {
            slideU = 0.3; tiltDeg = 2; turnDeg = -12; steerDeg = -3;
          } else if (wideRv || (small && a.lv.ivsdCm < 1.6)) {
            slideU = 0.6; slideV = wideRv ? 0.35 : 0.1;
            tiltDeg = wideRv ? 3.5 : 4.6; turnDeg = -11; steerDeg = -9;
          } else if (small) {
            slideU = 0.6; slideV = -0.66; tiltDeg = 7.6; turnDeg = -10; steerDeg = 1;
          } else if (a.lv.eddCm < 5 && a.lv.ivsdCm < 1.2) {
            slideU = 1.2; slideV = -0.3; tiltDeg = 6.5; turnDeg = -9; steerDeg = -6;
          } else {
            slideU = 1.2; slideV = -1; tiltDeg = 8.5; turnDeg = -8; steerDeg = 2;
          }
        }
        break;
      case 'psax-pm': steerDeg = byLearner ? -11.5 : -8.5; break;
      case 'psax-mv': steerDeg = -2.5; break;
      case 'psax-av':
        steerDeg = 3;
        if (byLearner) {
          if (largeRoot) tiltDeg = -1.5;
          else if (a.pericardium.effusionCm < 0.8 && a.aorticValve.calcification < 0.3) tiltDeg = 0.35;
        }
        break;
      case 'a3c':
        if (byLearner) {
          steerDeg = largeRoot || a.lv.eddCm >= 6 ? 5 : 1.5;
          // A short medial slide shortens the grazing path through the
          // anterior RV wall. Retain the outflow axis in enlarged roots.
          if (anteriorRv) slideU = -0.35;
          // A large RV turns its thick base across those rays. Half a centimetre
          // cranially they pass above it and reach the anterior aortic wall.
          if (anteriorRv && a.rv.basalDiameterCm >= 4.5) {
            slideU = -0.2;
            slideV = 0.5;
          }
        }
        break;
      case 'a5c': steerDeg = a5c.steerDeg; break;
      case 'rv-focused':
        // The right border has sector to spare. Spend it on the lateral LV wall so the
        // probe can stay medial, where the ray to the cavity clears the free wall.
        steerDeg = a.lv.eddCm >= 5.6 ? 5 : a.lv.ivsdCm >= 1.35 ? 1.5 : 0;
        break;
      case 'subcostal-4c':
        steerDeg = sectorDeg < 90 ? 18.6 : largeRoot && a.lv.eddCm >= 5.6 ? 8 : SUBCOSTAL_FOUR_CHAMBER_FAN.steerDeg;
        break;
    }
  }
  // Extra penetration through the short-axis walls and to the distal anterior aortic wall, only at the preset frequency.
  const apicalSurvey = clean && byLearner && viewId === 'psax-apex';
  const lowFrequency = apicalSurvey || viewId === 'subcostal-4c' || viewId === 'rv-focused' ||
    (byLearner && (anteriorRv || (viewId === 'a3c' && largeRoot))) ||
    (['a4c', 'a5c'].includes(viewId) && a.lv.ivsdCm >= 1.35) ||
    (viewId === 'subcostal-ivc' && (a.lv.eddCm >= 6 || a.la.volumeMl >= 80));
  const frequencyMHz = modality === '2d' && previousFrequency === DEFAULT_ACQUISITION.frequencyMHz && lowFrequency
    ? 2 : previousFrequency;
  const rightSurvey = clean && (viewId === 'rv-focused' || viewId === 'subcostal-4c');
  return { depthCm, sectorDeg, frequencyMHz, steerDeg, tiltDeg, turnDeg, slideU, slideV, rightSurvey };
}

// The worker returns one reference pose for TAPSE, Doppler and 2D. The
// console preserves the grip across its structured clone and dial clamp.
// Carry the optional 2D footprint there until the modality is known.
type SurveyGrip = ProbeGrip & { survey2d?: ProbeControl };

export function frameClinicalControl(reference: ProbeControl, framing: ReturnType<typeof clinicalFraming>) {
  const { tiltDeg, steerDeg, turnDeg, slideU, slideV } = framing;
  const grip = reference.grip as SurveyGrip | undefined;
  const base = framing.rightSurvey && grip?.survey2d ? grip.survey2d : reference;
  const footprint = slideU || slideV ? { ...base, u: base.u + slideU, v: base.v + slideV } : base;
  return steerSectorInPlane(tiltDeg || turnDeg ? nudgedControl(footprint, tiltDeg, turnDeg) : footprint, steerDeg);
}

/** One physical cut for the entire beat. Keep the unsteered reference for Doppler and TAPSE. */
export function resolveClinicalAcquisition(
  viewId: string, heart: HeartModel, thorax: ThoraxModel, tables: BeatTables,
  opts: ClinicalOptions & { baseControl?: ProbeControl } = {},
) {
  const framing = clinicalFraming(viewId, heart.anatomy, opts);
  const analytic = opts.analytic !== false;
  const ownSpace = viewId === 'plax' && analytic && !opts.measuring &&
    (opts.modality ?? '2d') === '2d' && heart.anatomy.aorta.sinusCm >= 3.8;
  // canonicalControl already solves the moving mitral leaflets against the reference beat.
  let baseControl = opts.baseControl ?? (ownSpace ? plaxOwnSpaceControl(heart, thorax)
    : canonicalControl(getViewTarget(viewId), heart, thorax));
  if (analytic && (viewId === 'rv-focused' || viewId === 'subcostal-4c')) {
    const worker = opts.baseControl && opts.modality === undefined && opts.byLearner === undefined;
    const rv = viewId === 'rv-focused';
    const survey = framing.rightSurvey
      ? (rv ? focusAnalyticRightVentricle : focusAnalyticSubcostalFourChamber)(
          baseControl, heart, thorax, tables, framing)
      : undefined;
    if (worker || !survey) {
      if (rv) baseControl = focusAnalyticRightVentricle(baseControl, heart, thorax, tables);
      if (survey) {
        const grip: SurveyGrip = { ...gripAt(baseControl), survey2d: survey };
        baseControl = { ...baseControl, grip };
      }
    } else baseControl = survey;
  }
  // Color/PW can open directly on A5C. Retain a separate 2D return pose at
  // the active depth and aperture without steering the Doppler reference.
  const a5c2d = analytic && viewId === 'a5c' && !opts.measuring && opts.modality !== 'cw'
    ? focusAnalyticApicalFiveChamber(baseControl, heart, thorax, tables, {
        ...framing, steerDeg: apicalFiveChamberSurvey(heart.anatomy).steerDeg,
      })
    : undefined;
  const control = a5c2d && (opts.modality ?? '2d') === '2d'
    ? a5c2d : frameClinicalControl(baseControl, framing);
  return { ...framing, baseControl, control, a5c2d };
}
