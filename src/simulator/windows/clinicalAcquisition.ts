import type { AnatomyConfig } from '@/cases/schema';
import type { HeartModel } from '@/simulator/anatomy/heartModel';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleState';
import { nudgedControl, steerSectorInPlane, type ProbeControl } from '@/simulator/probe/pose';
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
  const effusionAv = viewId === 'psax-av' && !largeRoot && a.pericardium.effusionCm >= 0.8;
  const a5c = apicalFiveChamberSurvey(a);
  const [lo, hi] = getViewTarget(viewId).recommendedDepthRangeCm;
  let depth = DEFAULT_ACQUISITION.depthCm;
  if (overview || (viewId === 'plax' && effusion) || opts.deepColor) depth = 18;
  if (byLearner && survey) {
    if (viewId === 'subcostal-4c') depth = dilated ? 19 : 18;
    // 16 cm holds the whole arch and its descending limb. Only an effusion keeps the closer field.
    if (viewId === 'suprasternal-arch') depth = a.pericardium.effusionCm >= 0.8 ? 14 : 16;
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
      'rv-focused': 96, a5c: a5c.sectorDeg, a3c: 96, 'psax-mv': 90, 'psax-pm': 96, 'psax-av': effusionAv ? 90 : 94,
      ...(deep ? { 'subcostal-4c': SUBCOSTAL_FOUR_CHAMBER_FAN.sectorDeg, 'subcostal-ivc': 88, a2c: 90 } : {}),
    };
    sectorDeg = sectors[viewId] ?? (surveySectors.has(previousSector) ? DEFAULT_ACQUISITION.sectorDeg : previousSector);
  }

  let steerDeg = 0;
  let tiltDeg = viewId === 'subcostal-4c' && survey ? SUBCOSTAL_FOUR_CHAMBER_FAN.tiltDeg : 0;
  if (overview) {
    steerDeg = -6;
    if (analytic && largeRoot) tiltDeg = -2.5;
  } else if (clean) {
    switch (viewId) {
      case 'plax':
        if (sectorDeg === DEFAULT_ACQUISITION.sectorDeg || sectorDeg === 100) steerDeg = 60 - sectorDeg / 2;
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
        if (byLearner) steerDeg = largeRoot || a.lv.eddCm >= 6 ? 5 : 1.5;
        break;
      case 'a5c': steerDeg = a5c.steerDeg; break;
      case 'rv-focused':
        // The RV is the subject: bring it towards the axis and let the edge graze the LV lateral wall, never its apex.
        // A larger LV needs more room on the right. A dilated RV already occupies the left margin.
        steerDeg = a.rv.basalDiameterCm >= 4.5 || effusion ? 0
          : Math.max(-2, Math.min(2.5, -2 + 3 * (a.lv.eddCm - 4.8)));
        break;
      case 'subcostal-4c':
        // Rock towards the LV apex, at the right edge. The narrower sector of a normal-sized heart needs more, up to
        // the point where the left edge would open the RA.
        steerDeg = sectorDeg >= 90 ? SUBCOSTAL_FOUR_CHAMBER_FAN.steerDeg : 12.5;
        break;
    }
  }
  const lowFrequency = viewId === 'subcostal-4c' ||
    (['a4c', 'rv-focused', 'a5c'].includes(viewId) && a.lv.ivsdCm >= 1.35) ||
    (viewId === 'subcostal-ivc' && (a.lv.eddCm >= 6 || a.la.volumeMl >= 80));
  const frequencyMHz = modality === '2d' && previousFrequency === DEFAULT_ACQUISITION.frequencyMHz && lowFrequency
    ? 2 : previousFrequency;
  return { depthCm, sectorDeg, frequencyMHz, steerDeg, tiltDeg };
}

export function frameClinicalControl(base: ProbeControl, { tiltDeg, steerDeg }: ReturnType<typeof clinicalFraming>) {
  return steerSectorInPlane(tiltDeg ? nudgedControl(base, tiltDeg, 0) : base, steerDeg);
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
  if (analytic && viewId === 'rv-focused') baseControl = focusAnalyticRightVentricle(baseControl, heart, thorax, tables);
  if (analytic && viewId === 'subcostal-4c') baseControl = focusAnalyticSubcostalFourChamber(baseControl, heart, thorax, tables);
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
