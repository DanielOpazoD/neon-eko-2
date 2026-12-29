import { lvActivation } from '@/simulator/cardiac-cycle/materialMotion';
import { computeCycleTimings } from '@/simulator/cardiac-cycle/timing';
import type { CaseDefinition } from '@/cases/schema';
import { LV_AHA17, type LvSegmentInfo } from '@/clinical/segmentation/catalog';

/**
 * Model estimate of longitudinal strain at aortic closure. GLS averages AHA 1..16,
 * matching the available regions in the tracked 2D report. Segment 17 remains
 * available to anatomical tools only. Model shortening is
 * derived purely from each case's biomechanical parameters (MAPSE/L, EF, regional `wallMotion[].amplitude`,
 * asymmetric/concentric wall thickness, myofibrillar disarray, and RV septal pressure overload) — never from
 * categorical visual wall-motion scores (1–4).
 *
 * Sign convention (ASE/EACVI consensus, Voigt et al. JASE 2015; Lang et al. JASE 2015):
 *   - Negative (%) = systolic longitudinal shortening (normal GLS <= -18 %, borderline -16 to -18 %, reduced > -16 %).
 *   - Positive (%) = paradoxical systolic lengthening (dyskinesia).
 */

export type GlsCategory = 'normal' | 'borderline' | 'reduced';

export interface SegmentStrain {
  segmentId: number;
  /** End-systolic longitudinal strain at AVC (%, negative = shortening). */
  strainPct: number;
  /** Mechanical contraction amplitude from the anatomy model (1 = normal, 0 = akinetic, <0 = dyskinetic). */
  amplitude: number;
  /** True when regional mechanical activation is delayed (post-systolic shortening pattern). */
  delayed: boolean;
}

export interface LvStrainMap {
  /** All 17 AHA segments in ascending ID order (1..17). */
  segments: SegmentStrain[];
  /** Global Longitudinal Strain = unweighted mean over segments 1..16 (%). */
  glsPct: number;
  /** ASE/EACVI clinical classification of GLS magnitude. */
  category: GlsCategory;
  /** Concise Spanish clinical label for the GLS category. */
  categoryLabelEs: string;
}

const SEPTAL_SEGMENTS = new Set([2, 3, 8, 9, 14]);
const LEVEL_GRADIENT: Record<LvSegmentInfo['level'], number> = {
  basal: 0.91,
  mid: 1.0,
  apical: 1.09,
  cap: 1.13,
};

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

/** Classify ASE/EACVI GLS (%) into Normal (<= -18%), Limítrofe (-16..-18%), or Reducido (> -16%). */
export function classifyGls(glsPct: number): { category: GlsCategory; labelEs: string } {
  if (glsPct <= -18.0) return { category: 'normal', labelEs: 'Normal' };
  if (glsPct <= -16.0) return { category: 'borderline', labelEs: 'Limítrofe' };
  return { category: 'reduced', labelEs: 'Reducido' };
}

/**
 * Compute the case reference at nominal AVC. Each live 2D scan uses its own acquired beat.
 */
export function computeLvStrain(c: CaseDefinition): LvStrainMap {
  const lv = c.anatomy.lv;
  const tm = computeCycleTimings(60 / c.rhythm.heartRateBpm, c.physiology, c.rhythm);
  const avc = tm.ejectionEndS / tm.rrS;
  const phys = c.physiology;
  const edv = Math.max(1, phys.edvMl);
  const efPct = clamp(((edv - phys.esvMl) / edv) * 100, 5, 85);
  const lengthCm = Math.max(4.5, lv.lengthEdCm);

  // Map regional wall-motion mechanics by segment ID (1..16); apical cap (17) averages apical 13..16
  const wmBySeg = new Map<number, { amplitude: number; delayPhase: number }>();
  for (const w of c.anatomy.wallMotion) {
    wmBySeg.set(w.segment, { amplitude: w.amplitude, delayPhase: w.delayPhase });
  }
  const ampOf = (id: number): number => {
    const explicit = wmBySeg.get(id);
    if (explicit !== undefined) return explicit.amplitude;
    if (id === 17) {
      return (ampOf(13) + ampOf(14) + ampOf(15) + ampOf(16)) / 4;
    }
    return 1;
  };
  const delayOf = (id: number): number => {
    const explicit = wmBySeg.get(id);
    if (explicit !== undefined) return explicit.delayPhase;
    if (id === 17) {
      return Math.max(delayOf(13), delayOf(14), delayOf(15), delayOf(16));
    }
    return 0;
  };

  let ampSum = 0;
  for (let id = 1; id <= 16; id++) ampSum += clamp(ampOf(id), 0, 1.2);
  const meanAmp = Math.max(0.25, ampSum / 16);

  // Global longitudinal shortening from mitral annular descent (MAPSE/L) blended with systolic EF.
  // When focal RWMA depresses global MAPSE/EF (meanAmp < 1), recover remote normal-wall baseline so
  // infarcted segments aren't penalized twice while remote walls retain realistic shortening.
  const mapseLongPct = (phys.mapseCm / lengthCm) * 123;
  const efLongPct = efPct * 0.32;
  const rawGlobalMag = 0.62 * mapseLongPct + 0.38 * efLongPct;
  const remoteComp = meanAmp < 0.99 ? 1 / (0.35 + 0.65 * meanAmp) : 1;
  const baseMag = clamp(rawGlobalMag * remoteComp, 4.0, 23.5);

  // Local hypertrophy & disarray subendocardial longitudinal blunting (AS, HFpEF concentric LVH, HCM asymmetric septum)
  const ivsExcess = Math.max(0, lv.ivsdCm - 1.1);
  const pwExcess = Math.max(0, lv.lvpwdCm - 1.1);
  const disarrayDb = Math.max(0, lv.myocardialBackscatterDb ?? 0);
  const septalFlat = clamp(c.anatomy.rv.septalFlattening, 0, 1);

  const segments: SegmentStrain[] = [];
  let sumStrain = 0;

  for (const info of LV_AHA17) {
    const id = info.id;
    const amp = ampOf(id);
    const delay = delayOf(id);
    const isSeptal = SEPTAL_SEGMENTS.has(id);

    // Local wall thickness excess: septal segments follow IVSd, non-septal follow LVPWd, tapered toward apex
    const localExcessCm = isSeptal ? ivsExcess : pwExcess;
    const levelLvhWeight =
      info.level === 'basal' ? 1.18 : info.level === 'mid' ? 1.0 : info.level === 'apical' ? 0.58 : 0.38;
    const lvhFactor = 1 / (1 + localExcessCm * 0.36 * levelLvhWeight);

    // Asymmetric myofibrillar disarray (e.g. HOCM) preferentially depresses hypertrophic septal longitudinal fibers
    const disarrayWeight = isSeptal && ivsExcess > 0.35 ? 1.0 : 0.25;
    const disarrayFactor = 1 / (1 + (disarrayDb / 18) * disarrayWeight * levelLvhWeight);

    // RV pressure-overload septal flattening (D-septum in PH) blunts septal longitudinal shortening
    const rvLoadFactor = isSeptal ? 1 - 0.24 * septalFlat : 1;

    // Physiologic base-to-apex longitudinal strain gradient
    const grad = LEVEL_GRADIENT[info.level];

    let strainPct: number;
    if (amp < 0) {
      // Dyskinesia: paradoxical systolic lengthening (positive strain %, continuous from 0)
      strainPct = clamp(-amp * 14, 0, 16);
    } else {
      // Only active shortening is delayed. The same fraction drives
      // the tracked longitudinal material in lvGeometry.lvActivationLag.
      const activation = lvActivation(tm, avc, delay).position;
      const localMag = baseMag * grad * lvhFactor * disarrayFactor * rvLoadFactor * amp * activation;
      strainPct = -clamp(localMag, 0, 28);
    }
    const rounded = Math.round(strainPct * 10) / 10 || 0;
    if (id <= 16) sumStrain += rounded;
    segments.push({
      segmentId: id,
      strainPct: rounded,
      amplitude: amp,
      delayed: amp > 0 && delay > 0,
    });
  }

  const glsPct = Math.round((sumStrain / 16) * 10) / 10 || 0;
  const { category, labelEs } = classifyGls(glsPct);
  return { segments, glsPct, category, categoryLabelEs: labelEs };
}

/**
 * Clinical GE-AFI / Philips-AutoStrain diverging Bull's-Eye colormap:
 *   <= -20% deep crimson -> -15% red -> -10% coral -> -4% pale pink -> 0% pale gray -> +5% sky blue -> >= +10% royal blue.
 */
export function strainFillRgb(strainPct: number): [number, number, number] {
  const stops: readonly [number, [number, number, number]][] = [
    [-22, [153, 27, 27]],
    [-18, [185, 28, 28]],
    [-14, [220, 38, 38]],
    [-9, [248, 113, 113]],
    [-4, [254, 202, 202]],
    [0, [226, 232, 240]],
    [5, [96, 165, 250]],
    [10, [37, 99, 235]],
  ];
  if (strainPct <= stops[0]![0]) return stops[0]![1];
  const last = stops[stops.length - 1]!;
  if (strainPct >= last[0]) return last[1];
  for (let i = 0; i < stops.length - 1; i++) {
    const [x0, c0] = stops[i]!;
    const [x1, c1] = stops[i + 1]!;
    if (strainPct >= x0 && strainPct <= x1) {
      const t = (strainPct - x0) / (x1 - x0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * t),
        Math.round(c0[1] + (c1[1] - c0[1]) * t),
        Math.round(c0[2] + (c1[2] - c0[2]) * t),
      ];
    }
  }
  return last[1];
}

export function strainFillCss(strainPct: number): string {
  const [r, g, b] = strainFillRgb(strainPct);
  return `rgb(${r},${g},${b})`;
}

function srgbChannelToLinear(c8: number): number {
  const s = c8 / 255;
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

/** WCAG-compliant high-contrast foreground text color (#ffffff or #0f172a) over a Bull's-Eye strain wedge. */
export function strainTextColor(strainPct: number): string {
  const [r, g, b] = strainFillRgb(strainPct);
  const relLum =
    0.2126 * srgbChannelToLinear(r) +
    0.7152 * srgbChannelToLinear(g) +
    0.0722 * srgbChannelToLinear(b);
  return relLum > 0.198 ? '#0f172a' : '#ffffff';
}
