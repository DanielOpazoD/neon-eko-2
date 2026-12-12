import type { HeartModel } from '@/simulator/anatomy/heartModel';
import type { HeartClassifier } from '@/simulator/anatomy/sceneClassifier';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { extractLaContour } from '@/simulator/measurements/autoLaVolume';
import { nudgedControl, type ProbeControl } from '@/simulator/probe/pose';
import { heartSectionSampler } from './rightAtrialFocus';

/** The view score the one-click measurement requires to take an image for its view (`ensureViewReady`). */
export const LA_FOCUS_MIN_VIEW_SCORE = 65;

/** The last plane of each view per heart: the search takes 0.2–0.45 s (13 fan scans and a few traced frames). */
const cache = new WeakMap<object, Partial<Record<'a4c' | 'a2c', { thorax: ThoraxModel; key: string; control: ProbeControl }>>>();

/**
 * Aim an apical A4C or A2C at the left atrium for its end-systolic volume (ASE/EACVI 2015: LA-focused apical views,
 * the LA as long and as wide as it gets). The LV presets foreshorten the LA: the biplane LAVI read 8–25 % low in all ten
 * cases (HOCM 33.1 for 36.8 mL/m², under the 34 cut-off) while the LA itself matches its declared volume within 2–4 %.
 * Of the candidates, the plane whose end-systolic LA has the largest area × long axis is kept, as long as it still
 * reads as the view (`viewScore` ≥ 65). In these planes the biplane LAVI reads −10 to +4 % (HOCM 38.3).
 */
export function focusLeftAtrium(
  base: ProbeControl,
  heart: HeartModel,
  thorax: ThoraxModel,
  anatomy: object,
  view: 'a4c' | 'a2c',
  atEndSystole: () => HeartClassifier,
  viewScore: (control: ProbeControl) => number,
  /** What the view score depends on besides the plane (the console settings). */
  scoreKey: string,
): ProbeControl {
  const saved = cache.get(anatomy) ?? {};
  const previous = saved[view];
  if (previous?.thorax === thorax && previous.key === scoreKey) return previous.control;
  const classify = atEndSystole();
  const { spec, scan } = heartSectionSampler(heart, thorax, 'apical');
  const extent = (c: ProbeControl) => {
    const la = extractLaContour(scan(c, classify), spec);
    return la ? la.areaCm2 * la.longAxisCm : 0;
  };
  let best = base;
  let bestExtent = extent(base);
  /** Keep the plane if its LA is larger and it still reads as the view; false when a larger LA no longer does. */
  const consider = (tilt: number, rotation: number) => {
    const c = nudgedControl(base, tilt, rotation);
    const e = extent(c);
    if (e <= bestExtent) return true;
    if (viewScore(c) < LA_FOCUS_MIN_VIEW_SCORE) return false;
    best = c;
    bestExtent = e;
    return true;
  };
  if (view === 'a4c') {
    // The four-chamber LA has an interior optimum in tilt (normal 43→49→46→43 mL at 0/−3/−6/−9°): −3° in six cases,
    // −1.5° in two, +3° in HFrEF, 0° in AS. Then a turn of at most ±4°.
    let tilt = 0;
    for (const t of [-6, -4.5, -3, -1.5, 1.5, 3, 4.5, 6]) {
      const before = best;
      consider(t, 0);
      if (best !== before) tilt = t;
    }
    for (const rotation of [-4, -2, 2, 4]) consider(tilt, rotation);
  } else {
    // In A2C the area × long axis keeps rising with the turn toward A3C up to +24–32°, while the view score falls
    // about 2.5 points per degree: the optimum is cap-limited. The ±8° cap and the score floor decide the plane (+8° in
    // seven cases, +6° in AS, PH and MS). At +12–16° the AR LAVI (32.2) would cross 34.
    for (const side of [1, -1]) {
      for (const turn of [2, 4, 6, 8]) {
        if (!consider(0, side * turn)) break;
      }
    }
  }
  saved[view] = { thorax, key: scoreKey, control: best };
  cache.set(anatomy, saved);
  return best;
}
