import type { ProbeControl } from '@/simulator/probe/pose';

export type LvotView = 'a5c' | 'a3c';
export interface LvotGate {
  thetaRad: number;
  depthCm: number;
}
export interface LvotSurveyAim {
  control: ProbeControl;
  pwControl: ProbeControl;
  cwGate: LvotGate;
  gates: LvotGate[];
  cavityAlternates?: LvotGate[];
}
export interface LvotPwSample {
  depthCm: number;
  speedMps: number | null;
  aliased: boolean;
}
export interface LvotSurvey {
  view: LvotView;
  pw: LvotPwSample[];
  windowPeaks?: Record<LvotView, number | null>;
}
export const LVOT_PW_LABELS = ['Cavidad VI', 'TSVI proximal', 'TSVI subaórtico'] as const;

/** Scan other cavity sites only when the first actual PW reference is folded or missing. */
export function lvotSurveySequence(aim: LvotSurveyAim) {
  return aim.gates.flatMap((gate, index) =>
    (index === 0 ? [gate, ...(aim.cavityAlternates ?? [])] : [gate]).map((site) => ({
      index,
      gate: site,
    })),
  );
}

/** A folded PW spectrum localises acceleration but cannot provide its numerical peak. */
export function pwShowsSubvalvularRise(samples: readonly LvotPwSample[]): boolean {
  if (samples.length !== LVOT_PW_LABELS.length) return false;
  const [cavity, proximal, distal] = samples;
  if (!cavity || !proximal || !distal || cavity.aliased || !(cavity.speedMps && cavity.speedMps > 0))
    return false;
  const accelerated = (site: LvotPwSample) =>
    site.aliased || (site.speedMps !== null && site.speedMps > Math.max(1.3, 1.35 * cavity.speedMps!));
  return accelerated(distal) && (proximal.aliased || proximal.speedMps !== null);
}

export function describeLvotWindows(study: LvotSurvey): string {
  if (!study.windowPeaks) return '';
  const peaks = study.windowPeaks;
  return (['a5c', 'a3c'] as const)
    .map(
      (view) =>
        view.toUpperCase() +
        ' ' +
        (peaks[view] == null ? 'no estimable' : peaks[view].toFixed(2) + ' m/s'),
    )
    .join(' · ');
}

export function describeLvotPw(samples: readonly LvotPwSample[]): string {
  return samples
    .map(
      (s, i) =>
        LVOT_PW_LABELS[i] +
        ' ' +
        (s.aliased ? 'aliasing' : s.speedMps === null ? 'sin señal' : s.speedMps.toFixed(2) + ' m/s'),
    )
    .join(' → ');
}
