import type { SimOutput, StripInfo } from '../core/protocol';

/** What places a strip point in time: the sweep (head column and time) and the seconds each column spans. */
export type StripSweep = Partial<Pick<StripInfo, 'x' | 'width' | 'columns' | 'headColumn' | 'headTimeS' | 'secondsPerColumn'>>;

/**
 * Acquisition time (s) of the strip at `x`: the newest column's centre at the head time, older to the left of the sweep
 * marker and the oldest just right of it. The time wraps on the marker, the head column's left edge: wrapping half a
 * column earlier read the right half of the newest column as the oldest instant (2533 ms back for 466 ms). Null without a
 * sweep (before the first column).
 */
export function stripTimeAtX(strip: StripSweep, x: number): number | null {
  const { columns, width, headColumn, headTimeS, secondsPerColumn } = strip;
  if (headTimeS === undefined || headColumn === undefined || !(columns! > 0) || !(width! > 0) || !(secondsPerColumn! > 0))
    return null;
  const c = ((x - (strip.x ?? 0)) / width!) * columns!;
  const back = (((headColumn - c) % columns!) + columns!) % columns! - 0.5;
  return headTimeS - back * secondsPerColumn!;
}

/** Velocity value (m/s, signed) at a y pixel on a spectral strip. */
export function stripVelocityAtY(
  y: number,
  strip: Pick<StripInfo, 'y' | 'height' | 'topValue' | 'bottomValue'>,
): number {
  return strip.topValue + ((y - strip.y) / strip.height) * (strip.bottomValue - strip.topValue);
}

export function evidenceColumn(hud: Pick<SimOutput, 'strip' | 'stripEvidence'>, x: number): number {
  const { strip, stripEvidence } = hud;
  if (!stripEvidence || !(strip.width > 0)) return -1;
  const index = Math.floor((x - strip.x) * stripEvidence.phase.length / strip.width);
  return Number.isFinite(stripEvidence.phase[index]) ? index : -1;
}

/** Signed physiological velocity, positive toward the probe even with display inversion. */
export function signedVelocityMps(hud: Pick<SimOutput, 'strip' | 'acquisition'>, y: number): number {
  return stripVelocityAtY(y, hud.strip) * (hud.acquisition?.spectral?.invert ? -1 : 1);
}

const signedVelocities = new Set(['pv-s', 'pv-ar', 'hv-s', 'hv-d', 'hv-ar', 'ao-desc-edv', 'ao-abd-edv']);

/** Preserve polarity after undoing display inversion. Other velocity protocols report speed. */
export function isSignedVelocity(id: string | null | undefined): boolean {
  return !!id && signedVelocities.has(id);
}

export function velocityReadingMps(id: string | null | undefined, signedMps: number): number {
  return isSignedVelocity(id) ? signedMps : Math.abs(signedMps);
}

/** Signed support above the receiver noise and wall filter at the acquired gate.
 * A tie between both sides of the baseline cannot establish a direction. */
function bandDirection(hud: SimOutput, c: number): number {
  const { strip, stripEvidence: e } = hud;
  if (!e || !Number.isFinite(e.phase[c])) return 0;
  const bins = e.samples.length / e.phase.length;
  let balance = 0;
  for (let b = 0; b < bins; b++) {
    if (!e.samples[c * bins + b]) continue;
    const velocity = signedVelocityMps(hud, strip.y + (b + 0.5) * strip.height / bins);
    if (Math.abs(velocity) > (strip.wallFilterMps ?? 0)) balance += Math.sign(velocity);
  }
  return Math.sign(balance);
}

/** A and Ar endpoints sit on the baseline. Check the central half of their
 * envelope instead, walking acquisition columns across a possible sweep wrap. */
export function atrialWaveSupport(
  hud: SimOutput, first: number, last: number, direction: 1 | -1,
): 'ok' | 'signal' | 'polarity' {
  const { strip, stripEvidence: e } = hud;
  if (!e || first < 0 || last < 0 || strip.kind !== 'spectral') return 'signal';
  const n = e.phase.length;
  const span = (last - first + n) % n;
  const time = (c: number) => stripTimeAtX(strip, strip.x + (c + 0.5) * strip.width / n);
  const start = time(first), end = time(last);
  if (span < 2 || (start !== null && end !== null && end <= start) ||
      (strip.positionSinceS !== undefined && (start === null || start < strip.positionSinceS))) return 'signal';
  let total = 0, supported = 0, correct = 0;
  for (let i = Math.ceil(span / 4); i <= 3 * span / 4; i++) {
    const sign = bandDirection(hud, (first + i) % n);
    total++;
    if (sign) supported++;
    if (sign === direction) correct++;
  }
  return supported <= total / 2 ? 'signal' : correct <= total / 2 ? 'polarity' : 'ok';
}

/** A single reversed end-diastolic point does not establish holodiastolic reversal.
 * Require predominantly reversed spectral support in all four quarters of the
 * preceding diastole, on the same beat and gate. A partial sweep is inconclusive.
 */
function reversalThroughoutDiastole(hud: SimOutput, x: number, antegrade: number): boolean {
  const e = hud.stripEvidence;
  const end = evidenceColumn(hud, x);
  if (!e || end < 0) return false;
  const beat = e.beatIndex[end]! - (e.phase[end]! < 0.5 ? 1 : 0);
  const start = (e.marksByBeat?.[beat] ?? hud.acquisition?.phaseMarks)?.ejectionEnd;
  if (start === undefined || !(start > 0 && start < 1)) return false;
  const { strip } = hud;
  const cols = e.phase.length;
  const counts = [0, 0, 0, 0];
  const reversed = [0, 0, 0, 0];
  for (let c = 0; c < cols; c++) {
    const phase = e.phase[c]!;
    if (e.beatIndex[c] !== beat || !(phase >= start && phase < 1)) continue;
    const time = stripTimeAtX(strip, strip.x + (c + 0.5) * strip.width / cols);
    if (strip.positionSinceS !== undefined && (time === null || time < strip.positionSinceS)) continue;
    const quarter = Math.floor(4 * (phase - start) / (1 - start));
    counts[quarter]!++;
    if (bandDirection(hud, c) === -antegrade) reversed[quarter]!++;
  }
  return counts.every((count, i) => count >= 2 && reversed[i]! > count / 2);
}

/** Shared by creation and dragging. A new column must not retain the previous beat's evidence. */
export function velocityEvidence(
  hud: SimOutput, id: string | null | undefined, modality: string, x: number, signedMps: number,
): Record<string, number> {
  if (id === 'ao-abd-edv' || id === 'ao-desc-edv') {
    const antegradeSign = id === 'ao-abd-edv' ? hud.gate?.abdominalAntegradeSign ?? 1 : -1;
    return {
      signedMps, antegradeSign,
      holodiastolicReversal: Number(signedMps * antegradeSign < 0 && reversalThroughoutDiastole(hud, x, antegradeSign)),
    };
  }
  return modality === 'tdi' || isSignedVelocity(id)
    ? { signedMps }
    : { signedMps, gradientMmHg: 4 * signedMps * signedMps };
}
