import { CAMUS_GOOD } from '@/clinical/reference-values/camusImageStats';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { sameCineProbePosition } from '@/simulator/measurements/acquisitionPose';
import type { ProbeControl } from '@/simulator/probe/pose';
import { DEFAULT_ACQUISITION, type AcquisitionSettings, type PolarFrameSpec } from '../types';
import {
  grayMapByte,
  LOG_KNEE_SPAN,
  LOG_KNEE_START,
  softKneeCompress,
  tgcAtDepth,
} from './consolePipeline';

/**
 * One-touch Auto-Opt (iScan). Per TGC band it moves the median grey of the myocardium toward the CAMUS Good
 * myocardium median, as far as the median grey of the band's blood stays at or below the CAMUS Good cavity median, so
 * a weak wall is not bought with a grey cavity. A grey difference becomes a dB difference through the inverse of the
 * active grey map (the log compression is linear in dB: ΔdB = Δy·DR). The gain takes the mean of the band totals and
 * each band's TGC the rest, within ±6 dB; a band with too little myocardium keeps its TGC clamped to ±6 dB, and a frame with almost no
 * heart in it (the suprasternal arch) asks for nothing. Samples in shadow are not read: a rib shadow read as dark
 * myocardium never met the target, and the press overgained the lit heart (normal A4C, probe 1.5 cm up: +8 dB, lit
 * myocardium 0.54 for a target of 0.38). A sector almost all in shadow asks for nothing; the shadow hint says to move.
 * Each band gathers the samples nearest its TGC knot, so the correction it asks for is the one the interpolated TGC
 * curve gives it.
 *
 * The myocardium is brighter in diastole than in systole (3–7 dB of median in the normal A4C and PLAX), so one frame
 * answers differently at each phase: the console reads the frames of the last beat, each against its own gain and TGC,
 * and a second press finds the targets met and changes nothing beyond rounding. The beat stops at a frame of another
 * probe position or other echo settings (a view or an image preset just chosen), which answers for another image.
 */
export interface AutoOptResult {
  gainDb: number;
  tgcDb: number[];
}

type AutoOptSettings = Pick<AcquisitionSettings, 'gainDb' | 'tgcDb' | 'dynamicRangeDb'> &
  Partial<Pick<AcquisitionSettings, 'grayMap' | 'depthCm'>>;

/** A frame of the cine as Auto-Opt reads it (`CineFrame` fits): its grey, its structures and how it was acquired. */
export interface AutoOptCineFrame {
  display: Uint8ClampedArray;
  structure: Uint8Array;
  /** Optional per-frame acoustic shadow mask (1 = shadowed on this frame); falls back to beat-wide `skip`. */
  shadow?: Uint8Array | null;
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'depthCm'>;
  timeS: number;
  rrS: number;
  acquisition: { settings: AcquisitionSettings; probe: ProbeControl };
}

/** Settings each frame is read against; any other one (frequency, harmonics, power, SRI…) changes the echo itself. */
const READ_PER_FRAME: ReadonlySet<string> = new Set(['gainDb', 'tgcDb', 'dynamicRangeDb', 'grayMap', 'tintMap']);
function sameEcho(a: AcquisitionSettings, b: AcquisitionSettings): boolean {
  const ra = a as unknown as Record<string, unknown>;
  const rb = b as unknown as Record<string, unknown>;
  for (const k of new Set([...Object.keys(ra), ...Object.keys(rb)])) {
    if (!READ_PER_FRAME.has(k) && ra[k] !== rb[k]) return false;
  }
  return true;
}

/** CAMUS Good apical 4-chamber end-diastole median greys: the myocardium aimed at, the cavity not to exceed. */
export const AUTO_OPT_MYOCARDIUM_GREY = CAMUS_GOOD['4CH-ED'].myocardiumGrey.median;
export const AUTO_OPT_MYOCARDIUM_HINT_GREY = Math.min(
  ...Object.values(CAMUS_GOOD).map((q) => q.myocardiumGrey.p10),
);
export const AUTO_OPT_MYOCARDIUM_MAX_GREY = CAMUS_GOOD['4CH-ED'].myocardiumGrey.p90;
export const AUTO_OPT_MIN_SYSTOLIC_MARGIN_DB = 6.0;
export const AUTO_OPT_BLOOD_CAP_GREY = CAMUS_GOOD['4CH-ED'].cavityGrey.median;
/** Fewest myocardium (or blood) samples of a frame whose median a band trusts. */
const MIN_BAND_SAMPLES = 24;
/**
 * Least share of the read sector in myocardium for a frame to vote. The suprasternal arch shows 0.1–1.4% (a sliver of
 * far wall, without the blood cap since the vessels' blood is not read: it asked for +22 dB), the subcostal IVC view
 * 1.9–6.4% and the other views 5.7% or more. Under a named shadow the view analysis judges no dark myocardium below
 * it either (lit myocardium only), so the tutor does not ask for gain a press would not give.
 */
export const AUTO_OPT_MIN_MYOCARDIUM_SHARE = 0.02;
/** Largest TGC Auto-Opt leaves on a band relative to the gain (dB). */
export const AUTO_OPT_TGC_LIMIT_DB = 6;
/** Calibrated offset (dB) from p95/p05 back to band median when the band median clips at 0 or 255. */
const CLIP_TAIL_DB = 9;
const GAIN_LIMIT_DB = 24;
const BAND_COUNT = 8;
/** Compressed level, before the soft knee, at which the knee reaches white. */
const Y_WHITE = LOG_KNEE_START + LOG_KNEE_SPAN;

const NOT_READ = 0;
const MYOCARDIUM = 1;
const BLOOD = 2;
function classTable(myocardium: readonly number[], blood: readonly number[]): Uint8Array {
  const table = new Uint8Array(256);
  for (const id of myocardium) table[id] = MYOCARDIUM;
  for (const id of blood) table[id] = BLOOD;
  return table;
}
const BY_TISSUE = classTable([Tissue.Myocardium], [Tissue.Blood]);
/**
 * The cine keeps structures, not tissues: the walls whose samples are all myocardium and the chambers whose samples
 * are all blood (the great vessels are left out, their walls share their structure).
 */
const BY_STRUCTURE = classTable(
  [
    Structure.LvWallSeptal,
    Structure.LvWallLateral,
    Structure.LvWallAnterior,
    Structure.LvWallInferior,
    Structure.LvApex,
    Structure.RvWall,
    Structure.LaWall,
    Structure.RaWall,
    Structure.PapillaryMuscle,
    Structure.InteratrialSeptum,
    Structure.ModeratorBand,
    Structure.RvPapillary,
  ],
  [
    Structure.LvCavity,
    Structure.RvCavity,
    Structure.LaCavity,
    Structure.RaCavity,
    Structure.Lvot,
    Structure.Rvot,
  ],
);

const inverseMaps = new Map<AcquisitionSettings['grayMap'], Float64Array>();

/**
 * Compressed echo level y (the echo in dB over the dynamic range, before the soft knee; one unit is DR dB wherever the
 * console puts white) at the centre of each displayed grey byte under a grey map: 256 entries built by bisection over
 * the map's forward table (the map is monotonic).
 */
export function inverseGrayMap(grayMap: AcquisitionSettings['grayMap']): Float64Array {
  const cached = inverseMaps.get(grayMap);
  if (cached) return cached;
  const byteAt = (y: number): number => grayMapByte(softKneeCompress(y), grayMap);
  /** Lowest y whose byte reaches g. */
  const reach = (g: number): number => {
    if (g <= 0) return 0;
    if (byteAt(Y_WHITE) < g) return Y_WHITE;
    let lo = 0;
    let hi = Y_WHITE;
    for (let k = 0; k < 40; k++) {
      const mid = 0.5 * (lo + hi);
      if (byteAt(mid) >= g) hi = mid;
      else lo = mid;
    }
    return hi;
  };
  const inv = new Float64Array(256);
  let from = reach(0);
  for (let g = 0; g < 256; g++) {
    const to = reach(g + 1);
    inv[g] = 0.5 * (from + to);
    from = to;
  }
  inverseMaps.set(grayMap, inv);
  return inv;
}

function quantileFromHist(hist: Uint32Array, offset: number, total: number, q: number): number {
  const target = total * q;
  let acc = 0;
  for (let g = 0; g < 256; g++) {
    acc += hist[offset + g]!;
    if (acc >= target) return g;
  }
  return 255;
}

/** Running sums of the band totals (gain + TGC, dB) the frames ask for, weighted by their myocardium samples. */
interface BandVotes {
  sum: Float64Array;
  weight: Float64Array;
}

/** The lines Auto-Opt reads, [first, end): not the outer 8% on each side, where rib and lung edges dominate. */
export function autoOptLines(lines: number): [number, number] {
  const lStart = Math.floor(lines * 0.08);
  return [lStart, Math.max(lStart + 1, Math.ceil(lines * 0.92))];
}

/** Add one frame's vote: per band, the gain + TGC that brings its myocardium to target under `target`'s DR/grey map without greying its blood. */
function voteFrame(
  display: Uint8ClampedArray,
  labels: Uint8Array,
  classOf: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples'> & Partial<Pick<PolarFrameSpec, 'depthCm'>>,
  acquired: AutoOptSettings,
  target: AutoOptSettings,
  votes: BandVotes,
  skip?: Uint8Array,
): void {
  const { lines, samples } = spec;
  const n = lines * samples;
  if (display.length < n || labels.length < n || lines < 2 || samples < BAND_COUNT) return;
  const shadow = skip?.length === n ? skip : undefined;
  const myo = new Uint32Array(BAND_COUNT * 256);
  const blood = new Uint32Array(BAND_COUNT * 256);
  const myoN = new Uint32Array(BAND_COUNT);
  const bloodN = new Uint32Array(BAND_COUNT);
  const obsDr = acquired.dynamicRangeDb > 0 ? acquired.dynamicRangeDb : DEFAULT_ACQUISITION.dynamicRangeDb;
  const grayMap = acquired.grayMap ?? 'clinical';
  const invObs = inverseGrayMap(grayMap);
  const depthCm =
    spec.depthCm && spec.depthCm > 0
      ? spec.depthCm
      : acquired.depthCm && acquired.depthCm > 0
        ? acquired.depthCm
        : 1;
  const dr = depthCm / samples;
  const tgcSettings = {
    tgcDb: acquired.tgcDb,
    depthCm: acquired.depthCm && acquired.depthCm > 0 ? acquired.depthCm : depthCm,
  };
  // each sample belongs to its nearest TGC knot (tgcAtDepth puts knot b at depth b/(BAND_COUNT − 1) of the image)
  const bandOf = new Uint8Array(samples);
  const toKnot = new Float64Array(samples);
  for (let si = 0; si < samples; si++) {
    bandOf[si] = Math.round(((si + 0.5) / samples) * (BAND_COUNT - 1));
    toKnot[si] = (acquired.tgcDb[bandOf[si]!]! - tgcAtDepth(tgcSettings, (si + 0.5) * dr)) / obsDr;
  }
  const [lStart, lEnd] = autoOptLines(lines);
  for (let li = lStart; li < lEnd; li++) {
    const row = li * samples;
    for (let si = 0; si < samples; si++) {
      const c = classOf[labels[row + si]!]!;
      if (c === NOT_READ || shadow?.[row + si]) continue;
      const b = bandOf[si]!;
      // Interpolated TGC varies within one band. Put each echo at the knot's gain
      // before taking a median. A median shifted by the band's mean gain is biased
      // when bright and dark tissue occupy different depths within that band.
      // Reserve the clipping bins for echoes actually clipped on acquisition.
      const g = display[row + si]!;
      const grey = g === 0 || g === 255 || toKnot[si] === 0 ? g :
        Math.min(254, Math.max(1, grayMapByte(softKneeCompress(invObs[g]! + toKnot[si]!), grayMap)));
      if (c === MYOCARDIUM) {
        myo[b * 256 + grey]!++;
        myoN[b]!++;
      } else {
        blood[b * 256 + grey]!++;
        bloodN[b]!++;
      }
    }
  }
  let myoTotal = 0;
  for (let b = 0; b < BAND_COUNT; b++) myoTotal += myoN[b]!;
  if (myoTotal < AUTO_OPT_MIN_MYOCARDIUM_SHARE * (lEnd - lStart) * samples) return;
  const tgtDr = target.dynamicRangeDb > 0 ? target.dynamicRangeDb : DEFAULT_ACQUISITION.dynamicRangeDb;
  const invTgt = inverseGrayMap(target.grayMap ?? 'clinical');
  // Log compression pivots at mid grey (y = 0.5 → DR_PIVOT_DB), so echo level relative to DR_PIVOT_DB is (y − 0.5)·DR.
  // Inverting the frame with its acquired DR/grey map and aiming at target's DR/grey map keeps Auto-Opt accurate right
  // after switching dynamic range or grey map (live or frozen). Under narrow DR or steep grey maps, guarantee at least
  // AUTO_OPT_MIN_SYSTOLIC_MARGIN_DB above the dark-myocardium hint grey (capped at CAMUS p90) so systole stays clear.
  const dbRelMyoBase = (invTgt[AUTO_OPT_MYOCARDIUM_GREY]! - 0.5) * tgtDr;
  const dbRelMyoFloor =
    (invTgt[AUTO_OPT_MYOCARDIUM_HINT_GREY]! - 0.5) * tgtDr + AUTO_OPT_MIN_SYSTOLIC_MARGIN_DB;
  const dbRelMyoCap = (invTgt[AUTO_OPT_MYOCARDIUM_MAX_GREY]! - 0.5) * tgtDr;
  const dbRelMyoTgt = Math.min(dbRelMyoCap, Math.max(dbRelMyoBase, dbRelMyoFloor));
  const dbRelBloodTgt = (invTgt[AUTO_OPT_BLOOD_CAP_GREY]! - 0.5) * tgtDr;
  const dbRelObs = (g: number): number => (invObs[g]! - 0.5) * obsDr;
  for (let b = 0; b < BAND_COUNT; b++) {
    const count = myoN[b]!;
    if (count < MIN_BAND_SAMPLES) continue;
    const myoMed = quantileFromHist(myo, b * 256, count, 0.5);
    let dbRelMyoObs = dbRelObs(myoMed);
    if (myoMed === 0) {
      const p95 = quantileFromHist(myo, b * 256, count, 0.95);
      // When p95 itself clips at 0 (≥95 % of myocardium black), the true 95th percentile lies below the floor.
      dbRelMyoObs = Math.min(dbRelMyoObs, dbRelObs(p95) - (p95 === 0 ? CLIP_TAIL_DB + 2 : CLIP_TAIL_DB));
    } else if (myoMed === 255) {
      const p05 = quantileFromHist(myo, b * 256, count, 0.05);
      dbRelMyoObs = Math.max(dbRelMyoObs, dbRelObs(p05) + (p05 === 255 ? CLIP_TAIL_DB + 2 : CLIP_TAIL_DB));
    }
    const knotGain = acquired.gainDb + acquired.tgcDb[b]!;
    let targetTotalDb = knotGain + (dbRelMyoTgt - dbRelMyoObs);
    if (bloodN[b]! >= MIN_BAND_SAMPLES) {
      const bloodMed = quantileFromHist(blood, b * 256, bloodN[b]!, 0.5);
      // When blood is clipped at black, its true dB is unknown (≤ floor); skip the blood cap so a
      // floor-clipped cavity does not falsely limit the gain jump (e.g. narrow DR at very low gain).
      if (bloodMed > 0) {
        let dbRelBloodObs = dbRelObs(bloodMed);
        if (bloodMed === 255) {
          dbRelBloodObs = Math.max(
            dbRelBloodObs,
            dbRelObs(quantileFromHist(blood, b * 256, bloodN[b]!, 0.05)) + CLIP_TAIL_DB,
          );
        }
        const capTotalDb = knotGain + (dbRelBloodTgt - dbRelBloodObs);
        targetTotalDb = Math.min(targetTotalDb, capTotalDb);
      }
    }
    votes.sum[b]! += targetTotalDb * count;
    votes.weight[b]! += count;
  }
}

const newVotes = (): BandVotes => ({
  sum: new Float64Array(BAND_COUNT),
  weight: new Float64Array(BAND_COUNT),
});
const whole = (x: number): number => Math.round(x) + 0; // + 0 turns −0 into 0

/** Gain = mean of the voted band totals; TGC = the rest within ±6 dB; unvoted bands are clamped to ±AUTO_OPT_TGC_LIMIT_DB. */
function settle(votes: BandVotes, current: AutoOptSettings): AutoOptResult {
  let sum = 0;
  let valid = 0;
  for (let b = 0; b < BAND_COUNT; b++) {
    if (votes.weight[b]! <= 0) continue;
    sum += votes.sum[b]! / votes.weight[b]!;
    valid++;
  }
  if (valid === 0) return { gainDb: current.gainDb, tgcDb: [...current.tgcDb] };
  const gainDb = Math.max(-GAIN_LIMIT_DB, Math.min(GAIN_LIMIT_DB, whole(sum / valid)));
  const clampTgc = (db: number): number =>
    Math.max(-AUTO_OPT_TGC_LIMIT_DB, Math.min(AUTO_OPT_TGC_LIMIT_DB, db));
  const tgcDb: number[] = [];
  for (let b = 0; b < BAND_COUNT; b++) {
    const w = votes.weight[b]!;
    tgcDb.push(
      clampTgc(w > 0 ? whole(votes.sum[b]! / w - gainDb) : (current.tgcDb[b] ?? 0)),
    );
  }
  return { gainDb, tgcDb };
}

/** Auto-Opt from one displayed frame and its tissue labels; `skip` marks the samples in shadow (1), left unread. */
export function computeAutoOpt(
  display: Uint8ClampedArray,
  tissue: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples'> & Partial<Pick<PolarFrameSpec, 'depthCm'>>,
  current: AutoOptSettings,
  skip?: Uint8Array,
): AutoOptResult {
  const votes = newVotes();
  voteFrame(display, tissue, BY_TISSUE, spec, current, current, votes, skip);
  return settle(votes, current);
}

/**
 * Auto-Opt from the frames of the last beat in the cine (newest first through `select(0)`, `select(-1)`…) acquired
 * without a break from the newest frame's geometry, probe position and echo settings, each inverted through its own
 * acquired gain, TGC, dynamic range and grey map and solved for `current`'s dynamic range and grey map. Null when the
 * cine is empty. `skip` marks the newest frame's samples in shadow (1): the ribs and the lung do not move with the
 * heart, so every frame of the beat leaves them unread.
 */
export function computeAutoOptOverBeat(
  cine: { readonly length: number; select(offset: number): AutoOptCineFrame | undefined },
  current: AutoOptSettings,
  skip?: Uint8Array,
): AutoOptResult | null {
  const newest = cine.length > 0 ? cine.select(0) : undefined;
  if (!newest) return null;
  const { spec } = newest;
  const votes = newVotes();
  for (let k = 0; k < cine.length; k++) {
    const f = cine.select(-k);
    if (!f || newest.timeS - f.timeS >= newest.rrS) break;
    if (f.spec.lines !== spec.lines || f.spec.samples !== spec.samples || f.spec.depthCm !== spec.depthCm) break;
    if (!sameEcho(f.acquisition.settings, newest.acquisition.settings)) break;
    if (!sameCineProbePosition(f.acquisition.probe, newest.acquisition.probe)) break;
    voteFrame(
      f.display,
      f.structure,
      BY_STRUCTURE,
      f.spec,
      f.acquisition.settings,
      current,
      votes,
      f.shadow ?? skip,
    );
  }
  return settle(votes, current);
}
