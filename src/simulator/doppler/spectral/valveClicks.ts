import {
  heartAnchors,
  ROOT_EXCURSION,
  type HeartModel,
  type HeartPose,
} from '@/simulator/anatomy/heartModel';
import { valveEventTimes, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { CLICK_SIGMA_S, DISPLAY_CLICK_MAX_SPREAD_MPS } from './spectrum';

/** Distance (cm) at which a valve's click has fallen to 1/e: its leaflets must lie in or next to the sample volume. */
const CLICK_REACH_CM = 0.5;
/** Default axial sweep (cm) for valves without an individual open tip depth. */
const LEAFLET_SWEEP_CM = 1.5;

/** Distance (cm) from a point to the cylinder a valve's leaflets sweep: the annulus radius, from its plane along its axis. */
function valveDistance(
  px: number,
  py: number,
  pz: number,
  cx: number,
  cy: number,
  cz: number,
  ax: number,
  ay: number,
  az: number,
  radius: number,
  sweepCm = LEAFLET_SWEEP_CM,
): number {
  const dx = px - cx,
    dy = py - cy,
    dz = pz - cz;
  const t = dx * ax + dy * ay + dz * az;
  const radial = Math.max(0, Math.hypot(dx - ax * t, dy - ay * t, dz - az * t) - radius);
  const axial = t < 0 ? -t : t > sweepCm ? t - sweepCm : 0;
  return Math.hypot(radial, axial);
}

/**
 * Peak weight of a Gaussian click of CLICK_SIGMA_S centred on `event` over the sweep column interval
 * `[t - colDtS/2, t + colDtS/2]` (bounded to ±6 ms so 2 ms valve clicks never drop silently between
 * discrete 25–50 mm/s sweep columns while preserving exact instant sampling when `colDtS === 0`).
 * An optional `extraSlackS` widens the window outside the 6 ms cap (used only by CW cache-bin pre-filtering
 * so a cached 1/192 phase bin retains valve points reachable from any shifted phase within that bin).
 */
function clickTime(t: number, event: number, rr: number, colDtS = 0, extraSlackS = 0): number {
  let d = Math.abs(t - event) % rr;
  if (d > rr / 2) d = rr - d;
  const halfSpan = (colDtS > 0 ? Math.min(0.006, 0.5 * colDtS) : 0) + Math.max(0, extraSlackS);
  const dEff = Math.max(0, d - halfSpan);
  return Math.exp(-0.5 * (dEff / CLICK_SIGMA_S) ** 2);
}

export interface ValveClickSignal {
  /** Scalar click intensity integrated over the sweep column interval (for visual strip & audio). */
  weight: number;
  /** Exact instantaneous Gaussian click weight at `timeInBeatS` (keeps measurement envelope un-broadened). */
  instantWeight: number;
  /** Time-resolved CW receiver power, separate from audio and the trace detector. */
  cwDisplayWeight: number;
  /** Velocity bandwidth of the leaflet portion intersecting a pulsed gate. */
  pwSpreadMps: number;
  /**
   * Signed directional projection (-1..+1) of leaflet motion onto the Doppler toward-probe axis (-rayHeartDir):
   * positive when leaflets snap toward the transducer (e.g. mitral opening in A4C), negative when moving away (MVC).
   */
  direction: number;
}

/**
 * Directional valve click (decision 103) for a spectral column at `timeInBeatS`, sampled at heart-frame `points`
 * (x, y, z, …): the PW gate centre and ends or the points of a CW line. Each valve clicks as it opens (motion along
 * `+axis`) and closes (motion along `-axis`), projecting onto `-rayHeartDir` for authentic clinical click polarity.
 */
export function valveClickSignal(
  heart: HeartModel,
  hp: HeartPose,
  tables: BeatTables,
  timeInBeatS: number,
  points: ArrayLike<number>,
  rayHeartDir?: { x: number; y: number; z: number },
  receivedPower?: ArrayLike<number>,
  colDtS = 0,
  extraSlackS = 0,
): ValveClickSignal {
  const A = heartAnchors(heart);
  const events = valveEventTimes(tables);
  const rr = tables.rrS;
  const sx = hp.swingX;
  const mvCalc = Math.max(0, Math.min(1, heart.anatomy.mitral.calcification ?? 0));
  const avCalc = Math.max(0, Math.min(1, heart.anatomy.aorticValve.calcification ?? 0));
  const valves: {
    c: [number, number, number];
    a: [number, number, number];
    r: number;
    sweepCm?: number;
    times: [number, number];
    calcBoost: number;
    pwClosureSpreadMps?: number;
  }[] = [
    {
      c: [A.mvCenter.x + sx, A.mvCenter.y, hp.zAnn],
      a: [0, 0, 1],
      r: A.mvR,
      // The PW gate stays at the open tips during closure. Use the farther
      // tip's axial reach in the two open profiles for both mitral events.
      sweepCm: Math.max(hp.valves.mitral.anterior.openProf[5]!, hp.valves.mitral.posterior.openProf[5]!),
      times: events.mitral,
      calcBoost: 1 + 0.55 * mvCalc,
    },
    {
      c: [A.avCenter.x + sx, A.avCenter.y, A.avCenter.z + hp.zAnn * ROOT_EXCURSION],
      a: [A.avAxis.x, A.avAxis.y, A.avAxis.z],
      r: A.avR,
      times: events.aortic,
      calcBoost: 1 + 0.55 * avCalc,
    },
    {
      c: [A.tvCenter.x + sx, A.tvCenter.y, A.tvCenter.z + hp.tvZ],
      a: [0, 0, 1],
      r: A.tvR,
      times: events.tricuspid,
      calcBoost: 1,
    },
    {
      c: [A.rvotB.x + sx, A.rvotB.y, A.rvotB.z + hp.pvZ],
      a: [A.paDir.x, A.paDir.y, A.paDir.z],
      r: A.pvR,
      times: events.pulmonary,
      // Thin native pulmonary cusps generate softer clicks than the thicker fibrous/calcified mitral & aortic valves.
      calcBoost: 0.55,
      // Model the small closing recoil seen from the RVOT as a narrow
      // transient, mostly below a normal blood-flow wall filter.
      pwClosureSpreadMps: 0.026,
    },
  ];
  let weight = 0;
  let instantWeight = 0;
  let cwDisplayWeight = 0;
  let dirAccum = 0;
  let pwSpread = 0;
  for (const v of valves) {
    const openW = clickTime(timeInBeatS, v.times[0], rr, colDtS, extraSlackS);
    const closeW = clickTime(timeInBeatS, v.times[1], rr, colDtS, extraSlackS);
    const inTime = Math.max(openW, closeW);
    if (inTime < 1e-3) continue;
    let near = 0;
    for (let i = 0; i + 2 < points.length; i += 3)
      near = Math.max(
        near,
        Math.exp(
          -(
            (valveDistance(
              points[i]!,
              points[i + 1]!,
              points[i + 2]!,
              v.c[0],
              v.c[1],
              v.c[2],
              v.a[0],
              v.a[1],
              v.a[2],
              v.r,
              v.sweepCm,
            ) /
              CLICK_REACH_CM) **
            2
          ),
        ) * (receivedPower?.[i / 3] ?? 1),
      );
    if (near < 0.02) continue;
    const contrib = near * inTime * v.calcBoost;
    weight += contrib;
    pwSpread += contrib * (closeW > openW && v.pwClosureSpreadMps !== undefined
      ? v.pwClosureSpreadMps : DISPLAY_CLICK_MAX_SPREAD_MPS);
    const instInTime =
      colDtS === 0 && extraSlackS === 0
        ? inTime
        : Math.max(clickTime(timeInBeatS, v.times[0], rr, 0, 0), clickTime(timeInBeatS, v.times[1], rr, 0, 0));
    if (instInTime >= 1e-3) instantWeight += near * instInTime * v.calcBoost;
    // A full column peak is appropriate for detecting a strike. The
    // displayed impulse decays continuously about the actual valve event.
    // Allow for finite sweep resolution even when it falls between columns.
    const sigma = Math.max(0.00135, Math.min(0.006, 0.62 * colDtS));
    cwDisplayWeight += near * v.calcBoost * instInTime ** ((CLICK_SIGMA_S / sigma) ** 2);
    if (rayHeartDir) {
      const axisDotRay = v.a[0] * rayHeartDir.x + v.a[1] * rayHeartDir.y + v.a[2] * rayHeartDir.z;
      const openSign = (openW - closeW) / Math.max(1e-6, openW + closeW);
      // Opening moves along +axis, closing along -axis; positive Doppler is toward probe (-rayHeartDir).
      dirAccum += contrib * (-axisDotRay * openSign);
    }
  }
  const direction = weight > 1e-6 ? Math.max(-1, Math.min(1, dirAccum / weight)) : 0;
  return { weight, instantWeight, cwDisplayWeight, direction, pwSpreadMps: weight > 0 ? pwSpread / weight : 0 };
}

/**
 * Scalar valve click weight (decision 103) for a spectral column at `timeInBeatS`.
 */
export function valveClickWeight(
  heart: HeartModel,
  hp: HeartPose,
  tables: BeatTables,
  timeInBeatS: number,
  points: ArrayLike<number>,
  receivedPower?: ArrayLike<number>,
  colDtS = 0,
  extraSlackS = 0,
): number {
  return valveClickSignal(heart, hp, tables, timeInBeatS, points, undefined, receivedPower, colDtS, extraSlackS).weight;
}
