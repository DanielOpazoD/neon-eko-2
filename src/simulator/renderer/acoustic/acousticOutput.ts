/**
 * Acoustic output of the transmitter and the safety indices a scanner displays (decision 361).
 *
 * A scanner shows the mechanical index (MI) and the thermal indices (TIS, TIB) of what it transmits, estimated in tissue
 * from its water measurements with the derating of IEC 62359 and the AIUM/NEMA output display standard: 0.3 dB·cm⁻¹·MHz⁻¹
 * of attenuation along the beam. Here they follow from the simulator's own beam (acoustics.ts): the energy a pulse carries
 * crosses each depth spread over the section of the beam, whose lateral and elevational half-widths (`beamHalfWidthCm`,
 * `sliceHalfWidthCm`) are read as the 1/e amplitude radii of a Gaussian profile (energy area π/2·w·s, energy width
 * √(π/2)·w across the scan).
 *
 *  MI  = p_r.3 / √f at the depth where the derated pressure is greatest (MPa, MHz);
 *  TIS = P·f / 210 mW·MHz, the power that warms soft tissue by 1 °C: scanned modes take the power of 1 cm of the
 *        aperture at the surface; stationary beams the smaller of the derated power and the derated intensity over 1 cm²
 *        (the whole power when the aperture is under 1 cm²);
 *  TIB = bone at the focus for stationary beams: min(√(P.3·I_TA.3) / 50 mW·cm⁻¹, P.3 / 4.4 mW) where the product is
 *        greatest; a scanned beam heats most at the surface, where bone and soft tissue read alike: its TIB is its TIS;
 *  I_SPTA.3 = the derated time-average intensity at its spatial peak. A scanned beam leaves at a point the energy of its
 *        profile spread over the arc the sector sweeps at that depth.
 * MI, TIS and TIB are evaluated beyond the break-point depth (1.5 equivalent aperture diameters, as IEC 62359 does).
 * I_SPTA.3 is searched from the face down, because the limit holds at every depth and a focus shallower than the break
 * point concentrates the beam there. The Gaussian taper only approximates the near field of a real aperture: its energy
 * area at the face is less than half the aperture the power leaves through, which put 2.4 times the face's own P/A a
 * millimetre in front of it. While the beam converges the intensity is therefore taken over no less than the
 * aperture's geometric cone towards its foci (`isptaAreaCm2`): P/A at the face, rising only as the beam narrows.
 * A thermal index estimates the greatest temperature rise (°C) under reasonable worst-case conditions.
 *
 * The console's power sets the drive, the transmitted pressure; the system lowers it further where it would pass the
 * regulatory output limits of FDA Track 3, as a scanner's output tables do: MI 1.9 for each component, and an I_SPTA.3
 * of 720 mW/cm² for the components of a combined mode together, each held to the share of it the schedule leaves it
 * (`componentOutput`, acousticOutputModes.ts). Its design holds the displayed TIS and TIB to TI_DESIGN_MAX (6) the same
 * way, a share for each component: FDA's guidance for diagnostic ultrasound asks the manufacturer to justify a thermal
 * index above 6, and the simulated console stays at or below it (a design limit, not one of Track 3). Each component
 * reports which limit lowered its drive (`limitedBy`).
 *
 * Calibration (an assumption of the model, not a measured probe): the source pressures and the energy-effective pulse
 * lengths are set so that the default console reads what adult cardiac phased arrays display at full power — 2D with
 * harmonics MI ≈ 1.4 and TIS ≈ 0.8, colour TIS ≈ 1.1, M-mode TIB ≈ 1.1, pulsed Doppler (9 cm gate) MI ≈ 0.6 with
 * TIS ≈ 1.1 and TIB ≈ 2.4, tissue Doppler TIS ≈ 0.4, continuous wave MI under 0.1 with TIS ≈ 1.6. The dependence on
 * power, frequency, focus, depth, PRF, gate length and packet follows from the formulas.
 */
import { SPEED_OF_SOUND_MPS } from '@/core/units';
import { bmodeTimeShare, lineTimeS, MMODE_PRF_HZ } from '../pulseTiming';
import type { AcquisitionSettings } from '../types';
import {
  beamHalfWidthCm,
  ELEVATION_FOCUS_CM,
  FOCUS_HALF_APERTURE_MM,
  FOCUS_HALF_ELEVATION_MM,
  sliceHalfWidthCm,
} from './acoustics';

/** Range of the console's transmit power (dB re the full drive): 0 dB is the most the output tables allow. */
export const POWER_DB_MIN = -20;
export const POWER_DB_MAX = 0;

/** The console power as the transmitter takes it: absent (older presets and sessions) is full power. */
export function clampPowerDb(db: number | undefined): number {
  if (db === undefined || !Number.isFinite(db)) return POWER_DB_MAX;
  return Math.max(POWER_DB_MIN, Math.min(POWER_DB_MAX, db));
}

/** Derating attenuation of IEC 62359 (dB·cm⁻¹·MHz⁻¹, on the pressure level). */
export const DERATING_DB_PER_CM_MHZ = 0.3;
/** Characteristic acoustic impedance of the propagation medium (Rayl). */
export const RHO_C_RAYL = 1.5e6;
/** FDA Track 3 limits of the derated output. */
export const TRACK3_MI_MAX = 1.9;
export const TRACK3_ISPTA3_MW_PER_CM2 = 720;
/**
 * Design ceiling of the displayed thermal indices (TIS and TIB, each summed over the components of a mode). Track 3
 * sets no TI limit, but FDA's guidance for diagnostic ultrasound asks the manufacturer to justify any TI above 6: the
 * simulated console stays at or below it by design (decision 361), a limit of its own and not a regulatory one.
 */
export const TI_DESIGN_MAX = 6;
/** Power (mW·MHz) that warms soft tissue by 1 °C (W_deg = 210 / f). */
export const TIS_W_DEG_MW_MHZ = 210;
/** Constants of the bone-at-focus index: 50 mW/cm (intensity form) and 4.4 mW (power form). */
export const TIB_C_MW_PER_CM = 50;
export const TIB_W_DEG_MW = 4.4;

/**
 * An output limit that can lower a component's drive: the MI or the I_SPTA.3 of FDA Track 3, or the console's TI
 * design ceiling.
 */
export type OutputLimit = 'mi' | 'ispta' | 'ti';
/** The output limits in the order the console lists them. */
export const OUTPUT_LIMITS: readonly OutputLimit[] = ['mi', 'ispta', 'ti'];

/**
 * The share of the output limits one component may take: of the Track 3 I_SPTA.3 (mW/cm²) and of the TI design
 * ceiling (its larger thermal index, TIS or TIB). Alone a component may take all of each; in a combined mode, what the
 * components before it leave at full console power (acousticOutputModes.ts).
 */
export interface OutputBudget {
  isptaMWcm2: number;
  ti: number;
}

/** The transmitting aperture of the simulated phased array (cm): its lateral and elevational extents (acoustics.ts). */
export const APERTURE_LATERAL_CM = (2 * FOCUS_HALF_APERTURE_MM) / 10;
export const APERTURE_ELEVATION_CM = (2 * FOCUS_HALF_ELEVATION_MM) / 10;

/**
 * What a transmit component fires: B-mode lines swept over the sector, the stationary M-mode line, colour packets swept
 * over the box or along the colour M-mode line, pulsed Doppler bursts (PW and TDI) or a continuous wave.
 */
export type TransmitKind = 'bmode' | 'mline' | 'color' | 'colorLine' | 'pulsed' | 'cw';

/** Peak pressure (MPa) the face transmits at full drive, by component (calibration, see above). */
export const SOURCE_PRESSURE_MPA: Readonly<Record<TransmitKind, number>> = {
  bmode: 0.87,
  mline: 0.87,
  color: 0.68,
  colorLine: 0.68,
  // 0.30 while the burst spanned the whole sample volume; half as long now (`pulsedBurstS`), it needs +2 dB to keep the
  // default PW at TIB ≈ 2–3 (2.4 at the 9 cm gate) with MI ≈ 0.6
  pulsed: 0.38,
  cw: 0.073,
};
/** Energy-effective length (cycles of the transmit frequency) of an imaging pulse; harmonic imaging sends a longer one. */
export const BMODE_PULSE_CYCLES = { fundamental: 1.0, harmonic: 1.2 } as const;
/** Energy-effective length (cycles) of a colour Doppler pulse. */
export const COLOR_PULSE_CYCLES = 3;
/** Shortest and longest pulsed Doppler burst (cycles); in between the burst forms half the sample volume (`pulsedBurstS`). */
export const PULSED_MIN_CYCLES = 4;
export const PULSED_MAX_CYCLES = 16;

/** One transmit component of an acquisition. */
export interface TransmitComponent {
  kind: TransmitKind;
  /** Transmit (fundamental) frequency, MHz. */
  frequencyMHz: number;
  /** Depth (cm) of the transmit focus. */
  focusCm: number;
  /** Pulses fired per second, averaged over the transmit schedule (continuous wave: unused). */
  pulsesPerS: number;
  /** Energy-effective duration of one pulse (s) (continuous wave: unused). */
  pulseS: number;
  /** Share of the time a continuous wave radiates (its duplex share); unused by pulsed components. */
  continuousShare?: number;
  /** Width (rad) of the sector a scanned component sweeps; 0 for a stationary beam. */
  scanRad: number;
  /** Share of the aperture that transmits: continuous wave sends on one half and listens on the other. */
  apertureShare: number;
  /** Power asked by the console (dB re the full drive). */
  powerDb: number;
}

/** The output of one component at the drive it transmits. */
export interface ComponentOutput {
  mi: number;
  tis: number;
  tib: number;
  /** Spatial-peak time-average derated intensity (mW/cm²), searched from the face. */
  isptaMWcm2: number;
  /** Derated peak rarefactional pressure at the depth of the MI (MPa). */
  pr3MPa: number;
  /** Depth of the MI (cm). */
  miDepthCm: number;
  /** Acoustic power leaving the face (mW). */
  powerMW: number;
  /** Drive transmitted (amplitude re the full drive): the console's power, lowered by the output limits if needed. */
  drive: number;
  /**
   * The output limits (the MI limit, the component's I_SPTA.3 budget or its share of the TI design ceiling) lowered
   * the drive below what the console asked: `limitedBy` is not empty.
   */
  limited: boolean;
  /**
   * The limits that hold the transmitted drive, in OUTPUT_LIMITS order: each one the component reaches at that drive
   * (MI at 1.9, I_SPTA.3 at its budget, the larger of TIS and TIB at its TI budget), listed only when the drive is
   * below what the console asked. Two when they bind together; empty when the console's power is what is transmitted.
   */
  limitedBy: OutputLimit[];
}

/** The output of a component at the full drive, before the limits. */
type FullDriveOutput = Omit<ComponentOutput, 'drive' | 'limited' | 'limitedBy'>;

const Z_STEP_CM = 0.1;
const Z_MAX_CM = 24;
/** Relative tolerance of the limit checks: a drive this close to a bound holds there. */
const LIMIT_TOLERANCE = 1e-9;
/** Energy width of a Gaussian profile over its 1/e amplitude radius: ∫exp(−2x²/w²)dx = √(π/2)·w. */
const GAUSSIAN_ENERGY_WIDTH = Math.sqrt(Math.PI / 2);

/** Energy area (cm²) of the beam at depth z: a Gaussian section with the beam's half-widths as 1/e radii. */
function beamAreaCm2(zCm: number, focusCm: number): number {
  return (Math.PI / 2) * beamHalfWidthCm(zCm, focusCm) * sliceHalfWidthCm(zCm);
}

/**
 * Area (cm²) the time-average intensity of the I_SPTA.3 is taken over at depth z: the beam's Gaussian energy area, and
 * while the beam converges no less than the geometric cone of the transmitting aperture towards its foci: the transmit
 * focus in the scan plane (the depth `beamHalfWidthCm` tapers to, 1 cm at the least) and the lens focus across it
 * (ELEVATION_FOCUS_CM). The power leaves the face through the whole aperture, so the intensity there is P/A; the
 * Gaussian taper, whose energy area at the face is less than half the aperture, put 2.4·P/A a millimetre in front of
 * it. The cone is the product of the two axes' convergence, so it closes at the nearer focus: past it, the axis still
 * converging keeps only the Gaussian taper, which reads its share up to about 1.5 times high where the transmit focus
 * and the lens focus lie far apart (an approximation on the side of caution, as I_SPTA.3 is a limit). A focus shallower
 * than the break point still concentrates the beam there.
 */
export function isptaAreaCm2(zCm: number, focusCm: number, apertureCm2: number): number {
  return Math.max(beamAreaCm2(zCm, focusCm), apertureConeCm2(zCm, focusCm, apertureCm2));
}

/** Section (cm²) of the aperture's geometric cone at depth z, closing at the nearer of its foci (`isptaAreaCm2`). */
function apertureConeCm2(zCm: number, focusCm: number, apertureCm2: number): number {
  return apertureCm2 * Math.max(0, 1 - zCm / Math.max(1, focusCm)) * Math.max(0, 1 - zCm / ELEVATION_FOCUS_CM);
}

/**
 * Share of its on-axis intensity a beam swept over `scanRad` leaves, time-averaged, at a point at depth z: the energy
 * width of its lateral profile over the arc it sweeps there (all of it near the face, where the lines overlap).
 */
export function scanCoverage(zCm: number, focusCm: number, scanRad: number): number {
  if (!(scanRad > 0)) return 1;
  return Math.min(1, (GAUSSIAN_ENERGY_WIDTH * beamHalfWidthCm(zCm, focusCm)) / (zCm * scanRad));
}

/** Output at the full drive (drive 1): MI scales with the drive, intensities and thermal indices with its square. */
function fullDriveOutput(c: TransmitComponent): FullDriveOutput {
  const f = Math.max(0.5, c.frequencyMHz);
  const p0 = SOURCE_PRESSURE_MPA[c.kind];
  const apertureCm2 = APERTURE_LATERAL_CM * APERTURE_ELEVATION_CM * c.apertureShare;
  // pulse-average intensity at the face (W/cm²) and the power it carries over the time the face radiates
  const faceWcm2 = (p0 * 1e6) ** 2 / (2 * RHO_C_RAYL) / 1e4;
  const duty =
    c.kind === 'cw'
      ? Math.max(0, Math.min(1, c.continuousShare ?? 1))
      : Math.max(0, c.pulseS) * Math.max(0, c.pulsesPerS);
  const powerMW = faceWcm2 * apertureCm2 * duty * 1e3;
  const breakPointCm = 1.5 * Math.sqrt((4 * apertureCm2) / Math.PI);
  // time-average intensity on the axis: the derated power over the beam's section, spread over the sweep if scanned
  const ita3At = (z: number, power3: number, area: number): number =>
    (power3 / area) * scanCoverage(z, c.focusCm, c.scanRad);
  // I_SPTA.3 is the spatial peak from the face down: a focus shallower than the break point is where the limit binds.
  // Its intensity is taken over no less than the aperture's cone while the beam converges (`isptaAreaCm2`).
  let ispta = 0;
  for (let k = 1; k * Z_STEP_CM < breakPointCm - 1e-9; k++) {
    const z = k * Z_STEP_CM;
    const pressureDerating = Math.pow(10, (-DERATING_DB_PER_CM_MHZ * f * z) / 20);
    ispta = Math.max(
      ispta,
      ita3At(z, powerMW * pressureDerating * pressureDerating, isptaAreaCm2(z, c.focusCm, apertureCm2)),
    );
  }
  // MI, TIS and TIB beyond the break point (IEC 62359), on the Gaussian section the calibration above was set with. The
  // near-face reading the cone corrects never reaches them, and the cone could only lower them where they peak short of
  // the foci: the bone index of the default console's stationary beams by 4–6 %, the MI of a 30 cm focus by a third
  let pr3 = 0;
  let miDepthCm = breakPointCm;
  let tisStationary = 0;
  let tibProduct = -1;
  let tibStationary = 0;
  for (let z = breakPointCm; z <= Z_MAX_CM + 1e-9; z += Z_STEP_CM) {
    const area = beamAreaCm2(z, c.focusCm);
    const pressureDerating = Math.pow(10, (-DERATING_DB_PER_CM_MHZ * f * z) / 20);
    const intensityDerating = pressureDerating * pressureDerating;
    // on-axis derated pressure: the face's, concentrated from the aperture onto the beam's section
    const p3 = p0 * Math.sqrt(apertureCm2 / area) * pressureDerating;
    if (p3 > pr3) {
      pr3 = p3;
      miDepthCm = z;
    }
    const power3 = powerMW * intensityDerating;
    const coverage = scanCoverage(z, c.focusCm, c.scanRad);
    const ita3 = (power3 / area) * coverage;
    // the I_SPTA.3 over the same section as in front of the break point (`isptaAreaCm2`), so that its search has no step
    // there: the Gaussian section alone put 1.6 times the face's P/A just past it for a 5 MHz line focused at 16 cm
    const spta3 = (power3 / Math.max(area, apertureConeCm2(z, c.focusCm, apertureCm2))) * coverage;
    if (spta3 > ispta) ispta = spta3;
    tisStationary = Math.max(tisStationary, Math.min(power3, ita3 * 1));
    const product = power3 * ita3;
    if (product > tibProduct) {
      tibProduct = product;
      tibStationary = Math.min(Math.sqrt(product) / TIB_C_MW_PER_CM, power3 / TIB_W_DEG_MW);
    }
  }
  let tis: number;
  let tib: number;
  if (c.scanRad > 0) {
    tis = (powerMW * Math.min(1, 1 / APERTURE_LATERAL_CM) * f) / TIS_W_DEG_MW_MHZ;
    tib = tis;
  } else {
    tis = ((apertureCm2 <= 1 ? powerMW : tisStationary) * f) / TIS_W_DEG_MW_MHZ;
    tib = tibStationary;
  }
  return { mi: pr3 / Math.sqrt(f), tis, tib, isptaMWcm2: ispta, pr3MPa: pr3, miDepthCm, powerMW };
}

/**
 * The budgets as the limiter takes them: an I_SPTA.3 budget within [0, 720] mW/cm² and a TI budget within
 * [0, TI_DESIGN_MAX], each the whole limit when not given.
 */
function limiterBudget(isptaBudgetMWcm2: number, tiBudget: number): OutputBudget {
  return {
    isptaMWcm2: Number.isFinite(isptaBudgetMWcm2)
      ? Math.max(0, Math.min(TRACK3_ISPTA3_MW_PER_CM2, isptaBudgetMWcm2))
      : TRACK3_ISPTA3_MW_PER_CM2,
    ti: Number.isFinite(tiBudget) ? Math.max(0, Math.min(TI_DESIGN_MAX, tiBudget)) : TI_DESIGN_MAX,
  };
}

/**
 * The drive a component transmits when the console asks `asked`: lowered to the MI limit, to its I_SPTA.3 budget and
 * to its share of the TI design ceiling. The thermal indices go with the square of the drive, like the intensity: the
 * larger of TIS and TIB is the one held to the budget.
 */
function limitedDrive(full: FullDriveOutput, asked: number, budget: OutputBudget): number {
  let drive = asked;
  if (full.mi * drive > TRACK3_MI_MAX) drive = TRACK3_MI_MAX / full.mi;
  if (full.isptaMWcm2 * drive * drive > budget.isptaMWcm2) drive = Math.sqrt(budget.isptaMWcm2 / full.isptaMWcm2);
  const ti = Math.max(full.tis, full.tib);
  if (ti * drive * drive > budget.ti) drive = Math.sqrt(budget.ti / ti);
  return drive;
}

/** The limits a component reaches at `drive`, in OUTPUT_LIMITS order, when they hold it below what the console asked. */
function limitsHolding(full: FullDriveOutput, asked: number, drive: number, budget: OutputBudget): OutputLimit[] {
  if (!(drive < asked * (1 - LIMIT_TOLERANCE))) return [];
  const reached = (value: number, limit: number) => value >= limit * (1 - LIMIT_TOLERANCE);
  const power = drive * drive;
  const holding: Record<OutputLimit, boolean> = {
    mi: reached(full.mi * drive, TRACK3_MI_MAX),
    ispta: reached(full.isptaMWcm2 * power, budget.isptaMWcm2),
    ti: reached(Math.max(full.tis, full.tib) * power, budget.ti),
  };
  return OUTPUT_LIMITS.filter((limit) => holding[limit]);
}

/**
 * The output of a component: the console's power, lowered where it would pass the MI limit of Track 3, the share of
 * the I_SPTA.3 limit it may take (`isptaBudgetMWcm2`) or its share of the TI design ceiling (`tiBudget`, held by the
 * larger of its TIS and TIB). Alone a component may take the whole 720 mW/cm² and the whole TI_DESIGN_MAX; in a
 * combined mode, what the components before it leave (acousticOutputModes.ts).
 */
export function componentOutput(
  c: TransmitComponent,
  isptaBudgetMWcm2: number = TRACK3_ISPTA3_MW_PER_CM2,
  tiBudget: number = TI_DESIGN_MAX,
): ComponentOutput {
  const full = fullDriveOutput(c);
  const asked = Math.pow(10, clampPowerDb(c.powerDb) / 20);
  const budget = limiterBudget(isptaBudgetMWcm2, tiBudget);
  const drive = limitedDrive(full, asked, budget);
  const power = drive * drive;
  return {
    mi: full.mi * drive,
    tis: full.tis * power,
    tib: full.tib * power,
    isptaMWcm2: full.isptaMWcm2 * power,
    pr3MPa: full.pr3MPa * drive,
    miDepthCm: full.miDepthCm,
    powerMW: full.powerMW * power,
    drive,
    limited: drive < asked * (1 - LIMIT_TOLERANCE),
    limitedBy: limitsHolding(full, asked, drive, budget),
  };
}

/**
 * Drive transmitted relative to what the same configuration transmits at 0 dB, under the same I_SPTA.3 and TI budgets.
 * The images were formed and calibrated at full power; where the output limits already lower the full drive (a low
 * frequency, a shallow focus, a budget the 2D has used, a high-PRF Doppler at the TI ceiling), lowering the console's
 * power takes off only what lies below that limit.
 */
export function relativeDrive(
  c: TransmitComponent,
  isptaBudgetMWcm2: number = TRACK3_ISPTA3_MW_PER_CM2,
  tiBudget: number = TI_DESIGN_MAX,
): number {
  const db = clampPowerDb(c.powerDb);
  if (db >= POWER_DB_MAX) return 1;
  const full = fullDriveOutput(c);
  const budget = limiterBudget(isptaBudgetMWcm2, tiBudget);
  const atFull = limitedDrive(full, 1, budget);
  return atFull > 0 ? Math.min(1, limitedDrive(full, Math.pow(10, db / 20), budget) / atFull) : 1;
}

/** Energy-effective duration (s) of a B-mode / M-mode pulse. */
export function bmodePulseS(settings: Pick<AcquisitionSettings, 'frequencyMHz' | 'harmonics'>): number {
  const cycles = settings.harmonics ? BMODE_PULSE_CYCLES.harmonic : BMODE_PULSE_CYCLES.fundamental;
  return cycles / (Math.max(0.5, settings.frequencyMHz) * 1e6);
}

/**
 * Duration (s) of a pulsed Doppler burst. The sample volume is the burst convolved with the receive gate, an axial
 * extent of c·(τ_burst + τ_gate)/2; with the gate matched to the burst (the matched filter of a rectangular burst) each
 * forms half of it, so τ = SV/c. Never shorter than PULSED_MIN_CYCLES (a shorter burst is an imaging pulse, too broadband
 * for a Doppler estimate) nor longer than PULSED_MAX_CYCLES (from 1 cm of sample volume at 2.5 MHz the receive gate alone
 * lengthens it, keeping the transmitted energy of long gates within an output table: an assumption of the model).
 * Earlier the burst spanned the whole sample volume (2·SV/c: 49 cycles for 15 mm at 2.5 MHz).
 */
export function pulsedBurstS(gateLengthCm: number, frequencyMHz: number): number {
  const cycleS = 1 / (Math.max(0.5, frequencyMHz) * 1e6);
  const gateS = Math.max(0, gateLengthCm) / 100 / SPEED_OF_SOUND_MPS;
  return Math.min(PULSED_MAX_CYCLES * cycleS, Math.max(PULSED_MIN_CYCLES * cycleS, gateS));
}

type BmodeSettings = Pick<
  AcquisitionSettings,
  'depthCm' | 'sectorDeg' | 'frequencyMHz' | 'harmonics' | 'focusCm' | 'powerDb'
>;

/**
 * The B-mode lines: the transmitter fires one after another to the image depth, so `share` of the time (all of it in
 * 2D, `bmodeTimeShare` beside a line or a strip) is `share / lineTimeS` pulses per second, swept over the sector.
 */
export function bmodeComponent(settings: BmodeSettings, share = 1): TransmitComponent {
  return {
    kind: 'bmode',
    frequencyMHz: settings.frequencyMHz,
    focusCm: settings.focusCm,
    pulsesPerS: share / lineTimeS(settings.depthCm),
    pulseS: bmodePulseS(settings),
    scanRad: (settings.sectorDeg * Math.PI) / 180,
    apertureShare: 1,
    powerDb: clampPowerDb(settings.powerDb),
  };
}

/**
 * The M-mode line: the B-mode pulse fired along the cursor MMODE_PRF_HZ times a second, the rate its trace is formed at
 * (mmodeStrip.ts), in M-mode and as the grey trace of colour M-mode.
 */
export function mlineComponent(settings: BmodeSettings): TransmitComponent {
  return {
    ...bmodeComponent(settings),
    kind: 'mline',
    pulsesPerS: Math.min(MMODE_PRF_HZ, 1 / lineTimeS(settings.depthCm)),
    scanRad: 0,
  };
}

/**
 * I_SPTA.3 budget (mW/cm²) of the 2D lines when they keep `share` of the transmit time: the Track 3 limit of their full
 * rate, scaled by the share. The 2D fires at the drive its own limits allow in 2D, in every mode (one transmit table): a
 * line or a Doppler beside it takes time from the 2D, not pressure, so the 2D echo (`bmodeEchoGain`) is the same in all.
 */
export function bmodeIsptaBudget(share: number): number {
  return TRACK3_ISPTA3_MW_PER_CM2 * Math.max(0, Math.min(1, share));
}

/**
 * TI budget of the 2D lines when they keep `share` of the transmit time: the design ceiling scaled by the share, as
 * their I_SPTA.3 budget (`bmodeIsptaBudget`), so that their drive is the same in every mode.
 */
export function bmodeTiBudget(share: number): number {
  return TI_DESIGN_MAX * Math.max(0, Math.min(1, share));
}

/**
 * The budgets of the M-mode line: what the 2D lines of M-mode leave of each limit at full console power
 * (`mlineIsptaBudget`, `mlineTiBudget`), worked out together.
 */
export function mlineBudget(settings: BmodeSettings): OutputBudget {
  const share = bmodeTimeShare('m-mode', settings.depthCm);
  const twoD = componentOutput(
    bmodeComponent({ ...settings, powerDb: POWER_DB_MAX }, share),
    bmodeIsptaBudget(share),
    bmodeTiBudget(share),
  );
  return {
    isptaMWcm2: Math.max(0, TRACK3_ISPTA3_MW_PER_CM2 - twoD.isptaMWcm2),
    ti: Math.max(0, TI_DESIGN_MAX - Math.max(twoD.tis, twoD.tib)),
  };
}

/**
 * I_SPTA.3 budget (mW/cm²) of the M-mode line: what the 2D leaves of the Track 3 limit at full power in M-mode. Colour
 * M-mode fires the same grey line at the same drive (its 2D keeps less of the time, so the line fits there too), and the
 * M-mode echo (`bmodeEchoGain(settings, true)`) is the same in both.
 */
export function mlineIsptaBudget(settings: BmodeSettings): number {
  return mlineBudget(settings).isptaMWcm2;
}

/**
 * TI budget of the M-mode line: what the 2D leaves of the design ceiling at full power in M-mode (the larger of its
 * TIS and TIB, alike for a scanned beam), the same in colour M-mode, like its I_SPTA.3 budget (`mlineIsptaBudget`).
 */
export function mlineTiBudget(settings: BmodeSettings): number {
  return mlineBudget(settings).ti;
}

/**
 * Amplitude factor the console's power puts on the B-mode (or, with `line`, M-mode) echo before the receiver noise joins
 * it: the drive relative to full power, under the same limits the console's indices show (acousticOutputModes.ts),
 * squared with harmonics, whose second harmonic grows with the square of the transmitted pressure (quasi-linear
 * propagation). The march uses H1(0) = 1, H2(0) = 0, so this is the only drive factor, also on the GPU.
 * Gain amplifies echo and noise alike; power changes the echo alone. Exactly 1 at full power, where the
 * images were calibrated.
 */
export function bmodeEchoGain(settings: BmodeSettings, line = false): number {
  if (clampPowerDb(settings.powerDb) >= POWER_DB_MAX) return 1;
  let drive: number;
  if (line) {
    const budget = mlineBudget(settings);
    drive = relativeDrive(mlineComponent(settings), budget.isptaMWcm2, budget.ti);
  } else drive = relativeDrive(bmodeComponent(settings), bmodeIsptaBudget(1), bmodeTiBudget(1));
  return settings.harmonics ? drive * drive : drive;
}
