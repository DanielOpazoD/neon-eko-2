/**
 * The acoustic output of an acquisition as the console displays it (decision 361): its transmit components — the 2D
 * lines, the M-mode line, the colour packets, the colour M-mode line, the pulsed Doppler bursts or the continuous wave —
 * each at its share of the transmit time, with the pulse repetition frequencies the acquisition actually uses
 * (`acquisitionLimits`, HPRF included). The 2D keeps the share of the schedule the HUD's frame rate is computed with
 * (`bmodeTimeShare`); the M-mode line fires MMODE_PRF_HZ times a second. A combined mode shows the largest MI of its
 * components, the sum of their thermal indices and the sum of their I_SPTA.3 (acousticOutput.ts).
 *
 * The Track 3 I_SPTA.3 limit holds for that sum: each component, in the order listed (the 2D first), may take what the
 * components before it leave of 720 mW/cm² at full console power, as a scanner's output tables set it. The 2D takes
 * what its own full-rate limits allow (`bmodeIsptaBudget`) and the M-mode line what the 2D leaves in M-mode
 * (`mlineIsptaBudget`), so that the echo factors the images use (`bmodeEchoGain`, `dopplerSignalPowerGain`,
 * `colorSignalPowerGain`) follow the same drives the console shows. The TI design ceiling (TI_DESIGN_MAX, decision 361)
 * is shared the same way, so that the displayed TIS and TIB stay at or below 6 together: the 2D takes 6 times its share
 * of the time (`bmodeTiBudget`), the M-mode line what the 2D leaves in M-mode (`mlineTiBudget`), the others what the
 * components before them leave of the larger of the summed TIS and TIB. It holds the high-PRF pulsed Doppler, whose
 * bone index reached 8.3 under the Track 3 limits alone.
 */
import {
  bmodeComponent,
  bmodeIsptaBudget,
  bmodeTiBudget,
  clampPowerDb,
  COLOR_PULSE_CYCLES,
  componentOutput,
  mlineBudget,
  mlineComponent,
  OUTPUT_LIMITS,
  POWER_DB_MAX,
  pulsedBurstS,
  relativeDrive,
  TI_DESIGN_MAX,
  TRACK3_ISPTA3_MW_PER_CM2,
  type ComponentOutput,
  type OutputBudget,
  type OutputLimit,
  type TransmitComponent,
  type TransmitKind,
} from '@/simulator/renderer/acoustic/acousticOutput';
import { bmodeTransmitLines, colorFrameTimeS } from '@/simulator/renderer/frameRate';
import { bmodeTimeShare, lineTimeS, mlineTimeShare } from '@/simulator/renderer/pulseTiming';
import { acquisitionLimits } from './acquisitionInput';
import type { SimInput } from './protocol';

type AcquisitionInput = Pick<SimInput, 'settings' | 'color' | 'spectral' | 'modality' | 'gateDepthCm'>;

/** One transmit component as the console lists it. */
export interface OutputPart extends ComponentOutput {
  label: string;
  kind: TransmitKind;
  /**
   * The share of the I_SPTA.3 limit (mW/cm²) and of the TI design ceiling the component may take: what the components
   * before it leave at full console power (the 2D: each limit times its share of the transmit time).
   */
  budget: OutputBudget;
}

/** The output of the whole acquisition. */
export interface AcquisitionOutput {
  mi: number;
  /** Summed over the components, at most TI_DESIGN_MAX. */
  tis: number;
  /** Summed over the components, at most TI_DESIGN_MAX. */
  tib: number;
  /**
   * Spatial-peak time-average derated intensity (mW/cm²): the components' peaks added, an upper bound of the combined
   * field (the line or the Doppler lies inside the 2D sector), and what the Track 3 limit is held to.
   */
  isptaMWcm2: number;
  /** A stationary beam (M-mode line, Doppler) is part of the mode: the bone index at its focus is the one to watch. */
  stationary: boolean;
  /**
   * The output limits (MI, a component's share of the I_SPTA.3 limit or of the TI design ceiling) lowered the drive of
   * some component: `limitedBy` is not empty.
   */
  limited: boolean;
  /** The limits that hold some component's drive (each part's `limitedBy` together), in OUTPUT_LIMITS order. */
  limitedBy: OutputLimit[];
  parts: OutputPart[];
}

const LABELS: Readonly<Record<string, string>> = {
  pw: 'PW',
  tdi: 'TDI',
  cw: 'CW',
};

/** What the components before one take, at full console power, of the I_SPTA.3 limit and of the TI ceiling. */
interface OutputUse {
  isptaMWcm2: number;
  tis: number;
  tib: number;
}

/** A component with the share of the limits it may take, given what the components before it take at full power. */
interface ScheduledComponent {
  label: string;
  component: TransmitComponent;
  budget: (used: OutputUse) => OutputBudget;
}

/**
 * What the components before leave of the Track 3 limit and of the TI ceiling. The displayed TIS and TIB are each a
 * sum over the components, so a component may take what the larger of the two sums leaves: both stay within 6.
 */
const remaining = (used: OutputUse): OutputBudget => ({
  isptaMWcm2: TRACK3_ISPTA3_MW_PER_CM2 - used.isptaMWcm2,
  ti: TI_DESIGN_MAX - Math.max(used.tis, used.tib),
});

/** The Doppler component of a spectral acquisition (PW, TDI or CW), or null for the other modalities. */
function spectralComponent(
  input: AcquisitionInput,
  limits: ReturnType<typeof acquisitionLimits>,
): TransmitComponent | null {
  const { settings, spectral, modality } = input;
  const powerDb = clampPowerDb(spectral.powerDb);
  // the Doppler fires whatever time the 2D leaves it
  const dopplerShare = 1 - bmodeTimeShare(modality, settings.depthCm);
  if (modality === 'cw')
    return {
      kind: 'cw',
      frequencyMHz: settings.frequencyMHz,
      focusCm: limits.gateDepthCm,
      pulsesPerS: 0,
      pulseS: 0,
      continuousShare: dopplerShare,
      scanRad: 0,
      apertureShare: 0.5,
      powerDb,
    };
  if (modality === 'pw' || modality === 'tdi')
    return {
      kind: 'pulsed',
      frequencyMHz: settings.frequencyMHz,
      focusCm: limits.gateDepthCm,
      pulsesPerS: dopplerShare * limits.spectral.prfHz,
      pulseS: pulsedBurstS(spectral.gateLengthCm, settings.frequencyMHz),
      scanRad: 0,
      apertureShare: 1,
      powerDb,
    };
  return null;
}

/** The transmit components of an acquisition in budget order (the 2D first), with their budget rules. */
function schedule(input: AcquisitionInput): ScheduledComponent[] {
  const { settings, color, modality } = input;
  const limits = acquisitionLimits(input);
  const f = settings.frequencyMHz;
  const powerDb = clampPowerDb(settings.powerDb);
  const colorPulseS = COLOR_PULSE_CYCLES / (Math.max(0.5, f) * 1e6);
  const twoD = (share: number): ScheduledComponent => ({
    label: '2D',
    component: bmodeComponent(settings, share),
    budget: () => ({ isptaMWcm2: bmodeIsptaBudget(share), ti: bmodeTiBudget(share) }),
  });
  const mline = (): ScheduledComponent => ({
    label: 'Modo M',
    component: mlineComponent(settings),
    budget: (used) => {
      const left = remaining(used);
      const own = mlineBudget(settings);
      return {
        isptaMWcm2: Math.min(left.isptaMWcm2, own.isptaMWcm2),
        ti: Math.min(left.ti, own.ti),
      };
    },
  });
  switch (modality) {
    case '2d':
      return [twoD(1)];
    case 'color': {
      // the frame's time splits between the B-mode lines and the colour packets (frameRate.ts)
      const bmodeS = bmodeTransmitLines(settings) * lineTimeS(settings.depthCm);
      const colourS = colorFrameTimeS(settings, { ...color, scaleMps: limits.color.scaleMps });
      const total = bmodeS + colourS;
      const rMax = Math.min(color.boxRMaxCm, settings.depthCm);
      return [
        twoD(bmodeS / total),
        {
          label: 'Color',
          component: {
            kind: 'color',
            frequencyMHz: f,
            focusCm: Math.max(1, (color.boxRMinCm + rMax) / 2),
            pulsesPerS: (colourS / total) * limits.color.prfHz,
            pulseS: colorPulseS,
            scanRad: Math.max(1e-3, color.boxThetaMaxRad - color.boxThetaMinRad),
            apertureShare: 1,
            powerDb,
          },
          budget: remaining,
        },
      ];
    }
    case 'm-mode':
      return [twoD(bmodeTimeShare('m-mode', settings.depthCm)), mline()];
    case 'cmm': {
      // the 2D keeps its duplex share, the grey line its MMODE_PRF_HZ pulses, and the colour packets fire the rest
      const twoDShare = bmodeTimeShare('cmm', settings.depthCm);
      const colourShare = Math.max(0, 1 - twoDShare - mlineTimeShare(settings.depthCm));
      return [
        twoD(twoDShare),
        mline(),
        {
          label: 'Color M',
          component: {
            kind: 'colorLine',
            frequencyMHz: f,
            focusCm: settings.focusCm,
            pulsesPerS: colourShare * limits.color.prfHz,
            pulseS: colorPulseS,
            scanRad: 0,
            apertureShare: 1,
            powerDb,
          },
          budget: remaining,
        },
      ];
    }
    default: {
      const doppler = spectralComponent(input, limits);
      return [
        twoD(bmodeTimeShare(modality, settings.depthCm)),
        ...(doppler ? [{ label: LABELS[modality] ?? modality, component: doppler, budget: remaining }] : []),
      ];
    }
  }
}

/**
 * The components with their budgets: each what the ones before it leave, at full console power, of the I_SPTA.3 limit
 * (mW/cm²) and of the TI design ceiling.
 */
function budgetedComponents(
  input: AcquisitionInput,
): { label: string; component: TransmitComponent; budget: OutputBudget }[] {
  const scheduled = schedule(input);
  const used: OutputUse = { isptaMWcm2: 0, tis: 0, tib: 0 };
  return scheduled.map(({ label, component, budget: rule }, i) => {
    const left = rule(used);
    const budget = { isptaMWcm2: Math.max(0, left.isptaMWcm2), ti: Math.max(0, left.ti) };
    if (i < scheduled.length - 1) {
      const atFull = componentOutput({ ...component, powerDb: POWER_DB_MAX }, budget.isptaMWcm2, budget.ti);
      used.isptaMWcm2 += atFull.isptaMWcm2;
      used.tis += atFull.tis;
      used.tib += atFull.tib;
    }
    return { label, component, budget };
  });
}

/** The transmit components of an acquisition, labelled, in the order the output limits are shared (the 2D first). */
export function transmitComponents(input: AcquisitionInput): { label: string; component: TransmitComponent }[] {
  return schedule(input).map(({ label, component }) => ({ label, component }));
}

/** MI, TIS, TIB and I_SPTA.3 of the acquisition, with each component's own. */
export function acquisitionOutput(input: AcquisitionInput): AcquisitionOutput {
  const parts: OutputPart[] = budgetedComponents(input).map(({ label, component, budget }) => ({
    label,
    kind: component.kind,
    budget,
    ...componentOutput(component, budget.isptaMWcm2, budget.ti),
  }));
  return {
    mi: Math.max(0, ...parts.map((p) => p.mi)),
    tis: parts.reduce((sum, p) => sum + p.tis, 0),
    tib: parts.reduce((sum, p) => sum + p.tib, 0),
    isptaMWcm2: parts.reduce((sum, p) => sum + p.isptaMWcm2, 0),
    stationary: parts.some((p) => p.kind !== 'bmode' && p.kind !== 'color'),
    limited: parts.some((p) => p.limited),
    limitedBy: OUTPUT_LIMITS.filter((limit) => parts.some((p) => p.limitedBy.includes(limit))),
    parts,
  };
}

/** Square of the relative drive of the first component of `kinds`, under its budgets; 1 without one. */
function signalPowerGain(input: AcquisitionInput, kinds: readonly TransmitKind[]): number {
  const part = budgetedComponents(input).find((p) => kinds.includes(p.component.kind));
  if (!part) return 1;
  const drive = relativeDrive(part.component, part.budget.isptaMWcm2, part.budget.ti);
  return drive * drive;
}

/**
 * Factor the console's Doppler power puts on the spectral signal power (PW, TDI, CW) against the receiver noise: the
 * square of the drive relative to full power (Doppler hears blood at the transmitted frequency), under the shares of the
 * I_SPTA.3 limit and of the TI ceiling the console's indices give it. Exactly 1 at full power.
 */
export function dopplerSignalPowerGain(input: AcquisitionInput): number {
  if (clampPowerDb(input.spectral.powerDb) >= POWER_DB_MAX) return 1;
  return signalPowerGain(input, ['pulsed', 'cw']);
}

/**
 * Factor the console's power puts on the colour Doppler signal power (colour box and colour M-mode line) against the
 * receiver noise: the square of the colour pulses' drive relative to full power, under the shares of the I_SPTA.3 limit
 * and of the TI ceiling the console's indices give them. Exactly 1 at full power and in the modalities without colour.
 */
export function colorSignalPowerGain(input: AcquisitionInput): number {
  if (clampPowerDb(input.settings.powerDb) >= POWER_DB_MAX) return 1;
  return signalPowerGain(input, ['color', 'colorLine']);
}
