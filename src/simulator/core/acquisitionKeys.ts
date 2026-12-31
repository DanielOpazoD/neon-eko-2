import type { PatientState } from '@/simulator/anatomy/thoraxModel';
import type { ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import type { ProbeControl } from '@/simulator/probe/pose';
import type { AcquisitionSettings, PolarFrameSpec } from '@/simulator/renderer/types';
import { dopplerSignalPowerGain } from './acousticOutputModes';
import { anatomicalMmodeKey } from './anatomicalMmode';
import type { SimInput } from './protocol';

/**
 * Minimum CW receive integration depth (cm). CW has no range gate and integrates wherever the
 * transmit and receive halves overlap, so changing 2D display depth within this range does not
 * change the acquired CW signal when focus and Track 3 power are unchanged.
 */
export const CW_RECEIVE_RANGE_CM = 24;

/**
 * Single source of truth for deterministic cache/invalidation keys and the formal
 * Acquisition vs. Postprocess boundary across SimClient, SimulatorCore, ColorFieldDriver,
 * StripEngine, FrameCompositor, and main-thread case-model memoisation.
 *
 * Replaces ad-hoc `JSON.stringify(...)` calls in per-frame hot paths and guarantees that
 * presentation-only controls (e.g. `showVariance`, `tintMap`, and future `palette` / `reject`)
 * never trigger redundant Kasai re-shading or strip resets.
 */

/** Deterministic key for patient positioning and respiratory state. */
export function patientKey(p: PatientState): string {
  return `${p.position}|${p.respiration}|${p.headElevationDeg}`;
}

function windowKey(difficulty: SimInput['windowDifficulty'] = 'case'): string {
  return difficulty === 'case' ? '' : `|window:${difficulty}`;
}

/** Every control that changes the model under the probe. Keep legacy keys for the case window. */
export function patientModelKey({ patient, windowDifficulty }: Pick<SimInput, 'patient' | 'windowDifficulty'>): string {
  return patientKey(patient) + windowKey(windowDifficulty);
}

/** Deterministic key for transducer probe pose and pressure. */
export function probeKey(p: ProbeControl): string {
  const angles = `${p.u}|${p.v}|${p.rotationDeg}|${p.tiltDeg}|${p.rockDeg}|${p.pressure}`;
  if (!p.grip) return angles;
  const { rotationDeg, tiltDeg, rockDeg, orientation: q } = p.grip;
  const orientationKey = `${angles}|${rotationDeg}|${tiltDeg}|${rockDeg}|${q.x}|${q.y}|${q.z}|${q.w}`;
  const s = p.grip.steering;
  return s ? `${orientationKey}|${s.at0}|${s.at90}` : orientationKey;
}

/** Deterministic key for artifact laboratory overrides. */
export function artifactOverridesKey(o: SimInput['artifactOverrides']): string {
  if (!o) return 'none';
  return `${o.sideLobe}|${o.mirror}|${o.beamWidth}|${o.clutter}`;
}

/**
 * Deterministic key for B-mode console & acquisition settings that affect `analyzeView`.
 * Omits pure presentation-only and temporal/spatial smoothing controls (`tintMap`, `invertLR`,
 * `sri`, `edgeEnhance`, `persistence`) so toggling them never resets or flashes the tutor analysis,
 * while keeping `zoom` because HD Write-Zoom scales the polar grid.
 */
export function analysisSettingsKey(s: AcquisitionSettings): string {
  const tgc = s.tgcDb;
  const tgcStr = `${tgc[0] ?? 0},${tgc[1] ?? 0},${tgc[2] ?? 0},${tgc[3] ?? 0},${tgc[4] ?? 0},${tgc[5] ?? 0},${tgc[6] ?? 0},${tgc[7] ?? 0}`;
  const scatter = s.harmonics && s.harmonicScatterElevation === true ? '|harmonic-elevation' : '';
  return `${s.depthCm}|${s.sectorDeg}|${s.gainDb}|${tgcStr}|${s.dynamicRangeDb}|${s.frequencyMHz}|${s.harmonics ? 1 : 0}|${s.focusCm}|${s.lineDensity}|${s.spatialCompound ?? ''}|${s.grayMap}|${s.zoom}|${s.depthCompensationDbPerCmMHz ?? ''}${scatter}${s.powerDb ? `|power${s.powerDb}` : ''}`;
}

/**
 * Deterministic key for B-mode console & echo settings that shape the pre-grayMap log buffer
 * held in temporal persistence history (`state.prev` / GPU `texHist`). Changing any of these
 * invalidates persistence for one frame so stale history never blends across a console edit.
 * Post-persistence / presentation controls (`grayMap`, `tintMap`, `invertLR`, `persistence`) are
 * deliberately excluded.
 */
export function persistenceSettingsKey(s: AcquisitionSettings): string {
  const tgc = s.tgcDb;
  const tgcStr = `${tgc[0] ?? 0},${tgc[1] ?? 0},${tgc[2] ?? 0},${tgc[3] ?? 0},${tgc[4] ?? 0},${tgc[5] ?? 0},${tgc[6] ?? 0},${tgc[7] ?? 0}`;
  const scatter = s.harmonics && s.harmonicScatterElevation === true ? '|harmonic-elevation' : '';
  const nr = s.neuralRefiner && s.neuralRefiner > 0 ? `|nr${s.neuralRefiner}|ns${s.neuralStyle ?? 'vivid'}` : '';
  return `${s.gainDb}|${tgcStr}|${s.dynamicRangeDb}|${s.powerDb ?? 0}|${s.frequencyMHz}|${s.harmonics ? 1 : 0}|${s.focusCm}|${s.sri ?? 0}|${s.spatialCompound ?? 0}|${s.edgeEnhance}|${s.depthCompensationDbPerCmMHz ?? ''}${scatter}${nr}`;
}

/**
 * Deterministic key for pre-refiner polar intensity (`Y_t`, post-SRI/log) held in the 4-frame
 * EchoRealNet-GL v11 temporal history ring. Excludes presentation-only controls (`grayMap`,
 * `tintMap`, `invertLR`, `persistence`, `edgeEnhance`) AND refiner toggles/styles (`neuralRefiner`,
 * `neuralStyle`) because pre-refiner intensity is identical across Vivid / EPIQ / POCUS / Off.
 */
export function refinerHistoryKey(s: AcquisitionSettings): string {
  const tgc = s.tgcDb;
  const tgcStr = `${tgc[0] ?? 0},${tgc[1] ?? 0},${tgc[2] ?? 0},${tgc[3] ?? 0},${tgc[4] ?? 0},${tgc[5] ?? 0},${tgc[6] ?? 0},${tgc[7] ?? 0}`;
  const scatter = s.harmonics && s.harmonicScatterElevation === true ? '|harmonic-elevation' : '';
  return `${s.gainDb}|${tgcStr}|${s.dynamicRangeDb}|${s.powerDb ?? 0}|${s.frequencyMHz}|${s.harmonics ? 1 : 0}|${s.focusCm}|${s.sri ?? 0}|${s.spatialCompound ?? 0}|${s.depthCompensationDbPerCmMHz ?? ''}${scatter}`;
}

/** Deterministic key for B-mode console & acquisition settings (including filter & presentation-only controls). */
export function acquisitionSettingsKey(s: AcquisitionSettings): string {
  const nr = s.neuralRefiner === undefined ? '' : `|nr${s.neuralRefiner}`;
  const ns = s.neuralStyle === undefined ? '' : `|ns${s.neuralStyle}`;
  return `${analysisSettingsKey(s)}|${s.persistence}|${s.edgeEnhance}|${s.sri ?? ''}|${s.tintMap ?? ''}|${s.invertLR ? 1 : 0}${nr}${ns}`;
}

/**
 * Color Doppler acquisition-only key (box geometry + autocorrelation/wall-filter/gain/persistence).
 * Presentation-only controls (such as `showVariance`) are deliberately excluded so toggling them
 * performs zero Kasai re-shading and preserves temporal history.
 * `signalPower` is the factor the console's transmit power puts on the colour echoes (`colorSignalPowerGain`): a field
 * formed at another power is another acquisition. Keyed only below full power, so the default key does not change.
 */
export function colorAcquisitionKey(c: ColorSettings, signalPower = 1): string {
  return `${c.boxThetaMinRad}|${c.boxThetaMaxRad}|${c.boxRMinCm}|${c.boxRMaxCm}|${c.scaleMps}|${c.baselineShiftMps}|${c.wallFilterMps}|${c.gainDb}|${c.persistence}|${c.smoothing}|${c.invert ? 1 : 0}|${c.parallelReceive ? 2 : 1}${signalPower !== 1 ? `|signal${signalPower}` : ''}`;
}

/** B-mode receive harmonics change neither the fundamental Doppler ROI nor its packet history. */
export function colorGeometryKey(
  probe: ProbeControl,
  color: ColorSettings,
  frequencyMHz: number,
  _harmonics: boolean,
  modelVersion: number,
  spec: PolarFrameSpec,
): string {
  return `${probeKey(probe)}|${color.boxThetaMinRad}|${color.boxThetaMaxRad}|${color.boxRMinCm}|${color.boxRMaxCm}|${frequencyMHz}|${modelVersion}|${spec.lines}|${spec.samples}|${spec.depthCm}|${spec.sectorRad}|${color.parallelReceive ? 2 : 1}`;
}

/** Combined geometry + acquisition key for the CPU fallback Color Doppler driver (`signalPower` as colorAcquisitionKey). */
export function colorCpuAcquisitionKey(
  probe: ProbeControl,
  color: ColorSettings,
  frequencyMHz: number,
  harmonics: boolean,
  modelVersion: number,
  spec: PolarFrameSpec,
  signalPower = 1,
): string {
  return `${colorGeometryKey(probe, color, frequencyMHz, harmonics, modelVersion, spec)}|${colorAcquisitionKey(color, signalPower)}`;
}

/**
 * Resolve B-mode display settings while frozen: acquisition-time controls (`depthCm`, `sectorDeg`,
 * `focusCm`, `frequencyMHz`, `harmonics`, `powerDb`, etc.) remain locked to the captured frame
 * (`acquired`), while postprocess display controls (`gainDb`, `tgcDb`, `dynamicRangeDb`, `grayMap`,
 * `tintMap`) respond immediately to live console changes (`live`), matching `FrameCompositor.frozenGrey`
 * and `ImageHud`.
 */
export function resolveFrozenDisplaySettings(
  acquired: AcquisitionSettings,
  live: AcquisitionSettings,
): AcquisitionSettings {
  return {
    ...acquired,
    gainDb: live.gainDb,
    tgcDb: [...live.tgcDb],
    dynamicRangeDb: live.dynamicRangeDb,
    grayMap: live.grayMap,
    tintMap: live.tintMap ?? acquired.tintMap,
  };
}

/**
 * Resolve Color Doppler settings while frozen: acquisition-time controls remain locked to the
 * captured frame (`acquired`, coherent with `reconstructCineColor`), while presentation-only
 * postprocess controls (`palette`, `showVariance`, circularly re-wrapped `baselineShiftMps` and
 * `invert`) respond immediately to live console changes (`live`), as in a scanner's freeze and cine
 * review. The stored velocities carry the acquired sign, so `flipSign` tells the painters to negate
 * them when the live invert differs.
 */
export function resolveFrozenColorSettings(
  acquired: ColorSettings,
  live: ColorSettings,
): ColorSettings {
  const maxShift = 0.85 * Math.max(0.01, acquired.scaleMps);
  const baselineShiftMps = Math.max(-maxShift, Math.min(maxShift, live.baselineShiftMps));
  return {
    ...acquired,
    palette: live.palette ?? acquired.palette,
    showVariance: live.showVariance,
    baselineShiftMps,
    invert: live.invert,
    flipSign: live.invert !== acquired.invert,
  };
}

type StripSettings = Pick<
  SimInput,
  'modality' | 'settings' | 'spectral' | 'color' | 'cursorThetaRad' | 'gateDepthCm' | 'anatomicalMmode' | 'windowDifficulty'
>;

/** Probe motion changes which columns can be measured, even at identical strip settings. */
export function stripAcquisitionKey(inp: StripSettings & Pick<SimInput, 'probe'>): string {
  return `${stripSettingsKey(inp)}|${probeKey(inp.probe)}`;
}

/**
 * Strip settings independent of pose. Modality-irrelevant and pure-presentation controls (`palette`, `showVariance`,
 * `spectral.reject`, `spectral.gainDb`, the colour M-mode baseline and invert) do not wipe strip history. The spectral gain is applied when the
 * strip is painted, as on a raw-data scanner: a 2 dB step used to erase the strip, which took 2 s to refill at 50 mm/s.
 */
export function stripSettingsKey(inp: StripSettings): string {
  const isCw = inp.modality === 'cw';
  const depthKey = isCw ? Math.max(inp.settings.depthCm, CW_RECEIVE_RANGE_CM) : inp.settings.depthCm;
  const base = `${inp.modality}${windowKey(inp.windowDifficulty)}|${inp.spectral.sweepSpeedMmPerS}|${depthKey}|${inp.settings.frequencyMHz}|${inp.cursorThetaRad}`;
  if (inp.modality === 'm-mode') {
    return inp.anatomicalMmode?.enabled ? `${base}|${anatomicalMmodeKey(inp.anatomicalMmode)}` : base;
  }
  if (inp.modality === 'cmm') {
    const c = inp.color;
    // the transmit power sets the colour line's echo against the noise, as the spectral Doppler power below
    const power = inp.settings.powerDb ? `|power${inp.settings.powerDb}` : '';
    // the baseline and invert are re-wrapped and flipped when the strip is painted (resolveFrozenColorSettings), and new
    // columns keep the acquired convention: a step repaints the strip, as a raw-data scanner does, so the Vp front can be
    // compared before and after it. A baseline step used to wipe the whole strip (175 coloured columns → 0)
    return `${base}|${c.scaleMps}|${c.wallFilterMps}|${c.gainDb}${power}`;
  }
  const sp = inp.spectral;
  const gateKey = isCw ? Math.min(inp.settings.depthCm, inp.gateDepthCm) : inp.gateDepthCm;
  const cwSignal = isCw ? dopplerSignalPowerGain(inp) : 1;
  return `${base}|${gateKey}|${sp.scaleMps}|${sp.baselineShiftMps}|${sp.invert ? 1 : 0}|${sp.wallFilterMps}|${sp.gateLengthCm}|${inp.modality === 'pw' && sp.hprf ? 1 : 0}${sp.powerDb ? `|power${sp.powerDb}` : ''}${cwSignal !== 1 ? `|signal${cwSignal}` : ''}`;
}

/** Fast deterministic key covering every field of `SimInput` (replaces `JSON.stringify` in `SimClient.send`). */
export function simInputKey(inp: SimInput): string {
  const c = inp.color;
  const sp = inp.spectral;
  return [
    probeKey(inp.probe),
    patientModelKey(inp),
    acquisitionSettingsKey(inp.settings),
    inp.modality,
    inp.frozen ? 1 : 0,
    inp.cineOffset,
    `${colorAcquisitionKey(c)}|${c.showVariance ? 1 : 0}|${c.palette ?? 'vivid'}`,
    `${sp.scaleMps}|${sp.baselineShiftMps}|${sp.wallFilterMps}|${sp.gainDb}|${sp.sweepSpeedMmPerS}|${sp.gateLengthCm}|${sp.invert ? 1 : 0}|${sp.reject ?? 0}|${sp.stripTintMap ?? 'inherit'}|${sp.hprf ? 1 : 0}${sp.powerDb ? `|power${sp.powerDb}` : ''}`,
    inp.cursorThetaRad,
    inp.gateDepthCm,
    anatomicalMmodeKey(inp.anatomicalMmode),
    inp.quality,
    `${inp.display.width}x${inp.display.height}`,
    inp.rendererBackend,
    inp.anatomy ?? 'analytic',
    inp.imageFormation ?? 'lattice',
    artifactOverridesKey(inp.artifactOverrides),
    inp.needSegments === undefined ? 'u' : inp.needSegments ? 1 : 0,
    inp.needStructure === undefined ? 'u' : inp.needStructure ? 1 : 0,
    inp.needFrozenHeart ? 1 : 0,
    inp.sessionEpoch ?? 0,
    inp.paused ? 1 : 0,
    inp.hintViewId ?? '',
    inp.neuralRealism ? 1 : 0,
    inp.neuralStyle ?? 'vivid',
  ].join('#');
}
