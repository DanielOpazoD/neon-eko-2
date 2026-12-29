import { denseBandVelocity, supportedWavePeak } from './denseWavePeak';
import { autoMeasureMitralGradient } from './autoMeasureMitralGradient';
import { SPECTRAL_BINS, spectralRange, type SpectralSettings } from '@/simulator/doppler/spectral/spectrum';
import { CwSite, type CwOrigins } from './outflowQuality';
import type { ImagingModality } from '@/simulator/renderer/types';
import type { PhaseMarks } from '../protocol';
import type {
  AutoArPhtSuccess,
  AutoMitralInflowSuccess,
  AutoMitralPhtSuccess,
  AutoStripMeasureResult,
} from './autoMeasureStrip';
import {
  autoTraceBestSystolicBeat,
  autoTraceSpectralEnvelope,
  detectSpectralAliasing,
} from './autoTrace';
import { findSpectralBeatSpans, spanColAt, spanLength } from './stripBeatSpans';

/** Hatle linear-slope conversion factor from deceleration time to pressure half-time (1 − 1/√2 ≈ 0.29). */
const PHT_FROM_DT = 0.29;

/**
 * Share of E from which an AR jet held in the mitral PW gate spoils E/A/DT. The jet adds to the filling velocity, and the
 * DT fit runs down to 22 % of E, so a holodiastolic AR return above a fifth of E lifts the A wave and the descending limb.
 * In the severe-AR case the automatic A4C gate holds AR at 30–48 % of E across eight probe poses (E up to +33 %, A up to
 * +49 %, DT up to +46 %); gates holding 23–24 % read A or DT 11–19 % high, and a gate 0.5 cm lateral and atrial of the
 * automatic one holds 19 % and reads E −5 %, A 0 %, DT +9 %.
 */
const AR_IN_MITRAL_GATE = 0.2;
export const AR_CONTAMINATES_MITRAL = 'IAo contamina el flujo mitral: aleja el volumen de muestra del chorro.';

/**
 * Whether the AR jet sampled by the gate (diastolic origins, on the side of the filling) exceeds a fifth of E for at
 * least 35 ms of the diastolic window.
 */
export function aorticRegurgitationInMitralGate(
  origins: CwOrigins,
  first: number,
  last: number,
  towardProbe: boolean,
  eAbs: number,
  secondsPerColumn: number,
): boolean {
  const site = CwSite.AorticRegurgitation + (towardProbe ? 1 : 0);
  const cols = origins.length;
  const wrapped = first > last && cols > 0;
  const len = wrapped ? cols - first + last + 1 : last - first + 1;
  let columns = 0;
  for (let i = 0; i < len; i++) {
    const col = wrapped ? (first + i) % cols : first + i;
    if ((origins[col]?.[site] ?? 0) > AR_IN_MITRAL_GATE * eAbs) columns++;
  }
  return columns >= Math.max(2, Math.ceil(0.035 / secondsPerColumn));
}

function median3(arr: readonly number[], i: number): number {
  const a = arr[Math.max(0, i - 1)]!;
  const b = arr[i]!;
  const c = arr[Math.min(arr.length - 1, i + 1)]!;
  return a <= b ? (b <= c ? b : a <= c ? c : a) : a <= c ? a : b <= c ? c : b;
}

/** Wrap a strip x coordinate (px) cleanly into `[0, displayWidth)`. */
function wrapXPx(xPx: number, displayWidth: number): number {
  return ((xPx % displayWidth) + displayWidth) % displayWidth;
}

/**
 * Pure strip-signal detector for Mitral E wave, A wave (omitted automatically in AF when absent),
 * and E-wave deceleration time (TD E) from the acquired PW/CW spectral strip.
 */
export function autoMeasureMitralInflow(
  strip: Float32Array,
  cols: number,
  displayCols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
  spectral: SpectralSettings,
  phaseMarks: PhaseMarks,
  modality: ImagingModality,
  _display?: Float32Array | null,
  origins: CwOrigins = [],
  selectedBeat?: number,
): AutoStripMeasureResult {
  if (modality !== 'pw' && modality !== 'cw') {
    return {
      ok: false,
      target: 'mitral-inflow',
      reason: 'wrong-modality',
      message: 'Activa Doppler pulsado (PW) sobre las puntas mitrales para medir E / A / TD.',
    };
  }
  if (cols < 16 || strip.length < cols * SPECTRAL_BINS) {
    return {
      ok: false,
      target: 'mitral-inflow',
      reason: 'incomplete-beat',
      message: 'Aún no hay suficientes datos espectrales para analizar el llenado mitral.',
    };
  }

  const pixelsPerColumn = (displayCols || cols) / cols;
  const displayWidth = cols * pixelsPerColumn;
  const spans = findSpectralBeatSpans(cols, head, stripPhase, stripBeatIndex, stripSampleTime);
  const hasExpectedA = phaseMarks.hasAWave !== false && phaseMarks.aStart < 0.96;
  const completeMaxPhase = hasExpectedA
    ? Math.min(0.97, Math.max(0.93, phaseMarks.aStart + 0.08))
    : 0.9;
  const completeSpans = spans.filter(
    (sp) =>
      (selectedBeat === undefined || sp.beatIndex === selectedBeat) &&
      sp.minPhase <= phaseMarks.mitralOpen + 0.02 &&
      sp.maxPhase >= completeMaxPhase,
  );

  if (!completeSpans.length) {
    return {
      ok: false,
      target: 'mitral-inflow',
      reason: 'incomplete-beat',
      message: 'Espera ~1 s para registrar una diástole completa en la tira Doppler.',
    };
  }

  const modal = modality === 'pw';
  const dStart = Math.max(0.25, phaseMarks.mitralOpen - 0.02);
  // In sinus rhythm keep the E-wave peak window strictly before atrial contraction so prolonged DT
  // (Grade I impaired relaxation, E < A) never captures the A wave as E.
  const eWinEnd = hasExpectedA
    ? Math.max(
        dStart + 0.08,
        Math.min(phaseMarks.aStart - 0.015, Math.max(phaseMarks.eEnd + 0.02, dStart + 0.16)),
      )
    : Math.min(0.92, Math.max(phaseMarks.eEnd + 0.04, dStart + 0.16));
  const aWinStart = hasExpectedA
    ? Math.max(dStart + 0.1, phaseMarks.aStart - 0.03)
    : Math.max(eWinEnd - 0.02, 0.85);

  // Prioritize beats whose diastolic measurement window is contiguous (cStart <= cEnd, newest first),
  // falling back to wrapped diastolic windows (cStart > cEnd) only when no contiguous window exists.
  const candidates = completeSpans
    .map((cand) => {
      let cStart = -1;
      let cEnd = -1;
      let winLen = 0;
      const totalLen = spanLength(cand, cols);
      for (let k = 0; k < totalLen; k++) {
        const c = spanColAt(cand, k, cols);
        const ph = stripPhase[c] ?? 0;
        if (ph >= dStart && ph <= 0.995) {
          if (cStart < 0) cStart = c;
          cEnd = c;
          winLen++;
        }
      }
      return { cand, cStart, cEnd, winLen, winWrapped: cStart > cEnd };
    })
    .filter((w) => w.cStart >= 0 && w.winLen >= 7)
    .sort((a, b) => Number(a.winWrapped) - Number(b.winWrapped) || b.cand.maxTimeS - a.cand.maxTimeS);

  for (const { cand, cStart, cEnd } of candidates) {
    const colAt = (i: number) => (cStart + i) % cols;

    if (modal && detectSpectralAliasing(strip, cols, cStart, cEnd, spectral)) {
      return {
        ok: false,
        target: 'mitral-inflow',
        reason: 'aliased',
        message:
          'Flujo transmitral aliaseado en PW (supera el límite de Nyquist): desplaza la línea base o cambia a Doppler continuo (CW).',
      };
    }

    const traced = autoTraceSpectralEnvelope(
      strip,
      cols,
      displayCols,
      spectral,
      (cStart + 0.5) * pixelsPerColumn,
      (cEnd + 0.5) * pixelsPerColumn,
      modal,
    );
    const spc = Math.max(1e-6, traced.secondsPerColumn);
    // Use the same sub-bin PW modal rim as the manual trace. A dip in
    // displayed STFT power can erase a small restrictive A-wave shoulder.
    const vels = traced.velocitiesMps;
    if (vels.length < 6) continue;

    const postE = Math.max(1, Math.round(0.015 / spc));
    const minDescCols = Math.max(2, Math.round(0.015 / spc));
    const aValleySkip = Math.max(1, Math.round(0.01 / spc));
    const aGap = Math.max(2, Math.round(0.02 / spc));
    const peakDropFrac = Math.min(0.45, 0.18 * Math.max(1, spc / 0.005));

    // 1. E-wave peak in early diastole
    const eEnd = vels.findIndex((_, i) => stripPhase[colAt(i)]! > eWinEnd);
    const bin = 2 * spectral.scaleMps / SPECTRAL_BINS;
    const eIdx = supportedWavePeak(vels, 0, eEnd < 0 ? vels.length - 1 : eEnd - 1, bin, peakDropFrac);
    const eAbs = eIdx < 0 ? 0 : Math.abs(vels[eIdx]!);
    if (eIdx < 0 || eAbs < 0.25) continue;
    const eVel = vels[eIdx]!;
    const towardProbe = (spectral.invert ? -eVel : eVel) >= 0;
    if (modal && !towardProbe) continue;
    const eSign = eVel >= 0 ? 1 : -1;
    if (modal && aorticRegurgitationInMitralGate(origins, cStart, cEnd, towardProbe, eAbs, traced.secondsPerColumn))
      return { ok: false, target: 'mitral-inflow', reason: 'aortic-regurgitation', message: AR_CONTAMINATES_MITRAL };
    const eXPx = (colAt(eIdx) + 0.5) * traced.pixelsPerColumn;
    const ePeakPhase = stripPhase[colAt(eIdx)] ?? dStart;

    // 2. E-wave deceleration time (linear regression over the descending limb after E peak)
    const signedRaw = vels.map((v) => v * eSign);
    const signedSm = signedRaw.map((_, i) => median3(signedRaw, i));
    // At high heart rates the initial filling wave can still be rising when atrial
    // contraction begins. Its last early column is a shoulder, not a separate E maximum.
    if (modal && hasExpectedA && phaseMarks.eEnd > phaseMarks.aStart && ePeakPhase >= phaseMarks.aStart - 0.065) {
      let trough = signedSm[eIdx]!;
      let later = trough;
      for (let i = eIdx + 1; i < signedSm.length; i++) {
        const ph = stripPhase[colAt(i)]!;
        if (ph <= phaseMarks.aStart + 0.025) trough = Math.min(trough, signedSm[i]!);
        if (ph >= phaseMarks.aStart) later = Math.max(later, signedSm[i]!);
      }
      if (signedSm[eIdx]! - trough < Math.max(0.035, 0.07 * eAbs) && later > eAbs + 2 * bin) {
        return { ok: false, target: 'mitral-inflow', reason: 'fused-waves',
          message: 'Llenado mitral con E y A fusionadas. Se ve una sola cresta y no se puede medir una relación E/A.' };
      }
    }
    let dt: AutoMitralInflowSuccess['dt'] = null;
    let descEnd = eIdx;
    let minAfterE = eAbs;
    let minAfterEIdx = eIdx;
    for (let i = eIdx + 1; i < signedSm.length; i++) {
      const v = signedSm[i]!;
      const ph = stripPhase[colAt(i)] ?? 0;
      if (v < minAfterE) {
        minAfterE = v;
        minAfterEIdx = i;
      }
      // When A starts before E has decayed, the fused A forms a plateau that neither exit below catches. The slope
      // then ends at A onset and is extrapolated to baseline (ASE). HFrEF at 88 bpm: E is still at 50 % at A onset;
      // fitting through the plateau read DT 189–218 ms, this reads 132–165 ms (truth 140).
      if (hasExpectedA && ph >= phaseMarks.aStart && i > eIdx + postE) {
        // A PW packet straddling the upslope already broadens the final
        // pre-A column. Exclude it from a short, interrupted E limb.
        descEnd = i - (modal && phaseMarks.aStart < phaseMarks.eEnd ? 2 : 1);
        break;
      }
      if (v <= 0.15 * eAbs) {
        descEnd = i;
        break;
      }
      if (
        i > eIdx + postE &&
        ((hasExpectedA && ph >= phaseMarks.aStart - 0.01 && v > minAfterE + 0.05) ||
          v > minAfterE + 0.1)
      ) {
        descEnd = minAfterEIdx;
        break;
      }
      descEnd = i;
    }
    if (descEnd - eIdx >= minDescCols) {
      const fitPts: { t: number; v: number; i: number }[] = [];
      for (let i = eIdx + 1; i <= descEnd; i++) {
        const v = Math.max(0, signedRaw[i]!);
        if (v <= 0.95 * eAbs && v >= 0.22 * eAbs) {
          fitPts.push({ t: (i - eIdx) * traced.secondsPerColumn, v, i });
        }
      }
      const usePts =
        fitPts.length >= 2
          ? fitPts
          : Array.from({ length: descEnd - eIdx }, (_, k) => {
              const idx = eIdx + 1 + k;
              return {
                t: (idx - eIdx) * traced.secondsPerColumn,
                v: Math.max(0, signedRaw[idx]!),
                i: idx,
              };
            });
      // Unconstrained OLS on the clean linear deceleration limb (0.85..0.25 of peak E) avoids tilting the entire
      // DT slope from a single-column speckle spike at eIdx, extrapolating the fitted limb directly to baseline
      // (`dtS = meanT + meanV / slope`) and falling back to peak-anchored fit on short limbs.
      const limbPts = fitPts.filter((p) => p.v <= 0.85 * eAbs && p.v >= 0.25 * eAbs);
      let slopeMpsPerS = 0;
      let dtS = 0;
      if (limbPts.length >= 4) {
        let sumT = 0,
          sumV = 0;
        for (const p of limbPts) {
          sumT += p.t;
          sumV += p.v;
        }
        const meanT = sumT / limbPts.length;
        const meanV = sumV / limbPts.length;
        let sTT = 0,
          sTV = 0;
        for (const p of limbPts) {
          const dtP = p.t - meanT;
          sTT += dtP * dtP;
          sTV += dtP * (p.v - meanV);
        }
        if (sTT > 1e-9 && -sTV / sTT > 0.18) {
          slopeMpsPerS = -sTV / sTT;
          dtS = meanT + meanV / slopeMpsPerS;
        }
      }
      if (!(slopeMpsPerS > 0.18 && dtS > 0)) {
        let num = 0;
        let den = 0;
        for (const p of usePts) {
          num += p.t * (eAbs - p.v);
          den += p.t * p.t;
        }
        slopeMpsPerS = den > 1e-9 ? num / den : 0;
        dtS = slopeMpsPerS > 0.18 ? eAbs / slopeMpsPerS : 0;
      }
      if (slopeMpsPerS > 0.18 && dtS > 0) {
        const dtMs = dtS * 1000;
        if (dtMs >= 75 && dtMs <= 1600) {
          const dropFrac = 0.45;
          const dtSlopeS = dtS * dropFrac;
          const slopeCols = dtSlopeS / Math.max(1e-6, traced.secondsPerColumn);
          const slopeXPx = wrapXPx(eXPx + slopeCols * traced.pixelsPerColumn, displayWidth);
          const slopeVelocityMps = eSign * eAbs * (1 - dropFrac);
          dt = {
            peakXPx: eXPx,
            peakVelocityMps: eVel,
            slopeXPx,
            slopeVelocityMps,
            dtMs,
          };
        }
      }
    }

    // 3. A-wave peak in late diastole — strictly signal-driven (naturally null in atrial fibrillation)
    let a: AutoMitralInflowSuccess['a'] = null;
    const aMinPhase = Math.max(aWinStart, ePeakPhase + 0.06);
    const aProminence = Math.max(0.015, 2 * bin);
    let valley = eAbs;
    let narrowCrest = -1;
    const late = signedSm.map((v, i) => {
      if (i <= eIdx + aValleySkip) return 0;
      const raw = signedRaw[i]!;
      // Evaluate prominence before updating the valley. At slow sweep the
      // median can clip a 20 ms crest. Keep the full prominence requirement
      // on the measured tip and require both shoulders above half height,
      // with two rising and two falling samples to exclude isolated spikes.
      const candidate = hasExpectedA && stripPhase[colAt(i)]! >= aMinPhase && raw - valley >= aProminence - 1e-6;
      if (
        candidate && modal && spc > 0.007 && i >= eIdx + aGap && i + 2 < signedRaw.length &&
        signedRaw[i - 2]! < signedRaw[i - 1]! && signedRaw[i - 1]! < raw &&
        raw > signedRaw[i + 1]! && signedRaw[i + 1]! > signedRaw[i + 2]! &&
        Math.min(signedRaw[i - 1]!, signedRaw[i + 1]!) >= (raw + valley) / 2 &&
        (narrowCrest < 0 || raw > signedRaw[narrowCrest]!)
      ) {
        narrowCrest = i;
      }
      const out = candidate && v - valley >= aProminence - 1e-6 ? raw : 0;
      if (v > 0) {
        valley = Math.min(valley, v);
        // At slow sweep (25 mm/s, 8–12.5 ms/col), median3 spans 25–37 ms and can clip a genuine
        // 1-column E-A V-notch. Only lower `valley` to `raw` when it is continuous (> 75% of v),
        // arrived via monotonic E-limb descent, and is followed by a multi-column A-limb ascent
        // (rejecting isolated speckle dips on flat or decaying plateaus).
        if (
          spc > 0.007 &&
          raw > 0.75 * v &&
          v > raw &&
          i >= 2 &&
          signedRaw[i - 2]! > signedRaw[i - 1]! &&
          signedRaw[i - 1]! > raw &&
          i + 2 < signedRaw.length &&
          raw < signedRaw[i + 1]! &&
          signedRaw[i + 1]! < signedRaw[i + 2]!
        ) {
          valley = Math.min(valley, raw);
        }
      }
      return out;
    });
    let aIdx = supportedWavePeak(late, eIdx + aGap, late.length - 1, bin, peakDropFrac);
    if (aIdx < 0 && spc > 0.007) {
      // At slow sweep (25 mm/s, 8–12.5 ms/col) a narrow restrictive sinus A-wave tip above
      // valley + aProminence can span only 2 columns (~17–25 ms), which zeros out its real
      // shoulders in `late`. Require >= 2 consecutive prominent columns and verify shoulder
      // support on the continuous `signedRaw` curve.
      let bestVal = 0;
      for (let i = Math.max(1, eIdx + aGap); i < late.length - 1; i++) {
        if (!(late[i]! > 0)) continue;
        if (!(late[i - 1]! > 0 || late[i + 1]! > 0)) continue;
        const v = Math.abs(signedRaw[i]!);
        const support = Math.min(Math.abs(signedRaw[i - 1]!), Math.abs(signedRaw[i + 1]!));
        if (support <= 0 || v - support > Math.max(3 * bin, peakDropFrac * v)) continue;
        if (v > bestVal) {
          bestVal = v;
          aIdx = i;
        }
      }
    }
    if (aIdx < 0) aIdx = narrowCrest;
    if (aIdx < 0 && modal && hasExpectedA && spc > 0.007 && phaseMarks.aStart < phaseMarks.eEnd) {
      // At slow sweep, broadening on the descending E limb can hide the
      // E–A notch at the rim. Require a resolved rise in the acquired mode
      // across two columns and a supported turn back down. The caliper
      // still reads the traced rim in that same column.
      const mode = signedRaw.map((v, i) =>
        v > 0 ? eSign * denseBandVelocity(strip, colAt(i), spectral, eSign, 0) : 0,
      );
      for (let i = eIdx + aGap; i + 2 < mode.length; i++) {
        const phase = stripPhase[colAt(i)]!;
        if (phase < phaseMarks.aStart || phase > phaseMarks.aEnd) continue;
        const low = mode[i - 2]!, left = mode[i - 1]!, peak = mode[i]!, right = mode[i + 1]!;
        // The mode is quantized. Round the half-height support down by at most half a bin.
        if (
          low > 0 && low < left && left < peak && peak >= right && right > mode[i + 2]! &&
          peak - low >= aProminence && Math.min(left, right) >= (peak + low - bin) / 2 &&
          signedRaw[i]! > signedRaw[i - 2]! && (aIdx < 0 || peak > mode[aIdx]!)
        ) aIdx = i;
      }
    }
    if (aIdx >= 0 && signedRaw[aIdx]! >= 0.2)
      a = { xPx: (colAt(aIdx) + 0.5) * traced.pixelsPerColumn, velocityMps: vels[aIdx]! };

    return {
      ok: true,
      target: 'mitral-inflow',
      beatIndex: cand.beatIndex,
      e: { xPx: eXPx, velocityMps: eVel },
      a,
      dt,
    };
  }

  return {
    ok: false,
    target: 'mitral-inflow',
    reason: 'no-signal',
    message: 'No se detectó onda E mitral clara; revisa que el gate PW esté en las puntas mitrales.',
  };
}

/**
 * Share of the first dome's peak that bounds the run whose centre is the RVOT acceleration peak.
 * 0.80 keeps the dome-centre timing invariant (≤ 10 ms) to ±6 % speckle bumps on the plateau.
 */
const RVOT_DOME_FRACTION = 0.8;

/**
 * Pure strip-signal detector for Pulmonary Acceleration Time (TAc pulmonar) and RVOT VTI on PW.
 * Measures from systolic ejection onset to peak pulmonary outflow velocity (< 105 ms supports PH).
 */
export function autoMeasureRvotAt(
  strip: Float32Array,
  cols: number,
  displayCols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
  spectral: SpectralSettings,
  phaseMarks: PhaseMarks,
  modality: ImagingModality,
): AutoStripMeasureResult {
  if (modality !== 'pw') {
    return {
      ok: false,
      target: 'rvot-at',
      reason: 'wrong-modality',
      message: 'Activa Doppler pulsado (PW) en el TSVD / válvula pulmonar para medir el TAc pulmonar.',
    };
  }
  const traced = autoTraceBestSystolicBeat(
    strip,
    cols,
    displayCols,
    head,
    stripPhase,
    stripBeatIndex,
    stripSampleTime,
    spectral,
    phaseMarks,
    'pw-outer',
  );
  if (!traced.ok) {
    return {
      ok: false,
      target: 'rvot-at',
      reason:
        traced.reason === 'incomplete-beat'
          ? 'incomplete-beat'
          : traced.reason === 'aliased'
            ? 'aliased'
            : 'no-signal',
      message: traced.message,
    };
  }
  const raw = traced.velocitiesMps;
  if (raw.length < 6) {
    return {
      ok: false,
      target: 'rvot-at',
      reason: 'no-signal',
      message: 'Flujo pulmonar demasiado breve o débil para determinar el tiempo de aceleración.',
    };
  }

  const dtMs = Math.max(0.5, traced.secondsPerColumn * 1000);
  const absRaw = raw.map(Math.abs);
  // Scale median and triangular smoothing radii in physical milliseconds so HIGH-tier strips
  // (~2.3 ms/col) get the same ~15 ms despeckling and ~28 ms dome smoothing as LOW-tier strips
  // (~6.25 ms/col) without being split by 2–4 column vertical PW speckle dropouts.
  const medR = Math.max(1, Math.round(7 / dtMs));
  const med = absRaw.map((_, i) => {
    if (medR === 1) return median3(absRaw, i);
    const win: number[] = [];
    for (let d = -medR; d <= medR; d++) {
      win.push(absRaw[Math.max(0, Math.min(absRaw.length - 1, i + d))]!);
    }
    win.sort((a, b) => a - b);
    return win[medR]!;
  });
  const smR = Math.max(2, Math.round(14 / dtMs));
  const sm = med.map((_, i) => {
    let wSum = 0;
    let vSum = 0;
    for (let d = -smR; d <= smR; d++) {
      const w = smR + 1 - Math.abs(d);
      const j = Math.max(0, Math.min(med.length - 1, i + d));
      wSum += w;
      vSum += w * med[j]!;
    }
    return vSum / wSum;
  });

  let maxSm = 0;
  for (let i = 0; i < sm.length; i++) {
    if (sm[i]! > maxSm) maxSm = sm[i]!;
  }
  const minFallCols = Math.max(2, Math.round(12 / dtMs));
  // Pick the initial systolic acceleration peak (avoids jumping to a late second shoulder in PH flying-W envelopes)
  let peakIdx = 0;
  for (let i = 1; i < sm.length; i++) {
    if (sm[i]! > sm[peakIdx]!) peakIdx = i;
    if (
      sm[peakIdx]! >= 0.96 * maxSm &&
      i >= peakIdx + minFallCols &&
      sm[i]! < sm[peakIdx]! * 0.95
    ) {
      break;
    }
  }
  // The ejection is a rounded dome and its plateau carries speckle, so the first maximum lands anywhere on the plateau
  // (AS and MVP read < 105 ms on every beat at the high tier). The peak is the dome's apex: the weighted centre of the
  // contiguous run around that first peak where the envelope holds RVOT_DOME_FRACTION of it.
  const domeFloor = RVOT_DOME_FRACTION * sm[peakIdx]!;
  let domeStart = peakIdx;
  let domeEnd = peakIdx;
  while (domeStart > 0 && sm[domeStart - 1]! >= domeFloor) domeStart--;
  while (domeEnd < sm.length - 1 && sm[domeEnd + 1]! >= domeFloor) domeEnd++;
  let domeWeight = 0;
  let domeMoment = 0;
  for (let i = domeStart; i <= domeEnd; i++) {
    domeWeight += sm[i]! - domeFloor;
    domeMoment += (sm[i]! - domeFloor) * i;
  }
  const peakPos = domeWeight > 0 ? domeMoment / domeWeight : peakIdx;
  if (domeWeight > 0) peakIdx = Math.round(peakPos);
  const peakAbs = med[peakIdx]!;
  if (peakAbs < 0.17) {
    return {
      ok: false,
      target: 'rvot-at',
      reason: 'no-signal',
      message: 'No se detectó señal de flujo pulmonar clara; verifica que el gate PW esté en el TSVD.',
    };
  }

  const onsetThr = Math.max(0.08, 0.14 * peakAbs);
  const maxGapCols = Math.max(2, Math.round(18 / dtMs));
  // Walk backward from the dome apex down the rising systolic limb, bridging brief PW speckle
  // dropouts (<= 18 ms) without jumping across wider baseline gaps to pre-ejection clicks/clutter.
  let onsetIdx = peakIdx;
  let belowRun = 0;
  for (let i = peakIdx - 1; i >= 0; i--) {
    if (med[i]! >= onsetThr) {
      onsetIdx = i;
      belowRun = 0;
    } else {
      belowRun++;
      if (belowRun > maxGapCols) break;
    }
  }
  const onsetPos =
    onsetIdx > 0 && med[onsetIdx]! > med[onsetIdx - 1]!
      ? onsetIdx - (med[onsetIdx]! - onsetThr) / (med[onsetIdx]! - med[onsetIdx - 1]!)
      : onsetIdx;
  const atMs = (peakPos - onsetPos) * traced.secondsPerColumn * 1000;
  if (!(atMs >= 30 && atMs <= 260)) {
    return {
      ok: false,
      target: 'rvot-at',
      reason: 'no-signal',
      message: 'No se pudo identificar un pico de aceleración pulmonar fisiológico en la tira PW.',
    };
  }

  const startCol = Math.floor(traced.x0 / traced.pixelsPerColumn);
  const peakSign = raw.reduce((s, v) => s + v, 0) < 0 ? -1 : 1;
  // Place the peak marker on the local outer modal apex rather than the box-smoothed average
  // (`sm[peakIdx]`), which sagged 10–12 cm/s inside the visual tip on narrow PH/HFrEF peaks.
  const localPeakAbs = Math.max(
    med[peakIdx]!,
    Math.abs(raw[peakIdx]!),
    Math.abs(raw[Math.max(0, peakIdx - 1)] ?? 0),
    Math.abs(raw[Math.min(raw.length - 1, peakIdx + 1)] ?? 0),
  );
  const displayWidth = cols * traced.pixelsPerColumn;
  return {
    ok: true,
    target: 'rvot-at',
    beatIndex: traced.beatIndex,
    onsetXPx: wrapXPx((startCol + onsetPos + 0.5) * traced.pixelsPerColumn, displayWidth),
    peakXPx: wrapXPx((startCol + peakPos + 0.5) * traced.pixelsPerColumn, displayWidth),
    peakVelocityMps: peakSign * localPeakAbs,
    atMs,
    vtiCm: traced.vtiCm,
  };
}

/** Pure strip-signal detector for peak holosystolic tricuspid regurgitation velocity (TR Vmax) on CW. */
export function autoMeasureTrVmax(
  strip: Float32Array,
  cols: number,
  displayCols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
  spectral: SpectralSettings,
  phaseMarks: PhaseMarks,
  modality: ImagingModality,
  _display?: Float32Array | null,
  origins?: CwOrigins,
): AutoStripMeasureResult {
  if (modality !== 'cw') {
    return {
      ok: false,
      target: 'tr-vmax',
      reason: 'wrong-modality',
      message: 'Activa Doppler continuo (CW) sobre la válvula tricúspide para medir Vmax IT.',
    };
  }
  const traced = autoTraceBestSystolicBeat(
    strip,
    cols,
    displayCols,
    head,
    stripPhase,
    stripBeatIndex,
    stripSampleTime,
    spectral,
    phaseMarks,
    false,
    'holosystolic',
  );
  if (!traced.ok) {
    return {
      ok: false,
      target: 'tr-vmax',
      reason: traced.reason === 'incomplete-beat' ? 'incomplete-beat' : 'no-signal',
      message: traced.message,
    };
  }
  let peakIdx = 0;
  let peakAbs = 0;
  for (let i = 0; i < traced.velocitiesMps.length; i++) {
    const av = Math.abs(traced.velocitiesMps[i]!);
    if (av > peakAbs) {
      peakAbs = av;
      peakIdx = i;
    }
  }
  if (peakAbs < 0.8) {
    return {
      ok: false,
      target: 'tr-vmax',
      reason: 'no-signal',
      message: 'No se detectó un chorro sistólico de IT suficiente en la tira CW.',
    };
  }
  const start = Math.floor(traced.x0 / traced.pixelsPerColumn);
  if (origins) {
    const { vMin, vMax } = spectralRange(spectral);
    const resolution = (vMax - vMin) / SPECTRAL_BINS;
    let nearPeak = 0,
      located = 0,
      confirmed = 0,
      crestSupported = false;
    let body = 0,
      validBody = 0;
    for (const [i, v] of traced.velocitiesMps.entries()) {
      const col = (start + i) % cols,
        speed = Math.abs(v);
      const phase = stripPhase[col]!;
      const direction = (spectral.invert ? -v : v) < 0 ? 0 : 1;
      const source = origins[col];
      const alignedSpeed = source?.[CwSite.AlignedTricuspid + direction] ?? 0;
      const supported = alignedSpeed >= 0.78 * speed && speed >= 0.8 * alignedSpeed;
      if (phase >= phaseMarks.ejectionStart && phase <= phaseMarks.ejectionEnd) {
        body++;
        if (speed > spectral.wallFilterMps && supported) validBody++;
      }
      if (speed < 0.8 * peakAbs) continue;
      nearPeak++;
      if ((source?.[CwSite.Tricuspid + direction] ?? 0) >= 0.78 * speed) located++;
      if (supported && (v > 0 ? vMax - v : v - vMin) > resolution) {
        confirmed++;
        if (speed >= peakAbs - 1.5 * resolution) crestSupported = true;
      }
    }
    if (
      !crestSupported ||
      confirmed < Math.max(3, 0.55 * nearPeak) ||
      body < 4 ||
      validBody < 0.65 * body
    )
      return {
        ok: false,
        target: 'tr-vmax',
        reason: 'no-signal',
        message:
          located >= Math.max(3, 0.55 * nearPeak) && confirmed < 0.55 * nearPeak
            ? 'El haz cruza el chorro de IT con una alineación o una cresta insuficiente. PSVD no estimable en esta ventana.'
            : 'PSVD no estimable en esta ventana. Alinea el CW con el chorro tricuspídeo en color hasta obtener una envolvente sistólica completa.',
      };
  }
  return {
    ok: true,
    target: 'tr-vmax',
    beatIndex: traced.beatIndex,
    vmax: {
      xPx: (((start + peakIdx) % cols) + 0.5) * traced.pixelsPerColumn,
      velocityMps: traced.velocitiesMps[peakIdx]!,
      peakGradientMmHg: 4 * peakAbs * peakAbs,
    },
  };
}

/**
 * For a well-resolved exponential descent, fit log pressure over at
 * least two observed half-lives. This averages the few velocity bins of spectral
 * broadening that otherwise move a single half-height crossing. Use only
 * acquired samples and their timestamps. Short, interrupted or non-
 * exponential limbs keep the measured crossing.
 */
function fittedHalfPressureTime(
  speeds: readonly number[], peak: number, end: number, time: (index: number) => number,
): number | undefined {
  const start = time(peak), vmax = speeds[peak]!;
  let n = 0, t = 0, p = 0, tt = 0, tp = 0, pp = 0;
  for (let i = peak; i <= end; i++) {
    const v = speeds[i]!;
    if (v < 0.3 * vmax) break;
    const x = time(i) - start, y = 2 * Math.log(v / vmax);
    n++;
    t += x;
    p += y;
    tt += x * x;
    tp += x * y;
    pp += y * y;
  }
  if (n < 12 || speeds[peak + n - 1]! > 0.5 * vmax) return;
  const variance = n * tt - t * t, covariance = n * tp - t * p;
  const r2 = covariance ** 2 / (variance * (n * pp - p * p));
  if (covariance < 0 && r2 >= 0.99) return -Math.LN2 * variance / covariance;
}

/**
 * Pure strip-signal detector for diastolic Aortic Regurgitation Vmax and Pressure Half-Time (PHT IAo)
 * on CW Doppler across the aortic valve / LVOT (< 200 ms supports severe AR).
 */
export function autoMeasureArPht(
  strip: Float32Array,
  cols: number,
  displayCols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
  spectral: SpectralSettings,
  phaseMarks: PhaseMarks,
  modality: ImagingModality,
  _display?: Float32Array | null,
  origins: CwOrigins = [],
): AutoStripMeasureResult {
  if (modality !== 'cw') {
    return {
      ok: false,
      target: 'ar-pht',
      reason: 'wrong-modality',
      message: 'Activa Doppler continuo (CW) sobre el chorro de IAo (A5C/A3C) para medir Vmax y PHT.',
    };
  }
  if (cols < 16 || strip.length < cols * SPECTRAL_BINS) {
    return {
      ok: false,
      target: 'ar-pht',
      reason: 'incomplete-beat',
      message: 'Aún no hay suficientes datos espectrales para analizar la diástole de IAo.',
    };
  }

  const pixelsPerColumn = (displayCols || cols) / cols;
  const displayWidth = cols * pixelsPerColumn;
  const spans = findSpectralBeatSpans(cols, head, stripPhase, stripBeatIndex, stripSampleTime);
  const dStart = Math.max(0.25, phaseMarks.ejectionEnd - 0.01);
  const completeSpans = spans.filter((sp) => sp.minPhase <= dStart + 0.03 && sp.maxPhase >= 0.88);

  if (!completeSpans.length) {
    return {
      ok: false,
      target: 'ar-pht',
      reason: 'incomplete-beat',
      message: 'Espera ~1 s en CW para registrar una diástole completa del chorro de IAo.',
    };
  }

  // Prioritize beats whose diastolic AR window is contiguous (cStart <= cEnd, newest first),
  // falling back to wrapped diastolic AR windows only when no contiguous window exists.
  const candidates = completeSpans
    .map((cand) => {
      let cStart = -1;
      let cEnd = -1;
      let winLen = 0;
      const totalLen = spanLength(cand, cols);
      for (let k = 0; k < totalLen; k++) {
        const c = spanColAt(cand, k, cols);
        const ph = stripPhase[c] ?? 0;
        if (ph >= dStart && ph <= 0.985) {
          if (cStart < 0) cStart = c;
          cEnd = c;
          winLen++;
        }
      }
      return { cand, cStart, cEnd, winLen, winWrapped: cStart > cEnd };
    })
    .filter((w) => w.cStart >= 0 && w.winLen >= 7)
    .sort((a, b) => Number(a.winWrapped) - Number(b.winWrapped) || b.cand.maxTimeS - a.cand.maxTimeS);

  for (const { cand, cStart, cEnd } of candidates) {
    const colAt = (i: number) => (cStart + i) % cols;

    const traced = autoTraceSpectralEnvelope(
      strip,
      cols,
      displayCols,
      spectral,
      (cStart + 0.5) * pixelsPerColumn,
      (cEnd + 0.5) * pixelsPerColumn,
      false,
      'bilateral-cw',
    );
    const vels = traced.velocitiesMps;
    if (vels.length < 6) continue;

    const earlyEndPhase = Math.min(0.75, dStart + 0.2);
    let peakIdx = -1;
    let peakAbs = 0;
    for (let i = 0; i < vels.length; i++) {
      const ph = stripPhase[colAt(i)] ?? 0;
      if (ph > earlyEndPhase) break;
      const av = Math.abs(vels[i]!);
      if (av > peakAbs) {
        peakAbs = av;
        peakIdx = i;
      }
    }
    if (peakIdx < 0 || peakAbs < 1.5) continue;

    const peakVel = vels[peakIdx]!;
    const sign = peakVel >= 0 ? 1 : -1;
    const side = (spectral.invert ? -sign : sign) > 0 ? 1 : 0;
    let crestColumns = 0;
    let aorticColumns = 0;
    // Confirm the source over the early diastolic crest before fitting a decline.
    // Fast mitral inflow can have the same shape and appear on the same side of the baseline.
    for (let i = 0; i < vels.length && stripPhase[colAt(i)]! <= earlyEndPhase; i++) {
      const speed = sign * vels[i]!;
      if (speed < 0.65 * peakAbs) continue;
      crestColumns++;
      const site = origins[colAt(i)];
      const ar = site?.[CwSite.AorticRegurgitation + side] ?? 0;
      const mitral = site?.[CwSite.Mitral + side] ?? 0;
      if (ar >= 0.62 * speed && ar > mitral && speed >= 0.65 * ar) aorticColumns++;
    }
    if (aorticColumns < Math.max(2, Math.ceil(0.6 * crestColumns))) {
      return { ok: false, target: 'ar-pht', reason: 'unconfirmed-aortic-regurgitation',
        message: 'El pico diastólico no corresponde con claridad al chorro de insuficiencia aórtica. Localízalo con color y repite el CW.' };
    }
    const peakXPx = (colAt(peakIdx) + 0.5) * traced.pixelsPerColumn;
    const signedRaw = vels.map((v) => v * sign);
    const signedSm = signedRaw.map((_, i) => median3(signedRaw, i));

    // Follow the *displayed* descending limb. Identifiable AR at the peak alone does
    // not distinguish a weaker crossing stream after the spectral envelope drops out.
    let soundColumns = 0;
    let supportedColumns = 0;
    for (let i = peakIdx; i < signedSm.length; i++) {
      const site = origins[colAt(i)];
      const ar = site?.[CwSite.AorticRegurgitation + side] ?? 0;
      const mitral = site?.[CwSite.Mitral + side] ?? 0;
      if (ar < 0.3 * peakAbs && signedRaw[i]! < 0.3 * peakAbs) continue;
      soundColumns++;
      if (ar > mitral && signedRaw[i]! >= 0.65 * ar && ar >= 0.62 * signedRaw[i]!) supportedColumns++;
    }
    const completeLimb = soundColumns >= 5 && supportedColumns >= 0.90 * soundColumns;
    let descEnd = peakIdx;
    let minAfter = peakAbs;
    let minAfterIdx = peakIdx;
    for (let i = peakIdx + 1; i < signedSm.length; i++) {
      const v = signedSm[i]!;
      if (v < minAfter) {
        minAfter = v;
        minAfterIdx = i;
      }
      if (v <= 0.2 * peakAbs) {
        descEnd = i;
        break;
      }
      if (i > peakIdx + 4 && v > minAfter + 0.35) {
        descEnd = minAfterIdx;
        break;
      }
      descEnd = i;
    }

    let pht: AutoArPhtSuccess['pht'] = null;
    if (completeLimb && descEnd - peakIdx >= 4) {
      const fitPts: { t: number; v: number }[] = [];
      for (let i = peakIdx + 1; i <= descEnd; i++) {
        const v = Math.max(0, signedRaw[i]!);
        if (v <= 0.96 * peakAbs && v >= 0.3 * peakAbs) {
          fitPts.push({ t: (i - peakIdx) * traced.secondsPerColumn, v });
        }
      }
      let num = 0;
      let den = 0;
      for (const p of fitPts) {
        num += p.t * (peakAbs - p.v);
        den += p.t * p.t;
      }
      const slopeMpsPerS = den > 1e-9 ? num / den : 0;
      if (slopeMpsPerS > 0.25) {
        const dtS = peakAbs / slopeMpsPerS;
        const dtMs = dtS * 1000;
        const phtMs = dtMs * PHT_FROM_DT;
        if (phtMs >= 60 && phtMs <= 1200) {
          const dropFrac = 0.35;
          const slopeCols = (dtS * dropFrac) / Math.max(1e-6, traced.secondsPerColumn);
          pht = {
            peakXPx,
            peakVelocityMps: peakVel,
            slopeXPx: wrapXPx(peakXPx + slopeCols * traced.pixelsPerColumn, displayWidth),
            slopeVelocityMps: sign * peakAbs * (1 - dropFrac),
            dtMs,
            phtMs,
          };
        }
      }
    }

    // Pressure difference is proportional to v². If the dense envelope actually
    // reaches half the peak gradient, locate the crossing before refining its time.
    // A complete, slower descent that never reaches it keeps the slope estimate above.
    if (completeLimb) {
      const half = peakAbs * Math.SQRT1_2;
      for (let i = peakIdx + 1; i + 2 < signedSm.length; i++) {
        const hi = signedSm[i - 1]!, lo = signedSm[i]!;
        if (hi <= half || lo > half || signedSm[i + 1]! > half || signedSm[i + 2]! > half) continue;
        const fraction = (hi - half) / (hi - lo);
        const start = stripSampleTime[colAt(peakIdx)]!;
        const left = stripSampleTime[colAt(i - 1)]!, right = stripSampleTime[colAt(i)]!;
        const observed = left + fraction * (right - left) - start;
        const fit = fittedHalfPressureTime(signedSm, peakIdx, descEnd, k => stripSampleTime[colAt(k)]!);
        // Require agreement with the direct crossing before refining it.
        const useFit = fit !== undefined && Math.abs(fit - observed) < 0.1 * observed;
        const phtMs = 1000 * (useFit ? fit : observed);
        if (phtMs >= 60 && phtMs <= 1200) {
          const offset = useFit ? fit / traced.secondsPerColumn : i - 1 + fraction - peakIdx;
          pht = { peakXPx, peakVelocityMps: peakVel,
            slopeXPx: wrapXPx(peakXPx + offset * traced.pixelsPerColumn, displayWidth),
            slopeVelocityMps: sign * half, phtMs, dtMs: phtMs / (1 - Math.SQRT1_2) };
        }
        break;
      }
    }

    return {
      ok: true,
      target: 'ar-pht',
      beatIndex: cand.beatIndex,
      vmax: {
        xPx: peakXPx,
        velocityMps: peakVel,
        peakGradientMmHg: 4 * peakAbs * peakAbs,
      },
      pht,
    };
  }

  return {
    ok: false,
    target: 'ar-pht',
    reason: 'no-signal',
    message: 'No se detectó un chorro diastólico de IAo claro en la tira CW.',
  };
}

/**
 * Pure strip-signal detector for Mitral Pressure Half-Time (PHT), Hatle MVA (220 / PHT),
 * and transmitral diastolic mean gradient on CW (preferred in mitral stenosis) or unaliased PW.
 */
export function autoMeasureMitralPht(
  strip: Float32Array,
  cols: number,
  displayCols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
  spectral: SpectralSettings,
  phaseMarks: PhaseMarks,
  modality: ImagingModality,
  display?: Float32Array | null,
  origins: CwOrigins = [],
): AutoStripMeasureResult {
  if (modality !== 'cw' && modality !== 'pw') {
    return {
      ok: false,
      target: 'mitral-pht',
      reason: 'wrong-modality',
      message: 'Activa Doppler continuo (CW) sobre el llenado mitral para medir PHT y gradiente medio.',
    };
  }
  const gradient = modality === 'cw' ? autoMeasureMitralGradient(strip, cols, displayCols, head,
    stripPhase, stripBeatIndex, stripSampleTime, spectral, phaseMarks, modality, display, origins) : null;
  if (gradient && !gradient.ok) return { ...gradient, target: 'mitral-pht' };
  const inflow = autoMeasureMitralInflow(
    strip,
    cols,
    displayCols,
    head,
    stripPhase,
    stripBeatIndex,
    stripSampleTime,
    spectral,
    phaseMarks,
    modality, display, origins, gradient?.beatIndex,
  );
  if (!inflow.ok) {
    return { ...inflow, target: 'mitral-pht' };
  }
  if (inflow.target !== 'mitral-inflow') {
    return {
      ok: false,
      target: 'mitral-pht',
      reason: 'no-signal',
      message: 'No se pudo medir el PHT mitral sobre la tira espectral.',
    };
  }

  const pht: AutoMitralPhtSuccess['pht'] = inflow.dt
    ? {
        ...inflow.dt,
        phtMs: inflow.dt.dtMs * PHT_FROM_DT,
        mvaCm2: 220 / Math.max(1, inflow.dt.dtMs * PHT_FROM_DT),
      }
    : null;

  return {
    ok: true,
    target: 'mitral-pht',
    beatIndex: inflow.beatIndex,
    e: inflow.e,
    ...(gradient ? {meanGradientMmHg: gradient.meanGradientMmHg} : {}),
    pht,
  };
}
