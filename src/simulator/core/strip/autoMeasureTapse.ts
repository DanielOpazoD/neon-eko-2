import type { AnnularDepthAt } from '@/simulator/measurements/tapseCine';
import type { ImagingModality } from '@/simulator/renderer/types';
import type { PhaseMarks } from '../protocol';
import type {
  AutoStripMeasureFailure,
  AutoTapseReview,
  AutoTapseSuccess,
} from './autoMeasureStrip';
import { findMmodeBeatSpans, spanColAt, spanLength } from './stripBeatSpans';

export type { AutoTapseReview };
export type AutoTapseSuccessResult = AutoTapseSuccess;
export type AutoTapseResult = AutoTapseSuccess | AutoStripMeasureFailure;

interface EvaluatedBeat {
  beatIndex: number;
  ed: { column: number; depth: number };
  es: { column: number; depth: number };
  tapseCm: number;
  score: number;
  reliable: boolean;
  ambiguous: boolean;
  wrapped: boolean;
}

/**
 * Pure M-mode pixel leading-edge detector for TAPSE (tricuspid annular plane systolic excursion).
 * Selects one measured beat by trajectory quality and, when available,
 * agreement across clean beats in the acquired M-mode strip.
 */
export function autoMeasureTapse(
  grey: Uint8ClampedArray,
  samples: number,
  cols: number,
  displayCols: number,
  head: number,
  depthCm: number,
  hintDepthCm: number,
  stripPhase: Float32Array,
  stripSampleTime: Float64Array,
  phaseMarks: PhaseMarks,
  modality: ImagingModality,
  annulus?: AnnularDepthAt,
  stripBeatIndex?: Uint32Array,
): AutoTapseResult {
  if (modality !== 'm-mode' && modality !== 'cmm') {
    return {
      ok: false,
      target: 'tapse',
      reason: 'wrong-modality',
      message: 'Activa Modo M sobre el anillo tricuspídeo lateral para medir TAPSE automáticamente.',
    };
  }
  if (!(depthCm > 0) || !Number.isFinite(depthCm)) {
    return {
      ok: false,
      target: 'tapse',
      reason: 'no-signal',
      message: 'Profundidad de Modo M inválida para medir TAPSE.',
    };
  }
  if (cols < 16 || samples < 32 || grey.length < samples * cols) {
    return {
      ok: false,
      target: 'tapse',
      reason: 'incomplete-beat',
      message: 'Aún no hay suficientes columnas en Modo M para analizar un latido completo.',
    };
  }

  const pixelsPerColumn = (displayCols || cols) / cols;
  const spans = findMmodeBeatSpans(cols, head, stripPhase, stripSampleTime, stripBeatIndex);
  // TAPSE follows the right systolic excursion; severe MR may delay the LV volume minimum.
  const esPhase = phaseMarks.ejectionEnd;
  const esEndPhase = Math.min(0.72, esPhase + 0.055);
  const candidates = spans
    .filter((sp) => sp.minPhase <= 0.08 && sp.maxPhase >= Math.min(0.72, esPhase + 0.015))
    .sort((a, b) => b.maxTimeS - a.maxTimeS);

  if (!candidates.length) {
    return {
      ok: false,
      target: 'tapse',
      reason: 'incomplete-beat',
      message: 'Espera ~1 s en Modo M para registrar un ciclo completo del anillo tricuspídeo.',
    };
  }

  const sampleCm = depthCm / samples;
  const fallbackHint = hintDepthCm >= 5 && hintDepthCm <= depthCm - 0.8 ? hintDepthCm : depthCm * 0.72;
  let hadValidBand = false;
  const evaluated: EvaluatedBeat[] = [];

  for (let idx = 0; idx < candidates.length; idx++) {
    const cand = candidates[idx]!;
    const candLen = spanLength(cand, cols);
    const edCols: number[] = [];
    const esCols: number[] = [];
    let firstOffset = -1;
    for (let off = 0; off < candLen; off++) {
      const c = spanColAt(cand, off, cols);
      const ph = stripPhase[c] ?? 0;
      if (ph <= Math.min(0.09, phaseMarks.ejectionStart)) {
        if (firstOffset < 0) firstOffset = off;
        edCols.push(c);
      }
      if (
        ph >= Math.max(phaseMarks.ejectionStart + 0.08, esPhase - 0.08) &&
        ph <= Math.min(0.58, esPhase + 0.08)
      ) {
        esCols.push(c);
      }
    }
    if (edCols.length < 2 || esCols.length < 2 || firstOffset < 0) continue;

    // The first M pulse can precede the first B frame of this acquisition.
    // Start inside the overlapping ED window instead of throwing out an
    // otherwise complete guide or extrapolating through the cursor move.
    if (annulus?.offsetCm) {
      const overlap = edCols.findIndex((c) => annulus(stripSampleTime[c]!) !== undefined);
      if (overlap > 0 && overlap < edCols.length - 1) firstOffset += overlap;
    }
    const first = spanColAt(cand, firstOffset, cols);
    let trackWidth = 1;
    while (
      firstOffset + trackWidth < candLen &&
      stripPhase[spanColAt(cand, firstOffset + trackWidth, cols)]! <= esEndPhase
    ) {
      trackWidth++;
    }
    const observed =
      annulus &&
      Array.from({ length: trackWidth }, (_, x) => annulus(stripSampleTime[(first + x) % cols]!));
    const hingeInBounds =
      observed !== undefined &&
      observed.length > 0 &&
      observed.every(
        (r): r is number =>
          r !== undefined && Number.isFinite(r) && r >= 3.0 && r <= depthCm - 0.4,
      );
    const hinge =
      hingeInBounds && observed[0]! >= 5 && observed[0]! <= depthCm - 0.6
        ? observed
        : undefined;

    // Prefer co-acquired B-mode cine ED depth over a potentially stale manual gateDepthCm (e.g. 9.0 cm).
    let cineEdHint: number | undefined;
    if (annulus) {
      const edSamples: number[] = [];
      for (const c of edCols) {
        const d = annulus(stripSampleTime[c]!);
        if (d !== undefined && Number.isFinite(d) && d >= 5 && d <= depthCm - 0.6) edSamples.push(d);
      }
      if (edSamples.length > 0) {
        edSamples.sort((a, b) => a - b);
        cineEdHint = edSamples[Math.floor(edSamples.length / 2)]!;
      } else if (hinge) {
        cineEdHint = hinge[0]!;
      }
    }
    const validHint =
      cineEdHint !== undefined && cineEdHint >= 5 && cineEdHint <= depthCm - 0.6
        ? cineEdHint
        : fallbackHint;
    const rTopCm = Math.max(3.0, validHint - 3.9);
    const rBotCm = Math.min(depthCm - 0.4, validHint + 0.7);
    const sTop = Math.max(2, Math.floor(rTopCm / sampleCm));
    const sBot = Math.min(samples - 3, Math.ceil(rBotCm / sampleCm));
    if (sBot - sTop < 20) continue;
    hadValidBand = true;

    const seeds = annularBandSeeds(grey, cols, sTop, sBot, sampleCm, validHint, rTopCm, edCols, esCols);
    // A continuous hinge on the co-acquired B-mode cine can guide a dim M-line.
    // Both calipers still have to land on a moving echo in the actual M-mode strip.
    const start = seeds ?? (hinge && [hinge[0]!, hinge[hinge.length - 1]!] as const);
    if (!start) continue;
    const tracked = trackAnnularEdge(
      grey,
      samples,
      cols,
      first,
      trackWidth,
      sTop,
      sBot,
      sampleCm,
      start[0],
      start[1],
      stripPhase,
      stripSampleTime,
      phaseMarks.ejectionStart,
      esPhase,
      hinge,
      !seeds,
      annulus?.offsetCm,
    );
    if (tracked) {
      const recencyBonus = Math.max(0, 1.5 - idx * 0.5);
      const fullCycleBonus = cand.maxPhase >= 0.7 ? 2 : 0;
      const wrapped = first + trackWidth > cols || tracked.ed.column > tracked.es.column;
      evaluated.push({
        beatIndex: cand.beatIndex,
        ed: tracked.ed,
        es: tracked.es,
        tapseCm: tracked.excursion,
        score: tracked.score + recencyBonus + fullCycleBonus,
        reliable: tracked.reliable,
        ambiguous: tracked.ambiguous,
        wrapped,
      });
    }
  }

  if (evaluated.length > 0) {
    // Prefer contiguous ED->ES windows (ed.xPx < es.xPx) ahead of wrapped beats, falling back to
    // circularly wrapped beats only when no contiguous beat is present (e.g. 100 mm/s sweep).
    evaluated.sort((a, b) => Number(a.wrapped) - Number(b.wrapped) || b.score - a.score);
    let best = evaluated[0]!;
    const reliable = evaluated.filter((b) => b.reliable);
    const beatSpreadCm =
      reliable.length >= 2
        ? Math.max(...reliable.map((b) => b.tapseCm)) - Math.min(...reliable.map((b) => b.tapseCm))
        : undefined;
    const discrepant = beatSpreadCm !== undefined && beatSpreadCm > 0.15;
    // A different M-mode pulse budget can change edge contrast enough to
    // reorder otherwise clean beats. When at least three agree, select a
    // measured median excursion. Preserve score order for ties and never
    // suppress a discrepancy or replace an ambiguous trajectory.
    if (best.reliable && !best.ambiguous && !discrepant) {
      const clean = reliable.filter((b) => !b.ambiguous && b.wrapped === best.wrapped);
      if (clean.length >= 3) {
        const sorted = clean.map((b) => b.tapseCm).sort((a, b) => a - b);
        const lo = sorted[(sorted.length - 1) >> 1]!;
        const hi = sorted[sorted.length >> 1]!;
        best = clean.find((b) => b.tapseCm >= lo && b.tapseCm <= hi)!;
      }
    }
    const review: AutoTapseReview | undefined =
      discrepant
        ? {
            needsReview: true,
            reason: 'beat-discrepancy',
            beatSpreadCm,
            message: `Discrepancia entre latidos (${beatSpreadCm.toFixed(2)} cm): verifica la alineación del cursor Modo M sobre el anillo tricuspídeo lateral.`,
          }
        : best.ambiguous
          ? {
              needsReview: true,
              reason: 'ambiguous-trajectory',
              ...(beatSpreadCm !== undefined ? { beatSpreadCm } : {}),
              message: 'Trayectoria anular ambigua o excéntrica: revisa la posición del cursor Modo M y los cáliperes TD/TS.',
            }
          : undefined;
    return {
      ok: true,
      target: 'tapse',
      beatIndex: best.beatIndex,
      ed: { xPx: (best.ed.column + 0.5) * pixelsPerColumn, depthCm: best.ed.depth },
      es: { xPx: (best.es.column + 0.5) * pixelsPerColumn, depthCm: best.es.depth },
      tapseCm: best.tapseCm,
      ...(review ? { review } : {}),
    };
  }

  if (!hadValidBand && candidates.length > 0) {
    const rTopCheck = Math.max(3.0, fallbackHint - 3.9);
    const rBotCheck = Math.min(depthCm - 0.4, fallbackHint + 0.7);
    if (Math.min(samples - 3, Math.ceil(rBotCheck / sampleCm)) - Math.max(2, Math.floor(rTopCheck / sampleCm)) < 20) {
      return {
        ok: false,
        target: 'tapse',
        reason: 'no-signal',
        message: 'La profundidad actual recorta el anillo tricuspídeo. Aumenta la profundidad.',
      };
    }
  }

  return {
    ok: false,
    target: 'tapse',
    reason: 'no-signal',
    message:
      'No se identificó la excursión del anillo tricuspídeo en la tira M; alinea el cursor con TAPSE M.',
  };
}

/** Peak estimates from the ED and ES profiles when the annular band is bright enough. */
function annularBandSeeds(
  grey: Uint8ClampedArray, cols: number, sTop: number, sBot: number, sampleCm: number,
  validHint: number, rTopCm: number, edCols: number[], esCols: number[],
): [number, number] | null {
  const nS = sBot - sTop + 1;
  const profEd = new Float64Array(nS);
  const profEs = new Float64Array(nS);
  for (let k = 0; k < nS; k++) {
    const s = sTop + k;
    let sumEd = 0;
    for (const c of edCols) sumEd += grey[s * cols + c] ?? 0;
    profEd[k] = sumEd / edCols.length;
    let sumEs = 0;
    for (const c of esCols) sumEs += grey[s * cols + c] ?? 0;
    profEs[k] = sumEs / esCols.length;
  }

  const rad = Math.max(2, Math.round(0.12 / sampleCm));
  const smEd = new Float64Array(nS);
  const smEs = new Float64Array(nS);
  for (let k = 0; k < nS; k++) {
    const a = Math.max(0, k - rad);
    const b = Math.min(nS - 1, k + rad);
    let s1 = 0;
    let s2 = 0;
    for (let j = a; j <= b; j++) {
      s1 += profEd[j]!;
      s2 += profEs[j]!;
    }
    const inv = 1 / (b - a + 1);
    smEd[k] = s1 * inv;
    smEs[k] = s2 * inv;
  }

  const bgLo = 0;
  const bgHi = Math.min(nS - 1, Math.max(2, Math.floor(0.55 / sampleCm)));
  let bgSum = 0;
  for (let k = bgLo; k <= bgHi; k++) bgSum += Math.min(smEd[k]!, smEs[k]!);
  const bloodFloor = bgSum / (bgHi - bgLo + 1);
  const edgeThr = Math.max(58, bloodFloor + 16);

  const edLo = Math.max(0, Math.floor((validHint - 0.65 - rTopCm) / sampleCm));
  const edHi = Math.min(nS - 1, Math.ceil((validHint + 0.35 - rTopCm) / sampleCm));
  let bestEdPeakK = -1;
  let bestEdScore = -Infinity;
  for (let k = edLo; k <= edHi; k++) {
    const r = (sTop + k + 0.5) * sampleCm;
    const drop = Math.max(0, smEd[k]! - smEs[k]!);
    const score = smEd[k]! * 0.65 + drop * 1.4 - Math.abs(r - validHint) * 18;
    if (score > bestEdScore) {
      bestEdScore = score;
      bestEdPeakK = k;
    }
  }
  if (bestEdPeakK < 0 || smEd[bestEdPeakK]! < edgeThr - 4) return null;
  let edLeadK = bestEdPeakK;
  const edLeadMin = Math.max(edLo, bestEdPeakK - Math.round(0.45 / sampleCm));
  for (let j = bestEdPeakK - 1; j >= edLeadMin; j--) {
    if (smEd[j]! >= edgeThr) edLeadK = j;
    else break;
  }
  const bestEdK = Math.round(0.5 * (edLeadK + bestEdPeakK));
  const edCm = (sTop + bestEdK + 0.5) * sampleCm;

  const esLo = Math.max(0, Math.floor((edCm - 3.65 - rTopCm) / sampleCm));
  const esHi = Math.min(nS - 1, Math.ceil((edCm - 0.2 - rTopCm) / sampleCm));
  let bestEsK = -1;
  for (let k = esLo; k <= esHi; k++) {
    const rise = smEs[k]! - smEd[k]!;
    if (smEs[k]! >= edgeThr && rise >= 6) {
      let peakK = k;
      const crestHi = Math.min(esHi, k + Math.round(0.3 / sampleCm));
      for (let j = k + 1; j <= crestHi; j++) {
        if (smEs[j]! > smEs[peakK]!) peakK = j;
      }
      bestEsK = Math.round(0.5 * (k + peakK));
      break;
    }
  }
  if (bestEsK < 0) return null;
  const esCm = (sTop + bestEsK + 0.5) * sampleCm;
  return [edCm, esCm];
}

/** Trace a single continuous blood-to-tissue interface across the observed M-mode columns. */
function trackAnnularEdge(
  grey: Uint8ClampedArray,
  samples: number,
  cols: number,
  first: number,
  width: number,
  top: number,
  bottom: number,
  spacing: number,
  edSeed: number,
  esSeed: number,
  phase: Float32Array,
  time: Float64Array,
  ejectionStart: number,
  ejectionEnd: number,
  reference: number[] | undefined,
  requireMovingEdge: boolean,
  offsetCm?: AnnularDepthAt['offsetCm'],
) {
  const height = bottom - top + 1;
  if (width < 6) return null;
  const colAt = (x: number) => (first + x) % cols;
  // When the cine supplies both radial and lateral insertion coordinates
  // resolve the fine fibrous edge over a pulse instead of a wall-sized band.
  const registered = Boolean(reference && offsetCm);
  const radius = Math.max(1, Math.round((registered ? 0.07 : 0.13) / spacing));
  const edge = new Float32Array(height * width);
  const above = new Float32Array(height * width);
  const sum = new Float64Array(samples + 1);
  const depth = (k: number) => (top + k + 0.5) * spacing;
  for (let x = 0; x < width; x++) {
    const cPrev = colAt(Math.max(0, x - 1));
    const c = colAt(x);
    const cNext = colAt(Math.min(width - 1, x + 1));
    for (let s = 0; s < samples; s++) {
      const j = s * cols;
      sum[s + 1] = sum[s]! + (grey[j + cPrev]! + grey[j + c]! + grey[j + cNext]!) / 3;
    }
    const avg = (a: number, b: number) => {
      const lo = Math.max(0, a),
        hi = Math.min(samples, b);
      return (sum[hi]! - sum[lo]!) / Math.max(1, hi - lo);
    };
    for (let k = 0; k < height; k++) {
      const s = top + k;
      const aboveMean = avg(s - 2 * radius, s);
      above[x * height + k] = aboveMean;
      edge[x * height + k] = avg(s, s + 2 * radius) - aboveMean;
    }
  }
  // Subtract stationary interfaces (pericardium, chest wall) before tracking.
  const stationaryWeight = 0.7;
  const stationary = new Float32Array(height);
  for (let k = 0; k < height; k++) {
    const samplesAtDepth = [];
    for (let x = 0; x < width; x += Math.max(1, Math.floor(width / 16)))
      samplesAtDepth.push(edge[x * height + k]!);
    samplesAtDepth.sort((a, b) => a - b);
    stationary[k] = stationaryWeight * Math.max(0, samplesAtDepth[Math.floor(samplesAtDepth.length / 5)]!);
  }
  const bloodVals: number[] = [];
  const axialNoise: number[] = [];
  const bgHi = Math.min(height - 1, Math.max(2, Math.floor(0.8 / spacing)));
  const xStep = Math.max(1, Math.floor(width / 12));
  for (let x = 0; x < width; x += xStep) {
    for (let k = 0; k <= bgHi; k += 2) bloodVals.push(above[x * height + k]!);
    // Adjacent samples are closer than a pulse width. Their typical
    // difference estimates high-frequency noise in this search window.
    const c = colAt(x);
    for (let j = top; j < bottom; j += 3)
      axialNoise.push(Math.abs(grey[(j + 1) * cols + c]! - grey[j * cols + c]!));
  }
  axialNoise.sort((a, b) => a - b);
  const motionFloor = Math.max(5, axialNoise[axialNoise.length >> 1]!);
  bloodVals.sort((a, b) => a - b);
  const bloodFloor = bloodVals.length ? bloodVals[Math.floor(bloodVals.length * 0.25)]! : 25;
  const leadScore = (x: number, row: number) => {
    const g = edge[x * height + row]! - stationary[row]!;
    if (g <= 0) return Math.max(-20, g);
    const excessAbove = Math.max(0, above[x * height + row]! - (bloodFloor + 18));
    const darkWeight = Math.max(0.25, 1 - excessAbove / 80);
    return Math.min(65, g) * darkWeight;
  };
  const ambiguityCm = 0.22;
  const offAxisCm = 0.36;
  let discordantEs = false;
  let cineDepth: number[] | undefined;
  if (reference) {
    const offset = leadingEdgeOffset(edge, above, stationary, height, spacing, top, reference, bloodFloor);
    cineDepth = reference.map((r) => r + offset);
    // A deeper stationary reflector can hide the moving hinge. Only extend
    // the terminal constraint when the M-mode seed is both too deep at ES
    // and short on excursion. A common offset of the two edges cancels.
    const minDepth = Math.min(...cineDepth);
    const cineExcursion = cineDepth[0]! - minDepth;
    discordantEs = !requireMovingEdge && esSeed - minDepth > ambiguityCm &&
      cineExcursion - (edSeed - esSeed) > ambiguityCm;
    edSeed = cineDepth[0]!;
    esSeed = cineDepth[width - 1]!;
  }
  const terminalWeight = 180;
  const parents = new Int16Array(width * height);
  let previous = new Float64Array(height),
    next = new Float64Array(height);
  for (let k = 0; k < height; k++)
    previous[k] =
      Math.abs(depth(k) - edSeed) <= 0.45
        ? leadScore(0, k) - 85 * Math.abs(depth(k) - edSeed)
        : -Infinity;
  for (let x = 1; x < width; x++) {
    const c = colAt(x);
    const cPrev = colAt(x - 1);
    const reach = Math.max(1, Math.ceil((0.04 + 22 * Math.max(0, time[c]! - time[cPrev]!)) / spacing));
    const progress = Math.max(0, Math.min(1, (phase[c]! - 0.04) / Math.max(0.1, ejectionEnd - 0.08)));
    const guide = cineDepth?.[x] ?? edSeed + ((esSeed - edSeed) * (1 - Math.cos(Math.PI * progress))) / 2;
    const endWeight = discordantEs && phase[c]! >= ejectionEnd - 0.08 ? terminalWeight : 0;
    const inEjection = phase[c]! >= ejectionStart && phase[c]! <= ejectionEnd;
    for (let k = 0; k < height; k++) {
      let best = -Infinity,
        parent = k;
      for (let j = Math.max(0, k - reach); j <= Math.min(height - 1, k + reach); j++) {
        const movePenalty = inEjection && k > j ? 65 : 25;
        const value = previous[j]! - movePenalty * spacing * Math.abs(k - j);
        if (value > best) {
          best = value;
          parent = j;
        }
      }
      parents[x * height + k] = parent;
      // Within isovolumic contraction the annulus can enter the band, but a deeper
      // stationary reflector on the atrial side is a different interface.
      next[k] =
        (phase[c]! < ejectionStart && depth(k) - edSeed > 0.27) ||
        (cineDepth && Math.abs(depth(k) - guide) > 0.46)
          ? -Infinity
          : best +
            leadScore(x, k) -
            (cineDepth ? (registered ? 240 : 65) + endWeight : 25) * Math.abs(depth(k) - guide);
    }
    [previous, next] = [next, previous];
  }
  let k = -1,
    best = -Infinity;
  for (let j = 0; j < height; j++) {
    const delta = Math.abs(depth(j) - esSeed),
      score = previous[j]! - terminalWeight * delta;
    if (delta <= 0.45 && score > best) {
      k = j;
      best = score;
    }
  }
  if (k < 0) return null;
  const path = new Int16Array(width);
  for (let x = width - 1; x >= 0; x--) {
    path[x] = k;
    k = parents[x * height + k]!;
  }
  let supported = 0;
  let moving = 0;
  let gap = 0,
    longestGap = 0;
  let leadSum = 0,
    excessJumpCm = 0,
    backstepCm = 0;
  let ed = -1,
    es = -1;
  for (let x = 0; x < width; x++) {
    const c = colAt(x);
    const row = path[x]!,
      ph = phase[c]!;
    const contrast = edge[x * height + row]!;
    leadSum += leadScore(x, row);
    if (x > 0) {
      const stepCm = Math.abs(row - path[x - 1]!) * spacing;
      const dt = Math.max(0.004, time[c]! - time[colAt(x - 1)]!);
      const physStep = 0.06 + 18 * dt;
      if (stepCm > physStep) excessJumpCm += stepCm - physStep;
      if (ph >= ejectionStart && ph <= ejectionEnd && row > path[x - 1]!) {
        backstepCm += (row - path[x - 1]!) * spacing;
      }
    }
    // The partial suppression above is useful for scoring a dim edge, but
    // residual static interfaces must never corroborate a moving cine guide.
    if (contrast - stationary[row]! / stationaryWeight >= motionFloor) moving++;
    if (contrast < 5 || (requireMovingEdge && contrast - stationary[row]! < 5)) {
      gap++;
      if (gap > longestGap) longestGap = gap;
      continue;
    }
    gap = 0;
    supported++;
    if (ph <= ejectionStart && depth(row) - edSeed > 0.24) continue;
    if (ph > ejectionEnd + 0.015 && cineDepth && cineDepth[x]! - depth(row) > 0.22) continue;
    if (
      Math.abs(row - path[Math.max(0, x - 1)]!) > 2 ||
      Math.abs(row - path[Math.min(width - 1, x + 1)]!) > 2
    ) {
      continue;
    }
    if (ph <= ejectionStart && (ed < 0 || row > path[ed]!)) ed = x;
    if (ph >= ejectionStart && (es < 0 || row < path[es]!)) es = x;
  }
  if (reference && moving < width / 3) return null;
  if (offsetCm && cineDepth) {
    // The wall, leaflet and fibrous ring can all supply a positive edge.
    // Require the two extrema to be the *same* interface: estimate their
    // common offset from the moving insertion in the acquired B-mode cine.
    // Search the local M-mode profiles jointly, before declaring dropout.
    const colsEd: number[] = [], colsEs: number[] = [];
    for (let x = 0; x < width; x++) {
      const p = phase[colAt(x)]!;
      if (p <= ejectionStart) colsEd.push(x);
      if (p >= ejectionEnd - 0.08) colsEs.push(x);
    }
    const extrema = (indices: number[], target: number) => {
      const peaks = [];
      for (let j = 1; j < height - 1; j++) {
        const delta = depth(j) - target;
        if (Math.abs(delta) > 0.32) continue;
        let xBest = -1, merit = -Infinity;
        for (const x of indices) {
          const miss = Math.abs(cineDepth![x]! - target);
          if (miss > 0.14 || Math.abs(j - path[x]!) * spacing > 0.30) continue;
          // Score the actual pulse at the candidate column. The three-column
          // mean used to follow motion may cancel a weak, briefly visible edge.
          const c = colAt(x);
          const s = top + j;
          const half = Math.min(2 * radius, s, samples - s);
          let rise = 0;
          for (let n = 0; n < half; n++) {
            rise += grey[(s + n) * cols + c]! - grey[(s - n - 1) * cols + c]!;
          }
          const contrast = rise / half - stationary[j]!;
          if (contrast < 5) continue;
          const value = Math.min(110, contrast) - 110 * miss - 60 * Math.abs(delta);
          if (value > merit) {
            merit = value;
            xBest = x;
          }
        }
        if (xBest >= 0) peaks.push({ x: xBest, j, merit, delta });
      }
      return peaks;
    };
    // A hinge travelling across the pencil by more than its full acceptance
    // width presents different parts of the insertion at ED and ES. A single
    // offset from the B-mode centroid can then truncate the M-mode stroke.
    // Re-centre each end on the strongest nearby blood-facing steps, with
    // the same pulse width as the tracker. Require repeat support so one
    // bright column cannot substitute a leaflet or a wall for the hinge.
    const offsets = [...colsEd, ...colsEs]
      .map((x) => offsetCm(time[colAt(x)]!))
      .filter((d): d is number => d !== undefined);
    const lateralTravel = offsets.length > 1 ? Math.max(...offsets) - Math.min(...offsets) : 0;
    const endDepth = (indices: number[], systolic: boolean) => {
      const depths = indices.map((x) => cineDepth[x]!);
      const target = systolic ? Math.min(...depths) : Math.max(...depths);
      if (lateralTravel <= 2 * offAxisCm) return target;
      const peaks: number[] = [];
      for (const x of indices) {
        const row = path[x]!, base = x * height;
        let peak = row;
        for (let j = Math.max(0, row - 2 * radius); j <= Math.min(height - 1, row + 2 * radius); j++) {
          if (edge[base + j]! > edge[base + peak]!) peak = j;
        }
        const contrast = edge[base + peak]! - stationary[peak]! / stationaryWeight;
        if (contrast >= motionFloor && Math.abs(depth(peak) - target) <= ambiguityCm) {
          peaks.push(depth(peak));
        }
      }
      if (peaks.length < 3) return target;
      peaks.sort((a, b) => (systolic ? a - b : b - a));
      return peaks[1]!;
    };
    const diastole = extrema(colsEd, endDepth(colsEd, false));
    const systole = extrema(colsEs, endDepth(colsEs, true));
    let maxScore = -Infinity;
    let edRow = -1, esRow = -1;
    for (const a of diastole) for (const b of systole) {
      // An adjacent reflector can be brighter off axis. Only refine the
      // tracked path if both offsets agree within one axial edge window.
      const mismatch = Math.abs(a.delta - b.delta);
      if (mismatch > 2 * radius * spacing) continue;
      const score = a.merit + b.merit - 240 * mismatch;
      if (score > maxScore) {
        maxScore = score;
        ed = a.x;
        es = b.x;
        edRow = a.j;
        esRow = b.j;
      }
    }
    if (edRow >= 0) {
      path[ed] = edRow;
      path[es] = esRow;
    }
  }
  if (ed < 0 || es <= ed || (requireMovingEdge && supported < width * 0.4)) return null;
  const excursion = (path[ed]! - path[es]!) * spacing;
  if (excursion < 0.15 || excursion > 3.8) return null;

  const supportRatio = supported / width;
  const meanLead = leadSum / width;
  const minEndLead = Math.min(leadScore(ed, path[ed]!), leadScore(es, path[es]!));
  let cineRmsCm: number | undefined;
  let cineExcDiffCm: number | undefined;
  if (cineDepth) {
    let sqErr = 0;
    let cineEd = -Infinity,
      cineEs = Infinity;
    for (let x = 0; x < width; x++) {
      const d = depth(path[x]!);
      const g = cineDepth[x]!;
      sqErr += (d - g) * (d - g);
      if (phase[colAt(x)]! <= ejectionStart && g > cineEd) cineEd = g;
      if (phase[colAt(x)]! >= ejectionStart && g < cineEs) cineEs = g;
    }
    cineRmsCm = Math.sqrt(sqErr / width);
    if (Number.isFinite(cineEd) && Number.isFinite(cineEs)) {
      cineExcDiffCm = Math.abs(excursion - Math.max(0, cineEd - cineEs));
    }
  }
  const clippedEnd =
    path[ed]! <= 1 || path[ed]! >= height - 2 || path[es]! <= 1 || path[es]! >= height - 2 ||
    Math.abs(depth(path[0]!) - edSeed) >= 0.4 || Math.abs(depth(path[width - 1]!) - esSeed) >= 0.4 ||
    (cineDepth !== undefined &&
      (Math.abs(depth(path[ed]!) - cineDepth[ed]!) >= 0.38 || Math.abs(depth(path[es]!) - cineDepth[es]!) >= 0.38));

  const edDriftCm = Math.abs(depth(path[ed]!) - depth(path[0]!));
  const score =
    supportRatio * 30 + Math.min(35, Math.max(0, meanLead)) * 0.4 + Math.min(30, Math.max(0, minEndLead)) * 0.7 -
    longestGap * 0.8 - excessJumpCm * 50 - backstepCm * 45 - edDriftCm * 35 - (clippedEnd ? 25 : 0) -
    (cineRmsCm !== undefined ? cineRmsCm * 45 + (cineExcDiffCm ?? 0) * 35 : 0);

  const endpointCollapse = minEndLead < 5 || (minEndLead < 10 && minEndLead < 0.3 * meanLead);
  const reliable = supportRatio >= 0.7 && !clippedEnd && !endpointCollapse;
  const offAxis = offsetCm && Math.max(
    Math.abs(offsetCm(time[colAt(ed)]!) ?? 0),
    Math.abs(offsetCm(time[colAt(es)]!) ?? 0),
  ) > offAxisCm;
  const ambiguous = offAxis ||
    supportRatio < 0.72 || endpointCollapse || clippedEnd || backstepCm >= 0.2 ||
    (cineExcDiffCm !== undefined && (cineExcDiffCm > ambiguityCm || (cineRmsCm ?? 0) > ambiguityCm));

  return {
    ed: { column: colAt(ed), depth: depth(path[ed]!) },
    es: { column: colAt(es), depth: depth(path[es]!) },
    excursion,
    score,
    reliable,
    ambiguous,
  };
}

/** Find the consistent bright blood-to-annulus edge near the observed insertion. A fixed
 * offset represents the separation of the B-mode hinge centre and the M-mode leading edge.
 * Positive blood-to-tissue transitions are weighted by dark-blood precedence immediately above
 * so the caliper locks onto the inner blood-to-annulus edge rather than deeper RA/pericardial echoes. */
function leadingEdgeOffset(
  edge: Float32Array,
  above: Float32Array,
  stationary: Float32Array,
  height: number,
  spacing: number,
  top: number,
  reference: number[],
  bloodFloor: number,
) {
  const rows = reference.map((r) => Math.round(r / spacing - top - 0.5));
  let bestScore = -Infinity,
    offset = 0;
  for (let d = -Math.ceil(0.45 / spacing); d <= Math.ceil(0.16 / spacing); d++) {
    let score = 0;
    for (let x = 0; x < rows.length; x++) {
      const k = rows[x]! + d;
      if (k < 0 || k >= height) continue;
      const g = edge[x * height + k]! - stationary[k]!;
      if (g > 0) {
        const excessAbove = Math.max(0, above[x * height + k]! - (bloodFloor + 18));
        const darkWeight = Math.max(0.25, 1 - excessAbove / 80);
        score += Math.min(65, g) * darkWeight;
      } else {
        score += Math.max(-15, g);
      }
    }
    score = score / rows.length - 8 * Math.abs(d * spacing + 0.08);
    if (score > bestScore) {
      bestScore = score;
      offset = d;
    }
  }
  return offset * spacing;
}
