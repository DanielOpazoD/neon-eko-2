import type { AnnularDepthAt } from '@/simulator/measurements/tapseCine';
import type { ImagingModality } from '@/simulator/renderer/types';
import type { PhaseMarks } from '../protocol';
import type { AutoStripMeasureResult } from './autoMeasureStrip';
import { findMmodeBeatSpans } from './stripBeatSpans';

/**
 * Pure M-mode pixel leading-edge detector for TAPSE (tricuspid annular plane systolic excursion).
 * Tracks the blood-to-annulus leading edge moving apically from ED to ES inside the acquired M-mode strip.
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
): AutoStripMeasureResult {
  if (modality !== 'm-mode' && modality !== 'cmm') {
    return {
      ok: false,
      target: 'tapse',
      reason: 'wrong-modality',
      message: 'Activa Modo M sobre el anillo tricuspídeo lateral para medir TAPSE automáticamente.',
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
  const spans = findMmodeBeatSpans(cols, head, stripPhase, stripSampleTime);
  // TAPSE follows the right systolic excursion; severe MR may delay the LV volume minimum.
  const esPhase = phaseMarks.ejectionEnd;
  const candidates = spans
    .filter((sp) => sp.minPhase <= 0.08 && sp.maxPhase >= Math.max(0.65, esPhase + 0.15))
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

  for (const cand of candidates) {
    const edCols: number[] = [];
    const esCols: number[] = [];
    for (let c = cand.c0; c <= cand.c1; c++) {
      const ph = stripPhase[c] ?? 0;
      if (ph <= Math.min(0.09, phaseMarks.ejectionStart)) edCols.push(c);
      if (
        ph >= Math.max(phaseMarks.ejectionStart + 0.08, esPhase - 0.08) &&
        ph <= Math.min(0.58, esPhase + 0.08)
      ) {
        esCols.push(c);
      }
    }
    if (edCols.length < 2 || esCols.length < 2) continue;

    const first = edCols[0]!;
    let last = first;
    while (last + 1 <= cand.c1 && stripPhase[last + 1]! <= Math.min(0.72, esPhase + 0.055)) last++;
    const observed = annulus && Array.from({ length: last - first + 1 }, (_, x) =>
      annulus(stripSampleTime[first + x]!));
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
      last,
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
    );
    if (tracked) {
      const { ed, es } = tracked;
      return {
        ok: true,
        target: 'tapse',
        beatIndex: cand.beatIndex,
        ed: { xPx: (ed.column + 0.5) * pixelsPerColumn, depthCm: ed.depth },
        es: { xPx: (es.column + 0.5) * pixelsPerColumn, depthCm: es.depth },
        tapseCm: ed.depth - es.depth,
      };
    }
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
  last: number,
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
) {
  const width = last - first + 1,
    height = bottom - top + 1;
  if (width < 6) return null;
  const radius = Math.max(1, Math.round(0.13 / spacing));
  const edge = new Float32Array(height * width);
  const above = new Float32Array(height * width);
  const sum = new Float64Array(samples + 1);
  const depth = (k: number) => (top + k + 0.5) * spacing;
  for (let x = 0; x < width; x++) {
    const c = first + x;
    for (let s = 0; s < samples; s++) {
      const j = s * cols;
      sum[s + 1] =
        sum[s]! + (grey[j + Math.max(first, c - 1)]! + grey[j + c]! + grey[j + Math.min(last, c + 1)]!) / 3;
    }
    const avg = (a: number, b: number) => {
      const lo = Math.max(0, a),
        hi = Math.min(samples, b);
      return (sum[hi]! - sum[lo]!) / Math.max(1, hi - lo);
    };
    for (let k = 0; k < height; k++) {
      const s = top + k;
      const aboveMean = avg(s - 2 * radius, s + 1);
      above[x * height + k] = aboveMean;
      edge[x * height + k] = avg(s, s + 2 * radius + 1) - aboveMean;
    }
  }
  // Subtract stationary interfaces (pericardium, chest wall) before tracking.
  const stationary = new Float32Array(height);
  for (let k = 0; k < height; k++) {
    const samplesAtDepth = [];
    for (let x = 0; x < width; x += Math.max(1, Math.floor(width / 16)))
      samplesAtDepth.push(edge[x * height + k]!);
    samplesAtDepth.sort((a, b) => a - b);
    stationary[k] = 0.7 * Math.max(0, samplesAtDepth[Math.floor(samplesAtDepth.length / 5)]!);
  }
  let cineDepth: number[] | undefined;
  if (reference) {
    const offset = leadingEdgeOffset(edge, above, stationary, height, spacing, top, reference);
    cineDepth = reference.map((r) => r + offset);
    edSeed = cineDepth[0]!;
    esSeed = cineDepth[width - 1]!;
  }
  const parents = new Int16Array(width * height);
  let previous = new Float64Array(height),
    next = new Float64Array(height);
  for (let k = 0; k < height; k++)
    previous[k] =
      Math.abs(depth(k) - edSeed) <= 0.45
        ? edge[k]! - stationary[k]! - 85 * Math.abs(depth(k) - edSeed)
        : -Infinity;
  for (let x = 1; x < width; x++) {
    const c = first + x;
    const reach = Math.max(1, Math.ceil((0.04 + 22 * (time[c]! - time[c - 1]!)) / spacing));
    const progress = Math.max(0, Math.min(1, (phase[c]! - 0.04) / Math.max(0.1, ejectionEnd - 0.08)));
    const guide = cineDepth?.[x] ?? edSeed + ((esSeed - edSeed) * (1 - Math.cos(Math.PI * progress))) / 2;
    for (let k = 0; k < height; k++) {
      let best = -Infinity,
        parent = k;
      for (let j = Math.max(0, k - reach); j <= Math.min(height - 1, k + reach); j++) {
        const value = previous[j]! - 25 * spacing * Math.abs(k - j);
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
            edge[x * height + k]! -
            stationary[k]! -
            (cineDepth ? 55 : 25) * Math.abs(depth(k) - guide);
    }
    [previous, next] = [next, previous];
  }
  let k = -1,
    best = -Infinity;
  for (let j = 0; j < height; j++) {
    const delta = Math.abs(depth(j) - esSeed),
      score = previous[j]! - 180 * delta;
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
  let ed = -1,
    es = -1;
  for (let x = 0; x < width; x++) {
    const k = path[x]!,
      ph = phase[first + x]!;
    const contrast = edge[x * height + k]!;
    if (contrast < 5 || (requireMovingEdge && contrast - stationary[k]! < 5)) continue;
    supported++;
    if (ph <= ejectionStart && depth(k) - edSeed > 0.24) continue;
    if (Math.abs(k - path[Math.max(0, x - 1)]!) > 2 || Math.abs(k - path[Math.min(width - 1, x + 1)]!) > 2)
      continue;
    if (ph <= ejectionStart && (ed < 0 || k > path[ed]!)) ed = x;
    if (ph >= ejectionStart && (es < 0 || k < path[es]!)) es = x;
  }
  if (ed < 0 || es <= ed || (requireMovingEdge && supported < width * 0.4)) return null;
  const excursion = (path[ed]! - path[es]!) * spacing;
  if (excursion < 0.15 || excursion > 3.8) return null;
  return {
    ed: { column: first + ed, depth: depth(path[ed]!) },
    es: { column: first + es, depth: depth(path[es]!) },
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
) {
  const rows = reference.map((r) => Math.round(r / spacing - top - 0.5));
  const bloodVals: number[] = [];
  const bgHi = Math.min(height - 1, Math.max(2, Math.floor(0.8 / spacing)));
  const xStep = Math.max(1, Math.floor(rows.length / 12));
  for (let x = 0; x < rows.length; x += xStep) {
    for (let k = 0; k <= bgHi; k += 2) bloodVals.push(above[x * height + k]!);
  }
  bloodVals.sort((a, b) => a - b);
  const bloodFloor = bloodVals.length ? bloodVals[Math.floor(bloodVals.length * 0.25)]! : 25;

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
