import {
  AI_CLASS_LA,
  AI_CLASS_LV,
  AI_CLASS_MYO,
  AI_INPUT_SIZE,
  type AiViewClass,
} from './aiConstants';

export const FLOW_INPUT_SIZE = 96;
const S = FLOW_INPUT_SIZE;
const S2 = S * S;
const NUM_SEGMENTS = 6;
const SUB_PER_SEG = 6;
// Half a frame at 20 samples/RR. A missed closure requires another beat.
export const AVC_PHASE_TOLERANCE = 0.025;
export const STRAIN_LAYER = 'mid-miocárdico' as const;
export const STRAIN_KNOTS = NUM_SEGMENTS * SUB_PER_SEG + 1; // 37 knots

/** Apical views supporting 2D longitudinal speckle-tracking strain & GLS. */
export type StrainApicalView = 'a4c' | 'a2c' | 'a3c' | 'a5c';
/** Canonical apical views eligible for 16-region AHA strain and multi-view GLS. */
export type TriplaneStrainView = 'a4c' | 'a2c' | 'a3c';

export function isStrainApicalView(v: AiViewClass | null | undefined): v is StrainApicalView {
  return v === 'a4c' || v === 'a2c' || v === 'a3c' || v === 'a5c';
}

export function isTriplaneStrainView(v: string | null | undefined): v is TriplaneStrainView {
  return v === 'a4c' || v === 'a2c' || v === 'a3c';
}

/**
 * AHA regions 1..16 for the 6 longitudinal wall segments per view,
 * ordered counter-clockwise from left mitral annulus -> apex -> right mitral annulus:
 *   [0: basal-left, 1: mid-left, 2: apical-left, 3: apical-right, 4: mid-right, 5: basal-right]
 */
export const APICAL_VIEW_AHA_SEGMENTS: Readonly<Record<StrainApicalView, readonly [number, number, number, number, number, number]>> = {
  a4c: [3, 9, 14, 16, 12, 6],   // InfSept (left) -> Lat (right)
  a5c: [2, 8, 14, 16, 12, 6],   // AntSept (left) -> AntLat (right)
  a2c: [4, 10, 15, 13, 7, 1],   // Inferior (left) -> Anterior (right)
  a3c: [5, 11, 16, 14, 8, 2],   // InfLat (left) -> AntSept (right)
};

export const APICAL_SEGMENT_SHORT_LABELS: Readonly<Record<StrainApicalView, readonly [string, string, string, string, string, string]>> = {
  a4c: ['BS', 'MS', 'AS', 'AL', 'ML', 'BL'],
  a5c: ['BAS', 'MAS', 'AS', 'AL', 'ML', 'BL'],
  a2c: ['BI', 'MI', 'AI', 'AA', 'MA', 'BA'],
  a3c: ['BIL', 'MIL', 'AL', 'AS', 'MAS', 'BAS'],
};

export interface KnotPt {
  x: number;
  y: number;
}

/**
 * Relax bending energy along the arch. A symmetric fourth difference damps a
 * pixel-scale zigzag without shrinking a smoothly curving wall. Both hinges and
 * the apex remain material landmarks. Use the preceding pass on both sides.
 */
export function smoothArch(
  knots: readonly KnotPt[],
  passes: number,
  allowed?: (p: KnotPt) => boolean,
): KnotPt[] {
  let pts = knots.slice();
  for (let pass = 0; pass < passes; pass++) {
    const curvature = pts.map((p, i) => {
      if (!i || i === pts.length - 1) return { x: 0, y: 0 };
      const left = pts[i - 1]!, right = pts[i + 1]!;
      return { x: left.x + right.x - 2 * p.x, y: left.y + right.y - 2 * p.y };
    });
    pts = pts.map((p, i) => {
      if (!i || i === pts.length - 1 || i === (STRAIN_KNOTS - 1) / 2) return p;
      const a = curvature[i - 1]!, b = curvature[i]!, c = curvature[i + 1]!;
      const next = {
        x: p.x + (2 * b.x - a.x - c.x) / 16,
        y: p.y + (2 * b.y - a.y - c.y) / 16,
      };
      return allowed && !allowed(next) ? p : next;
    });
  }
  return pts;
}

export interface BeatStrainResult {
  view: StrainApicalView;
  /** Aortic valve closure of this beat, in RR fractions. */
  ejectionEnd: number;
  layer: typeof STRAIN_LAYER;
  /** Global longitudinal strain at AVC (%) — negative in normal contraction (e.g. -20.5%). */
  glsPct: number;
  /** End-systolic strain at AVC (%) per segment, retaining the legacy field name (6 segments ordered left-base -> apex -> right-base). */
  segmentPeakPct: [number, number, number, number, number, number];
  /** Live strain (%) per segment at each tracked frame index `t`. */
  segmentCurvesPct: [number[], number[], number[], number[], number[], number[]];
  /** Global strain curve (%) across tracked frames. */
  glsCurvePct: number[];
  /** Acquired phases, with the closing ED frame unwrapped into the next RR. */
  phases: number[];
  /** 37 mid-myocardial Lagrangian knots in normalized [0, 1] crop space at each frame. */
  knotsByFrame: KnotPt[][];
  /** Nearest acquired frame to AVC (legacy field name), independent of curve minima. */
  peakFrameIdx: number;
  /** AHA IDs 1..16 corresponding to `segmentPeakPct[0..5]`. */
  ahaIds: readonly [number, number, number, number, number, number];
  /** Short clinical wall labels for the 6 segments. */
  segmentLabels: readonly [string, string, string, string, string, string];
  /** Tracking quality confidence in [0, 1]. */
  confidence: number;
}

/**
 * Extract 37 physically arc-length-spaced mid-myocardial knots along the U-shaped LV wall purely from a
 * pixel-only MobileEchoUNet 128×128 mask (`LV` + `MYO` + `LA`), pinning the apex strictly at knot 18 and
 * snapping to nearby LV myocardium where the mask resolves the wall. Strictly left-right
 * mirror-symmetric under `invertLR`.
 * Returns the unregularized seeds in the segmentation mask's pixel coordinates.
 */
export function extractLvWallSeeds128(mask128: Uint8Array, aspectX = 1): KnotPt[] | null {
  const M = AI_INPUT_SIZE; // 128
  if (mask128.length < M * M) return null;
  const ax = Number.isFinite(aspectX) && aspectX > 0.25 && aspectX < 4 ? aspectX : 1;

  // 1. Locate LV cavity vertical extent and horizontal span per row
  let yMin = M;
  let yMax = -1;
  let lvCount = 0;
  const rowXL = new Int16Array(M).fill(-1);
  const rowXR = new Int16Array(M).fill(-1);
  for (let y = 0; y < M; y++) {
    const row = y * M;
    let bestLen = 0;
    let bestL = -1;
    let bestR = -1;
    let curL = -1;
    for (let x = 0; x <= M; x++) {
      const isLv = x < M && mask128[row + x] === AI_CLASS_LV;
      if (isLv) {
        if (curL < 0) curL = x;
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
        lvCount++;
      } else if (curL >= 0) {
        const len = x - curL;
        if (len > bestLen) {
          bestLen = len;
          bestL = curL;
          bestR = x - 1;
        } else if (len === bestLen) {
          // A papillary cut can split a row equally. Keep both outer edges
          // so the selected wall is independent of scan direction.
          bestR = x - 1;
        }
        curL = -1;
      }
    }
    if (bestLen >= 3) {
      rowXL[y] = bestL;
      rowXR[y] = bestR;
    }
  }
  const height = yMax - yMin;
  if (lvCount < 60 || height < 14) return null;

  // Strict contiguous MYO thickness directly touching the LV endocardium along dir (-1 left, +1 right)
  const myoThickDir = (xEdge: number, y: number, dir: -1 | 1): number => {
    const row = y * M;
    let t = 0;
    for (let k = 1; k <= 16; k++) {
      const xx = xEdge + dir * k;
      if (xx < 0 || xx >= M) break;
      if (mask128[row + xx] === AI_CLASS_MYO) t = k;
      else break;
    }
    return t;
  };

  // Mid-inner myocardial offset (~42% transmural depth, strictly clamped inside [1.0, thick - 0.5]
  // so knots sit squarely inside LV myocardium without leaking into LV cavity, lung, or pericardium)
  const transmuralOff = (thick: number): number =>
    thick <= 1 ? 1.0 : Math.min(thick - 0.5, Math.max(1.3, 0.45 + thick * 0.42));

  const touchesLaBelow = (x: number, y: number): boolean => {
    const xi = Math.max(0, Math.min(M - 1, Math.round(x)));
    for (let dy = 0; dy <= 1; dy++) {
      const yy = y + dy;
      if (yy < 0 || yy >= M) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const xx = xi + dx;
        if (xx >= 0 && xx < M && mask128[yy * M + xx] === AI_CLASS_LA) return true;
      }
    }
    return false;
  };

  // 2. Build left and right muscular walls independently from yDome downward to each side's true muscular base
  const yDome = yMin + Math.max(4, Math.round(height * 0.18));
  const yBasalCheck = yMin + Math.round(height * 0.74);

  interface RawSideRow {
    y: number;
    xEdge: number;
    xMid: number;
    thick: number;
  }

  const extractSideWall = (dir: -1 | 1): KnotPt[] => {
    const rows: RawSideRow[] = [];
    for (let y = yDome; y <= yMax; y++) {
      const xL = rowXL[y]!;
      const xR = rowXR[y]!;
      if (xL < 0 || xR - xL < 3) continue;
      const xEdge = dir === -1 ? xL : xR;
      const thick = myoThickDir(xEdge, y, dir);
      const xMid =
        thick > 0
          ? Math.max(1, Math.min(M - 2, xEdge + dir * transmuralOff(thick)))
          : Math.max(1, Math.min(M - 2, xEdge + dir * 0.6));
      rows.push({ y, xEdge, xMid, thick });
    }

    // Trim tail below bottommost contiguous solid myocardium (thick >= 2) to exclude LVOT, aortic root & LA
    let endIdx = rows.length - 1;
    while (endIdx >= 0 && rows[endIdx]!.thick < 2) endIdx--;
    if (endIdx < 3) return [];

    // Strip basal inward mitral-leaflet hooks (sharp inward horizontal bend in bottom 26% of LV)
    let trimmedEarly = false;
    for (let i = 1; i <= endIdx; i++) {
      const cur = rows[i]!;
      if (cur.y < yBasalCheck) continue;
      const prev = rows[i - 1]!;
      const inwardStep = dir === -1 ? cur.xEdge - prev.xEdge : prev.xEdge - cur.xEdge;
      if (inwardStep >= 2.5) {
        endIdx = i - 1;
        trimmedEarly = true;
        break;
      }
      if (i >= 3) {
        const prev3 = rows[i - 3]!;
        const dy3 = Math.max(1, cur.y - prev3.y);
        const inward3 = dir === -1 ? cur.xEdge - prev3.xEdge : prev3.xEdge - cur.xEdge;
        if (inward3 / dy3 >= 0.78) {
          endIdx = i - 2;
          trimmedEarly = true;
          break;
        }
      }
      // Stop right above rows whose myocardial midpoint sits directly over LA (mitral leaflet hinge / LA wall)
      if (touchesLaBelow(cur.xMid, cur.y)) {
        endIdx = i - 1;
        trimmedEarly = true;
        break;
      }
    }

    // Re-strip any trailing thin/dropout rows exposed by hook/LA trim
    while (endIdx >= 0 && rows[endIdx]!.thick < 2) endIdx--;
    if (endIdx < 3) return [];

    // Distinguish mitral-annulus termination (LA sits beneath THIS side's own basal quadrant, never crossing
    // cavity center into the opposite wall's atrium) from LVOT/aortic-root termination (A3C/A5C anteroseptum).
    const tip = rows[endIdx]!;
    const lvSpan = rowXL[tip.y]! >= 0 && rowXR[tip.y]! >= 0 ? rowXR[tip.y]! - rowXL[tip.y]! : 16;
    const inwardBound = Math.round(tip.xEdge - dir * Math.max(3, Math.round(lvSpan * 0.35)));
    const outerBound = Math.round(tip.xMid);
    const xSearchMin = Math.max(0, Math.min(inwardBound, outerBound));
    const xSearchMax = Math.min(M - 1, Math.max(inwardBound, outerBound));
    let hasLaUnderneath = false;
    for (let dy = 1; dy <= 7 && !hasLaUnderneath; dy++) {
      const yy = tip.y + dy;
      if (yy >= M) break;
      for (let xx = xSearchMin; xx <= xSearchMax; xx++) {
        if (mask128[yy * M + xx] === AI_CLASS_LA) {
          hasLaUnderneath = true;
          break;
        }
      }
    }
    if (!hasLaUnderneath) {
      // LVOT / aortic root side (A3C/A5C anteroseptum): step 3 rows above fibrous aortic-root collar
      endIdx = Math.max(2, endIdx - 3);
      while (endIdx > 2 && rows[endIdx]!.thick === 0) endIdx--;
    } else if (!trimmedEarly && tip.y >= yMax - 1) {
      // Wall ran all the way to yMax without a valve/LA gap: inset 1 px off fibrous mitral annulus
      endIdx = Math.max(2, endIdx - 1);
    }

    // Emit from base (endIdx) upward to yDome (0)
    const pts: KnotPt[] = [];
    for (let i = endIdx; i >= 0; i--) {
      const r = rows[i]!;
      pts.push({ x: r.xMid, y: r.y });
    }
    return pts;
  };

  const leftWall = extractSideWall(-1);
  const rightWall = extractSideWall(1);
  if (leftWall.length < 4 || rightWall.length < 4) return null;

  // 3. Radial curved apical dome sweep from upper-LV pivot (strictly mirror-symmetric, zero blood-pool chord!)
  const cyDome = Math.min(yMax - 2, yMin + Math.max(5, Math.round(height * 0.24)));
  let cxSum = 0;
  let cxCnt = 0;
  for (let y = Math.max(yMin, cyDome - 1); y <= Math.min(yMax, cyDome + 1); y++) {
    if (rowXL[y]! >= 0 && rowXR[y]! >= 0) {
      cxSum += 0.5 * (rowXL[y]! + rowXR[y]!);
      cxCnt++;
    }
  }
  const leftTop = leftWall[leftWall.length - 1]!;
  const rightTop = rightWall[rightWall.length - 1]!;
  const cxDome = cxCnt > 0 ? cxSum / cxCnt : 0.5 * (leftTop.x + rightTop.x);

  const sampleDomeRay = (phi: number): KnotPt | null => {
    const ux = Math.sin(phi);
    const uy = -Math.cos(phi);
    const maxR = Math.max(24, height * 0.65);
    let rMyoIn = -1;
    let rMyoOut = -1;
    let seenLv = false;
    let gapAfterLv = 0;
    for (let r = 0.5; r <= maxR; r += 0.5) {
      const sx = cxDome + ux * r;
      const sy = cyDome + uy * r;
      const ix = Math.round(sx);
      const iy = Math.round(sy);
      if (ix < 1 || ix >= M - 1 || iy < 1 || iy >= M - 1) break;
      // A vertical ray midway between columns must see the same wall after
      // mirroring. Require MYO on both sides of that subpixel crown.
      let cls = mask128[iy * M + ix]!;
      if (sx === ix - 0.5) {
        const left = mask128[iy * M + ix - 1]!;
        if (left === AI_CLASS_LV || cls === AI_CLASS_MYO) cls = left;
      }
      if (rMyoIn < 0) {
        if (cls === AI_CLASS_LV) {
          seenLv = true;
          gapAfterLv = 0;
        } else if (cls === AI_CLASS_MYO) {
          rMyoIn = r;
          rMyoOut = r;
        } else if (seenLv) {
          gapAfterLv++;
          if (gapAfterLv > 2) break;
        }
      } else {
        if (cls === AI_CLASS_MYO) {
          rMyoOut = r;
        } else {
          break;
        }
      }
    }
    if (rMyoIn < 0) return null;
    const thick = rMyoOut - rMyoIn + 0.5;
    const rMid = rMyoIn + Math.min(Math.max(0.35, thick * 0.42), Math.max(0.35, thick - 0.5));
    return {
      x: Math.max(1, Math.min(M - 2, cxDome + ux * rMid)),
      y: Math.max(1, Math.min(M - 2, cyDome + uy * rMid)),
    };
  };

  // Angle relative to straight up (-pi/2): negative = left, 0 = apex crown, positive = right
  const rawPhiL = Math.atan2(leftTop.x - cxDome, -(leftTop.y - cyDome));
  const rawPhiR = Math.atan2(rightTop.x - cxDome, -(rightTop.y - cyDome));
  const phiL = Math.max(-Math.PI * 0.85, Math.min(-0.18, rawPhiL));
  const phiR = Math.min(Math.PI * 0.85, Math.max(0.18, rawPhiR));

  const N_DOME = 8;
  const leftDome: KnotPt[] = [];
  for (let i = 1; i < N_DOME; i++) {
    const pt = sampleDomeRay(phiL * (1 - i / N_DOME));
    if (pt) leftDome.push(pt);
  }
  const rightDome: KnotPt[] = [];
  for (let i = 1; i < N_DOME; i++) {
    const pt = sampleDomeRay(phiR * (i / N_DOME));
    if (pt) rightDome.push(pt);
  }

  let apexPt = sampleDomeRay(0);
  if (!apexPt) {
    let apThick = 0;
    const axI = Math.max(0, Math.min(M - 1, Math.round(cxDome)));
    for (let k = 1; k <= 12 && yMin - k >= 0; k++) {
      if (mask128[(yMin - k) * M + axI] === AI_CLASS_MYO) apThick = k;
      else if (apThick > 0) break;
    }
    apexPt = {
      x: cxDome,
      y: Math.max(1, yMin - (apThick > 0 ? transmuralOff(apThick) : 1.0)),
    };
  }

  // Gentle 1-pass smoothing (preserves convex apical curvature without shrinking into LV cavity)
  const smoothHalf = (pts: KnotPt[]): KnotPt[] => {
    if (pts.length <= 2) return pts.map((p) => ({ x: p.x, y: p.y }));
    const next = pts.map((p) => ({ x: p.x, y: p.y }));
    for (let i = 1; i < pts.length - 1; i++) {
      next[i]!.x = 0.25 * pts[i - 1]!.x + 0.5 * pts[i]!.x + 0.25 * pts[i + 1]!.x;
      next[i]!.y = 0.25 * pts[i - 1]!.y + 0.5 * pts[i]!.y + 0.25 * pts[i + 1]!.y;
    }
    return next;
  };

  // Resample each half independently by physical arc-length in 128×128 space so knot 18 lands strictly on apex
  const resampleHalf128 = (raw: KnotPt[], nPts: number): KnotPt[] | null => {
    const poly = smoothHalf(raw);
    const cumLen = new Float64Array(poly.length);
    for (let i = 1; i < poly.length; i++) {
      cumLen[i] =
        cumLen[i - 1]! +
        Math.hypot((poly[i]!.x - poly[i - 1]!.x) * ax, poly[i]!.y - poly[i - 1]!.y);
    }
    const totalLen = cumLen[poly.length - 1]!;
    if (totalLen < 10) return null;
    const out: KnotPt[] = [];
    let segIdx = 0;
    for (let k = 0; k < nPts; k++) {
      const target = (k / (nPts - 1)) * totalLen;
      while (segIdx < poly.length - 2 && cumLen[segIdx + 1]! < target) segIdx++;
      const s0 = cumLen[segIdx]!;
      const s1 = cumLen[segIdx + 1]!;
      const t = s1 > s0 ? Math.max(0, Math.min(1, (target - s0) / (s1 - s0))) : 0;
      out.push({
        x: poly[segIdx]!.x * (1 - t) + poly[segIdx + 1]!.x * t,
        y: poly[segIdx]!.y * (1 - t) + poly[segIdx + 1]!.y * t,
      });
    }
    return out;
  };

  const halfN = (STRAIN_KNOTS + 1) / 2; // 19 (0..18 left->apex, 18..36 apex->right)
  const left128 = resampleHalf128([...leftWall, ...leftDome, apexPt], halfN);
  const right128 = resampleHalf128([apexPt, ...rightDome, ...rightWall.slice().reverse()], halfN);
  if (!left128 || !right128) return null;
  const full128 = [...left128, ...right128.slice(1)];

  // 4. Mirror-symmetric myocardial snap safety net (keeps every knot strictly on AI_CLASS_MYO if within 3 px)
  const snapToMyo128 = (pt: KnotPt): KnotPt => {
    const xi = Math.max(0, Math.min(M - 1, Math.round(pt.x)));
    const yi = Math.max(0, Math.min(M - 1, Math.round(pt.y)));
    if (mask128[yi * M + xi] === AI_CLASS_MYO) return pt;
    let bestScore = Infinity;
    let sumX = 0;
    let sumY = 0;
    let cnt = 0;
    for (let dy = -3; dy <= 3; dy++) {
      const py = yi + dy;
      if (py < 1 || py >= M - 1) continue;
      for (let dx = -3; dx <= 3; dx++) {
        const px = xi + dx;
        if (px < 1 || px >= M - 1) continue;
        if (mask128[py * M + px] !== AI_CLASS_MYO) continue;
        let myoNbr = 0;
        let laNbr = 0;
        const n0 = mask128[(py - 1) * M + px]!;
        const n1 = mask128[(py + 1) * M + px]!;
        const n2 = mask128[py * M + (px - 1)]!;
        const n3 = mask128[py * M + (px + 1)]!;
        if (n0 === AI_CLASS_MYO) myoNbr++;
        if (n1 === AI_CLASS_MYO) myoNbr++;
        if (n2 === AI_CLASS_MYO) myoNbr++;
        if (n3 === AI_CLASS_MYO) myoNbr++;
        if (n0 === AI_CLASS_LA || n1 === AI_CLASS_LA || n2 === AI_CLASS_LA || n3 === AI_CLASS_LA) laNbr = 1;
        const d2 = (px - pt.x) * (px - pt.x) + (py - pt.y) * (py - pt.y);
        const score = d2 - 0.18 * myoNbr + 4.0 * laNbr;
        if (score < bestScore - 1e-6) {
          bestScore = score;
          sumX = px;
          sumY = py;
          cnt = 1;
        } else if (Math.abs(score - bestScore) <= 1e-6) {
          sumX += px;
          sumY += py;
          cnt++;
        }
      }
    }
    if (cnt === 0) return pt;
    return { x: sumX / cnt, y: sumY / cnt };
  };

  return full128.map(snapToMyo128);
}

/** Constrain the regularized arch to myocardium before converting to flow-grid pixel centres. */
export function extractLvWallKnotsFromMask(mask128: Uint8Array, aspectX = 1): KnotPt[] | null {
  const seeds = extractLvWallSeeds128(mask128, aspectX);
  if (!seeds) return null;
  const M = AI_INPUT_SIZE, scale = S / M;
  const classAt = (p: KnotPt) => {
    const xi = Math.round(p.x);
    const yi = Math.round(p.y);
    return xi >= 0 && xi < M && yi >= 0 && yi < M ? mask128[yi * M + xi] : undefined;
  };
  const onMyo = (p: KnotPt): boolean => classAt(p) === AI_CLASS_MYO;
  // A split LV row can leave an isolated spike in the cavity, too far
  // from the wall for a single smoothing step to reach it.
  for (let i = 1; i < seeds.length - 1; i++) {
    if (i === (STRAIN_KNOTS - 1) / 2 || classAt(seeds[i]!) !== AI_CLASS_LV) continue;
    const a = seeds[i - 1]!, b = seeds[i + 1]!;
    const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    if (onMyo(a) && onMyo(b) && onMyo(mid)) seeds[i] = mid;
  }
  const arch = smoothArch(seeds, 48, onMyo);
  // A thin wall can drop out beyond the snap radius. Bridge at most three
  // knots, never through the left atrium or outside the segmentation grid.
  let offMyo = 0;
  for (const p of arch) {
    const cls = classAt(p);
    if (cls === undefined || cls === AI_CLASS_LA) return null;
    if (cls !== AI_CLASS_MYO && ++offMyo > 3) return null;
  }
  return arch.map((p) => {
    const px = (p.x + 0.5) * scale - 0.5;
    const py = (p.y + 0.5) * scale - 0.5;
    return {
      x: Math.max(0.5, Math.min(S - 1.5, px)),
      y: Math.max(0.5, Math.min(S - 1.5, py)),
    };
  });
}

/** Catmull–Rom to cubic Bézier. Neighbours extend across segment colour changes. */
export function strainCubic(points: readonly KnotPt[], i: number) {
  const a = points[i]!, b = points[i + 1]!;
  const prev = points[i - 1] ?? a, next = points[i + 2] ?? b;
  const c1 = { x: a.x + (b.x - prev.x) / 6, y: a.y + (b.y - prev.y) / 6 };
  const c2 = { x: b.x - (next.x - a.x) / 6, y: b.y - (next.y - a.y) / 6 };
  return { a, c1, c2, b };
}

/**
 * Measure the 6 myocardial segment arc lengths in physical aspect-corrected units (`aspectX = crop.sw / crop.sh`)
 * so rectangular sector crops never distort longitudinal vs lateral strain.
 */
export function measureSegmentLengths(
  knots: readonly KnotPt[],
  aspectX = 1,
): [number, number, number, number, number, number] {
  const ax = Number.isFinite(aspectX) && aspectX > 0.25 && aspectX < 4 ? aspectX : 1;
  const lens: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
  for (let seg = 0; seg < NUM_SEGMENTS; seg++) {
    let sum = 0;
    const base = seg * SUB_PER_SEG;
    for (let j = 0; j < SUB_PER_SEG; j++) {
      const { a, c1, c2, b } = strainCubic(knots, base + j);
      // Three-point Gauss–Legendre integration of the displayed cubic's speed.
      const speed = (t: number) => {
        const u = 1 - t;
        const dx = u * u * (c1.x - a.x) + 2 * u * t * (c2.x - c1.x) + t * t * (b.x - c2.x);
        const dy = u * u * (c1.y - a.y) + 2 * u * t * (c2.y - c1.y) + t * t * (b.y - c2.y);
        return 3 * Math.hypot(dx * ax, dy);
      };
      const d = Math.sqrt(3 / 5) / 2;
      sum += (5 * (speed(0.5 - d) + speed(0.5 + d)) + 8 * speed(0.5)) / 18;
    }
    lens[seg] = sum;
  }
  return lens;
}

/**
 * Downsample a 128×128 normalized grayscale crop to 96×96 bilinearly for EchoFlowNet / EchoNavNet.
 */
export function downsample128To96(src128: Float32Array, dst96: Float32Array = new Float32Array(S2)): Float32Array {
  const M = AI_INPUT_SIZE;
  for (let y = 0; y < S; y++) {
    const fy = ((y + 0.5) * M) / S - 0.5;
    const y0 = Math.max(0, Math.min(M - 1, Math.floor(fy)));
    const y1 = Math.min(M - 1, y0 + 1);
    const wy = Math.max(0, Math.min(1, fy - y0));
    const r0 = y0 * M;
    const r1 = y1 * M;
    const dRow = y * S;
    for (let x = 0; x < S; x++) {
      const fx = ((x + 0.5) * M) / S - 0.5;
      const x0 = Math.max(0, Math.min(M - 1, Math.floor(fx)));
      const x1 = Math.min(M - 1, x0 + 1);
      const wx = Math.max(0, Math.min(1, fx - x0));
      const v0 = src128[r0 + x0]! * (1 - wx) + src128[r0 + x1]! * wx;
      const v1 = src128[r1 + x0]! * (1 - wx) + src128[r1 + x1]! * wx;
      dst96[dRow + x] = v0 * (1 - wy) + v1 * wy;
    }
  }
  return dst96;
}

/**
 * Interpolate tracked 37 knots (in `[0, 1]` crop space) and live 6-segment strain (%) at any cardiac phase `[0, 1)`.
 * Strictly C0-continuous across the cyclic wrap boundary `1 -> 0` and safe on empty/single-frame inputs.
 */
export function interpolateStrainAtPhase(
  res: BeatStrainResult,
  phase: number,
): { knots01: KnotPt[]; segPct: [number, number, number, number, number, number]; glsPct: number } {
  const T = Math.min(res.phases.length, res.knotsByFrame.length, res.glsCurvePct.length);
  if (T === 0) {
    return { knots01: [], segPct: [0, 0, 0, 0, 0, 0], glsPct: 0 };
  }
  const wrapped = Number.isFinite(phase) ? ((phase % 1) + 1) % 1 : 0;
  let i0 = 0;
  let i1 = 0;
  let w = 0;
  if (T >= 2) {
    const pFirst = res.phases[0]!;
    const pLast = res.phases[T - 1]!;
    const p = wrapped < pFirst && pLast > 1 ? wrapped + 1 : wrapped;
    if (p >= pLast || p < pFirst) {
      // Smooth wrap across [pLast -> 1 -> 0 -> pFirst]
      const span = 1 - pLast + pFirst;
      if (span <= 1e-4) {
        i0 = p >= pLast ? T - 1 : 0;
        i1 = i0;
        w = 0;
      } else {
        i0 = T - 1;
        i1 = 0;
        const dist = p >= pLast ? p - pLast : 1 - pLast + p;
        w = Math.max(0, Math.min(1, dist / span));
      }
    } else {
      for (let i = 0; i < T - 1; i++) {
        const p0 = res.phases[i]!;
        const p1 = res.phases[i + 1]!;
        if (p >= p0 && p <= p1) {
          i0 = i;
          i1 = i + 1;
          w = p1 > p0 ? (p - p0) / (p1 - p0) : 0;
          break;
        }
      }
    }
  }
  const k0 = res.knotsByFrame[i0]!;
  const k1 = res.knotsByFrame[i1]!;
  const nKnots = Math.min(k0.length, k1.length);
  const knots01: KnotPt[] = new Array(nKnots);
  for (let k = 0; k < nKnots; k++) {
    knots01[k] = {
      x: k0[k]!.x * (1 - w) + k1[k]!.x * w,
      y: k0[k]!.y * (1 - w) + k1[k]!.y * w,
    };
  }
  const segPct: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
  for (let s = 0; s < NUM_SEGMENTS; s++) {
    segPct[s] = res.segmentCurvesPct[s]![i0]! * (1 - w) + res.segmentCurvesPct[s]![i1]! * w;
  }
  const glsPct = res.glsCurvePct[i0]! * (1 - w) + res.glsCurvePct[i1]! * w;
  return { knots01, segPct, glsPct };
}

export interface BullseyeStrainSummary {
  segments: ReadonlyMap<number, number>;
  viewsAcquired: readonly TriplaneStrainView[];
  meanGlsPct: number | null;
}

const EMPTY_BULLSEYE: BullseyeStrainSummary = {
  segments: new Map(),
  viewsAcquired: [],
  meanGlsPct: null,
};

/**
 * Multi-view 16-region AHA bull's-eye cache: populates segments strictly from the 3 canonical
 * triplane apical views (`A4C`, `A2C`, `A3C` — excluding `A5C` so LVOT/aortic root views never
 * double-count lateral walls or contaminate AHA segment 2). Memoized for zero per-frame allocations.
 */
export class AiBullseyeStrainCache {
  private studyKey = '';
  private byView = new Map<TriplaneStrainView, BeatStrainResult>();
  private cachedSummary: BullseyeStrainSummary = EMPTY_BULLSEYE;

  reset(): void {
    this.studyKey = '';
    this.byView.clear();
    this.cachedSummary = EMPTY_BULLSEYE;
  }

  record(studyKey: string, res: BeatStrainResult): void {
    if (!isTriplaneStrainView(res.view)) return;
    if (studyKey !== this.studyKey) {
      this.studyKey = studyKey;
      this.byView.clear();
    }
    this.byView.set(res.view, res);
    this.rebuildCache();
  }

  private rebuildCache(): void {
    if (this.byView.size === 0) {
      this.cachedSummary = EMPTY_BULLSEYE;
      return;
    }
    const sums = new Map<number, { sum: number; n: number }>();
    const views: TriplaneStrainView[] = [];
    let glsSum = 0;
    for (const [v, r] of this.byView.entries()) {
      views.push(v);
      glsSum += r.glsPct;
      for (let i = 0; i < 6; i++) {
        const id = r.ahaIds[i]!;
        const prev = sums.get(id) ?? { sum: 0, n: 0 };
        prev.sum += r.segmentPeakPct[i]!;
        prev.n += 1;
        sums.set(id, prev);
      }
    }
    const segs = new Map<number, number>();
    for (const [id, v] of sums.entries()) segs.set(id, v.sum / v.n);
    // Per ASE/EACVI 2015 Chamber Quantification guidelines, omit synthetic segment 17 average (keep center neutral)
    this.cachedSummary = {
      segments: segs,
      viewsAcquired: views,
      meanGlsPct: glsSum / views.length,
    };
  }

  /** Returns acquired segments (AHA 1..16 → strain at AVC) + triplane/available GLS %. */
  getBullseye(studyKey: string): BullseyeStrainSummary {
    if (studyKey !== this.studyKey || this.byView.size === 0) {
      return EMPTY_BULLSEYE;
    }
    return this.cachedSummary;
  }
}

/**
 * Clinical ASE/EACVI strain color palette:
 *   <= -18% normal shortening -> deep crimson (#dc2626)
 *   -12% mild reduction       -> warm orange-red (#f97316)
 *   -6%  severe hypokinesis   -> pale peach/pink (#fda4af)
 *   >= 0% akinesis/dyskinesis -> ice blue (#38bdf8)
 */
export function strainColorRgb(strainPct: number): [number, number, number] {
  const s = Math.max(-28, Math.min(8, strainPct));
  if (s <= -18) return [210, 32, 40];
  if (s <= -10) {
    const t = (s + 18) / 8; // 0 at -18, 1 at -10
    return [
      Math.round(210 + (245 - 210) * t),
      Math.round(32 + (115 - 32) * t),
      Math.round(40 + (55 - 40) * t),
    ];
  }
  if (s <= 0) {
    const t = (s + 10) / 10; // 0 at -10, 1 at 0
    return [
      Math.round(245 + (235 - 245) * t),
      Math.round(115 + (225 - 115) * t),
      Math.round(55 + (235 - 55) * t),
    ];
  }
  const t = Math.min(1, s / 8);
  return [
    Math.round(235 + (56 - 235) * t),
    Math.round(225 + (189 - 225) * t),
    Math.round(235 + (248 - 235) * t),
  ];
}
