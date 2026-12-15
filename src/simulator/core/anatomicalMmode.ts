import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import type { AnatomicalMmodeLine } from './protocol';

export type { AnatomicalMmodeLine };

/** Default Adjustable Anatomical M-Mode (AMM) cursor configuration. */
export const DEFAULT_ANATOMICAL_MMODE: Readonly<AnatomicalMmodeLine> = {
  enabled: false,
  xCm: 0,
  yCm: 7.5,
  angleDeg: 0,
  lengthCm: 12,
};

/** Minimum guaranteed physical length of a clipped AMM scan line (cm). */
export const AMM_MIN_SPAN_CM = 2.0;
/** Minimum radial distance from the transducer apex (cm), matching the radial M-mode cursor. */
export const AMM_MIN_RADIUS_CM = 0.3;
/** Minimum pivot depth below the transducer apex (cm). */
export const AMM_MIN_PIVOT_Y_CM = 1.5;
/** Fraction of half-sector angle within which the AMM pivot is clamped. */
export const AMM_PIVOT_THETA_FRAC = 0.92;
/** Clinical slider bounds for requested AMM line length (cm). */
export const AMM_MIN_LENGTH_CM = 6;
export const AMM_MAX_LENGTH_CM = 18;

export interface SectorPointCm {
  xCm: number;
  yCm: number;
}

export interface ResolvedAnatomicalMmode {
  /** Clamped pivot inside the active 2D sector (cm). */
  center: SectorPointCm;
  /** Proximal endpoint (strip top, s = 0 cm). Always shallower/upper (or left at ±90°). */
  p0: SectorPointCm;
  /** Distal endpoint (strip bottom, s = spanCm). */
  p1: SectorPointCm;
  /** Unit direction vector along p0 -> p1 in sector cm (x lateral, y depth). */
  dir: { x: number; y: number };
  /** Clamped rotation angle in [-90, +90] degrees. */
  angleDeg: number;
  /** Clipped physical length of the AMM segment (cm, >= 2.0). */
  spanCm: number;
}

export type AmmHandleId = 'p0' | 'p1' | 'center' | 'body';

/** Convert sector-plane centimetres (x lateral, y depth) to display pixels, respecting `invertLR` and `zoom`. */
export function sectorCmToPixel(
  m: Pick<SectorMapping, 'apexX' | 'apexY' | 'pxPerCm' | 'invertLR'>,
  xCm: number,
  yCm: number,
): { x: number; y: number } {
  const sign = m.invertLR ? -1 : 1;
  return {
    x: m.apexX + xCm * m.pxPerCm * sign,
    y: m.apexY + yCm * m.pxPerCm,
  };
}

/** Convert display pixels to sector-plane centimetres (x lateral, y depth), respecting `invertLR` and `zoom`. */
export function pixelToSectorCm(
  m: Pick<SectorMapping, 'apexX' | 'apexY' | 'pxPerCm' | 'invertLR'>,
  px: number,
  py: number,
): SectorPointCm {
  const sign = m.invertLR ? -1 : 1;
  return {
    xCm: ((px - m.apexX) * sign) / m.pxPerCm,
    yCm: (py - m.apexY) / m.pxPerCm,
  };
}

/** Clamp pivot `(xCm, yCm)` inside the active 2D sector (`y >= 1.5`, `r <= depthCm - 1`, `|θ| <= 0.92·sectorRad/2`). */
export function clampAmmPivot(
  xCm: number,
  yCm: number,
  depthCm: number,
  sectorRad: number,
): SectorPointCm {
  const half = Math.max(0.05, sectorRad / 2);
  const rMax = Math.max(AMM_MIN_PIVOT_Y_CM + 0.5, depthCm - 1.0);
  const maxThetaByDepth = Math.acos(Math.min(1, AMM_MIN_PIVOT_Y_CM / rMax));
  const maxTheta = Math.min(half * AMM_PIVOT_THETA_FRAC, maxThetaByDepth);
  const yIn = Number.isFinite(yCm) ? yCm : depthCm * 0.47;
  const xIn = Number.isFinite(xCm) ? xCm : 0;
  const yClamped = Math.max(AMM_MIN_PIVOT_Y_CM, Math.min(rMax, yIn));
  const rawTheta = Math.atan2(xIn, Math.max(0.1, yClamped));
  const theta = Math.max(-maxTheta, Math.min(maxTheta, rawTheta));
  const rMinForY = AMM_MIN_PIVOT_Y_CM / Math.max(1e-6, Math.cos(theta));
  const rRaw = Math.hypot(xIn, yClamped);
  const r = Math.max(rMinForY, Math.min(rMax, rRaw));
  return {
    xCm: r * Math.sin(theta),
    yCm: r * Math.cos(theta),
  };
}

/** Clamp an AMM line configuration cleanly to valid store bounds for the current sector. */
export function clampAnatomicalMmode(
  line: AnatomicalMmodeLine,
  depthCm: number,
  sectorRad: number,
): AnatomicalMmodeLine {
  const pivot = clampAmmPivot(line.xCm, line.yCm, depthCm, sectorRad);
  const angleDeg = Math.max(-90, Math.min(90, Number.isFinite(line.angleDeg) ? line.angleDeg : 0));
  const lengthCm = Math.max(
    AMM_MIN_LENGTH_CM,
    Math.min(AMM_MAX_LENGTH_CM, Number.isFinite(line.lengthCm) ? line.lengthCm : DEFAULT_ANATOMICAL_MMODE.lengthCm),
  );
  return {
    enabled: Boolean(line.enabled),
    xCm: pivot.xCm,
    yCm: pivot.yCm,
    angleDeg,
    lengthCm,
  };
}

/** Intersect ray `P(t) = (cx + t·ux, cy + t·uy)` with active sector cone `r ∈ [R_MIN, depthCm]`, `|θ| <= sectorRad/2`. */
function clipRayToSector(
  cx: number,
  cy: number,
  ux: number,
  uy: number,
  depthCm: number,
  sectorRad: number,
): [number, number] {
  const half = Math.max(0.05, Math.min(Math.PI * 0.49, sectorRad / 2));
  const cosH = Math.cos(half);
  const sinH = Math.sin(half);

  // Outer circle: |P(t)|² <= depthCm²
  const dot = cx * ux + cy * uy;
  const r2 = cx * cx + cy * cy;
  const discOut = dot * dot - (r2 - depthCm * depthCm);
  if (discOut <= 0) return [0, 0];
  const sOut = Math.sqrt(discOut);
  let tLo = -dot - sOut;
  let tHi = -dot + sOut;

  // Left sector edge: x·cosH + y·sinH >= 0
  const a1 = ux * cosH + uy * sinH;
  const b1 = cx * cosH + cy * sinH;
  if (Math.abs(a1) < 1e-12) {
    if (b1 < 0) return [0, 0];
  } else if (a1 > 0) {
    tLo = Math.max(tLo, -b1 / a1);
  } else {
    tHi = Math.min(tHi, -b1 / a1);
  }

  // Right sector edge: -x·cosH + y·sinH >= 0
  const a2 = -ux * cosH + uy * sinH;
  const b2 = -cx * cosH + cy * sinH;
  if (Math.abs(a2) < 1e-12) {
    if (b2 < 0) return [0, 0];
  } else if (a2 > 0) {
    tLo = Math.max(tLo, -b2 / a2);
  } else {
    tHi = Math.min(tHi, -b2 / a2);
  }

  // Inner apex exclusion circle: |P(t)| >= AMM_MIN_RADIUS_CM (pivot always has r >= 1.5 > 0.3)
  const discIn = dot * dot - (r2 - AMM_MIN_RADIUS_CM * AMM_MIN_RADIUS_CM);
  if (discIn > 0) {
    const sIn = Math.sqrt(discIn);
    const tInLo = -dot - sIn;
    const tInHi = -dot + sIn;
    if (tInHi <= 0) tLo = Math.max(tLo, tInHi);
    else if (tInLo >= 0) tHi = Math.min(tHi, tInLo);
  }

  return tHi >= tLo ? [tLo, tHi] : [0, 0];
}

/**
 * Resolve an AMM cursor configuration into exact sector-clipped endpoints `(p0, p1)` in centimetres:
 * - Clamps pivot `(xCm, yCm)` inside the active 2D sector (`y >= 1.5`, `r <= depthCm - 1`, `|θ| <= 0.92·half`).
 * - Directs `p0 -> p1` top→bottom (`cos α >= 0`; left→right at `±90°`).
 * - Clips cleanly to `r ∈ [0.3, depthCm]`, `|θ| <= sectorRad/2` while guaranteeing `spanCm >= 2.0 cm`.
 */
export function resolveAnatomicalMmodeSegment(
  line: AnatomicalMmodeLine,
  depthCm: number,
  sectorRad: number,
): ResolvedAnatomicalMmode {
  const safeDepth = Math.max(4, depthCm);
  const angleDeg = Math.max(-90, Math.min(90, Number.isFinite(line.angleDeg) ? line.angleDeg : 0));
  const alpha = (angleDeg * Math.PI) / 180;
  const horizontal = Math.abs(Math.cos(alpha)) < 1e-6;
  const ux = horizontal ? 1 : Math.sin(alpha);
  const uy = horizontal ? 0 : Math.cos(alpha);

  let center = clampAmmPivot(line.xCm, line.yCm, safeDepth, sectorRad);
  let [tLo, tHi] = clipRayToSector(center.xCm, center.yCm, ux, uy, safeDepth, sectorRad);

  // If the pivot sits in an ultra-narrow shallow corner where the full sector chord is < 2 cm,
  // slide the pivot gently deeper toward the sector centerline until the chord holds >= 2 cm.
  if (tHi - tLo < AMM_MIN_SPAN_CM) {
    const targetY = Math.min(safeDepth - 1.0, Math.max(center.yCm, safeDepth * 0.65));
    for (let step = 1; step <= 12; step++) {
      const f = step / 12;
      const cand = clampAmmPivot(center.xCm * (1 - f), center.yCm + (targetY - center.yCm) * f, safeDepth, sectorRad);
      const [cLo, cHi] = clipRayToSector(cand.xCm, cand.yCm, ux, uy, safeDepth, sectorRad);
      center = cand;
      tLo = cLo;
      tHi = cHi;
      if (tHi - tLo >= AMM_MIN_SPAN_CM) break;
    }
  }

  const reqLen = Math.max(
    AMM_MIN_SPAN_CM,
    Math.min(2 * safeDepth, Number.isFinite(line.lengthCm) ? line.lengthCm : DEFAULT_ANATOMICAL_MMODE.lengthCm),
  );
  const halfLen = reqLen / 2;
  let t0 = Math.max(tLo, -halfLen);
  let t1 = Math.min(tHi, halfLen);

  // Preserve centered symmetry unless clipping near a border shrinks the line below AMM_MIN_SPAN_CM.
  const minSpan = Math.min(AMM_MIN_SPAN_CM, tHi - tLo);
  if (t1 - t0 < minSpan) {
    const deficit = minSpan - (t1 - t0);
    if (t0 <= tLo + 1e-9) t1 = Math.min(tHi, t1 + deficit);
    else if (t1 >= tHi - 1e-9) t0 = Math.max(tLo, t0 - deficit);
  }

  const p0: SectorPointCm = { xCm: center.xCm + t0 * ux, yCm: center.yCm + t0 * uy };
  const p1: SectorPointCm = { xCm: center.xCm + t1 * ux, yCm: center.yCm + t1 * uy };
  const spanCm = Math.hypot(p1.xCm - p0.xCm, p1.yCm - p0.yCm);

  return {
    center,
    p0,
    p1,
    dir: { x: ux, y: uy },
    angleDeg,
    spanCm,
  };
}

/** Pixel endpoints and pivot of the clipped AMM scan line, respecting `sector.invertLR` and `zoom`. */
export function ammEndpointsPx(
  sector: SectorMapping,
  line: AnatomicalMmodeLine,
): {
  p0: { x: number; y: number };
  p1: { x: number; y: number };
  center: { x: number; y: number };
  resolved: ResolvedAnatomicalMmode;
} {
  const resolved = resolveAnatomicalMmodeSegment(line, sector.depthCm, sector.sectorRad);
  return {
    p0: sectorCmToPixel(sector, resolved.p0.xCm, resolved.p0.yCm),
    p1: sectorCmToPixel(sector, resolved.p1.xCm, resolved.p1.yCm),
    center: sectorCmToPixel(sector, resolved.center.xCm, resolved.center.yCm),
    resolved,
  };
}

/** Distance from point `p` to line segment `a..b` in pixels. */
function pointToSegmentDistPx(
  p: { x: number; y: number },
  a: { x: number; y: number },
  b: { x: number; y: number },
): number {
  const vx = b.x - a.x;
  const vy = b.y - a.y;
  const len2 = vx * vx + vy * vy;
  if (len2 <= 1e-9) return Math.hypot(p.x - a.x, p.y - a.y);
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * vx + (p.y - a.y) * vy) / len2));
  return Math.hypot(p.x - (a.x + t * vx), p.y - (a.y + t * vy));
}

/** Hit-test the AMM proximal/distal rotation handles, center pivot, or scan-line body in display pixels. */
export function hitTestAmmHandle(
  p: { x: number; y: number },
  sector: SectorMapping,
  line: AnatomicalMmodeLine,
  hitRadiusPx = 12,
): AmmHandleId | null {
  if (!line.enabled) return null;
  const { p0, p1, center } = ammEndpointsPx(sector, line);
  const r = Math.max(8, hitRadiusPx);
  if (Math.hypot(p.x - p0.x, p.y - p0.y) <= r) return 'p0';
  if (Math.hypot(p.x - p1.x, p.y - p1.y) <= r) return 'p1';
  if (Math.hypot(p.x - center.x, p.y - center.y) <= r) return 'center';
  if (pointToSegmentDistPx(p, p0, p1) <= Math.max(8, r * 0.75)) return 'body';
  return null;
}

/**
 * Compute updated AMM rotation angle (deg ∈ [-90, +90]) while dragging either endpoint handle
 * around `centerCm` in sector centimetres. Always keeps `p0 -> p1` oriented top→bottom.
 * Returns `null` when dragging within 0.25 cm of the pivot so the previous angle is preserved.
 */
export function ammAngleFromDrag(
  centerCm: SectorPointCm,
  dragCm: SectorPointCm,
  handle: 'p0' | 'p1',
): number | null {
  let vx = dragCm.xCm - centerCm.xCm;
  let vy = dragCm.yCm - centerCm.yCm;
  if (handle === 'p0') {
    vx = -vx;
    vy = -vy;
  }
  if (Math.hypot(vx, vy) < 0.25) return null;
  // Keep dir pointing top -> bottom (vy >= 0) so rotating past ±90° flips cleanly through horizontal
  if (vy < 0) {
    vx = -vx;
    vy = -vy;
  }
  const deg = (Math.atan2(vx, vy) * 180) / Math.PI;
  return Math.max(-90, Math.min(90, Math.round(deg * 2) / 2));
}

/** Deterministic cache/wire key for an optional `AnatomicalMmodeLine`. */
export function anatomicalMmodeKey(line: AnatomicalMmodeLine | undefined): string {
  if (!line || !line.enabled) return 'amm:0';
  return `amm:1:${line.xCm.toFixed(3)},${line.yCm.toFixed(3)},${line.angleDeg.toFixed(2)},${line.lengthCm.toFixed(2)}`;
}
