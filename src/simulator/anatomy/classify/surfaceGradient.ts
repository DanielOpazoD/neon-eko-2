import { makeSample } from '../tissue';
import { ctx, type ClassifyCtx } from './context';

// A 30 µm offset resolves the narrowest wall without subtracting nearly equal
// float32 depths. The normal is sampled only after the central point won a hit.
export const SURFACE_STEP_CM = 0.003;

// Positive selects the outer face, negative the inner face. At the medial
// ridge choose once at the centre so the stencil never cancels opposite sides.
export const Surface = {
  Sample: 0, Left: 1, Medial: 2, Right: 3, Column: 4, RightAppendage: 5, LeftAppendage: 6,
  Epicardium: 7, Ventricles: 8, Parietal: 9,
} as const;

const probe: ClassifyCtx = {
  ...ctx,
  out: makeSample(),
  lvNormal: new Float64Array(3),
  rvSdf: new Float64Array(3),
  sleeveRad: new Float64Array(4),
  veinSeg: new Float64Array(24),
  csGeo: new Float64Array(16),
};

let skipSurfaceNormals = false;

/** Enter label-only mode (no tetrahedral 3D surface normals) without closure allocation. */
export function enterSkipSurfaceNormals(): boolean {
  const prev = skipSurfaceNormals;
  skipSurfaceNormals = true;
  return prev;
}

/** Restore the prior surface-normal skip state returned by `enterSkipSurfaceNormals`. */
export function exitSkipSurfaceNormals(prev: boolean): void {
  skipSurfaceNormals = prev;
}

/** Run a label-only classification block without computing tetrahedral 3D surface normals. */
export function withSkipSurfaceNormals<T>(fn: () => T): T {
  const prev = enterSkipSurfaceNormals();
  try {
    return fn();
  } finally {
    exitSkipSurfaceNormals(prev);
  }
}

/**
 * Tetrahedral stencil: the signed corner vectors sum to zero and Σ vvᵀ = 4I.
 * The common 1/(4h) cancels at normalization. Sample the chosen continuous
 * field, never a neighbouring label. No allocations or re-entry of classifyHeart.
 * At a flat clamp keep the local fallback supplied by the surface.
 */
export function setSurfaceNormal(
  c: Pick<ClassifyCtx, 'm' | 'A' | 'hp' | 'aaOuter' | 'x' | 'y' | 'z' | 'out'>,
  distance: (q: ClassifyCtx, field: number) => number,
  field: number,
): number {
  if (skipSurfaceNormals) return 0;
  probe.m = c.m;
  probe.A = c.A;
  probe.hp = c.hp;
  probe.aaOuter = c.aaOuter;
  let nx = 0, ny = 0, nz = 0;
  for (let i = 0; i < 4; i++) {
    const a = i < 2 ? 1 : -1;
    const b = i === 0 || i === 2 ? 1 : -1;
    probe.x = c.x + a * SURFACE_STEP_CM;
    probe.y = c.y + b * SURFACE_STEP_CM;
    probe.z = c.z + a * b * SURFACE_STEP_CM;
    const d = distance(probe, field);
    nx += a * d;
    ny += b * d;
    nz += a * b * d;
  }
  const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
  if (len > 1e-7) {
    c.out.nx = nx / len;
    c.out.ny = ny / len;
    c.out.nz = nz / len;
  }
  // The contact taper adds a second derivative term before normalisation.
  return len / (4 * SURFACE_STEP_CM);
}
