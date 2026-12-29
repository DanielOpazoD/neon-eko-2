import type { CineFrame } from '@/simulator/core/cineBuffer';
import type { Point } from './endocardialBoundary';

export interface ContourContrast {
  /** Longest continuous span below 45 levels on the acquired 8-bit display. */
  lowContrastCm: number;
  qualityHint: string | null;
}

/**
 * Inspect the open wall from hinge to hinge, never the artificial basal chord.
 * The winding of the polygon closed by that chord gives the inward normal for
 * both atria and ventricles. Sample at most 1 mm apart, independently of the
 * number of vertices retained by simplification. No contour refit or rejection.
 */
export function contourContrast(
  { spec, display }: Pick<CineFrame, 'spec' | 'display'>,
  wall: readonly Point[],
): ContourContrast | null {
  const { lines, samples, depthCm, sectorRad } = spec;
  if (wall.length < 3 || display?.length !== lines * samples) return null;
  let area = 0;
  for (let i = 0; i < wall.length; i++) {
    const a = wall[i]!, b = wall[(i + 1) % wall.length]!;
    area += a.x * b.y - b.x * a.y;
  }
  const side = Math.sign(area);
  if (!side) return null;
  const gray = (x: number, y: number) => {
    const line = Math.floor((Math.atan2(x, y) / sectorRad + 0.5) * lines);
    const sample = Math.floor(Math.hypot(x, y) / depthCm * samples);
    return line >= 0 && line < lines && sample < samples
      ? display[line * samples + sample]! : NaN;
  };
  let run = 0, longest = 0, valid = 0;
  for (let i = 1; i < wall.length; i++) {
    const a = wall[i - 1]!, b = wall[i]!;
    const dx = b.x - a.x, dy = b.y - a.y, length = Math.hypot(dx, dy);
    if (!length) continue;
    const nx = -side * dy / length, ny = side * dx / length;
    const steps = Math.ceil(length / 0.1);
    for (let j = 0; j < steps; j++) {
      const t = (j + 0.5) / steps, x = a.x + t * dx, y = a.y + t * dy;
      const at = (cm: number) => gray(x + nx * cm, y + ny * cm);
      // Allow a thin, slightly displaced bright interface. Compare with
      // adjacent blood, so that a uniformly bright sector also scores low.
      const contrast = Math.max(at(0), at(-0.12), at(-0.24)) - (at(0.2) + at(0.32)) / 2;
      if (Number.isFinite(contrast)) valid++;
      run = contrast < 45 ? run + length / steps : 0;
      longest = Math.max(longest, run);
    }
  }
  if (!valid) return null;
  return {
    lowContrastCm: longest,
    qualityHint: longest >= 1.5 ? 'Borde con poco contraste. Revisa el contorno trazado.' : null,
  };
}
