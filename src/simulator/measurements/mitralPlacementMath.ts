import type { PisaTarget } from '@/clinical/pisa';
import { Structure } from '../anatomy/tissue';

export interface MitralNeck {
  x: number;
  y: number;
  dx: number;
  dy: number;
}

type Pt = { x: number; y: number };

export function venaContractaPlacement(
  neck: MitralNeck | null | undefined,
  a: Pt,
  b: Pt,
  ppc: number,
) {
  if (!neck) return 'unseen' as const;
  const x = ((a.x + b.x) / 2 - neck.x) / ppc,
    y = ((a.y + b.y) / 2 - neck.y) / ppc;
  if (Math.abs(x * neck.dx + y * neck.dy) > 0.25 || Math.abs(x * neck.dy - y * neck.dx) > 0.23)
    return 'site' as const;
  const len = Math.hypot(b.x - a.x, b.y - a.y);
  if (len < 1 || Math.abs((b.x - a.x) * neck.dx + (b.y - a.y) * neck.dy) > len * 0.42)
    return 'angle' as const;
  return 'ok' as const;
}

export interface PisaStructureSample {
  /** Structure ids at the two caliper endpoints `[a, b]`. */
  ends: readonly [number, number];
  /** Structure ids sampled along the caliper segment. */
  along: readonly number[];
  /** Sector apex, only for a parasternal long-axis acquisition, in displayed pixels. */
  plaxApex?: Pt;
}

export function pisaProximalBlood(target: PisaTarget, structure: number): boolean {
  if (target === 'ar') return structure === Structure.AorticRoot || structure === Structure.AscendingAorta;
  return structure === (target === 'tr' ? Structure.RvCavity : Structure.LvCavity);
}

/**
 * All three neck projections sit 2 mm downstream of the valve orifice.
 * Require an endpoint within 4.5 mm of it and a radius extending upstream.
 * Either click order remains valid for historical calipers.
 */
export function pisaPlacement(
  neck: MitralNeck | null | undefined,
  a: Pt,
  b: Pt,
  ppc: number,
  structures?: PisaStructureSample,
  target: PisaTarget = 'mr',
) {
  if (!neck) return 'unseen' as const;
  const ox = neck.x - 0.2 * ppc * neck.dx;
  const oy = neck.y - 0.2 * ppc * neck.dy;
  const da = Math.hypot(a.x - ox, a.y - oy) / ppc;
  const db = Math.hypot(b.x - ox, b.y - oy) / ppc;
  if (Math.min(da, db) > 0.45) return 'site' as const;
  const near = da <= db ? a : b;
  const far = da <= db ? b : a;
  const vx = far.x - near.x;
  const vy = far.y - near.y;
  const len = Math.hypot(vx, vy);
  if (len < 1) return 'site' as const;
  const alongJet = (vx * neck.dx + vy * neck.dy) / len;
  const farAlongJet = ((far.x - ox) * neck.dx + (far.y - oy) * neck.dy) / ppc;
  if (structures) {
    const farStructure = da <= db ? structures.ends[1] : structures.ends[0];
    const downstream = target === 'ar'
      ? farStructure === Structure.Lvot || farStructure === Structure.LvCavity
      : farStructure === (target === 'tr' ? Structure.RaCavity : Structure.LaCavity);
    if (downstream || !structures.along.some(st => pisaProximalBlood(target, st))) {
      return 'side' as const;
    }
    // An eccentric jet turns across the PLAX beam. A radius measured along
    // the beam toward the probe may then be almost perpendicular to the jet.
    const apex = structures.plaxApex;
    if (target === 'mr' && apex && farStructure === Structure.LvCavity) {
      const bx = apex.x - ox,
        by = apex.y - oy;
      const beam = Math.hypot(bx, by);
      if (
        beam > 0 &&
        vx * bx + vy * by >= len * beam * Math.cos(Math.PI / 6) &&
        (far.x - ox) * bx + (far.y - oy) * by > 0
      )
        return 'ok' as const;
    }
  }
  if (alongJet > -0.2 || farAlongJet >= 0) return 'side' as const;
  return 'ok' as const;
}
