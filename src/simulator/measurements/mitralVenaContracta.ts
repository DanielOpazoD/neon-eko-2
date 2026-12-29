import { add, dot, scale, sub, type Vec3 } from '@/core/vec3';
import { heartDirToTorso, heartToTorso } from '../anatomy/heartModel';
import { Structure } from '../anatomy/tissue';
import type { CineFrame } from '../core/cineBuffer';
import {
  mitralJetAngle,
  mrJetInitialDirection,
  mitralRegurgitantOrigin,
} from '../doppler/flow-primitives/regurgitantJets';
import type { ColorSettings } from '../doppler/color/colorDoppler';
import { MR_ELEV_MAX_ABS_NHZ, mrProximalElevationCm } from '../doppler/color/mitralElevation';
import { sliceHalfWidthCm } from '../renderer/acoustic/acoustics';
import { pixelToPolar, type SectorMapping } from '../renderer/scanConvert';

export interface MitralNeck {
  x: number;
  y: number;
  dx: number;
  dy: number;
}

type NeckFrame = Pick<CineFrame, 'scene' | 'flow' | 'beam' | 'colorVel' | 'spec' | 'structure'>;

/** The neck can only be graded on an acquired colour frame containing a systolic signal at the orifice. */
export function visibleMitralNeck(
  f: NeckFrame,
  sector: SectorMapping,
  color: ColorSettings,
): MitralNeck | null {
  const hp = f.scene.heartPose,
    area = hp.state.mrEffectiveAreaCm2 ?? 0;
  if (!f.colorVel || !(area > 0) || !(f.flow.mrEroCm2 > 0) || f.flow.enabled['mr-jet'] === false) return null;
  const centre = mitralRegurgitantOrigin(f.flow, hp),
    dir = mrJetInitialDirection(mitralJetAngle(f.flow, hp));
  const longAxis = Math.abs(dot(f.beam.normal, f.scene.heart.frame.ez)) <= MR_ELEV_MAX_ABS_NHZ;
  return visibleJetNeck(f, sector, color, centre, dir, area, MITRAL_NECK_BLOOD, longAxis);
}
const MITRAL_NECK_BLOOD = [Structure.LaCavity, Structure.LvCavity];

/**
 * The jet neck 2 mm past `centre` (unswung heart coordinates) along `dir`, in pixels of the displayed sector, when the
 * plane holds it and colour fills it in `blood`; null otherwise.
 */
export function visibleJetNeck(
  f: NeckFrame,
  sector: SectorMapping,
  color: ColorSettings,
  centre: Vec3,
  dir: Vec3,
  area: number,
  blood: readonly number[],
  integrateMitralSlice = false,
): MitralNeck | null {
  const hp = f.scene.heartPose,
    vel = f.colorVel;
  if (!vel) return null;
  const point = add(centre, scale(dir, 0.2));
  point.x += hp.swingX;
  const b = f.beam,
    h = f.scene.heart.frame,
    pos = sub(heartToTorso(h, point), b.origin),
    axis = heartDirToTorso(h, dir);
  const r = Math.sqrt(area / Math.PI),
    ppc = sector.pxPerCm;
  // A colour gate can receive the throat away from the zero-thickness
  // anatomical cut. Keep the actual in-box blood and velocity checks below.
  const depth = Math.hypot(dot(pos, b.lateral), dot(pos, b.forward));
  const reach = integrateMitralSlice
    ? mrProximalElevationCm(Math.abs(f.flow.mrJetDirRad) < 0.18, sliceHalfWidthCm(depth))
    : 0;
  if (Math.abs(dot(pos, b.normal)) > r + reach + 1 / ppc) return null;
  const sign = sector.invertLR ? -1 : 1,
    dx = sign * dot(axis, b.lateral),
    dy = dot(axis, b.forward),
    len = Math.hypot(dx, dy);
  if (len < 0.5) return null;
  const x = sector.apexX + sign * dot(pos, b.lateral) * ppc,
    y = sector.apexY + dot(pos, b.forward) * ppc;
  const support = Math.max(0.16, r) * ppc;
  let colored = 0,
    total = 0;
  const p = f.spec;
  for (let j = Math.floor(y - support); j <= y + support; j++)
    for (let i = Math.floor(x - support); i <= x + support; i++) {
      if ((i - x) ** 2 + (j - y) ** 2 > support ** 2) continue;
      total++;
      const { thetaRad: t, rCm: d } = pixelToPolar(sector, i, j);
      if (
        i < 0 ||
        j < 0 ||
        i >= sector.width ||
        j >= sector.height ||
        t < color.boxThetaMinRad ||
        t > color.boxThetaMaxRad ||
        d < color.boxRMinCm ||
        d > color.boxRMaxCm ||
        d >= p.depthCm ||
        Math.abs(t) >= p.sectorRad / 2
      )
        continue;
      const k =
        Math.floor((t / p.sectorRad + 0.5) * p.lines) * p.samples +
        Math.floor((d / p.depthCm) * p.samples);
      const st = f.structure[k],
        v = vel[k];
      if (
        blood.includes(st!) &&
        Number.isFinite(v) &&
        Math.abs(v!) > 0.1 * color.scaleMps
      )
        colored++;
    }
  return colored >= 2 && colored >= 0.12 * total ? { x, y, dx: dx / len, dy: dy / len } : null;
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

/**
 * Grade a mitral PISA radius caliper against the visible systolic regurgitant neck:
 * - Requires a visible systolic MR jet (`unseen` when absent, e.g. normal heart or diastolic frame).
 * - At least one endpoint must sit near the regurgitant orifice (`<= 0.45 cm`, located 0.2 cm upstream of `neck`).
 * - The far endpoint must extend toward the LV convergence hemisphere (opposite the LA jet direction or along
 *   the proximal PLAX beam into the LV, never lying purely inside `LaCavity` without reaching `LvCavity`),
 *   rejecting calipers in the LA roof, posterior LA (e.g. horizontal eccentric PLAX jets), LV apex, or along the LA jet.
 */
export function pisaPlacement(
  neck: MitralNeck | null | undefined,
  a: Pt,
  b: Pt,
  ppc: number,
  structures?: PisaStructureSample,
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
    if (farStructure === Structure.LaCavity || !structures.along.includes(Structure.LvCavity)) {
      return 'side' as const;
    }
    // An eccentric jet turns across the PLAX beam. A radius measured along
    // the beam toward the probe may then be almost perpendicular to the jet.
    const apex = structures.plaxApex;
    if (apex && farStructure === Structure.LvCavity) {
      const bx = apex.x - ox, by = apex.y - oy;
      const beam = Math.hypot(bx, by);
      if (beam > 0 && vx * bx + vy * by >= len * beam * Math.cos(Math.PI / 6) &&
          (far.x - ox) * bx + (far.y - oy) * by > 0) return 'ok' as const;
    }
  }
  if (alongJet > -0.2 || farAlongJet >= 0) return 'side' as const;
  return 'ok' as const;
}
