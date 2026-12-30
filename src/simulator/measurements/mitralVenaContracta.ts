import { sampleTable } from '../cardiac-cycle/tableSample';
import { add, dot, scale, sub, type Vec3 } from '@/core/vec3';
import { heartDirToTorso, heartToTorso } from '../anatomy/heartModel';
import { Structure } from '../anatomy/tissue';
import type { CineFrame } from '../core/cineBuffer';
import {
  mitralJetAngle,
  mrJetInitialDirection,
  mitralRegurgitantOrigin,
} from '../doppler/flow-primitives/regurgitantJets';
import type { ColorSettings } from '../doppler/color/colorSettings';
import { trRegurgitantOrigin } from '../doppler/flow-primitives/flowField';
import { MR_ELEV_MAX_ABS_NHZ, mrProximalElevationCm, trProximalElevationCm } from '../doppler/color/mitralElevation';
import { sliceHalfWidthCm } from '../renderer/acoustic/beamWidth';
import { pixelToPolar, type SectorMapping } from '../renderer/scanConvert';
import {
  pisaPlacement,
  venaContractaPlacement,
  type MitralNeck,
  type PisaStructureSample,
} from './mitralPlacementMath';

export {
  pisaPlacement,
  venaContractaPlacement,
  type MitralNeck,
  type PisaStructureSample,
};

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
  return visibleJetNeck(f, sector, color, centre, dir, area, MITRAL_NECK_BLOOD, longAxis ? 'mr' : null);
}
// The proximal TR jet stays straight along −z for the first 4.5 mm.
export function visibleTricuspidNeck(
  f: CineFrame, sector: SectorMapping, color: ColorSettings,
): MitralNeck | null {
  const area = f.flow.trEroCm2;
  if (!area || f.flow.enabled['tr-jet'] === false || !(sampleTable(f.tables.trFlowMlps, f.phase) > 1)) return null;
  const longAxis = Math.abs(dot(f.beam.normal, f.scene.heart.frame.ez)) <= MR_ELEV_MAX_ABS_NHZ;
  return visibleJetNeck(f, sector, color, trRegurgitantOrigin(f.flow, f.scene.heartPose),
    { x: 0, y: 0, z: -1 }, area, [Structure.RaCavity, Structure.RvCavity], longAxis ? 'tr' : null);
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
  integrateSlice: 'mr' | 'tr' | null = null,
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
  const reach = integrateSlice === 'tr' ? trProximalElevationCm(sliceHalfWidthCm(depth)) : integrateSlice === 'mr'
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
