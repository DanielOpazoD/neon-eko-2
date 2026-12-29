import { Structure, Tissue } from '../tissue';
import { LV_WALL_BASAL_OVERHANG_CM, ROOT_EXCURSION } from '../heartFrame';
import { LA_CORNER_ANTERIOR_MARGIN_CM } from '../laGeometry';
import { AORTIC_ROOT_WALL_CM } from '../aorticValve';
import { setSample, type ClassifyCtx } from './context';

import { setSurfaceNormal } from './surfaceGradient';
import { rootCoordinates } from './root';

function rootSurface(q: ClassifyCtx, side: number): number {
  rootCoordinates(q);
  return side * (q.rootRr - q.rootR);
}

/** Aortic root / LVOT (tube along avAxis) and the aorto-mitral curtain. True when the point is one of them. */
export function classifyAorticRoot(c: ClassifyCtx): boolean {
  const { hp, x, y, z, out, rootT, rootRr, rootR, rootQx, rootQy, rootQz, inAnnularRegion } = c;
  const zAnn = hp.zAnn;
  if (rootT > -1.6) {
    const t = rootT,
      rr = rootRr,
      R = rootR;
    const wall = AORTIC_ROOT_WALL_CM;
    if (rr < R) {
      setSample(
        out,
        Tissue.Blood,
        rr - R,
        rootQx / rr,
        rootQy / rr,
        rootQz / rr,
        x,
        y,
        z - zAnn * ROOT_EXCURSION,
        0,
        t < 0 ? Structure.Lvot : Structure.AorticRoot,
      );
      return true;
    }
    if (rr < R + wall) {
      const dIn = -Math.min(rr - R, R + wall - rr);
      setSample(
        out,
        Tissue.VesselWall,
        dIn,
        rootQx / rr,
        rootQy / rr,
        rootQz / rr,
        x,
        y,
        z,
        0,
        Structure.AorticRoot,
      );
      setSurfaceNormal(c, rootSurface, rr - R < R + wall - rr ? -1 : 1);
      return true;
    }
  }

  // aorto-mitral curtain / fibrous skeleton: in the annular region, and basal of the hinge at this azimuth only in front
  // of the atrium's septal corner, where it is the curtain itself (decision 327): the annulus is a saddle, and under the
  // septal hinge of the four-chamber view, apical of the mean plane and 3 mm in front of the straight edge, this filler
  // hung 2-4.5 mm into the left atrium as a bright tooth beside the septum; withdrawn from everywhere basal of the hinge
  // it left the atrium's orifice column against the outflow tract at the curtain
  const mv = c.hp.valves.mitral;
  // in front of the corner's bound: the curtain, a sheet between the atrium and the outflow tube, with the sheet's own
  // faces and normal (decision 328): drawn as a block with its distance fixed at 1.5 mm and its normal along the beam of
  // the apical views, it read as a bright mass under the anterior hinge of the two-chamber view
  const inFront = (x - mv.cx) * mv.ux + (y - mv.cy) * mv.uy - (mv.D + LA_CORNER_ANTERIOR_MARGIN_CM);
  // Bound the fibrous curtain laterally to the mitral D-edge trigone span so it does not sever the LAA mouth in A2C.
  const latU = -(x - mv.cx) * mv.uy + (y - mv.cy) * mv.ux;
  const inCurtainSpan =
    Boolean(c.m.atrialVolumeReference) || latU * latU <= Math.max(0, mv.R * mv.R - mv.D * mv.D);
  if (inAnnularRegion && z > zAnn - 1.2) {
    if (inFront > 0 && rootT > -90 && inCurtainSpan) {
      const toLumen = rootRr - rootR - AORTIC_ROOT_WALL_CM;
      setSample(
        out,
        Tissue.Fibrous,
        -Math.max(0, Math.min(inFront, toLumen)),
        mv.ux,
        mv.uy,
        0,
        x,
        y,
        z,
        0,
        Structure.AortomitralCurtain,
      );
      return true;
    }
    if (z >= c.zHinge - LV_WALL_BASAL_OVERHANG_CM) {
      const dShelf = Math.min(0.15, z - (c.zHinge - LV_WALL_BASAL_OVERHANG_CM));
      setSample(out, Tissue.Fibrous, -dShelf, 0, 0, 1, x, y, z, 0, Structure.AortomitralCurtain);
      return true;
    }
  }
  return false;
}
