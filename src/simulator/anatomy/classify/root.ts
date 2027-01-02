import { fastAtan2 } from '@/core/noise';
import { aorticWallOffsetCm, rootRadiusAt, ROOT_STJ_T } from '../aorticValve';
import { ROOT_EXCURSION } from '../heartFrame';
import type { ClassifyCtx } from './context';

/**
 * Fraction of the transverse displacement at the STJ. Zero slope at
 * both joins keeps the LVOT and the acquired tube tangent to the root.
 * The vector in AV_BX/Y/Z carries the patient-specific distance in cm.
 */
export function rootBend(t: number): number {
  // Turn above the sinus belly (t > 1.33, as anchors.ts lays out the axis): a lower turn carries the
  // grazing sinus wall across the A2C outflow lumen. It must end at exactly 1, where the arch begins.
  const u = Math.max(0, Math.min(1, (t - 1.33) / 0.67));
  return u * u * (3 - 2 * u);
}

/** Root domain ends at the sinotubular junction; the shared vascular path continues from there. */
export const ROOT_TUBE_END_T = ROOT_STJ_T;

/** Aortic root coordinates (tube along avAxis; also carves the LV base). Writes the root fields of the context. */
export function rootCoordinates(c: ClassifyCtx): void {
  const { hp, A, x, y, z } = c;
  const zAnn = hp.zAnn;
  let rootT = -99,
    rootRr = 0,
    rootR = 0,
    rootQx = 0,
    rootQy = 0,
    rootQz = 0,
    rootPhi = 0;
  {
    const cc = A.avCenter;
    const ax = A.avAxis;
    const czz = cc.z + zAnn * ROOT_EXCURSION;
    const dx = x - cc.x,
      dy = y - cc.y,
      dz = z - czz;
    const t = dx * ax.x + dy * ax.y + dz * ax.z; // along axis, 0 at annulus, negative toward LV
    if (t > -1.6 && t < ROOT_TUBE_END_T) {
      // Above the sinotubular junction, the acquired vascular tree owns the ascending lumen.
      const bend = rootBend(t);
      rootQx = dx - ax.x * t - A.avBend.x * bend;
      rootQy = dy - ax.y * t - A.avBend.y * bend;
      rootQz = dz - ax.z * t - A.avBend.z * bend;
      rootRr = Math.sqrt(rootQx * rootQx + rootQy * rootQy + rootQz * rootQz);
      rootT = t;
      // sinuses of Valsalva bulge at the cusp centres (trefoil in short axis, ±6 %), narrowing at the commissures;
      // the bulge fades to nothing at the annulus and at the sinotubular junction
      rootPhi = fastAtan2(
        rootQx * A.avE2.x + rootQy * A.avE2.y + rootQz * A.avE2.z,
        rootQx * A.avE1.x + rootQy * A.avE1.y + rootQz * A.avE1.z,
      );
      rootR = rootRadiusAt(hp.valves.root, t, rootPhi);
    }
  }
  c.rootT = rootT;
  c.rootRr = rootRr;
  c.rootCuspR = rootR;
  if (rootT > -1.6 && !c.m.atrialVolumeReference && !c.m.calibratingChambers) {
    const { avR, sinusR, count } = hp.valves.root;
    rootR += aorticWallOffsetCm(avR, sinusR, count, rootT, rootPhi);
  }
  c.rootR = rootR;
  c.rootQx = rootQx;
  c.rootQy = rootQy;
  c.rootQz = rootQz;
  c.rootPhi = rootPhi;
  // the aortic lumen from the annulus upward is never LV wall or fibrous skeleton
  c.inRootLumen = rootT >= -0.05 && rootRr < rootR;
  // nor is the outflow tract below it: the basal septal shell reached 0.35 cm into the tract at end diastole and, once
  // the root descended with the base (ROOT_EXCURSION), 0.75 cm at end systole
  c.inOutflowLumen = rootT > -1.6 && rootRr < rootR;
}
