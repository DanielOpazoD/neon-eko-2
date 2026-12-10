import { Structure, Tissue } from '../tissue';
import { sdCapsule, sdRoundCone, smin } from '../sdf';
import { skirtOffsetAt } from '../valveSkirt';
import { rvCrescent, rvInflowSdf, rvTrabecularDepth } from '../rv';
import { setSample, type ClassifyCtx } from './context';
import { LV_WALL_BASAL_OVERHANG_CM } from '../heartFrame';
import { PA_WALL_CM, pulmonaryTrunkDistance } from '../greatVessels';

/** RV free-wall thickness now: thickens with the contraction. */
export function rvFreeWallNow(freeWallCm: number, contraction: number): number {
  return freeWallCm * (1 + 0.35 * contraction);
}

/**
 * Blend (cm) of the smooth union between the RV body and the outflow cones (decision 214): the inflow sinus narrows into
 * the infundibulum without a boundary (Ho and Nihoyannopoulos, Heart 2006). A plain union left a crease between the two
 * lumens, and in systole, when the body pulled in, a band of wall a centimetre thick between them in the long axis.
 */
export const RV_OUTFLOW_BLEND_CM = 0.6;

/**
 * Where the free wall stops at the annulus plane (decision 367): from RV_HINGE_INNER_CM inside the tricuspid ring to
 * RV_HINGE_REACH_CM outside it, over the hinge and the groove beside it, never under the infundibulum, which rises above
 * the plane. Deeper inside the ring the crescent's wall still closes the atrium's floor where the atrium's body does not
 * reach it: cut there too, the atrium of the HFrEF case opened onto epicardial fat 0.6 radii behind the ring's centre.
 */
export const RV_HINGE_INNER_CM = 0.5;
export const RV_HINGE_REACH_CM = 1.5;

/** Radial scale of the outflow tract and pulmonary root with the contraction. */
export function rvOutflowScale(contraction: number): number {
  return 0.85 + 0.15 * (1 - contraction);
}

/** Invert longitudinal shortening from the moving tricuspid hinge to the fixed apex. */
function rvWallMaterialZ(c: ClassifyCtx) {
  const apex = c.A.rvApexFrac * c.m.lv.lengthCm;
  const basal = Math.max(0, Math.min(1, (apex - c.z) / Math.max(0.5, apex - c.A.tvCenter.z - c.hp.tvZ)));
  return c.z - c.hp.tvZ * basal;
}

/**
 * RV: crescent around the septum, infundibulum, outflow, pulmonary trunk and branches. Leaves c.rvSdf[0] as the
 * distance to the RV cavity united with the tricuspid inflow and the outflow tract, the cavity its wall is drawn around,
 * which the pericardium reads. True when the point is one of these.
 */
export function classifyRightVentricle(c: ClassifyCtx): boolean {
  const { m, hp, A, x, y, z, out, az } = c;
  const V = hp.valves;
  const s = hp.state.contraction;
  const rvTmp = c.rvSdf;
  rvCrescent(m, hp, A, x, y, z, az, rvTmp);
  const dRv = rvTmp[0]!;
  const dRvU = smin(dRv, rvInflowSdf(x, y, z, V.tv, hp.tvZ, rvTmp[2]!), 0.3);
  const fw = rvFreeWallNow(m.anatomy.rv.freeWallThicknessCm, s);
  const k = rvOutflowScale(s);
  // outflow: infundibulum → subpulmonary region as two tapering segments bowed anteriorly over the aortic root
  // the outflow tract and the pulmonary root move with the base (pvZ, decision 111): evaluated at the point shifted back
  const pvZ = hp.pvZ;
  const zo = z - pvZ;
  const dRvot = Math.min(
    sdRoundCone(
      x,
      y,
      zo,
      A.rvotA.x,
      A.rvotA.y,
      A.rvotA.z,
      A.rvotM.x,
      A.rvotM.y,
      A.rvotM.z,
      A.rvotRa * k,
      A.rvotRm * k,
    ),
    sdRoundCone(
      x,
      y,
      zo,
      A.rvotM.x,
      A.rvotM.y,
      A.rvotM.z,
      A.rvotB.x,
      A.rvotB.y,
      A.rvotB.z,
      A.rvotRm * k,
      A.rvotR * k,
    ),
  );
  // pulmonary trunk from the valve to the bifurcation; right branch behind the ascending aorta, left branch
  const dTrunk = pulmonaryTrunkDistance(A, pvZ, x, y, z);
  const vx = x - A.rvotB.x,
    vy = y - A.rvotB.y,
    vz = zo - A.rvotB.z;
  if (dTrunk < 0) {
    setSample(out, Tissue.Blood, dTrunk, vx, vy, vz, x, y, z, 0, Structure.PulmonaryArtery);
    return true;
  }
  if (dTrunk < PA_WALL_CM && dRvot > 0 && dRvU > 0) {
    setSample(
      out,
      Tissue.VesselWall,
      -Math.min(dTrunk, PA_WALL_CM - dTrunk),
      vx,
      vy,
      vz,
      x,
      y,
      z,
      0,
      Structure.PulmonaryArtery,
    );
    return true;
  }
  // tricuspid inflow: the RV cavity and its wall reach the whole annulus. The crescent is closed at the tricuspid
  // plane, so its wall ran as a floor 0.5-1.5 cm thick across the orifice, and in systole its free wall pulled in
  // while the annulus stayed put: the lateral hinge sat outside the heart in 6-10 of 10 frames of eleven cases.
  const dCavRv = smin(dRvU, dRvot, RV_OUTFLOW_BLEND_CM);
  // the pericardium wraps the wall drawn around this cavity: with the crescent and the inflow alone, the wall of the
  // outflow tract, which descends with the base, stood out of the sac in end-systole
  rvTmp[0] = dCavRv;
  if (dCavRv < 0) {
    const sc3 = 1 - 0.3 * s;
    let rvTrab = false;
    if (dRv < 0) {
      // moderator band: tapering muscular trabecula from the lower septomarginal band (0.34 cm) to the base of
      // the anterior papillary muscle (0.28 cm)
      const L = m.lv.lengthCm;
      const rIn = rvTmp[1]!;
      const rOut = rvTmp[2]!;
      const bx0 = -(rIn + 0.12),
        by0 = -0.2,
        bz0 = L * 0.6;
      const rB = rOut - fw * 1.2;
      const bx1 = rB * Math.cos(A.rvPapAz),
        by1 = rB * Math.sin(A.rvPapAz),
        bz1 = L * 0.68;
      const dBand = sdCapsule(x, y, z, bx0, by0, bz0, bx1, by1, bz1, 0.31);
      if (dBand < 0) {
        setSample(out, Tissue.Myocardium, dBand, 0, 0, 1, x, y, z, 0, Structure.ModeratorBand);
        return true;
      }
      const P = hp.rvPap;
      const dRp = sdRoundCone(x, y, z, P[0]!, P[1]!, P[2]!, P[3]!, P[4]!, P[5]!, P[6]!, P[7]!);
      if (dRp < 0) {
        setSample(out, Tissue.Myocardium, dRp, x, y, 0, x, y, z, 0, Structure.RvPapillary);
        return true;
      }
      // coarse RV endocardial trabecular meshwork along the free wall and RV apex (clear of septal gap)
      const trabDepth = rvTrabecularDepth(z, L, az);
      rvTrab = trabDepth > 0 && Math.hypot(x, y) > rIn + 0.12 && dRv + trabDepth > 0;
    }
    const rr = Math.hypot(x, y) || 1;
    // the supraventricular crest (decision 334): above the annulus the inflow column is atrium, and between it and the
    // outflow tract stands the muscular fold that parts the tricuspid orifice from the pulmonary one (Ho and
    // Nihoyannopoulos, Heart 2006). The smooth union of decision 214 joined them: right atrial blood against the
    // infundibulum's over 0.2-1.4 cm² in every case. The column keeps a free wall's thickness from the outflow tract.
    const zAnnulus = A.tvCenter.z + hp.tvZ + skirtOffsetAt(V.tv, x, y);
    if (dRvot >= dRvU && dRv >= 0 && z <= zAnnulus && dRvot < fw) {
      setSample(
        out,
        Tissue.Myocardium,
        // both positive where the crest stands
        -Math.min(fw - dRvot, dRvot - dRvU),
        x / rr,
        y / rr,
        0,
        x,
        y,
        z,
        0,
        Structure.RvWall,
      );
      return true;
    }
    setSample(
      out,
      rvTrab ? Tissue.Myocardium : Tissue.Blood,
      rvTrab ? -fw : dCavRv,
      x / rr,
      y / rr,
      0,
      x / sc3,
      y / sc3,
      rvTrab ? rvWallMaterialZ(c) : z,
      0,
      rvTrab
        ? Structure.RvWall
        : dRvot < dRvU
          ? Structure.Rvot
          : // the inflow column above the annulus is atrium (the annulus level itself since decisions 133 and 138)
            dRv >= 0 && z <= zAnnulus
            ? Structure.RaCavity
            : Structure.RvCavity,
    );
    return true;
  }
  if (dCavRv < fw) {
    // the free wall ends at its tricuspid hinge (decision 367), as the left ventricle's ends at its mitral one (decision
    // 327): above the annulus, around the ring and clear of the outflow tract, the atrium and the groove take its place
    const zHingeT = A.tvCenter.z + hp.tvZ + skirtOffsetAt(V.tv, x, y) - LV_WALL_BASAL_OVERHANG_CM;
    const ring = Math.hypot(x - V.tv.cx, y - V.tv.cy) - V.tv.R;
    if (z < zHingeT && dRvot >= fw && ring > -RV_HINGE_INNER_CM && ring < RV_HINGE_REACH_CM)
      return false;
    const rr = Math.hypot(x, y) || 1;
    setSample(
      out,
      Tissue.Myocardium,
      -Math.min(dCavRv, fw - dCavRv),
      x / rr,
      y / rr,
      0,
      x / (1 - 0.3 * s),
      y / (1 - 0.3 * s),
      rvWallMaterialZ(c),
      0,
      Structure.RvWall,
    );
    return true;
  }
  return false;
}
