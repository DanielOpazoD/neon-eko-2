import { setSurfaceNormal } from './surfaceGradient';
import { fastAtan2 } from '@/core/noise';
import { smoothstep } from '@/core/vec3';
import { Structure, Tissue } from '../tissue';
import { sdCapsule, sdRoundCone, smin } from '../sdf';
import { skirtOffsetAt, tvInflowSdf } from '../valveSkirt';
import {
  rvCrescent, rvInflowSdf, rvMaterialFrame, rvRadialState, rvReferenceTrabecularDepth,
  rvSeptomarginalInset, rvTrabecularInset,
} from '../rv';
import { ctx, setSample, type ClassifyCtx } from './context';
import { LV_WALL_BASAL_OVERHANG_CM } from '../heartFrame';
import { PA_WALL_CM, pulmonaryTrunkDistance } from '../greatVessels';

function pulmonarySurface(q: ClassifyCtx, side: number): number {
  return side * pulmonaryTrunkDistance(q.A, q.hp.pvZ, q.x, q.y, q.z);
}

/** Thicken just the compact layer (4 → 5 mm normal, 7 → 8.75 mm in PH).
 * Endocardial trabeculae and the external sac have their own boundaries. */
export function rvFreeWallNow(freeWallCm: number, contraction: number): number {
  return freeWallCm * (1 + 0.25 * contraction);
}

/**
 * Blend (cm) of the smooth union between the RV body and the outflow cones (decision 214): the inflow sinus narrows into
 * the infundibulum without a boundary (Ho and Nihoyannopoulos, Heart 2006). A plain union left a crease between the two
 * lumens, and in systole, when the body pulled in, a band of wall a centimetre thick between them in the long axis.
 */
export const RV_OUTFLOW_BLEND_CM = 0.6;
/** Systolic inward radial shift (XY center fraction) & lumen shortening of the muscular proximal/mid RVOT cones. */
export const RVOT_INWARD_A = 0.08;
export const RVOT_INWARD_M = 0.05;
export const RVOT_RADIAL_A = 0.18;
export const RVOT_RADIAL_M = 0.14;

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

/** Homogeneous systolic scale factor (center inward shift or lumen shortening) for the muscular proximal/mid RVOT. */
export function rvotContractionScale(sEff: number, factor: number): number {
  return 1 - factor * Math.max(0, Math.min(1.2, sEff));
}

/** Invert longitudinal shortening from the moving tricuspid hinge to the fixed apex. */
function rvWallMaterialZ(c: ClassifyCtx) {
  const apex = c.A.rvApexFrac * c.m.lv.lengthCm;
  const basal = Math.max(0, Math.min(1, (apex - c.z) / Math.max(0.5, apex - c.A.tvCenter.z - c.hp.tvZ)));
  return c.z - c.hp.tvZ * basal;
}

/** Cavity + inflow + outflow used by both the wall and the smooth epicardial union. */
export function rvWallFields(c: ClassifyCtx): void {
  const { m, hp, A, x, y, z, az } = c;
  const V = hp.valves;
  const s = hp.state.contraction;
  const rvTmp = c.rvSdf;
  rvCrescent(m, hp, A, x, y, z, az, rvTmp);
  const dRv = rvTmp[0]!;
  const dRvU = smin(dRv, rvInflowSdf(x, y, z, V.tv, hp.tvZ, rvTmp[2]!, !m.atrialVolumeReference), 0.3);
  const sEff = rvRadialState(hp.rvRadialTvZ ?? hp.tvZ, A.rvTapseCm, s) * A.rvRadialScale;
  const kB = rvOutflowScale(s);
  const cA = m.atrialVolumeReference ? 1 : rvotContractionScale(sEff, RVOT_INWARD_A);
  const cM = m.atrialVolumeReference ? 1 : rvotContractionScale(sEff, RVOT_INWARD_M);
  const kA = m.atrialVolumeReference ? kB : rvotContractionScale(sEff, RVOT_RADIAL_A);
  const kM = m.atrialVolumeReference ? kB : rvotContractionScale(sEff, RVOT_RADIAL_M);
  // outflow: infundibulum → subpulmonary region as two tapering segments bowed anteriorly over the aortic root
  // the outflow tract and the pulmonary root move with the base (pvZ, decision 111); proximal/mid muscular
  // infundibulum (rvotA/rvotM) contracts homogeneously inward with the anterior RV free wall while rvotB stays
  // anchored to the fibrous pulmonary annulus and trunk.
  const pvZ = hp.pvZ;
  const zo = z - pvZ;
  const dRvotA = sdRoundCone(
    x,
    y,
    zo,
    A.rvotA.x * cA,
    A.rvotA.y * cA,
    A.rvotA.z,
    A.rvotM.x * cM,
    A.rvotM.y * cM,
    A.rvotM.z,
    A.rvotRa * kA,
    A.rvotRm * kM,
  );
  const dRvotB = sdRoundCone(
    x,
    y,
    zo,
    A.rvotM.x * cM,
    A.rvotM.y * cM,
    A.rvotM.z,
    A.rvotB.x,
    A.rvotB.y,
    A.rvotB.z,
    A.rvotRm * kM,
    A.rvotR * kB,
  );
  const dRvot = m.atrialVolumeReference ? Math.min(dRvotA, dRvotB) : smin(dRvotA, dRvotB, 0.06);
  c.rvBody = dRv;
  c.rvInflow = dRvU;
  c.rvOutflow = dRvot;
  rvTmp[0] = smin(dRvU, dRvot, RV_OUTFLOW_BLEND_CM);
}

/** Offset the two radial faces independently. Offsetting all four faces
 * with a shared cutoff also grew an isolated strip parallel to the septum.
 * Leave rvSdf[0] smooth for epicardium, pericardium and wall transport. */
function rvEndocardium(c: ClassifyCtx): number {
  const { m, hp, A, x, y, az, rvSdf } = c;
  const d = rvSdf[0]!;
  const mz = rvWallMaterialZ(c);
  const width = rvSdf[2]! - rvSdf[1]!;
  if (mz <= 0.24 * m.lv.lengthCm || width <= 0 || m.atrialVolumeReference || m.calibratingChambers) return d;
  const e = rvRadialState(hp.rvRadialTvZ ?? hp.tvZ, A.rvTapseCm, hp.state.contraction) * A.rvRadialScale;
  const r = Math.hypot(x, y);
  // A ridge merges into the moving anterior papillary base. Avoid
  // superimposing its full height where the muscle already fills the
  // footprint. Use the same taper along the entire radial line.
  const p = hp.rvPap;
  // The septomarginal insertion fans out with the annulus (u=1 in
  // dBand below). Share that footprint with the trabecular relief,
  // otherwise a second ridge crosses the band during contraction.
  const spread = 1.6 * Math.max(0, A.tvR - 1.7);
  const u = ((y * p[0]! - x * p[1]!) / Math.max(0.1, r) + spread) / (0.65 + spread);
  const v = (c.z - p[2]!) / 0.85;
  const foot = x < 0 ? Math.max(0, 1 - u * u - v * v) : 0;
  const inset = rvTrabecularInset(mz, m.lv.lengthCm, az, width, e) * (1 - 0.48 * foot * foot);
  const septal = rvSeptomarginalInset(mz / m.lv.lengthCm, az, width);
  // The tricuspid inlet can approach the free wall from the outside.
  // Carry its blend at the ridge's foot along the whole radial line.
  // Sampling it at each depth can split a ridge off the compact wall.
  let free = r - rvSdf[2]! + inset - c.rvInflow;
  if (free > 0) {
    const k = rvSdf[2]! / Math.max(0.1, r);
    const inlet = tvInflowSdf(x * k, y * k, c.z, hp.valves.tv, hp.tvZ);
    free += smin(0, Math.max(0, inlet), 0.3);
    // Fade in at the start of the trabecular chart over the maximum
    // displacement of the smooth union (0.3 / 4 cm).
    free *= smoothstep(0, 0.075, mz - 0.36 * m.lv.lengthCm);
  }
  return d + Math.max(0, Math.min(width, free), septal - (c.rvBody - (rvSdf[1]! - r)));
}

function rvSurface(q: ClassifyCtx, face: number): number {
  q.az = fastAtan2(q.y, q.x);
  rvWallFields(q);
  return face < 0 ? -rvEndocardium(q) : q.rvSdf[0]!;
}

// In the overlap with the tricuspid inlet, a diagonal tetrahedral probe can
// cross the inflow limiter at only one corner. Sample opposing axes 10 µm
// apart from the centre on protruding ridges, keeping the compact-wall path.
const ridgeProbe: ClassifyCtx = { ...ctx, rvSdf: new Float64Array(3) };
function setRvRidgeNormal(c: ClassifyCtx, fw: number): void {
  const q = ridgeProbe;
  q.m = c.m;
  q.hp = c.hp;
  q.A = c.A;
  let nx = 0, ny = 0, nz = 0;
  for (let i = 0; i < 6; i++) {
    const sign = i % 2 === 0 ? 1 : -1;
    q.x = c.x + (i < 2 ? sign * 0.001 : 0);
    q.y = c.y + (i >= 2 && i < 4 ? sign * 0.001 : 0);
    q.z = c.z + (i >= 4 ? sign * 0.001 : 0);
    const inner = rvSurface(q, -1);
    // Round the medial-axis switch deep inside coarse bundles. This
    // leaves both zero surfaces fixed and avoids a step in the normal.
    const value = -sign * smin(-inner, fw - q.rvSdf[0]!, 0.04);
    if (i < 2) nx += value;
    else if (i < 4) ny += value;
    else nz += value;
  }
  const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
  if (len > 1e-7) {
    c.out.nx = nx / len;
    c.out.ny = ny / len;
    c.out.nz = nz / len;
  }
}

/**
 * RV: crescent around the septum, infundibulum, outflow, pulmonary trunk and branches. Leaves c.rvSdf[0] as the
 * distance to the RV cavity united with the tricuspid inflow and the outflow tract, the cavity its wall is drawn around,
 * which the pericardium reads. True when the point is one of these.
 */
export function classifyRightVentricle(c: ClassifyCtx): boolean {
  const { m, hp, A, x, y, z, out, az } = c;
  const V = hp.valves, s = hp.state.contraction, pvZ = hp.pvZ, zo = z - pvZ;
  rvWallFields(c);
  const { rvSdf: rvTmp, rvBody: dRv, rvInflow: dRvU, rvOutflow: dRvot } = c;
  const dCavRv = rvTmp[0]!;
  const fw = rvFreeWallNow(m.anatomy.rv.freeWallThicknessCm, s);
  // pulmonary trunk from the valve to the bifurcation; right branch behind the ascending aorta, left branch
  const dTrunk = pulmonaryTrunkDistance(A, pvZ, x, y, z);
  const vx = x - A.rvotB.x,
    vy = y - A.rvotB.y,
    vz = zo - A.rvotB.z;
  if (dTrunk < 0) {
    // The rounded root cap overlaps the infundibulum. Keep its continuous blood
    // surface, but separate the two flow domains at the moving pulmonary annulus.
    const ventricular = vx * A.paDir.x + vy * A.paDir.y + vz * A.paDir.z < 0;
    setSample(out, Tissue.Blood, dTrunk, vx, vy, vz, x, y, z, 0,
      ventricular ? Structure.Rvot : Structure.PulmonaryArtery);
    return true;
  }
  if (dTrunk < PA_WALL_CM && dRvot > 0 && dRvU > 0 && (m.atrialVolumeReference || dCavRv > 0)) {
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
    // Follow the local intima/adventitia over the valve-to-trunk transition
    // and through the bifurcation, including the taper of the right branch.
    if (!m.atrialVolumeReference && !m.calibratingChambers)
      setSurfaceNormal(c, pulmonarySurface, dTrunk < PA_WALL_CM - dTrunk ? -1 : 1);
    return true;
  }
  // tricuspid inflow: the RV cavity and its wall reach the whole annulus. The crescent is closed at the tricuspid
  // plane, so its wall ran as a floor 0.5-1.5 cm thick across the orifice, and in systole its free wall pulled in
  // while the annulus stayed put: the lateral hinge sat outside the heart in 6-10 of 10 frames of eleven cases.
  if (dCavRv < 0) {
    const sc3 = 1 - 0.3 * s;
    let rvTrab = false;
    let endo = dCavRv;
    const fine = !m.atrialVolumeReference && !m.calibratingChambers;
    // The smooth union can extend beyond the unblended crescent. Carry the
    // same endocardial surface all the way to the tricuspid inlet.
    if (fine) {
      endo = rvEndocardium(c);
      rvTrab = endo > 0;
    }
    if (dRv < 0 && !rvTrab) {
      // Follow the two moving radial faces. The septomarginal bundle is
      // narrow axially and fans anteriorly into the papillary insertion.
      // The old capsule only touched the septum in long-axis sections.
      const L = m.lv.lengthCm;
      const rIn = rvTmp[1]!;
      const rOut = rvTmp[2]!;
      let dBand = 1e3;
      if (fine) {
        if (x < 0) {
          const u = Math.min(1, Math.max(0, (Math.hypot(x, y) - rIn) / Math.max(0.1, rOut - rIn)));
          const y0 = -0.06 + u * (0.06 + rOut * Math.sin(A.rvPapAz));
          // Bow toward the apex between the two moving attachments.
          // The free span narrows before flaring into the papillary base.
          const arch = 4 * u * (1 - u);
          const z0 = hp.zAnn + (L - hp.zAnn) * (0.64 + 0.07 * u + 0.022 * arch);
          // As the tricuspid annulus dilates the bundle fans anteriorly.
          // Preserve its posterior edge and thin the expanded sheet.
          const spread = Math.max(0, A.tvR - 1.7) * (1.2 + 0.4 * u);
          const w = 0.39 + 0.26 * u;
          const t = (y - y0 - spread) / (w + spread);
          const h = (z - z0) / (0.195 + 0.025 * u - 0.024 * arch) * (1 + 0.75 * spread / w);
          dBand = 0.18 * (Math.hypot(t, h) - 1);
        }
      } else {
        const rB = rOut - fw * 1.2;
        dBand = sdCapsule(x, y, z, -(rIn + 0.12), -0.2, L * 0.6,
          rB * Math.cos(A.rvPapAz), rB * Math.sin(A.rvPapAz), L * 0.68, 0.31);
      }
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
      if (!fine) {
        const trabDepth = rvReferenceTrabecularDepth(z, L, az);
        rvTrab = trabDepth > 0 && Math.hypot(x, y) > rIn + 0.12 && dRv + trabDepth > 0;
      }
    }
    const rr = Math.hypot(x, y) || 1;
    // the supraventricular crest (decision 334): above the annulus the inflow column is atrium, and between it and the
    // outflow tract stands the muscular fold that parts the tricuspid orifice from the pulmonary one (Ho and
    // Nihoyannopoulos, Heart 2006). The smooth union of decision 214 joined them: right atrial blood against the
    // infundibulum's over 0.2-1.4 cm² in every case. The column keeps a free wall's thickness from the outflow tract.
    const zAnnulus = A.tvCenter.z + hp.tvZ + skirtOffsetAt(V.tv, x, y, !m.atrialVolumeReference);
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
      rvMaterialFrame(out, m, hp, A, x, y, z, rvWallMaterialZ(c), dRvot, fw);
      return true;
    }
    setSample(
      out,
      rvTrab ? Tissue.Myocardium : Tissue.Blood,
      rvTrab ? (fine ? -smin(endo, fw - dCavRv, 0.04) : -fw) : endo,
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
    if (rvTrab) {
      if (fine) setRvRidgeNormal(c, fw);
      rvMaterialFrame(out, m, hp, A, x, y, z, out.mz, dCavRv, fw);
    }
    return true;
  }
  if (dCavRv < fw) {
    // the free wall ends at its tricuspid hinge (decision 367), as the left ventricle's ends at its mitral one (decision
    // 327): above the annulus, around the ring and clear of the outflow tract, the atrium and the groove take its place
    const zHingeT = A.tvCenter.z + hp.tvZ + skirtOffsetAt(V.tv, x, y, !m.atrialVolumeReference) - LV_WALL_BASAL_OVERHANG_CM;
    const ring = Math.hypot(x - V.tv.cx, y - V.tv.cy) - V.tv.R;
    if (
      z < zHingeT &&
      dRvot >= (m.atrialVolumeReference ? fw : fw + 0.35) &&
      ring > -RV_HINGE_INNER_CM &&
      ring < RV_HINGE_REACH_CM &&
      (m.atrialVolumeReference || y <= V.tv.cy + 1.8)
    )
      return false;
    const rr = Math.hypot(x, y) || 1;
    const endo = rvEndocardium(c);
    setSample(
      out,
      Tissue.Myocardium,
      -Math.min(endo, fw - dCavRv),
      x / rr,
      y / rr,
      0,
      x / (1 - 0.3 * s),
      y / (1 - 0.3 * s),
      rvWallMaterialZ(c),
      0,
      Structure.RvWall,
    );
    setSurfaceNormal(c, rvSurface, endo < fw - dCavRv ? -1 : 1);
    rvMaterialFrame(out, m, hp, A, x, y, z, out.mz, dCavRv, fw);
    return true;
  }
  return false;
}
