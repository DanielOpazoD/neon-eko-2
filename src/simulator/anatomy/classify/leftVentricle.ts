import { LV_CUFF_CM, longitudinalLag, longitudinalLevel, mvLateralness, myocardialZ, tetherShare } from '../basalMotion';
import { setSurfaceNormal } from './surfaceGradient';
import { rootCoordinates } from './root';
import { Structure, Tissue } from '../tissue';
import { sdRoundCone, smax, smin } from '../sdf';
import { lvApicalTaper, lvCavitySdf } from '../lvShape';
import { fastAtan2, latticeNoise3 } from '@/core/noise';
import { smoothstep } from '@/core/vec3';
import { insideMitralOutline, mitralHingeZ, mitralInflowSdf } from '../mitralValve';
import {
  lvReferenceTrabecularRelief,
  lvTrabecularRelief,
  papillaryShoulder,
  papillaryFluting,
  septalCrestFactor,
  septalShare,
  septalApicalShift,
  septalDChordRadialCm,
  septalShoulder,
  septalShiftAt,
  wallThicknessAt,
} from '../lvWall';
import { lvSegmentCode, lvWallKind } from '../lvSegments';
import { lvMaterialFrame, lvRegionalMotion, regionalCavityOffset } from '../lvGeometry';
import { myoCos, myoSin } from '../myoFrame';
import { setSample, type ClassifyCtx } from './context';
import { LV_WALL_BASAL_OVERHANG_CM } from '../heartFrame';

/** Physiological systolic LV torsional twist (rad, matching Rodero CT / Kocabay 2014: -6.9° base → +13.0° apex). */
export const LV_TWIST_BASE_RAD = -0.1204;
export const LV_TWIST_APEX_RAD = 0.2269;
/** Reference normal end-systolic LV radial strain (1 − radialScale ≈ 0.33 at FE 62.5 %, phase 0.43). */
export const LV_TWIST_REF_RADIAL_STRAIN = 0.33;
/** Organic mural shoulder fillet (cm) blending analytic papillary muscles into the LV endocardium. */
export const PAP_MURAL_FILLET_CM = 0.2;

/** Smooth LV surface only. Does not sample trabeculae, papillary muscles or labels. */
export function lvWallFields(c: ClassifyCtx): void {
  const { m, hp, x, y, z, rootT, rootRr, rootR } = c;
  const lv = m.lv, zAnn = hp.zAnn, V = hp.valves;
  // local wall thickness by azimuth (septal thicker if IVS > PW) & level, regional motion across the segments
  const az = fastAtan2(y, x);
  const levelFrac = Math.min(1, Math.max(0, (z - zAnn) / Math.max(hp.lengthNow, 1)));
  c.az = az;
  c.levelFrac = levelFrac;
  // septal flattening (D-shape): the septum is pushed toward the LV centre by the RV; the LV ellipsoids are
  // evaluated at x − shift so that both endocardium and epicardium move (the RV crescent uses the same shift)
  const fine = !m.atrialVolumeReference && !m.calibratingChambers;
  const septalShift = septalShiftAt(hp.septalShiftCm, az, levelFrac);
  const xs =
    x -
    septalShift -
    (fine
      ? septalShoulder(septalShift, az) + septalApicalShift(hp.septalShiftCm, az, levelFrac)
      : 0);
  const dChord = fine ? septalDChordRadialCm(hp.septalShiftCm, az, levelFrac) : 0;
  const xEval = dChord !== 0 ? xs + dChord * Math.cos(az) : xs;
  const yEval = dChord !== 0 ? y + dChord * Math.sin(az) : y;
  const sh = lv.shape;
  const n = c.lvNormal;
  let dProf = lvCavitySdf(hp.prof, sh.ratio, xEval, yEval, z, n);
  // Under high systolic RV pressure the septum approaches a single chord.
  // Blend the unwarped oval with that half-space in Cartesian coordinates.
  // This avoids intersecting several angular lobes near the small ES lumen.
  if (fine && hp.septalShiftCm > 0.56 && levelFrac > 0.28 && levelFrac < 0.85) {
    const load = smoothstep(0.56, 0.83, hp.septalShiftCm) *
      smoothstep(0.28, 0.43, levelFrac) * (1 - smoothstep(0.65, 0.85, levelFrac));
    const oval = lvCavitySdf(hp.prof, sh.ratio, x, y, z, n);
    const plane = -0.8 * x + 0.6 * y - 0.54 * hp.rMax;
    const w = Math.min(1, Math.max(0, 0.5 + (plane - oval) / 1.5));
    dProf += load * (smax(oval, plane, 0.75) - dProf);
    n[0] = n[0]! + load * w * (-0.8 - n[0]!);
    n[1] = n[1]! + load * w * (0.6 - n[1]!);
    n[2] = n[2]! * (1 - load * w);
  }
  const nx0 = n[0]!,
    ny0 = n[1]!,
    nz0 = n[2]!;
  c.nx0 = nx0;
  c.ny0 = ny0;
  c.nz0 = nz0;
  // Regional wall motion, continuous across the segment borders: the share of the normal excursion the wall makes here
  // (1 when the case has no regional abnormality). An akinetic wall keeps its end-diastolic radius → the local cavity SDF
  // is shifted outward by the excursion it withholds, and the wall keeps its end-diastolic thickness (wallThicknessAt).
  const motion = m.regionalMeanFrac > 0 ? lvRegionalMotion(m.segAmp, az, levelFrac) : 1;
  const regional = regionalCavityOffset(lv, hp.rMax, az, levelFrac, motion);
  const tFull = wallThicknessAt(m, hp.thickK, az, levelFrac, motion);
  // the septum narrows under the membranous septum (decision 223); the atrium and the ventricle take the space
  const tNow = tFull * septalCrestFactor(az, z - zAnn);
  c.crestLoss = tFull - tNow;

  // Mitral inflow: the ventricle opens onto the whole annulus. The bullet profile is centred on the long axis and the
  // annulus 0.9 cm behind it, so the posterior and commissural hinges used to lie 0.2-0.8 cm (diastole) and up to
  // 1.2 cm (systole) inside the wall: the posterior leaflet grew out of myocardium and its insertion was lost. The
  // cavity and the wall around it are the smooth union of the profile with the annular outline, which narrows apically
  // into the profile (inflowTaper); basal to the hinges the column is atrium. The outflow tract and root keep their own
  // geometry.
  const inRootTube = rootT > -1.6 && rootRr < rootR + 0.2;
  const zHinge = mitralHingeZ(x, y, V.mitral);
  c.zHinge = zHinge;
  // The valve funnel was fitted on the unshortened inflow axis.
  const inflowZ = z + levelFrac * (hp.prof.capInwardCm ?? 0);
  const dInflow = inRootTube ? 1e3 : mitralInflowSdf(x, y, inflowZ, V.mitral);
  // these are read by the aortic root, atria and pericardium blocks even when this one classifies nothing
  // Thin the distal shell progressively, leaving the true apical cap,
  // the basal calipers and the calibrated endocardium fixed.
  const taper = fine ? smoothstep(0.70, 0.86, levelFrac) * (1 - smoothstep(0.9, 1, levelFrac)) : 0;
  // Preserve the common septal insertion as the free epicardial wall
  // tapers in diastole. Both faces reach the same systolic gain.
  const edTaper = 0.027 * smoothstep(-0.6, 1.0, x - 0.4 * y);
  const wallT = tNow * (1 - (edTaper + (0.13 - edTaper) * smoothstep(0.2, 0.9, hp.state.contraction))
    * (1 - smoothstep(1.05, 1.35, lv.ivsd)) * taper);
  // the regional offset moves the profile, as in the cavity above, not the inflow column: offset after the union, it
  // pushed the column out too, and at end-systole the akinetic basal inferior wall began 1-5 mm outside the blood, the
  // gap between them filled by the epicardial fat of the blocks below
  // Basal ellipticity redistributes the radial gain to the orthogonal
  // walls. The second harmonic has zero circumferential mean.
  let basal = 0;
  if (hp.prof.capInwardCm && levelFrac < 0.42) {
    const v = (Math.sqrt(3) * y - x) / (2 * Math.max(0.1, Math.hypot(x, y)));
    const gain = 0.5 * ((1 + v) * hp.prof.basalSeptalCm! + (1 - v) * hp.prof.basalLateralCm!);
    basal = gain * (2 * v * v - 1) * smoothstep(0.08, 0.18, levelFrac) * (1 - smoothstep(0.28, 0.42, levelFrac));
  }
  // On a scar the correction must carry the epicardium with the
  // endocardium. Only contracting muscle can take it up as thickening.
  const dEllR = smin(dProf - regional + (1 - motion) * basal, dInflow, 0.3);
  c.wallT = wallT;
  c.dEllR = dEllR;
  c.lvMotion = motion;
  c.lvInflow = dInflow;
  c.lvProfile = dProf - regional + basal;
}

function lvEpicardium(q: ClassifyCtx): number {
  rootCoordinates(q);
  lvWallFields(q);
  return q.dEllR - q.wallT;
}

/**
 * LV cavity, papillary muscles, wall and the annular-plane blood. Writes az, levelFrac, the cavity normal, dEllR,
 * wallT and inAnnularRegion for the blocks after it. True when the point is one of these.
 */
export function classifyLeftVentricle(c: ClassifyCtx): boolean {
  const { m, hp, A, x, y, z, out, rootT, rootRr, rootR, inRootLumen, inOutflowLumen } = c;
  const lv = m.lv;
  const zAnn = hp.zAnn;
  const V = hp.valves;
  lvWallFields(c);
  const { az, levelFrac, nx0, ny0, nz0, zHinge, dEllR, wallT, lvMotion: motion } = c;
  const inRootTube = rootT > -1.6 && rootRr < rootR + 0.2;
  // segment of the tissue here (decision 152)
  const segCode = lvSegmentCode(az, levelFrac, A.rvAzA, A.rvAzP);
  const rsc = hp.radialScale;
  const lsc = hp.longScale;
  const fine = !m.atrialVolumeReference && !m.calibratingChambers;
  const zApex = fine ? zAnn + hp.lengthNow : lv.lengthCm;
  // The wall's own radial scale: its endocardium is at that share of its end-diastolic radius, so its material
  // coordinates (speckle, trabeculae) stay with the tissue. With the global scale an akinetic wall, which stays where it
  // was, read material points up to 45 % further out at end-systole, and its speckle swept through it as if it moved.
  const rscWall = rsc + (1 - motion) * (1 - rsc);
  const uxW = x / rscWall,
    uyW = y / rscWall,
    mzW = (z - zApex) / lsc;
  const twistFrac = Math.max(0, Math.min(1.5, (1 - rscWall) / LV_TWIST_REF_RADIAL_STRAIN));
  const twistRad = twistFrac * (LV_TWIST_BASE_RAD + (LV_TWIST_APEX_RAD - LV_TWIST_BASE_RAD) * levelFrac);
  let trab = 0;
  if (levelFrac > 0.45) {
    if (fine) {
      // Project onto a cylinder in ED material space. A point farther along
      // the same ray must see exactly the same relief, even at peak twist.
      const az0 = (x * x + y * y > 1e-12 ? Math.atan2(y, x) : 0) - twistRad;
      const coarse = latticeNoise3(4.8 * Math.cos(az0) + 11.3, 4.8 * Math.sin(az0) + 2.9,
        mzW * 1.1 + 6.1, m.wallNoise) - 0.5;
      // Stagger the oblique bundles away from the septal shoulder in a
      // thin, dilated LV. Register them in ED material space so their
      // height, spacing and systolic twist stay unchanged.
      const bundleAz = az0 - 0.26 * (1 - smoothstep(0.24, 0.30, lv.lvpwd / lv.rMax));
      trab = lvApicalTaper(az0, levelFrac, rscWall) +
        rscWall * lvTrabecularRelief(bundleAz, mzW, levelFrac, coarse);
      // A disproportionately thick septum leaves less room for the
      // crests to project into the small LV lumen. Keep the recesses,
      // free wall and the compact septal thickness at their own depths.
      if (trab > 0 && lv.ivsd - lv.lvpwd > 0.25) {
        const crowding = smoothstep(0.25, 0.95, lv.ivsd - lv.lvpwd) * septalShare(az0, A.rvAzA, A.rvAzP);
        trab *= 1 - 0.65 * crowding * smoothstep(0, 0.03 * rscWall, trab);
      }
    } else {
      trab = lvReferenceTrabecularRelief(az, mzW, levelFrac,
        latticeNoise3(uxW * 2.6 + 11.3, uyW * 2.6 + 2.9, mzW * 1.1 + 6.1, m.wallNoise) - 0.5);
    }
  }
  // Radial regional motion cannot displace the basal clipping plane into the atrium.
  // Apply deformation before intersecting the ventricular half-space (decision 291).
  // Keep the basal fillet in material units as the bore contracts.
  const dCavR = smax(c.lvProfile + trab, zAnn - z, fine ? 0.6 * rscWall : 0.6);
  const dLvBlood = smin(dCavR, c.lvInflow, 0.3);
  c.inAnnularRegion = dEllR < 0 && z < zAnn && !inRootLumen;
  // Papillary muscles inside the cavity (smoothly filleted into the LV endocardium for organic mural shoulders)
  if (dLvBlood < 0) {
    const P = hp.paps;
    let dPa = sdRoundCone(x, y, z, P[0]!, P[1]!, P[2]!, P[3]!, P[4]!, P[5]!, P[6]!, P[7]!);
    let dPm = sdRoundCone(x, y, z, P[8]!, P[9]!, P[10]!, P[11]!, P[12]!, P[13]!, P[14]!, P[15]!);
    if (fine && dPm < 0.85) {
      // A shorter daughter splays along the mural tangent. Keep the main
      // tip as the origin of the two chordal fans throughout the beat.
      const inv = 1 / Math.max(0.1, Math.hypot(P[8]!, P[9]!));
      const tx = -P[9]! * inv, ty = P[8]! * inv;
      const branch = sdRoundCone(x, y, z,
        P[8]! + 0.18 * tx, P[9]! + 0.18 * ty, P[10]!,
        P[11]! + 0.54 * tx, P[12]! + 0.54 * ty, P[13]! + 0.14,
        0.86 * P[14]!, 0.91 * P[15]!);
      dPm = smin(dPm, branch, 0.09);
    }
    if (fine && z > P[5]! && z < P[10]!) {
      for (let i = 16; i < P.length; i += 8) {
        const branch = sdRoundCone(x, y, z, P[i]!, P[i + 1]!, P[i + 2]!,
          P[i + 3]!, P[i + 4]!, P[i + 5]!, P[i + 6]!, P[i + 7]!);
        if (i < 32) dPa = smin(dPa, branch, 0.08);
        else dPm = smin(dPm, branch, 0.08);
      }
    }
    // Fluting follows the same longitudinal material label as the wall.
    const papZ = fine ? mzW + lv.lengthCm : z / lsc;
    let rawPap = Math.min(dPa, dPm) + papillaryFluting(x / rsc, y / rsc, papZ);
    if (fine && rawPap < 0.55) {
      const i = dPa < dPm ? 0 : 8;
      const tangent = (y * P[i]! - x * P[i + 1]!) / Math.max(0.1, Math.hypot(P[i]!, P[i + 1]!));
      rawPap -= rscWall * papillaryShoulder(levelFrac, -dLvBlood / rscWall, tangent / rscWall);
      // A shallow groove marks the broad AL head. The PM groove tracks
      // the diverging axes, fading where they merge in the wall.
      const u = Math.min(1, Math.max(0, (P[i + 2]! - z) / (P[i + 2]! - P[i + 5]!)));
      const tip = (P[i + 4]! * P[i]! - P[i + 3]! * P[i + 1]!) / Math.max(0.1, Math.hypot(P[i]!, P[i + 1]!));
      // Redistribute the belly along the inward radius. The paired
      // fascicles share a foot, then split towards the chordal insertions.
      // Stop short of the tips and taper across the mural tangent to
      // avoid widening the long-axis silhouette of the column.
      const belly = smoothstep(0.0, 0.19, u) * (1 - smoothstep(0.44, 0.85, u));
      // Taper the shaft between belly and chordal head, returning
      // displaced lumen before reaching the terminal cleft.
      const shaft = smoothstep(0.41, 0.69, u) * (1 - smoothstep(0.80, 0.94, u));
      rawPap += 0.15 * rscWall * shaft;
      const across = (tangent - u * tip - (i === 0 ? 0.08 : 0.22)) / P[i + 6]!;
      const ridge = Math.max(0, 1 - (i === 0 ? 0.88 : 0.32) * across * across);
      rawPap -= belly * rscWall * ((i === 0 ? 0.36 : 0.38) * ridge - 0.06);
      const split = (tangent - u * tip - (i === 0 ? -0.09 : 0.09 + 0.18 * u)) / P[i + 6]!;
      const cleft = Math.max(0, 1 - 5 * split * split);
      rawPap += (u + 0.52 * belly) * (cleft * cleft * (i === 0 ? 0.08 * u : 0.18) - 0.035);
    }
    const dPap = m.atrialVolumeReference ? rawPap : smin(rawPap, -dLvBlood, PAP_MURAL_FILLET_CM);
    if (dPap < 0) {
      setSample(
        out,
        Tissue.Myocardium,
        dPap,
        x,
        y,
        0,
        x / rsc,
        y / rsc,
        papZ,
        0,
        Structure.PapillaryMuscle,
      );
      return true;
    }
    // LV blood (the inflow column basal to the hinge plane belongs to the atrium)
    setSample(
      out,
      Tissue.Blood,
      dLvBlood,
      nx0,
      ny0,
      nz0,
      x / rsc,
      y / rsc,
      mzW,
      0,
      dCavR >= 0 && z < zHinge ? Structure.LaCavity : Structure.LvCavity,
    );
    return true;
  }
  // Ventricular wall: shell of local thickness around the *unclipped* profile, apical to (slightly above)
  // the hinge at this azimuth (decision 327): the annulus is a saddle, and a wall that ended at the mean annular plane
  // hung 3-4 mm past the septal hinge into the left atrium in the four-chamber view, under the hinge, where the
  // commissural hinges sit apical of the plane. The annular plane itself is not a wall: it holds the mitral orifice,
  // the LVOT and fibrous tissue.
  // the trabeculated inner surface belongs to the wall: from the rough endocardium to the smooth epicardium
  if (
    (dEllR + trab >= 0 || (!m.atrialVolumeReference && z >= zAnn)) &&
    dEllR < wallT &&
    z >= zHinge - LV_WALL_BASAL_OVERHANG_CM &&
    !inOutflowLumen
  ) {
    const dWall = Math.max(0, dEllR);
    // the wall label follows the AHA wall of the segment, bounded by the RV insertions (decision 154)
    const wall = lvWallKind(segCode);
    const structure =
      z > lv.lengthCm - 0.6
        ? Structure.LvApex
        : wall === 1
          ? Structure.LvWallSeptal
          : wall === 2
            ? Structure.LvWallAnterior
            : wall === 3
              ? Structure.LvWallInferior
              : Structure.LvWallLateral;
    const nearEpi = wallT - dWall < dWall;
    // The only coherent interface of the wall is its smooth epicardium: the trabeculated endocardium is rough at the
    // wavelength and scatters, it does not reflect. Until decision 144 the sample distance reached the endocardium too
    // and the renderer drew a specular line along it, so the wall read brightest at its inner edge (1.24-1.32 of the
    // mid-wall grey against 0.80-0.84 in CAMUS Good, whose edge pixels mix with blood).
    const dIn = nearEpi ? -(wallT - dWall) : -wallT;
    const sign = nearEpi ? 1 : -1;
    const ct = Math.cos(twistRad),
      st = Math.sin(twistRad);
    const mxW = uxW * ct + uyW * st,
      myW = -uxW * st + uyW * ct;
    setSample(
      out,
      Tissue.Myocardium,
      dIn,
      sign * nx0,
      sign * ny0,
      sign * nz0,
      mxW,
      myW,
      mzW,
      0,
      structure,
    );
    // where across the wall the sample lies, for the fibre helix of the renderer (decision 144)
    out.transmural = Math.min(1, Math.max(0, dWall / wallT));
    const twistPerCm = twistFrac * (LV_TWIST_APEX_RAD - LV_TWIST_BASE_RAD) / lv.lengthCm;
    // Evaluate the full resting fibre frame at its material depth. The
    // macroscopic wall and its classifier coordinates stay unchanged.
    let materialZ = mzW;
    if (hp.basal && z < zApex) {
      const b = hp.basal;
      const lat = mvLateralness(x, y, A.mvCenter.x, A.mvCenter.y);
      const level = longitudinalLevel(z, zAnn, zApex);
      const share = tetherShare(m, az, level, lat, b.septal, b.lateral);
      const excursion = (b.lv + b.delta * lat) * share + longitudinalLag(b, az, level, lat);
      // Preserve MAPSE labels up to the cap. Undo its independent
      // displacement with zero slope at the junction and full travel
      // at the pole. Differentiate the same map in tissueClutterVelocity.
      const inward = lv.lengthCm - zApex;
      const u = Math.max(0, 1 + (z - zApex) / Math.max(0.1, 0.6 - inward));
      materialZ = myocardialZ(z + inward * u * u, 0, lv.lengthCm, excursion, LV_CUFF_CM) - lv.lengthCm;
    }
    lvMaterialFrame(
      out, m, dEllR, uxW, uyW, materialZ, rscWall, lsc, hp.thickK, motion,
      myoCos(twistRad), myoSin(twistRad), twistPerCm, nx0, ny0, nz0,
    );
    if (nearEpi) setSurfaceNormal(c, lvEpicardium, 0);
    out.segment = segCode;
    // chronic scar where the wall has lost its motion: full when akinetic, none above half the normal excursion
    out.scar = Math.min(1, Math.max(0, (0.5 - motion) / 0.4));
    return true;
  }
  // Annular plane region (inside the ellipsoid but basal to the annulus): mitral orifice is blood
  // continuous with the LA; the LVOT is handled by the aortic tube next; the rest is fibrous tissue.
  if (c.inAnnularRegion) {
    // the mitral orifice column basal to the annular plane is atrial blood (the LV ends at the annulus); it follows the
    // D-shaped annulus, so in front of the straight segment the aortomitral curtain and the outflow tract remain
    if (insideMitralOutline(x, y, V.mitral) && (m.atrialVolumeReference || !inRootTube)) {
      setSample(out, Tissue.Blood, -0.3, 0, 0, 1, x, y, z, 0, Structure.LaCavity);
      return true;
    }
  }
  return false;
}
