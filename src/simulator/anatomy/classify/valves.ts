import { smoothstep } from '@/core/vec3';
import type { HeartPose } from '../heartPose';
import { chordExtraReflect, CHORD_STRIDE, CHORD_SUPPORT_CM } from '../chordae';
import { Structure, Tissue } from '../tissue';
import { sdCapsule, sdSegmentChain, sdTorusZ, type ChainHit } from '../sdf';
import {
  aorticCoaptHalf,
  aorticCoaptNodule,
  aorticContactBand,
  aorticCuspDistance,
  aorticHit,
  aorticLunuleSweep,
  aorticMineralFraction,
  aorticOutwardNodule,
  aorticPlaqueMottle,
  aorticStiffness,
  cuspCalciumPatch,
} from '../aorticValve';
import {
  MITRAL_ANNULUS_CALCIUM_SHARE,
  MITRAL_ANNULUS_RADIUS_CM,
  mitralAnnulusCalcium,
  mitralAnnulusDistance,
  mitralAnnulusMineralFraction,
  mitralCalciumPatch,
  mitralDistance,
  mitralHit,
  mitralHalfThickness,
  mitralTipFeatherScale,
  SHEET_MARGIN_CM,
  mitralLeafletCalcium,
} from '../mitralValve';
import { TWO_PI, skirtDistance, skirtHit, skirtOffset, skirtWarpScale } from '../valveSkirt';
import { setSample, type ClassifyCtx } from './context';

const chainHit: ChainHit = { d: 0, frac: 0 };
const ringNormal = { x: 0, y: 0, z: 0, macShellCm: 0 };

// Distance to the same non-circular, saddle-shaped tube used for classification.
function tricuspidRingDistance(V: HeartPose['valves'], x: number, y: number, z: number): number {
  const q = V.tvRing;
  const wr = skirtWarpScale(V.tv, x - q[0], y - q[1]);
  const freeWall = Math.max(0, -(x - q[0]) / q[3]);
  // The lateral anchor narrows from 1.04 to 0.93 mm as it stretches in systole.
  // Checked ahead of the leaflet skirt so the bright hinge is never occluded without pulling
  // the TAPSE cursor laterally into the curved mid-RV free wall.
  return sdTorusZ(
    q[0] + (x - q[0]) * wr,
    q[1] + (y - q[1]) * wr,
    z - skirtOffset(V.tv, Math.atan2(y - q[1], x - q[0])),
    q[0],
    q[1],
    q[2],
    q[3],
    0.09 * (1 + (0.16 - 0.13 * V.tv.closed) * Math.min(1, freeWall)),
  );
}

function nearSheet(out: ClassifyCtx['out'], gap: number, half: number, nx: number, ny: number, nz: number) {
  if (!(half > 0 && gap >= 0 && gap < out.sheetGap!)) return;
  const length = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
  out.thinCm = 2 * half;
  out.sheetGap = gap;
  out.sheetNx = nx / length;
  out.sheetNy = ny / length;
  out.sheetNz = nz / length;
}

/** Membranes and annuli. Off-axis M-mode quadrature only needs this subset. */
export function classifyValveSheets(c: ClassifyCtx): boolean {
  const { m, hp, A, x, y, z, out, rootT, rootRr, rootCuspR, rootQx, rootQy, rootQz, rootPhi } = c;
  const V = hp.valves;
  const hit = chainHit;
  out.thinCm = 0;
  out.sheetGap = SHEET_MARGIN_CM;
  // mitral leaflets: anterior leaflet on the aortomitral curtain, posterior around the rest of the D-shaped annulus
  {
    const t = mitralDistance(x, y, z, V.mitral);
    // The geometric SDF includes a support margin on both sides. It is
    // neither collagen nor mineral. The mid-surface does not move.
    const padding = !V.mitral.reference && mitralHit.d < t + SHEET_MARGIN_CM
      ? mitralHalfThickness(0, mitralHit.frac, mitralHit.w) * mitralTipFeatherScale(V.mitral.thickness, mitralHit.frac) : 0;
    if (mitralHit.d < t) {
      const mv = V.mitral;
      const mitral = m.anatomy.mitral;
      const scale = A.mvR / mv.R;
      const length = mitralHit.leaflet === 0
        ? mitral.anteriorLeafletLengthCm : mitral.posteriorLeafletLengthCm;
      const basal = Number(mitral.calcificationPattern === 'degenerative-basal');
      setSample(
        out,
        Tissue.Valve,
        mitralHit.d - t,
        mitralHit.nx,
        mitralHit.ny,
        mitralHit.nz,
        A.mvCenter.x + (x - mv.cx - mitralHit.insetX) * scale,
        A.mvCenter.y + (y - mv.cy - mitralHit.insetY) * scale,
        length * mitralHit.frac,
        mitralLeafletCalcium(mitral.calcification, mitralHit.frac, mitralHit.leaflet, basal, mitralHit.q),
        mitralHit.leaflet === 0 ? Structure.MitralAnterior : Structure.MitralPosterior,
      );
      out.thinCm = 2 * (t - padding);
      out.sheetGap = mitralHit.d - (t - padding);
      // Rheumatic disease mineralizes commissural/nodular leaflet plaques; degenerative-basal
      // disease extends posterior MAC smoothly from the mural annulus into the basal posterior leaflet.
      if (mitral.calcification > 0) {
        // Even the fused tips retain a fibrous component.
        // A symmetric transition about the material face preserves the
        // core's integrated mass independently of echo brightness.
        const u = padding > 0 ? Math.min(1, (t - mitralHit.d) / (2 * padding)) : 1;
        const core = u * u * (3 - 2 * u);
        if (!basal) {
          out.mineralFraction = 0.85 * mitral.calcification * core *
            mitralCalciumPatch(mitralHit.frac, mitralHit.q, mitralHit.leaflet);
        } else if (mitralHit.leaflet === 1) {
          const bf = Math.max(0, Math.min(1, (mitralHit.frac - 0.08) / 0.40));
          const basalPatch = 1 - bf * bf * (3 - 2 * bf);
          const aq = Math.max(0, Math.min(1, (Math.abs(mitralHit.q) - 0.55) / 0.40));
          const basalArc = 1 - aq * aq * (3 - 2 * aq);
          out.mineralFraction = Math.min(1, 1.15 * mitral.calcification * core * basalPatch * basalArc);
        }
      }
      return true;
    }
    nearSheet(out, mitralHit.d - (t - padding), t - padding, mitralHit.nx, mitralHit.ny, mitralHit.nz);
  }
  // aortic cusps: pockets hung from the crown-shaped attachment on the sinus wall
  const sweep = V.cuspCount === 3 && rootT > 0 && rootRr < V.root.avR && !m.atrialVolumeReference
    ? aorticLunuleSweep(rootRr / V.root.avR, V.aortic.open, aorticStiffness(V.aortic.thickness)) : 0;
  const cuspPhi = rootPhi - sweep;
  if (rootT > -0.5 && rootRr < rootCuspR + 0.02) {
    const baseHalf = aorticCuspDistance(V.aortic, V.root, rootT, rootRr, cuspPhi, m.atrialVolumeReference);
    const calcium = m.anatomy.aorticValve.calcification;
    const deposit = calcium > 0 && baseHalf > 0 ? cuspCalciumPatch(aorticHit.frac, rootPhi, V.cuspCount) : 0;
    const stiff = aorticStiffness(V.aortic.thickness);
    // Keep the calcific sinus bridge active through late-systolic closure (`open ≈ 0.33` in
    // severe AS) so PSAX-AV end-systole never loses its calcific cusp mass, while closed ED
    // (`open = 0`) remains exact 0.
    const uOpen = Math.min(1, Math.max(0, (V.aortic.open - 0.14) / 0.16));
    const sOpen = stiff * uOpen * uOpen * (3 - 2 * uOpen);
    const outCone =
      aorticHit.signedOut > 0
        ? Math.min(1, Math.max(0, (aorticHit.signedOut / Math.max(1e-4, aorticHit.d) - 0.35) / 0.65))
        : 0;
    // In open systole above the annulus (rootT > 0.24), points out near the 1.60-1.77 cm sinus wall project onto
    // basal segment 0->1 (frac -> 0); flooring `nodFrac` smoothly by axial height keeps the aortic-face calcific
    // masses continuous from the cusp margin all the way into the sinus wall without touching the annulus or inner GOA.
    const sinusFloor = sOpen * Math.min(1, Math.max(0, (rootT - 0.24) / 0.24)) * 0.72;
    const nodFrac = Math.max(aorticHit.frac, sinusFloor);
    const rawNodule =
      calcium > 0 && stiff > 0 && baseHalf > 0 && outCone > 0
        ? aorticOutwardNodule(nodFrac, rootPhi, V.cuspCount, aorticHit.aq)
        : 0;
    const outNodule = rawNodule * Math.min(1, aorticHit.signedOut / 0.04) * outCone;
    // Outward aortic-face calcific masses bulge into the sinuses in closed diastole (0.30 cm) and thicken
    // asymmetrically on calcified cusp bellies (~0.55 cm) while anchoring all the way to the sinus wall at
    // fused commissures (`commAnchor`) so 3 distinct craggy calcified cusps + dark sinus blood pockets read cleanly.
    const uCommA = Math.min(1, Math.max(0, (aorticHit.aq - 0.45) / 0.4));
    const commAnchor = uCommA * uCommA * (3 - 2 * uCommA);
    const outReach = Math.min(1, outNodule * (1 + 0.65 * sOpen));
    const outThick = (0.30 + (0.28 + 0.62 * commAnchor) * sOpen) * calcium * stiff * outReach;
    // Thin the relaxed belly between the hinge and the nodulus. Leave
    // the free margin, mineral and open ejection profiles untouched.
    const belly = m.atrialVolumeReference ? 0 : (1 - stiff) * (1 - smoothstep(0, 0.12, V.aortic.open))
      * smoothstep(0.08, 0.30, aorticHit.frac) * (1 - smoothstep(0.65, 0.94, aorticHit.frac));
    const half = baseHalf * (1 - 0.105 * belly) + 0.09 * calcium * deposit + outThick;
    if (aorticHit.d < half) {
      const ur = 1 / (rootRr || 1);
      const ax = A.avAxis;
      // Retain a small diffuse mineral component between exposed nodules.
      const calBase = 0.26 - 0.24 * sOpen;
      const commOpen = sOpen * Math.min(1, Math.max(0, (aorticHit.aq - 0.55) / 0.3));
      const outerOpen = sOpen * Math.min(1, Math.max(0, (aorticHit.signedOut - 0.12) / 0.12));
      const depScale = 1 - 0.56 * Math.max(commOpen, outerOpen);
      const mottle = sOpen > 0 ? aorticPlaqueMottle(rootRr, rootPhi, aorticHit.frac) : 1;
      // Use un-damped `rawNodule` (with smooth signedOut ramp) inside the open bridged sinus body so mottled
      // calcific brightness extends evenly all the way to the sinus wall without dropping into a dark outer moat.
      const brightNod = rawNodule * Math.min(1, aorticHit.signedOut / 0.04);
      const openNod = brightNod * (1 - sOpen + sOpen * (0.28 + 0.72 * mottle));
      const nodScale = 0.84 + 0.10 * sOpen;
      const nodSignal = Math.max(depScale * deposit, nodScale * openNod);
      setSample(
        out,
        Tissue.Valve,
        aorticHit.d - half,
        aorticHit.nr * rootQx * ur + aorticHit.nt * ax.x,
        aorticHit.nr * rootQy * ur + aorticHit.nt * ax.y,
        aorticHit.nr * rootQz * ur + aorticHit.nt * ax.z,
        A.avCenter.x + rootQx * ur * aorticHit.restR + ax.x * aorticHit.restT,
        A.avCenter.y + rootQy * ur * aorticHit.restR + ax.y * aorticHit.restT,
        A.avCenter.z + rootQz * ur * aorticHit.restR + ax.z * aorticHit.restT,
        calcium * (calBase + (1 - calBase) * nodSignal),
        Structure.AorticValve,
      );
      out.thinCm = 2 * half;
      if (stiff > 0 && calcium > 0) {
        // Evaluate at the true material fraction even where the visual sinus bridge floors nodFrac.
        const nodule = aorticOutwardNodule(aorticHit.frac, rootPhi, V.cuspCount, aorticHit.aq);
        out.mineralFraction = aorticMineralFraction(calcium, stiff, deposit, nodule, aorticHit.signedOut);
        const closedThickCm = 2 * half;
        // Mottled fibrotic stroma studded with discrete bright calcific nodules
        const stromaFloor = 0.068 + 0.072 * outerOpen;
        const focal = Math.min(1, nodSignal * 2.5) * (0.28 + 0.72 * mottle);
        const openContrastCm = stromaFloor + 0.52 * focal;
        out.membraneCm = closedThickCm + (openContrastCm - closedThickCm) * sOpen;
      }
      return true;
    }
    if (half > 0 && aorticHit.d - half < out.sheetGap!) {
      const radial = aorticHit.nr / (rootRr || 1);
      const ax = A.avAxis;
      nearSheet(out, aorticHit.d - half, half, radial * rootQx + aorticHit.nt * ax.x,
        radial * rootQy + aorticHit.nt * ax.y, radial * rootQz + aorticHit.nt * ax.z);
    }
  }
  // aortic coaptation surfaces: when the valve is closed adjacent cusps press together along the lines from the
  // centre to each commissure (Y sign in PSAX-AV), in a band below the free margin that is 4.5 mm tall at the centre
  // and rises with the margin toward the commissures. Until 2026-09-13 these fins sat 28.6° away from the commissures
  // of the cusps — 3.7° from the parasternal long-axis plane — reached 0.65 cm down into the ventricular side of the
  // valve and were 0.8 mm thick: a long bright line through the middle of the closed valve in PLAX.
  if (V.aortic.open < 1 && rootT > 0 && rootT < V.aortic.hComm && rootRr < rootCuspR * 0.97) {
    const descent = m.atrialVolumeReference ? 0 : hp.zAnn;
    const band = aorticContactBand(V.aortic, V.root, rootT, rootRr, cuspPhi, descent);
    const calcium = m.anatomy.aorticValve.calcification;
    const stiff = aorticStiffness(V.aortic.thickness);
    const coaptNod =
      band && stiff > 0 && calcium > 0
        ? aorticCoaptNodule(band.restR / Math.max(1e-4, rootCuspR), rootPhi, V.cuspCount)
        : 0;
    // Two apposed margins form a single sheet. Keep the unloaded line
    // fine and broaden the recruited contact only above the sinus belly.
    const rim = band && V.cuspCount === 3 ? 0.016 * (1 - stiff) * band.overlap
      * smoothstep(0.2, 0.8, descent) * smoothstep(0.65, 1.15, rootT) : 0;
    const coaptHalf = band
      ? aorticCoaptHalf(V.aortic.thickness, band.overlap) * (1 + 1.05 * stiff * calcium * coaptNod) + rim
      : 0;
    const axialDistance = band ? Math.max(band.bottom - rootT, rootT - band.top, 0) : Infinity;
    if (band && axialDistance < coaptHalf + SHEET_MARGIN_CM) {
      const n = V.cuspCount;
      let dphi = (((cuspPhi - 0.5 - Math.PI / n) % (TWO_PI / n)) + TWO_PI / n) % (TWO_PI / n);
      if (dphi > Math.PI / n) dphi = TWO_PI / n - dphi;
      const dist = Math.hypot(rootRr * Math.sin(dphi), axialDistance);
      if (dist >= coaptHalf && dist - coaptHalf < out.sheetGap!) {
        const ax = A.avAxis;
        nearSheet(out, dist - coaptHalf, coaptHalf, ax.y * rootQz - ax.z * rootQy,
          ax.z * rootQx - ax.x * rootQz, ax.x * rootQy - ax.y * rootQx);
      }
      if (dist < coaptHalf) {
        // the surface normal is tangential (the band contains the axis and the radial direction)
        const ux = rootQx / (rootRr || 1),
          uy = rootQy / (rootRr || 1),
          uz = rootQz / (rootRr || 1);
        const ax = A.avAxis;
        const coaptPatch = cuspCalciumPatch(0.45 * (band.restR / Math.max(1e-4, rootCuspR)), rootPhi, n);
        const coaptCalc =
          calcium > 0
            ? calcium * band.overlap * (0.2 + 0.55 * Math.max(coaptPatch, 0.78 * stiff * coaptNod))
            : 0;
        setSample(
          out,
          Tissue.Valve,
          dist - coaptHalf,
          ax.y * uz - ax.z * uy,
          ax.z * ux - ax.x * uz,
          ax.x * uy - ax.y * ux,
          A.avCenter.x + ux * band.restR + ax.x * band.restT,
          A.avCenter.y + uy * band.restR + ax.y * band.restT,
          A.avCenter.z + uz * band.restR + ax.z * band.restT,
          coaptCalc,
          Structure.AorticValve,
        );
        // Contact overlap changes the intersected volume, never its intrinsic density.
        out.mineralFraction = aorticMineralFraction(calcium, stiff, Math.max(coaptPatch, coaptNod), 0, 0);
        out.thinCm = 2 * coaptHalf;
        out.membraneCm = 2 * coaptHalf;
        return true;
      }
    }
  }
  // pulmonary cusps (three, hinged at the outflow–trunk junction; clipped to the trunk lumen). They must not enter
  // the aortic root or its wall: at the level of the sinuses they used to replace 0.3 cm of the anterior aortic wall
  // (decision 75)
  const outsideAorticRoot = rootT <= -1.6 || rootRr > c.rootR + 0.22;
  if (
    outsideAorticRoot &&
    sdCapsule(
      x,
      y,
      z,
      A.rvotB.x,
      A.rvotB.y,
      A.rvotB.z + hp.pvZ,
      A.paEnd.x,
      A.paEnd.y,
      A.paEnd.z,
      A.paR + 0.02,
    ) < 0
  ) {
    for (let i = 0; i < 3; i++) {
      const wx = V.pvWidths[i * 3]!,
        wy = V.pvWidths[i * 3 + 1]!,
        wz = V.pvWidths[i * 3 + 2]!;
      sdSegmentChain(x, y, z, V.pvSegs, i * 12, 2, V.pvSegLen, wx, wy, wz, V.pvHalf, hit, 0.75);
      const t = V.pvThickness * (1 - 0.3 * hit.frac) * 0.5 + (m.atrialVolumeReference ? 0.03 : 0.025);
      if (hit.d < t + SHEET_MARGIN_CM) {
        const o = i * 12 + Math.min(1, Math.floor(hit.frac * 2)) * 6;
        const dx = V.pvSegs[o + 3]!,
          dy = V.pvSegs[o + 4]!,
          dz = V.pvSegs[o + 5]!;
        if (hit.d >= t) {
          nearSheet(out, hit.d - t, t, dy * wz - dz * wy, dz * wx - dx * wz, dx * wy - dy * wx);
          continue;
        }
        out.thinCm = 2 * t;
        setSample(
          out,
          Tissue.Valve,
          hit.d - t,
          dy * wz - dz * wy,
          dz * wx - dx * wz,
          dx * wy - dy * wx,
          x,
          y,
          z - hp.pvZ,
          0,
          Structure.PulmonaryValve,
        );
        return true;
      }
    }
  }
  // tricuspid fibrous annulus (checked before the leaflet skirt so the bright fibro-adipose lateral
  // AV-groove hinge anchor is never swallowed by the thin grazing leaflet insertion)
  {
    const q = V.tvRing;
    // the ring of the extended annulus: drawn where it is a circle again (decision 224)
    const dT = tricuspidRingDistance(V, x, y, z);
    if (dT < 0) {
      // Follow the tube across its atrial and ventricular faces as the hinge descends.
      const h = 0.01;
      const scale = A.tvR / V.tv.R;
      setSample(
        out,
        Tissue.Fibrous,
        dT,
        tricuspidRingDistance(V, x + h, y, z) - tricuspidRingDistance(V, x - h, y, z),
        tricuspidRingDistance(V, x, y + h, z) - tricuspidRingDistance(V, x, y - h, z),
        tricuspidRingDistance(V, x, y, z + h) - tricuspidRingDistance(V, x, y, z - h),
        A.tvCenter.x + (x - q[0]) * scale,
        A.tvCenter.y + (y - q[1]) * scale,
        A.tvCenter.z + z - q[2],
        0,
        Structure.TricuspidAnnulus,
      );
      return true;
    }
  }
  // tricuspid leaflets (anterior, septal, posterior)
  {
    const t = skirtDistance(x, y, z, V.tv, Boolean(m.atrialVolumeReference), Boolean(m.atrialVolumeReference || m.calibratingChambers));
    if (skirtHit.d < t) {
      const scale = A.tvR / V.tv.R;
      out.thinCm = 2 * t;
      setSample(
        out,
        Tissue.Valve,
        skirtHit.d - t,
        skirtHit.nx,
        skirtHit.ny,
        skirtHit.nz,
        A.tvCenter.x + (x - V.tv.cx) * scale,
        A.tvCenter.y + (y - V.tv.cy) * scale,
        A.tvCenter.z + z - V.tv.cz,
        0,
        V.tv.zones[skirtHit.zone]!.structure,
      );
      return true;
    }
    nearSheet(out, skirtHit.d - t, t, skirtHit.nx, skirtHit.ny, skirtHit.nz);
  }
  // mitral fibrous annulus (bright hinge points in long-axis views)
  {
    const mvCalc = m.anatomy.mitral.calcification;
    const mvBasal = Number(m.anatomy.mitral.calcificationPattern === 'degenerative-basal');
    const dR = mitralAnnulusDistance(x, y, z, V.mitral, MITRAL_ANNULUS_RADIUS_CM, ringNormal, mvCalc, mvBasal);
    if (dR < 0) {
      const scale = A.mvR / V.mitral.R;
      const dxM = x - V.mitral.cx,
        dyM = y - V.mitral.cy;
      const vM = dxM * V.mitral.ux + dyM * V.mitral.uy;
      const uM = -dxM * V.mitral.uy + dyM * V.mitral.ux;
      const rhoM = Math.max(1e-6, Math.hypot(uM, vM));
      const mural = Math.max(0, -(vM / rhoM));
      const annCalc = V.mitral.reference
        ? MITRAL_ANNULUS_CALCIUM_SHARE * mvCalc
        : mitralAnnulusCalcium(mvCalc, mvBasal, mural, uM / rhoM);
      setSample(
        out,
        Tissue.Fibrous,
        dR,
        ringNormal.x,
        ringNormal.y,
        ringNormal.z,
        A.mvCenter.x + (x - V.mitral.cx) * scale,
        A.mvCenter.y + (y - V.mitral.cy) * scale,
        ringNormal.z,
        annCalc,
        Structure.MitralAnnulus,
      );
      if (!V.mitral.reference) {
        out.mineralFraction = mitralAnnulusMineralFraction(mural, ringNormal.macShellCm);
      }
      return true;
    }
  }
  return false;
}

export function classifyValves(c: ClassifyCtx): boolean {
  const { hp: { valves: V }, x, y, z, out } = c;
  out.cordMask = 0;
  if (classifyValveSheets(c)) return true;
  // Retain all nearby cords even in blood. Only true capsule hits get
  // a structural label. The renderer integrates its finite slice independently.
  const box = V.chordaeBounds;
  if (x < box[0]! || y < box[1]! || z < box[2]! || x > box[3]! || y > box[4]! || z > box[5]!) return false;
  const ch = V.chordae;
  let hit = false;
  for (let o = 0; o < ch.length; o += CHORD_STRIDE) {
    const d = sdCapsule(
      x,
      y,
      z,
      ch[o]!,
      ch[o + 1]!,
      ch[o + 2]!,
      ch[o + 3]!,
      ch[o + 4]!,
      ch[o + 5]!,
      ch[o + 6]!,
    );
    if (d < CHORD_SUPPORT_CM) out.cordMask |= 1 << (o / CHORD_STRIDE);
    // Keep the first capsule's anatomy, but complete the acoustic mask at forks.
    if (d < 0 && !hit) {
      hit = true;
      out.thinCm = 2 * ch[o + 6]!;
      setSample(
        out,
        Tissue.Chordae,
        d,
        ch[o + 3]! - ch[o]!,
        ch[o + 4]! - ch[o + 1]!,
        ch[o + 5]! - ch[o + 2]!,
        x,
        y,
        z,
        chordExtraReflect(o / CHORD_STRIDE, V.mitralChordBoost),
        Structure.Chordae,
      );
    }
  }
  return hit;
}
