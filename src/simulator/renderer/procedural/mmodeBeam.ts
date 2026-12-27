import { anchorsCached } from '@/simulator/anatomy/anchors';
import { ctx as classifierScratch } from '@/simulator/anatomy/classify/context';
import { rootCoordinates } from '@/simulator/anatomy/classify/root';
import { classifyValveSheets } from '@/simulator/anatomy/classify/valves';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { makeSample, Structure, Tissue, TISSUE_PROPS, type TissueSample } from '@/simulator/anatomy/tissue';
import { latticeNoise3 } from '@/core/noise';
import {
  ELEVATION_SIGMA_PER_HALF_WIDTH, HARMONIC_ELEVATION_WIDTH_SCALE, membraneFaceGain,
  membraneOccupancy, membraneSigma, sheetCdf, sliceHalfWidthCm,
} from '../acoustic/acoustics';
import { effectiveBeamWidthBoost, lateralFwhmMm } from '../acoustic/psf';
import { wavenumberRadPerCm } from '../acoustic/scatterers';
import type { LineContext } from './beamMarch';

/** Gaussian pressure integrated over each cell, in standard deviations.
 * Doubling either radius halves that pitch at fixed outer centres. */
function quadrature(radius: number, extent: number) {
  const pitch = extent / radius;
  return Array.from({ length: radius * 2 + 1 }, (_, i) => {
    const x = (i - radius) * pitch;
    const left = i === 0 ? 0 : sheetCdf(x - 0.5 * pitch);
    const right = i === 2 * radius ? 1 : sheetCdf(x + 0.5 * pitch);
    return { x, weight: right - left };
  });
}

function aperture(lateral: number, elevation: number) {
  const l = quadrature(lateral, 2.5), e = quadrature(elevation, 1.5);
  return {
    taps: l.flatMap(a => e.map(b => ({
      u: a.x, v: b.x, w: a.weight * b.weight,
      // A second apodization for the coherent return of a smooth sheet.
      // The unresolved, diffusely scattering hinge retains the full aperture.
      receive: Math.exp(-0.65 * (a.x * a.x + b.x * b.x)),
    }))),
    dl: 2.5 / lateral, de: 1.5 / elevation,
  };
}
const nominal = aperture(2, 1), root = aperture(2, 2), reference = aperture(4, 2);

export function isThinTarget(q: TissueSample) {
  return (q.tissue === Tissue.Valve && q.structure !== Structure.RaWall) ||
    q.structure === Structure.TricuspidAnnulus || q.structure === Structure.MitralAnnulus;
}

/**
 * Thin-target term of the complex M-mode field. The broad tissue carrier,
 * chest-wall path, reverberation and transmission are evaluated once on the
 * undeviated pencil. Only the spatially unresolved reflectors need extra
 * classification. No side sample may change central tissue or Doppler labels.
 */
export function mmodeBeam(ctx: LineContext, theta: number, order: 5 | 9) {
  const { scene, spec, dr, harm } = ctx;
  const { physics, heart, heartPose: hp } = scene;
  const { frequencyMHz: f } = physics;
  const axis = ctx.line!.heartAxes;
  const o = torsoToHeart(heart.frame, ctx.beam.origin);
  const ox = o.x - hp.swingX;
  const q = makeSample();
  // rootCoordinates / classifyValveSheets are precisely the thin-structure stage
  // of classifyChambers. Use separate scratch so no central answer is lost.
  const c = { ...classifierScratch, m: heart, A: anchorsCached(heart), hp, out: q };
  const k = wavenumberRadPerCm(f, harm);
  const boost = effectiveBeamWidthBoost(physics.beamWidth, physics.windowAttenuation, harm);
  const lateralScale = 0.05 * ELEVATION_SIGMA_PER_HALF_WIDTH / Math.cos(theta);
  const elevScale = ELEVATION_SIGMA_PER_HALF_WIDTH * (harm ? HARMONIC_ELEVATION_WIDTH_SCALE : 1);
  const result = { re: 0, im: 0, fill: 0, mineral: 0, calcium: 0 };
  const tv = hp.valves.tv;
  const mv = hp.valves.mitral;
  const av = c.A.avCenter;
  // An axial block is at most the classifier's sheet margin long. Scout
  // across the aperture before resolving all its 0.2 mm depth samples.
  // The dense reference never uses this broad-phase rejection.
  let lastBlock = -1, occupiedBlock = false;
  const pitch = Math.max(1, Math.floor(0.1 / dr));
  const ac = { sigma: 0, spec: 0, bundle: 1 };

  return (r: number, s: TissueSample, acoustic: (
    sample: TissueSample, heart: boolean, central: boolean, r: number, a: typeof ac,
  ) => void) => {
    const x = ox + r * axis[0]!, y = o.y + r * axis[1]!, z = o.z + r * axis[2]!;
    const thin = isThinTarget(s);
    if (!thin) {
      if (s.tissue !== Tissue.Blood && s.tissue !== Tissue.Chordae &&
          s.structure !== Structure.RvWall && s.structure !== Structure.RaWall) return;
      if (Math.abs(z - tv.cz) > 3.6 && Math.abs(z - mv.cz) > 3.6 && Math.abs(z - av.z) > 3.6) return;
    }
    const sigmaL = lateralScale * lateralFwhmMm(r, spec.focusCm, f, harm, boost);
    const sigmaE = elevScale * sliceHalfWidthCm(r);
    if (!thin && order === 5 && !s.thinCm) {
      const block = Math.floor(r / (pitch * dr));
      if (block !== lastBlock) {
        lastBlock = block;
        const centre = (block + 0.5) * pitch * dr;
        const bx = ox + centre * axis[0]!, by = o.y + centre * axis[1]!, bz = o.z + centre * axis[2]!;
        occupiedBlock = false;
        for (let i = -2; i <= 2 && !occupiedBlock; i += 2) {
          for (let j = -1; j <= 1; j++) {
            const u = sigmaL * i, v = 1.4 * sigmaE * j;
            c.x = bx + u * axis[3]! + v * axis[6]!;
            c.y = by + u * axis[4]! + v * axis[7]!;
            c.z = bz + u * axis[5]! + v * axis[8]!;
            rootCoordinates(c);
            const target = classifyValveSheets(c);
            if ((target && isThinTarget(q)) || q.thinCm) {
              occupiedBlock = true;
              break;
            }
          }
        }
      }
      if (!occupiedBlock) return;
    }
    // A cusp can cross the elevation aperture twice near a commissure.
    // Sample both intermediate heights in the root lumen as well as on
    // the leaflet, keeping the central ray and lateral pitch unchanged.
    const inRoot = s.structure === Structure.AorticRoot || s.structure === Structure.AorticValve;
    const grid = order === 9 ? reference : inRoot ? root : nominal;
    const dl = grid.dl * sigmaL, de = grid.de * sigmaE;
    let re = 0, im = 0, fill = 0, mineral = 0, calcium = 0;
    let coherent = 0, mitralRe = 0, mitralIm = 0;
    for (const tap of grid.taps) {
      const u = tap.u * sigmaL, v = tap.v * sigmaE;
      let hit: TissueSample;
      if (u === 0 && v === 0) {
        if (!thin) continue;
        hit = s;
      } else {
        // Equal-range arc, expressed in the cursor frame. The sagitta
        // matters for phase even when it is less than one axial sample.
        const sag = -(u * u + v * v) / (2 * r);
        c.x = x + u * axis[3]! + v * axis[6]! + sag * axis[0]!;
        c.y = y + u * axis[4]! + v * axis[7]! + sag * axis[1]!;
        c.z = z + u * axis[5]! + v * axis[8]! + sag * axis[2]!;
        rootCoordinates(c);
        if (!classifyValveSheets(c) || !isThinTarget(q)) continue;
        hit = q;
      }
      const nb = hit.nx * axis[0]! + hit.ny * axis[1]! + hit.nz * axis[2]!;
      const ne = hit.nx * axis[6]! + hit.ny * axis[7]! + hit.nz * axis[8]!;
      const ring = hit.tissue === Tissue.Fibrous;
      const mitral = hit.structure === Structure.MitralAnterior || hit.structure === Structure.MitralPosterior;
      const h = hit.thinCm ?? 0;
      const gap = mitral ? hit.sheetGap! : hit.sdf;
      const width = membraneSigma(ne, nb, dr, dl, de / Math.sqrt(12));
      const occupied = ring || !h ? 1 : membraneOccupancy(gap + h / 2, h, width);
      // A grazing TV sheet has little projected area in an apical beam.
      // Suppress its off-axis pressure before coherent summation, keeping
      // the actual occupied volume for the central residual and RMS gain.
      const area = tap.w * occupied;
      const w = hit.structure === Structure.TricuspidValve ? area * tap.receive * nb * nb : area;
      if (w <= 0) continue;
      fill += area;
      mineral += area * hit.mineralFraction;
      calcium += w * hit.extraReflect;
      // The mitral classifier carries an explicit sheet margin. Evaluate
      // its two-sided interface and the B-mode grazing law on that core.
      // Other cusps/hinges have only interior hits, so integrate their
      // projected laminar area without the centre-plane grazing boost.
      acoustic(hit, true, mitral, r, ac);
      const incidence = Math.abs(nb);
      const reflection = TISSUE_PROPS[hit.tissue]!.specular;
      const faces = ring ? 1 : membraneFaceGain(h * nb, k);
      // The two faces have opposite polarity. Their band-averaged
      // interference is already in faces. Co-phase the resolved return
      // at focus. Unresolved collagen has a material-locked random phase.
      const aortic = hit.structure === Structure.AorticValve;
      // A calcified cusp can be many pulse lengths thick. Reflect at its
      // exposed boundary and at the collagen sheet inside the deposit,
      // attenuating through the entire mineral column between them.
      const plaque = aortic && hit.mineralFraction > 0;
      const depth = plaque ? Math.min(-gap, Math.abs(gap + h / 2)) : 0;
      const skin = plaque ? Math.exp(-0.5 * (depth / (0.034 * 2.5 / f)) ** 2) : 1;
      // Microfacets broaden the angular response of a calcific surface.
      // Their specular strength follows local mineral load rather than the
      // bulk thickness (which would fill the whole volume with white).
      const reflectance = aortic ? reflection * (1 + 12 * hit.extraReflect) : reflection;
      const projected = aortic ? 0.24 + 0.76 * incidence * incidence : incidence * incidence;
      const laminar = mitral ? 0 : reflectance * projected * faces * skin;
      const phase = (latticeNoise3(hit.mx * 3, hit.my * 3, hit.mz * 3, ctx.latB) - 0.5) * 2 * Math.PI;
      const projection = ring ? 1 : hit.structure === Structure.TricuspidValve ? incidence * incidence : Math.sqrt(incidence);
      // Two uncorrelated cusp faces contribute power. Normalize the
      // diffuse pressure by the occupied fraction relative to a uniform
      // cell of this grid, limiting the contribution of vanishing tails.
      const cuspRms = aortic && !plaque ? Math.sqrt(2 / Math.max(0.125, area * grid.taps.length)) : 1;
      const diffuse = ac.sigma * projection * (0.13 + 0.87 * skin) * cuspRms;
      coherent += w * (laminar + ac.spec * faces * skin);
      if (mitral) {
        mitralRe += w * diffuse * Math.cos(phase);
        mitralIm += w * diffuse * Math.sin(phase);
        continue;
      }
      re += w * diffuse * Math.cos(phase);
      im += w * diffuse * Math.sin(phase);
    }
    if (fill === 0 && !thin) return;
    // The incoherent variance grows with the occupied volume. Apply
    // the same gain to both baseband components, keeping cancellation
    // between neighbouring scatterers (including across the axial PSF).
    const gain = (ctx.line!.kernels.reference.coherentPeakScale ?? 1) / Math.sqrt(Math.max(fill, 1e-6));
    // The grazing term is calibrated as a diffuse echo. A tip confined to
    // one cell retains its own phase. As the sheet fills the aperture,
    // remove the extra coherent lateral gain, bounded by the RMS of the
    // occupied patches. Refinement samples the same physical patches.
    const lateralGain = ctx.line!.kernels.lateralCoherent[Math.floor(r / dr)]!;
    const patches = 1 + (nominal.taps.length - 1) * fill;
    const scale = Math.max(1 / lateralGain, 1 / Math.sqrt(patches));
    result.re = coherent + (re + mitralRe * scale) * gain;
    result.im = (im + mitralIm * scale) * gain;
    result.fill = fill;
    result.mineral = mineral;
    result.calcium = calcium;
    return result;
  };
}
