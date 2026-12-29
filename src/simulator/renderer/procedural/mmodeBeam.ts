import { anchorsCached } from '@/simulator/anatomy/anchors';
import { ctx as classifierScratch } from '@/simulator/anatomy/classify/context';
import { rootCoordinates } from '@/simulator/anatomy/classify/root';
import { classifyValveSheets } from '@/simulator/anatomy/classify/valves';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { skirtOffset } from '@/simulator/anatomy/valveSkirt';
import { makeSample, Structure, Tissue, TISSUE_PROPS, type TissueSample } from '@/simulator/anatomy/tissue';
import { latticeNoise3 } from '@/core/noise';
import { smoothstep } from '@/core/vec3';
import {
  ELEVATION_SIGMA_PER_HALF_WIDTH, HARMONIC_ELEVATION_WIDTH_SCALE, membraneFaceGain,
  membraneOccupancy, membraneSigma, mineralAttenNp, sheetCdf, sliceHalfWidthCm,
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
  // In the denser elevation grid place the inner pair at half amplitude.
  // A commissure at this height can fall between the broad outer cells.
  const extent = elevation === 2 ? 2 / ELEVATION_SIGMA_PER_HALF_WIDTH : 1.5;
  const l = quadrature(lateral, 2.5), e = quadrature(elevation, extent);
  return {
    taps: l.flatMap(a => e.map(b => ({
      u: a.x, v: b.x, w: a.weight * b.weight,
      // A second apodization for the coherent return of a smooth sheet.
      // The unresolved, diffusely scattering hinge retains the full aperture.
      receive: Math.exp(-0.65 * (a.x * a.x + b.x * b.x)),
      // Flat across the mitral tips, steep roll-off in the aperture tails.
      mitral: 1.28 * Math.exp(-0.063 * (a.x ** 4 + b.x ** 4)),
    }))),
    dl: 2.5 / lateral, de: extent / elevation,
  };
}
const nominal = aperture(2, 1), root = aperture(2, 2), mineralized = aperture(3, 2), reference = aperture(4, 2);

/** Effective fibre bundle widths in the lateral AV groove (cm). The
 * attachment fans radially but remains axially narrower than one pulse. */
const TV_INSERTION_SIGMA_CM = 0.135;
const TV_FIBRE_SIGMA_CM = 0.025;
export const APICAL_BEAM_COS = 0.55;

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
  // Integrate the lateral collagen bundle in the two-way aperture.
  // An apical pencil resolves one insertion spanning both sides of the tube.
  const [tx, ty, tz, radius] = hp.valves.tvRing;
  const apical = smoothstep(APICAL_BEAM_COS, 0.8, -axis[2]!);
  let hingeDepth = 0, hingeWeight = 0;
  if (apical) {
    const count = 80, step = Math.PI / count;
    for (let i = 0; i < count; i++) {
      const phi = Math.PI / 2 + (i + 0.5) * step;
      // The radial skirt extension is confined to the opposite half.
      const x = tx + radius * Math.cos(phi) - ox;
      const y = ty + radius * Math.sin(phi) - o.y;
      const z = tz + skirtOffset(tv, phi) - o.z;
      const depth = x * axis[0]! + y * axis[1]! + z * axis[2]!;
      if (depth < 0 || depth > spec.depthCm) continue;
      const u = x * axis[3]! + y * axis[4]! + z * axis[5]!;
      const v = x * axis[6]! + y * axis[7]! + z * axis[8]!;
      const sl = lateralScale * lateralFwhmMm(depth, spec.focusCm, f, harm, boost);
      const se = elevScale * sliceHalfWidthCm(depth);
      const d2 = u * u / (sl * sl + TV_INSERTION_SIGMA_CM ** 2) + v * v / (se * se);
      if (d2 > 25) continue;
      const weight = Math.exp(-0.5 * d2) * (radius * step) / (Math.sqrt(2 * Math.PI) * se);
      hingeWeight += weight;
      hingeDepth += weight * depth;
    }
    if (hingeWeight) {
      hingeDepth /= hingeWeight;
      ctx.line!.lateralHinge = { depthCm: hingeDepth, occupancy: apical * Math.sqrt(Math.min(1, hingeWeight)) };
    }
  }
  // Concentrate the 2 mm fibrous attachment into the axial bundle.
  // Its unresolved patches contribute power in proportion to occupancy.
  const hingePeak = apical * (0.20 / TV_FIBRE_SIGMA_CM) * TISSUE_PROPS[Tissue.Fibrous]!.specular *
    (ctx.line!.kernels.reference.coherentPeakScale ?? 1) * Math.sqrt(Math.min(1, hingeWeight));
  const mv = hp.valves.mitral;
  // Fused mitral tips can skim just one side of the pencil. March each
  // subray's mineral loss before averaging received power across the
  // aperture, so a glancing plaque cannot switch off the whole far field.
  const fused = heart.anatomy.mitral.maxOpeningDeg < 52 && heart.anatomy.mitral.calcification > 0;
  const mitralGrid = order === 9 ? reference : fused ? mineralized : nominal;
  const calcified = heart.anatomy.aorticValve.calcification > 0;
  const rootGrid = order === 9 ? reference : calcified ? mineralized : root;
  const closed = 1 - smoothstep(0, 0.30, hp.valves.aortic.open);
  // The calcified plate covers the centre of the coherent beam. Preserve
  // partial transmission on the marginal rays so an oblique near cusp
  // does not extinguish the far lip of the orifice.
  const bundle = (count: number, share: number) => ({
    rays: new Float64Array(count).fill(1), power: 1, share,
  });
  const mitralPath = fused ? bundle(mitralGrid.taps.length, 1) : undefined;
  const rootPath = calcified ? bundle(rootGrid.taps.length, 0.45) : undefined;
  const mineralNp = fused || calcified ? mineralAttenNp(dr, ctx.fAtten) : 0;
  const drag = smoothstep(0.1, 0.9, mv.samBlend);
  const flutter = smoothstep(0.15, 0.35, heart.aorticClosureOpening) * smoothstep(0.15, 0.4, mv.open);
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
    const hinge = hingePeak && Math.abs(r - hingeDepth) < 5 * TV_FIBRE_SIGMA_CM
      ? hingePeak * Math.exp(-0.5 * ((r - hingeDepth) / TV_FIBRE_SIGMA_CM) ** 2) : 0;
    const thin = isThinTarget(s);
    if (!thin) {
      if (s.tissue !== Tissue.Blood && s.tissue !== Tissue.Chordae &&
          s.structure !== Structure.RvWall && s.structure !== Structure.RaWall) return;
      if (Math.abs(z - tv.cz) > 3.6 && Math.abs(z - mv.cz) > 3.6 && Math.abs(z - av.z) > 3.6) return;
    }
    const sigmaL = lateralScale * lateralFwhmMm(r, spec.focusCm, f, harm, boost);
    const sigmaE = elevScale * sliceHalfWidthCm(r);
    if (!thin && !hinge && order === 5 && !s.thinCm) {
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
    // the leaflet. Resolve small deposits with a finer lateral pitch.
    const inRoot = s.structure === Structure.AorticRoot || s.structure === Structure.AorticValve;
    const grid = inRoot ? rootGrid : mitralGrid;
    const dl = grid.dl * sigmaL, de = grid.de * sigmaE;
    let re = 0, im = 0, fill = 0, mineral = 0, calcium = 0;
    let leftSheet = false;
    let coherent = 0, mitralRe = 0, mitralIm = 0;
    const path = inRoot ? rootPath : mitralPath;
    const entering = path?.power ?? 1;
    for (let i = 0; i < grid.taps.length; i++) {
      const tap = grid.taps[i]!;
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
      // The transmit path and residual blood use actual occupancy. Only
      // the reflected pressure sees the angular and receive lobes.
      const area = tap.w * occupied;
      if (area <= 0) continue;
      fill += area;
      if (path && hit.mineralFraction > 0 && (inRoot ? hit.structure === Structure.AorticValve : mitral)) {
        const { rays } = path;
        const remaining = rays[i]! * Math.exp(-2 * mineralNp * occupied * hit.mineralFraction);
        path.power += tap.w * (remaining - rays[i]!);
        rays[i] = remaining;
        mineral += (1 - path.share) * area * hit.mineralFraction;
      } else mineral += area * hit.mineralFraction;
      const aortic = hit.structure === Structure.AorticValve;
      const plaque = aortic && hit.mineralFraction > 0;
      let receive = 1, rough = 0;
      if (mitral) {
        leftSheet = true;
        receive = tap.mitral;
        if (flutter && hit.structure === Structure.MitralAnterior) {
          // A vibrating leaflet has a short lateral coherence length.
          // Concentrate its echo on the resolved face of the pencil.
          receive *= 1 + flutter * (3.5 * tap.receive - 0.85);
        }
        if (drag && hit.structure === Structure.MitralAnterior) {
          // The curved leading edge during SAM exposes a broader fan
          // of fibres. A grazing pencil may only meet it off axis.
          receive *= 1 + 0.50 * drag * (1 - tap.receive);
        }
        if (drag && hit.structure === Structure.MitralPosterior) {
          // The separated posterior scallop is seen nearly end-on under
          // SAM. Reject tangential sidelobes, keeping its resolved faces.
          receive *= 1 - drag * (1 - tap.receive * (0.36 + 0.64 * nb * nb));
        }
        if (fused) {
          // Thick, fibrous leaflets expose two distinct faces. Their
          // interior has little diffuse signal even when mineralized.
          const face = Math.exp(-0.5 * (gap * f / 0.055) ** 2);
          receive *= (0.16 + 1.65 * tap.receive) * (0.045 + 1.8 * face);
        }
      } else if (aortic) {
        leftSheet = true;
        // The central tap uses the primary classifier, so its root
        // coordinates are not yet in the side-sample scratch space.
        if (hit === s) {
          c.x = x; c.y = y; c.z = z;
          rootCoordinates(c);
        }
        const radius = c.rootRr / Math.max(1e-6, c.rootCuspR);
        if (plaque) {
          // Emphasize the resolved mineral lip facing the open lumen
          // while rejecting sidelobes. Keep the transmit shadow intact.
          const lip = 1 - smoothstep(0.4, 0.65, radius);
          receive = 0.55 + 2.7 * tap.receive + (1 - closed) * (2.4 * lip * tap.receive - 0.08);
          rough = 0.24;
        } else {
          // Fibre directions disperse at the crown and where three free
          // edges meet. In between, the closed sinus is a smooth pocket
          // with almost no return when seen tangentially.
          const rim = Math.max(0, Math.min(1, (radius - 0.84) / 0.08));
          const centre = Math.max(0, Math.min(1, (0.19 - radius) / 0.10));
          rough = 0.90 * rim + 0.30 * centre;
          const angular = Math.min(1, hp.valves.aortic.open * 2 + rim + centre + 1.6 * nb * nb);
          // The flanks of an apposed pocket are specular. A tangential
          // return leaking in through the lateral lobes otherwise leaves
          // a second, diffuse trace in front of the closure line.
          const pocket = smoothstep(0.12, 0.24, radius) * (1 - smoothstep(0.84, 0.97, radius));
          receive = angular * Math.min(1.6, 2.5 * tap.receive + rim * Math.sqrt(tap.receive))
            * (1 - 0.96 * closed * pocket * (1 - nb * nb));
        }
      } else if (hit.structure === Structure.TricuspidValve) {
        receive = tap.receive * nb * nb;
      } else if (hingeWeight && hit.structure === Structure.TricuspidAnnulus && hit.mx < c.A.tvCenter.x) {
        // Avoid counting the same fibres again as two tubular interfaces.
        receive = 1 - apical;
      }
      const w = area * receive;
      calcium += area * hit.extraReflect;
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
      // A calcified cusp can be many pulse lengths thick. Reflect at its
      // exposed boundary and at the collagen sheet inside the deposit,
      // attenuating through the entire mineral column between them.
      const depth = plaque ? Math.min(-gap, Math.abs(gap + h / 2)) : 0;
      const skin = plaque ? Math.exp(-0.5 * (depth / (0.021 * 2.5 / f)) ** 2) : 1;
      // Microfacets broaden the angular response of a calcific surface.
      // Their specular strength follows local mineral load rather than the
      // bulk thickness (which would fill the whole volume with white).
      const reflectance = aortic ? reflection * (1 + 12 * hit.extraReflect) : reflection;
      const projected = rough + (1 - rough) * incidence * incidence;
      const laminar = mitral ? 0.08 * reflection * faces : reflectance * projected * faces * skin;
      const phase = (latticeNoise3(hit.mx * 3, hit.my * 3, hit.mz * 3, ctx.latB) - 0.5) * 2 * Math.PI;
      const projection = ring ? 1 : hit.structure === Structure.TricuspidValve ? incidence * incidence : Math.sqrt(incidence);
      // Two independent faces add in power, regardless of grid order.
      const cuspRms = aortic && !plaque ? Math.SQRT2 : 1;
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
    if (fill === 0 && !thin && !hinge) return;
    // The incoherent variance grows with the occupied volume. Apply
    // the same gain to both baseband components, keeping cancellation
    // between neighbouring scatterers (including across the axial PSF).
    // Below one resolved patch, pressure must decay linearly with area.
    // Never normalize an isolated edge sliver back to a full reflector.
    const gain = (ctx.line!.kernels.reference.coherentPeakScale ?? 1) / Math.sqrt(Math.max(fill, leftSheet ? 0.10 : 1e-6));
    // The grazing term is calibrated as a diffuse echo. A tip confined to
    // one cell retains its own phase. As the sheet fills the aperture,
    // remove the extra coherent lateral gain, bounded by the RMS of the
    // occupied patches. Refinement samples the same physical patches.
    const lateralGain = ctx.line!.kernels.lateralCoherent[Math.floor(r / dr)]!;
    const patches = 1 + (nominal.taps.length - 1) * fill;
    const scale = Math.max(1 / lateralGain, 1 / Math.sqrt(patches));
    result.re = hinge + coherent + (re + mitralRe * scale) * gain;
    result.im = (im + mitralIm * scale) * gain;
    result.fill = fill;
    result.mineral = path && path.power < entering
      ? mineral + path.share * Math.log(Math.max(1e-12, entering) / Math.max(1e-12, path.power)) / (2 * mineralNp)
      : mineral;
    result.calcium = calcium;
    return result;
  };
}
