import { smoothstep } from '@/core/vec3';
import { mitralClosedArchCm, mitralLeafletPoint, MV_BINS, type MitralValve } from './mitralValve';
import { skirtTip, type SkirtDesc } from './valveSkirt';

/** Four primary mitral fans (a fork and one strut each), then the three
 * anterior tricuspid segments. All secondary fans after these are mitral. */
export const TRICUSPID_CHORD_START = 4 * 4;
export const REGISTERED_SEGMENTS = TRICUSPID_CHORD_START + 3;
export const CHORD_SEGMENTS = REGISTERED_SEGMENTS + 13; // one bit per segment, including the sign bit

/** Fractional increase in echo pressure for this fibre, before beam integration. */
export function chordExtraReflect(segment: number, mitralBoost: number): number {
  return segment >= TRICUSPID_CHORD_START && segment < REGISTERED_SEGMENTS ? 0 : mitralBoost;
}

/** Main columns followed by their five tapering secondary heads. */
export const PAP_AXIS_COUNT = 7;
export const PAP_AXIS_STRIDE = 8;
const AL_ANT = 16, AL_POST = 24, PM_CENTRAL = 32, PM_MEDIAL = 40, PM_POST = 48;

/** Split off the terminal portions of the moving AL and PM bellies. Each
 * axis starts in its column or the mural base and ends on the same
 * material point that carries its chordae. The angular spread contracts
 * with the ventricle, following regional motion even under asymmetric load. */
export function branchPapillaryHeads(paps: Float64Array, open: number, septalShift: number): void {
  // The secondary fascicles spread under early inflow, then gather
  // back on the trunk as their chordae take the closing load. A pressure-
  // loaded septum leaves proportionately less room for lateral spread.
  const spread = open * open * (3 - 2 * open);
  const room = 1 - 0.78 * Math.min(1, septalShift);
  const splay = room * (0.10 + 0.90 * spread);
  function head(i: number, parent: number, turn: number, radius: number, rise: number, size: number) {
    const x = paps[parent + 3]!, y = paps[parent + 4]!;
    const c = radius * Math.cos(turn), s = radius * Math.sin(turn);
    // The shared A2/P2 origin crosses the groove between the PM heads.
    // Keep a muscular cuff there even when the pressure-loaded bed tapers.
    const r = Math.max(i === PM_CENTRAL ? 0.13 : 0, paps[parent + 7]! * size * (0.43 + 0.57 * room));
    for (let k = 0; k < 3; k++) {
      paps[i + k] = 0.68 * paps[parent + k]! + 0.32 * paps[parent + k + 3]!;
    }
    paps[i + 3] = x + splay * (x * c - y * s - x);
    paps[i + 4] = y + splay * (x * s + y * c - y);
    paps[i + 5] = paps[parent + 5]! + rise * (paps[parent + 2]! - paps[parent + 5]!);
    paps[i + 6] = 1.26 * r;
    paps[i + 7] = r;
  }
  // Redistribute the muscle cross-section between core and daughters.
  paps[6] = paps[6]! * 0.88;
  paps[14] = paps[14]! * 0.9;
  head(AL_ANT, 0, 0.62, 1.02, 0.36, 0.46);
  head(AL_POST, 0, -0.48, 1.16, 0.29, 0.51);
  head(PM_CENTRAL, 8, 0.54, 0.62, 0.24, 0.65);
  // A2/P2 runs over the inferolateral shoulder. Its old origin in the
  // middle of the PM column put the entire stalk out of the long-axis
  // section when its tip spread into view. Root it on the broad mural
  // foot, just behind its open meridian. Keep the moving insertion and
  // the cleft between the two main lobes unchanged.
  const foot = Math.atan2(paps[9]!, paps[8]!) + 0.91;
  const radius = Math.hypot(paps[8]!, paps[9]!);
  // The broad shoulder is recruited as the fan unfurls. Under closing
  // tension the secondary column gathers on its parent trunk.
  const reach = smoothstep(0, 0.5, open);
  paps[PM_CENTRAL]! += reach * (radius * Math.cos(foot) - paps[PM_CENTRAL]!);
  paps[PM_CENTRAL + 1]! += reach * (radius * Math.sin(foot) - paps[PM_CENTRAL + 1]!);
  paps[PM_CENTRAL + 6]! += reach * (0.8 * paps[14]! - paps[PM_CENTRAL + 6]!);
  head(PM_MEDIAL, 8, -1.33, 0.56, 0.25, 0.60);
  head(PM_POST, 8, -0.38, 0.82, 0.17, 0.51);
}
export const CHORD_STRIDE = 7; // papillary end xyz, leaflet end xyz, radius (cm)
/** Search support only. At the mitral apparatus this spans over three
 * harmonic lens sigmas. The capsule and its Doppler label retain their true radius. */
export const CHORD_SUPPORT_CM = 0.55;

/** Four mitral fans (both leaflets supplied by each papillary) and one anterior
 * tricuspid fan. Each trunk bifurcates. The anterior mitral fans supply a
 * marginal and a deeper rough-zone insertion. The vertices follow today's
 * papillary tips and leaflets in the same phase of the cardiac cycle. */
export function buildChordae(
  mv: MitralValve,
  tv: SkirtDesc,
  paps: Float64Array,
  rvPap: Float64Array,
  restriction: number,
  lvCavityAt?: (x: number, y: number, z: number) => number,
  muralOriginZ?: number,
  contraction = 0,
) {
  const segments = new Float64Array((mv.registeredProfile ? REGISTERED_SEGMENTS : CHORD_SEGMENTS) * CHORD_STRIDE);
  const bounds = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  let offset = 0;
  function segment(start: ArrayLike<number>, end: ArrayLike<number>, radius: number) {
    const support = radius + CHORD_SUPPORT_CM;
    for (let k = 0; k < 3; k++) {
      const a = start[k]!, b = end[k]!;
      segments[offset+k] = a;
      segments[offset+3+k] = b;
      bounds[k] = Math.min(bounds[k]!, a - support, b - support);
      bounds[k+3] = Math.max(bounds[k+3]!, a + support, b + support);
    }
    segments[offset+6] = radius;
    offset += CHORD_STRIDE;
  }
  const a = [0, 0, 0], b = [0, 0, 0], fork = [0, 0, 0], stem = [0, 0, 0];
  const closingLoad = mv.registeredProfile ? 0 : smoothstep(0, 0.25, contraction) * (1 - mv.open) ** 3;
  function bifurcate(
    pap: ArrayLike<number>, fused: number, live: boolean, first = a, second = b,
    share = 0.5, fan?: 'pm-anterior' | 'al-posterior', calibre = 1,
  ) {
    // In the restricted rheumatic apparatus the thicker common trunk extends
    // farther toward the leaflets and its separate distal branches are shorter.
    // As the tips swing toward the papillary muscle, the thinner branches
    // take up more slack than the common stem. Keep the CT bake fixed.
    // The short P1 pair shares more of its stem under closing tension.
    // Let it spread again as the scallop unloads. The fan vertices and
    // radii below are packed directly into the GPU chord table.
    const tension = fan === 'al-posterior' ? 0.06 * (1 - mv.open) ** 3 : 0;
    // The oblique posteromedial fan shares a slightly longer stem.
    const stemExtension = fan === 'pm-anterior' ? 0.01 : 0;
    const f = 0.48 + 0.23 * fused + (live ? (0.08 * mv.open + tension + stemExtension) * (1 - fused) : 0);
    if (live && fan === 'al-posterior') {
      // When P2 tents apically, the inner P1 limb takes up more of the
      // closing load. Draw the fork toward it by at most the belly's
      // deflection, leaving both insertions and the unloaded fan intact.
      const bow = mitralClosedArchCm(mv.posterior.tent[MV_BINS / 2 - 1]!, 1);
      const span = Math.hypot(first[0]! - second[0]!, first[1]! - second[1]!, first[2]! - second[2]!);
      // The leaflets can be closed at ED before the ventricle loads the cord.
      share += Math.min(0.2, Math.max(0, bow) / Math.max(0.01, f * span)) * closingLoad;
    }
    for (let k = 0; k < 3; k++) {
      const mid = share * first[k]! + (1 - share) * second[k]!;
      fork[k] = pap[k]! + f * (mid - pap[k]!);
    }
    // On the narrower PM head the marginal branch has half the usual
    // radius. Preserve the deeper strut and conserve the combined area
    // at the fork as the two branches thicken under fusion.
    const taper = live && fan === 'pm-anterior' ? 0.019 * (1 - fused) : 0;
    // Retain a broader P1 strut under tension. The trunk takes up
    // the combined cross-section without moving either insertion.
    const support = live && fan === 'al-posterior' ? 0.006 * closingLoad : 0;
    const r1 = calibre * (0.038 + 0.016 * fused - taper);
    const r2 = calibre * (0.042 + 0.016 * fused + support);
    segment(pap, fork, live ? Math.hypot(r1, r2) : 0.052 + 0.025 * fused);
    segment(fork, first, r1);
    segment(fork, second, r2);
  }
  // The posteromedial fan and its two mural supports share P2 and P3
  // insertions. Keep reference baking on the original geometry.
  const p2 = [0, 0, 0], p3 = [0, 0, 0];
  if (!mv.reference) {
    mitralLeafletPoint(mv, 1, -0.21, 0.98, p2);
    mitralLeafletPoint(mv, 1, 0.65, 1, p3);
  }
  for (const leaflet of [0, 1] as const) {
    for (const side of [-1, 1]) {
      const pap = paps.subarray(side < 0 ? 3 : 11);
      if (!mv.reference && leaflet === 1 && side > 0) {
        // The P2–P3 pair spans roughly three times the angular range.
        // Bias the trunk toward P3, keeping the oblique P2 limb clear
        // of the central regurgitant slit in a tethered valve.
        bifurcate(pap, restriction, !mv.registeredProfile, p2, p3, 0.4);
      } else {
        mitralLeafletPoint(mv, leaflet, side * (leaflet === 0 ? 0.20 : 0.48), 1, a);
        mitralLeafletPoint(mv, leaflet, side * (leaflet === 0 ? 0.50 : 0.76), leaflet === 0 ? 0.79 : 1, b);
        const fan = leaflet === 0 && side > 0 ? 'pm-anterior' : leaflet === 1 && side < 0 ? 'al-posterior' : undefined;
        bifurcate(pap, restriction, !mv.registeredProfile, a, b, 0.5, fan);
      }
      if (mv.reference) {
        // Keep Rodero CT reference chordae 100% bit-exact for apparatus baking invariance.
        const qCentral = leaflet === 0 ? (side < 0 ? -0.04 : 0.08) : side < 0 ? -0.08 : 0.12;
        const alongCentral = leaflet === 0 ? (side < 0 ? 0.80 : 0.82) : 1;
        const rCentral =
          (leaflet === 0 ? (side < 0 ? 0.064 : 0.062) : side < 0 ? 0.056 : 0.055) +
          0.008 * restriction;
        mitralLeafletPoint(mv, leaflet, qCentral, alongCentral, a);
        for (let k = 0; k < 3; k++) stem[k] = pap[k]! + 0.24 * (a[k]! - pap[k]!);
        const zMin = mv.cz + rCentral + 0.12;
        if (a[2]! < zMin && stem[2]! > zMin) {
          const t = (zMin - stem[2]!) / (a[2]! - stem[2]!);
          a[0] = stem[0]! + t * (a[0]! - stem[0]!);
          a[1] = stem[1]! + t * (a[1]! - stem[1]!);
          a[2] = zMin;
        }
        segment(stem, a, rCentral);
        continue;
      }
      // A2 strut and marginal P2 cord. Use the full length even when
      // the leaflet prolapses above the annulus. Clipping at a fixed z
      // separated the cord from the very scallop it should follow.
      if (side < 0) {
        if (leaflet === 0) mitralLeafletPoint(mv, 0, -0.04, 0.8, a);
        else mitralLeafletPoint(mv, 1, -0.08, 1, a);
        segment(pap, a, (leaflet === 0 ? 0.064 : 0.052) + 0.014 * restriction);
        continue;
      }

      // Two tertiary branches (slots 7, 15) arise on the posterior wall.
      // Splay the finer P2 stem a little toward P1 to separate the two
      // supports. Keep P3 inside even a hypertrophic LV.
      const supportsP3 = leaflet === 0;
      const ix = -mv.uy, iy = mv.ux;
      const u2 = (p2[0]! - pap[0]!) * ix + (p2[1]! - pap[1]!) * iy;
      const u3 = (p3[0]! - pap[0]!) * ix + (p3[1]! - pap[1]!) * iy;
      const du = supportsP3 ? u2 + (u3 - u2) / 3 : u2 - (0.065 + 0.03 * closingLoad) * (u3 - u2);
      // Tertiary chordae arise on the wall. Moving the PM head toward
      // the valve must not carry these origins into the closing leaflet.
      const bx = pap[0]! + du * ix, by = pap[1]! + du * iy, bz = muralOriginZ ?? pap[2]! + 0.42;
      let s = 0.90 * mv.R;
      if (lvCavityAt) {
        // Bracket the true regional wall and stop just inside the lumen.
        // Bound both searches even for a degenerate cavity callback.
        let start = -1.2, hi = 0;
        for (let i = 0; i < 10 && lvCavityAt(bx - mv.ux * start, by - mv.uy * start, bz) >= 0; i++) start -= 0.35;
        for (let i = 0; i < 24 && lvCavityAt(bx - mv.ux * hi, by - mv.uy * hi, bz) < 0; i++) hi += 0.25;
        let lo = Math.max(start, hi - 0.25);
        for (let i = 0; i < 12; i++) {
          const mid = (lo + hi) * 0.5;
          if (lvCavityAt(bx - mv.ux * mid, by - mv.uy * mid, bz) < 0) lo = mid;
          else hi = mid;
        }
        s = Math.max(start, lo - 0.01);
      }
      stem[0] = bx - mv.ux * s;
      stem[1] = by - mv.uy * s;
      stem[2] = bz;
      segment(stem, supportsP3 ? p3 : p2, (supportsP3 ? 0.054 : 0.042) + 0.014 * restriction);
    }
  }
  skirtTip(tv, tv.zones[0]!, -0.50, a);
  skirtTip(tv, tv.zones[0]!, 0.40, b);
  bifurcate(rvPap.subarray(3), 0, false);
  if (!mv.registeredProfile) {
    // Secondary fans spread across the rough zone and fork toward the
    // marginal insertions. Even a central cut now follows the two A2/P2
    // strands to a shared, oblique head, distinct from the mural cord.
    const root = (i: number) => paps.subarray(i + 3, i + 6);
    const calibre = 0.24 + 0.62 * mv.fanTension;
    const pair = (i: number, leaf: 0 | 1, q: number, q2: number, along: number) => {
      mitralLeafletPoint(mv, leaf, q, 1, a);
      mitralLeafletPoint(mv, leaf, q2, along, b);
      bifurcate(root(i), restriction, true, a, b, 0.5, undefined, calibre);
    };
    mitralLeafletPoint(mv, 0, 0.035, 1, a);
    mitralLeafletPoint(mv, 1, -0.21, 1, b);
    bifurcate(root(PM_CENTRAL), restriction, true, a, b, 0.5, undefined, calibre);
    pair(PM_MEDIAL, 0, 0.73, 0.66, 0.82);
    pair(AL_ANT, 0, -0.54, -0.49, 0.80);
    pair(AL_POST, 1, -0.79, -0.69, 0.85);
    mitralLeafletPoint(mv, 1, 0.49, 1, a);
    segment(root(PM_POST), a, 0.044 * calibre + 0.012 * restriction);
  }
  return { segments, bounds };
}
