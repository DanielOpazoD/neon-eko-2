import { cross, dot, orthonormalBasis, type Vec3 } from '@/core/vec3';
import { anchorsCached } from '@/simulator/anatomy/anchors';
import { aorticStiffness, ROOT_STJ_T } from '@/simulator/anatomy/aorticValve';
import { heartDirToTorso, ROOT_EXCURSION } from '@/simulator/anatomy/heartFrame';
import { makeSample, TISSUE_PROPS, Tissue } from '@/simulator/anatomy/tissue';
import type { Scene } from '@/simulator/renderer/types';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import {
  ATTEN_NP_PER_DB,
  sliceHalfWidthCm,
  mineralAttenNp,
  CHEST_WALL_ATTEN_DB,
  SOFT_TISSUE_ATTEN_DB,
} from '@/simulator/renderer/acoustic/acoustics';
import { DOPPLER_SHADOW_TRANSMISSION } from './color/colorDoppler';
import { cwOverlapWidthSq, RAYLEIGH_REF_MHZ } from './spectral/scatteringModel';

/** 1 mm midpoint quadrature, independent of display resolution; refinements are checked explicitly. */
export const PATH_STEP_CM = 0.1;

/**
 * Incoherent CW blood returns add in power. A five-point quadrature over
 * the Tx/Rx overlap preserves the variance of a Gaussian exp(-2x²/w²):
 * 2/5 × offset² = w²/4. Halving the lateral aperture doubles the waist.
 * Accumulate optical depth separately on each path, not the transmission
 * averaged at each depth (which would let a ray switch sides behind a plate).
 * The soft path, contact and thoracic shadow are common to the footprint.
 */
function cwMineralPath(
  scene: Scene,
  classify: ReturnType<typeof sceneClassifier>,
  lateral: Vec3,
  normal: Vec3,
  focusCm: number,
  stepCm: number,
  frequencyMHz: number,
) {
  const { heart, heartPose: hp } = scene;
  const { mitral: mv, aortic: av } = hp.valves;
  const hasAortic = heart.anatomy.aorticValve.calcification > 0 && aorticStiffness(av.thickness) > 0;
  const hasMitral = heart.anatomy.mitral.calcification > 0;
  if (!hasAortic && !hasMitral && !scene.testHeartClassifier) return;
  // Only the valve classifier writes mineral. Reject side taps outside its
  // axial support before paying for four more whole-scene queries per mm.
  const { avCenter, avAxis } = anchorsCached(heart);
  const rootAxis = heartDirToTorso(heart.frame, avAxis);
  const rootBase = dot(heart.frame.origin, rootAxis) + dot(avCenter, avAxis)
    + hp.swingX * avAxis.x + hp.zAnn * ROOT_EXCURSION * avAxis.z;
  const mvBase = dot(heart.frame.origin, heart.frame.ez) + mv.cz;
  const annulusOnly = heart.anatomy.mitral.calcificationPattern === 'degenerative-basal';
  const ringReach = Math.abs(mv.lift) + Math.abs(mv.saddle) + 0.4;
  const below = annulusOnly ? ringReach : 2.5;
  const above = annulusOnly ? ringReach : 3.5;
  const sample = makeSample();
  const loss = new Float64Array(5);
  const offset = Math.sqrt(5 / 8);
  const np = mineralAttenNp(stepCm, frequencyMHz);
  let pressure = 1;
  return (x: number, y: number, z: number, r: number, central: number) => {
    const u = offset * Math.sqrt(cwOverlapWidthSq(r, focusCm));
    const v = offset * sliceHalfWidthCm(r);
    if (!scene.testHeartClassifier && !central) {
      const pad = Math.max(u, v);
      const t = x * rootAxis.x + y * rootAxis.y + z * rootAxis.z - rootBase;
      const ez = heart.frame.ez;
      const h = x * ez.x + y * ez.y + z * ez.z - mvBase;
      if ((!hasAortic || t < -0.5 - pad || t > ROOT_STJ_T + pad) &&
          (!hasMitral || h < -below - pad || h > above + pad)) return pressure;
    }
    let changed = false;
    for (let j = 0; j < 5; j++) {
      let fraction = central;
      if (j > 0) {
        const axis = j < 3 ? lateral : normal;
        const q = (j & 1 ? -1 : 1) * (j < 3 ? u : v);
        classify(x + axis.x * q, y + axis.y * q, z + axis.z * q, sample);
        fraction = sample.mineralFraction;
      }
      if (fraction > 0) {
        loss[j] = loss[j]! + fraction * np;
        changed = true;
      }
    }
    if (changed) {
      let power = 0;
      for (const tau of loss) power += Math.exp(-2 * tau);
      pressure = Math.sqrt(power / loss.length);
    }
    return pressure;
  };
}

/**
 * Fundamental T₁₁ at the current spectral phase. Query lazily up to the deepest
 * source, retaining the transmission for shallower, out-of-order gate taps.
 */
export function relativeEchoAmplitude(
  scene: Scene,
  origin: Vec3,
  direction: Vec3,
  contact: number,
  stepCm = PATH_STEP_CM,
  /**
   * The frequency the path is charged at, the frame's by default. The automatic aim searches (LVOT survey and PW, TR
   * window, mitral CW cursor) pass RAYLEIGH_REF_MHZ: they choose a skin window, and at 3.5-5 MHz the 2D frequency of the
   * moment otherwise moved the window they chose (the LVOT survey then samples at 1.5 MHz, where both windows reach the
   * unity cap, so the move gained nothing).
   */
  frequencyMHz = scene.physics.frequencyMHz,
  splitAperture = false,
  /** Unit vector transverse to the cursor, in its scan plane. */
  lateral?: Vec3,
  focusCm = 9,
) {
  const classify = sceneClassifier(scene);
  const sample = makeSample();
  const transmission: number[] = [1];
  let soft = 1;
  let mineral = 1;
  const u = splitAperture ? lateral ?? orthonormalBasis(direction).u : undefined;
  const aperture = u ? cwMineralPath(scene, classify, u, cross(direction, u), focusCm, stepCm, frequencyMHz) : undefined;
  const coupling = Math.min(1, Math.max(0, contact));
  // Doppler is transmitted at the fundamental; the B-mode THI toggle does not change its propagation.
  const k = ATTEN_NP_PER_DB * frequencyMHz * stepCm;
  // The soft-tissue reference is compensated at the 2.5 MHz the Rayleigh gain is normalised to, not at the transmit
  // frequency: otherwise the tissue loss cancelled at every frequency and only Rayleigh f⁴ was left, so a higher
  // frequency made deep Doppler stronger through tissue while the 2D darkened. Hepatic vein through liver (normal,
  // subcostal, 6.8 cm), PW p95 at 2.5 / 3.5 / 5 MHz: −8.6 / −6.5 / −9.0 dB before, −8.6 / −13.2 / −25.6 dB now. Written
  // as a ratio so 2.5 MHz stays bit for bit. The on-target mitral and LVOT strip gates already reach the unity cap at
  // 2.5 MHz, so below it they keep their former (Rayleigh-weaker) signal.
  const softTissueRefDb = SOFT_TISSUE_ATTEN_DB * (RAYLEIGH_REF_MHZ / frequencyMHz);
  const wallAtten = scene.physics.windowAttenuation ?? 0;
  return (depth: number): number => {
    if (coupling <= 0 || depth < 0) return 0;
    const n = Math.ceil(depth / stepCm);
    while (transmission.length <= n) {
      const i = transmission.length;
      if (soft === 0) return 0;
      const r = (i - 0.5) * stepCm;
      const x = origin.x + direction.x * r;
      const y = origin.y + direction.y * r;
      const z = origin.z + direction.z * r;
      const cls = classify(x, y, z, sample);
      if (cls !== 0) {
        if (sample.tissue === Tissue.Lung) soft = 0;
        else {
          const wallExtraDb =
            cls === 1 && (sample.tissue === Tissue.Fat || sample.tissue === Tissue.Muscle)
              ? CHEST_WALL_ATTEN_DB * wallAtten
              : 0;
          soft *= Math.exp(-(TISSUE_PROPS[sample.tissue]!.attenuation + wallExtraDb - softTissueRefDb) * k);
        }
      }
      if (aperture) mineral = aperture(x, y, z, r, sample.mineralFraction);
      else if (sample.mineralFraction > 0)
        mineral *= Math.exp(-mineralAttenNp(sample.mineralFraction * stepCm, frequencyMHz));
      // As in beamMarch, apply mineral last. Depth compensation of blood
      // must not restore energy already lost at a calcific deposit.
      transmission.push(Math.min(1, soft) * mineral);
    }
    return coupling * transmission[n]!;
  };
}

/** Boolean compatibility query; received power uses relativeEchoAmplitude squared. */
export function acousticAccess(
  scene: Scene,
  origin: Vec3,
  direction: Vec3,
  contact: number,
  stepCm = PATH_STEP_CM,
) {
  const amplitude = relativeEchoAmplitude(scene, origin, direction, contact, stepCm);
  return (depth: number): boolean => amplitude(depth) >= DOPPLER_SHADOW_TRANSMISSION;
}
