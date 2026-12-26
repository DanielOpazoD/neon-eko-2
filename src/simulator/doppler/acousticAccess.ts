import type { Vec3 } from '@/core/vec3';
import { makeSample, TISSUE_PROPS, Tissue } from '@/simulator/anatomy/tissue';
import type { Scene } from '@/simulator/renderer/types';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import {
  ATTEN_NP_PER_DB,
  mineralAttenNp,
  CHEST_WALL_ATTEN_DB,
  SOFT_TISSUE_ATTEN_DB,
} from '@/simulator/renderer/acoustic/acoustics';
import { DOPPLER_SHADOW_TRANSMISSION } from './color/colorDoppler';
import { RAYLEIGH_REF_MHZ } from './spectral/scatteringModel';

/** 1 mm midpoint quadrature, independent of display resolution; refinements are checked explicitly. */
export const PATH_STEP_CM = 0.1;

/**
 * Central-ray propagation at the spectral acquisition phase, never an older B-mode frame.
 * All transverse samples share this pencil ray: partial aperture occlusion is not resolved.
 * The returned query is lazy and advances only to the deepest source requested in this column.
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
  /**
   * Split-aperture CW probes transmit and receive across a wide (~8–10 mm) aperture rather than a
   * pencil ray, so a localized ~2 mm calcified leaflet nodule only partially occludes the beam
   * (capped here to <= ~7.4 dB amplitude loss) while rib, bone, and lung still produce full shadows.
   */
  splitAperture = false,
) {
  const classify = sceneClassifier(scene);
  const sample = makeSample();
  const transmission: number[] = [1];
  let valveCalcNp = 0;
  const maxValveCalcNp = 0.85;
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
      const previous = transmission[i - 1]!;
      if (previous === 0) return 0;
      const r = (i - 0.5) * stepCm;
      let t = previous;
      const cls = classify(
        origin.x + direction.x * r,
        origin.y + direction.y * r,
        origin.z + direction.z * r,
        sample,
      );
      if (cls !== 0) {
        if (sample.tissue === Tissue.Lung) t = 0;
        else {
          const wallExtraDb =
            cls === 1 && (sample.tissue === Tissue.Fat || sample.tissue === Tissue.Muscle)
              ? CHEST_WALL_ATTEN_DB * wallAtten
              : 0;
          let calcNp = mineralAttenNp(sample.mineralFraction * stepCm, frequencyMHz);
          if (splitAperture && sample.tissue === Tissue.Valve && calcNp > 0) {
            const avail = Math.max(0, maxValveCalcNp - valveCalcNp);
            calcNp = Math.min(calcNp, avail);
            valveCalcNp += calcNp;
          }
          t *= Math.exp(
            -((TISSUE_PROPS[sample.tissue]!.attenuation + wallExtraDb - softTissueRefDb) * k + calcNp),
          );
        }
      }
      transmission.push(t);
    }
    // Reference soft-tissue compensation is capped at unity before coupling. A less attenuating
    // blood path cannot restore energy lost at the probe–skin interface.
    return coupling * Math.min(1, transmission[n]!);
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
