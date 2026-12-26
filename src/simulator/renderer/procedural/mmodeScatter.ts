import type { BeamFrame } from '@/simulator/probe/pose';
import type { HeartFrame } from '@/simulator/anatomy/heartFrame';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { latticeNoise3 } from '@/core/noise';
import { formEnvelopeLine, LINE_LATTICE_PATH, type LineKernels } from '../acoustic/psf';
import {
  BLOOD_DECORRELATION_CELLS,
  GRAIN_OFFSET,
  PHASOR_IM_A,
  PHASOR_IM_B,
  PHASOR_NORM,
  PHASOR_RE_B,
  SCATTER_FREQ,
  SCATTER_FREQ_RATIO,
} from '../acoustic/acoustics';
import { grainCoef, torsoToHeartDir, type LineContext } from './beamMarch';

const [PRB_X, PRB_Y, PRB_Z] = PHASOR_RE_B;
const [PIA_X, PIA_Y, PIA_Z] = PHASOR_IM_A;
const [PIB_X, PIB_Y, PIB_Z] = PHASOR_IM_B;
const [GR_X, GR_Y, GR_Z] = GRAIN_OFFSET;
const [, PATH_Y, PATH_Z] = LINE_LATTICE_PATH;

/**
 * Reusable scratch buffers for M-mode single-line formation (decision 84).
 * Allocated only when the line sample count changes so steady-state M-mode
 * pulses incur zero typed-array allocations.
 */
export class MmodeLineBuffers {
  pulse = 0;
  re = new Float32Array(0);
  im = new Float32Array(0);
  tmpRe = new Float32Array(0);
  tmpIm = new Float32Array(0);
  sigma = new Float32Array(0);
  across = new Float32Array(0);
  elevation = new Float32Array(0);
  along = new Float32Array(0);
  grainScale = new Float32Array(0);
  grainCells = new Float32Array(0);

  /** Resize buffers if needed, clear per-line accumulators, and build `LineContext['line']`. */
  prepare(
    samples: number,
    kernels: LineKernels,
    beam: BeamFrame,
    heartFrame: HeartFrame,
    theta: number,
    pulse: number,
  ): NonNullable<LineContext['line']> {
    if (this.re.length !== samples) {
      this.re = new Float32Array(samples);
      this.im = new Float32Array(samples);
      this.tmpRe = new Float32Array(samples);
      this.tmpIm = new Float32Array(samples);
      this.sigma = new Float32Array(samples);
      this.across = new Float32Array(samples);
      this.elevation = new Float32Array(samples);
      this.along = new Float32Array(samples);
      this.grainScale = new Float32Array(samples);
      this.grainCells = new Float32Array(samples);
    }
    this.pulse = pulse;
    this.sigma.fill(0);
    this.grainScale.fill(0);

    const ct = Math.cos(theta);
    const sn = Math.sin(theta);
    const lat = {
      x: beam.lateral.x * ct - beam.forward.x * sn,
      y: beam.lateral.y * ct - beam.forward.y * sn,
      z: beam.lateral.z * ct - beam.forward.z * sn,
    };
    const fwd = {
      x: beam.forward.x * ct + beam.lateral.x * sn,
      y: beam.forward.y * ct + beam.lateral.y * sn,
      z: beam.forward.z * ct + beam.lateral.z * sn,
    };
    const fH = torsoToHeartDir(heartFrame, fwd);
    const lH = torsoToHeartDir(heartFrame, lat);
    const nH = torsoToHeartDir(heartFrame, beam.normal);

    return {
      kernels,
      torsoAxes: [
        fwd.x,
        fwd.y,
        fwd.z,
        lat.x,
        lat.y,
        lat.z,
        beam.normal.x,
        beam.normal.y,
        beam.normal.z,
      ],
      heartAxes: [fH.x, fH.y, fH.z, lH.x, lH.y, lH.z, nH.x, nH.y, nH.z],
      // a new realization of the flowing blood in every pulse (decision 163)
      bloodCells: (pulse % 4096) * BLOOD_DECORRELATION_CELLS,
      sigma: this.sigma,
      across: this.across,
      elevation: this.elevation,
      along: this.along,
      grainScale: this.grainScale,
      grainCells: this.grainCells,
    };
  }
}

/**
 * Synthesizes per-structure moving speckle + parenchymal grains along one M-mode line and forms
 * its linear envelope.
 *
 * Each contiguous run of a heart structure and tissue along the line receives an axial coordinate
 * relative to the run's centre so its speckle travels with moving leaflets/walls rather than
 * streaking horizontally; static thorax tissue retains its material coordinate.
 */
export function synthesizeMmodeLine(
  bufs: MmodeLineBuffers,
  ctx: Pick<LineContext, 'latA' | 'latB' | 'latC'>,
  kernels: LineKernels,
  depthCm: number,
  samples: number,
  st: Uint8Array,
  ti: Uint8Array,
  amp: Float32Array,
): void {
  const { latA, latB, latC } = ctx;
  const R = SCATTER_FREQ_RATIO;
  const dr = depthCm / samples;
  const { re, im, sigma, across, elevation: elev, along, grainScale, grainCells, pulse } = bufs;

  // Smooth C∞-periodic cross-beam micro-drift (period 128 divides every power-of-2 M-mode bin count in
  // [128, 2048], exact 0 at pulse === 0 so standalone calibration pulses stay bit-identical). Breaks rigid
  // horizontal "Venetian-blind" speckle slats in static thorax layers and both near- and far-field LV
  // myocardium (e.g. PLAX posterior wall at 9.5–11.5 cm) while keeping near-field walls, RV/RA TAPSE
  // tracking bands (including deep pericardial effusion), valves, annuli, pericardium, and blood untouched.
  let a1 = 0;
  let driftY = 0;
  let driftZ = 0;
  let deepExtraY = 0;
  let deepExtraZ = 0;
  if (pulse !== 0) {
    a1 = (2 * Math.PI * (pulse & 127)) / 128;
    driftY = 1.65 * (Math.cos(a1) - 1) + 0.85 * Math.sin(2 * a1);
    driftZ = 1.65 * Math.sin(a1) + 0.85 * (Math.cos(3 * a1) - 1);
    deepExtraY = 0.45 * (Math.cos(4 * a1) - 1);
    deepExtraZ = 0.45 * Math.sin(5 * a1);
  }

  for (let a = 0; a < samples; ) {
    let b = a + 1;
    while (b < samples && st[b] === st[a] && ti[b] === ti[a]) b++;
    const centre = (a + b) / 2;
    const stRun = st[a]!;
    const tiRun = ti[a]!;
    const offset = stRun * 7.31 + tiRun * 3.17;
    const isProtectedEdge =
      tiRun === Tissue.Blood ||
      tiRun === Tissue.Valve ||
      tiRun === Tissue.Pericardium ||
      stRun === Structure.TricuspidAnnulus ||
      stRun === Structure.MitralAnnulus;
    const isLvWall =
      tiRun === Tissue.Myocardium &&
      stRun >= Structure.LvWallSeptal &&
      stRun <= Structure.LvApex;
    for (let i = a; i < b; i++) {
      const sg = sigma[i]!;
      if (sg === 0) continue;
      const isStatic = !Number.isNaN(along[i]!);
      const uc = isStatic ? along[i]! : (i + 0.5 - centre) * dr;
      const u = uc * SCATTER_FREQ;
      let dy = 0;
      let dz = 0;
      if (pulse !== 0 && !isProtectedEdge) {
        if (isStatic) {
          const depthPhase = uc * 4.6;
          const staticShearY = 0.42 * (Math.cos(2 * a1 + depthPhase) - Math.cos(depthPhase));
          const staticShearZ = 0.42 * (Math.sin(3 * a1 - depthPhase * 1.13) + Math.sin(depthPhase * 1.13));
          dy = driftY + staticShearY;
          dz = driftZ + staticShearZ;
        } else {
          const r = (i + 0.5) * dr;
          const uNf = Math.max(0, Math.min(1, (r - 6.5) / 3.0));
          const nf = 1 - uNf * uNf * (3 - 2 * uNf);
          if (isLvWall) {
            const deep = 1 - nf;
            const w = 0.56 + 0.22 * nf;
            // Depth-staggered C∞-periodic myocardial phase shear breaks horizontal lockstep ribbons across IVS/LVPW
            // while remaining exact 0 at pulse === 0 and leaving endocardial/epicardial borders & TAPSE untouched.
            const depthPhase = uc * 5.2;
            const layerShearY = 0.52 * (Math.cos(2 * a1 + depthPhase) - Math.cos(depthPhase));
            const layerShearZ = 0.52 * (Math.sin(3 * a1 - depthPhase * 1.17) + Math.sin(depthPhase * 1.17));
            dy = (driftY + deepExtraY * deep + layerShearY) * w;
            dz = (driftZ + deepExtraZ * deep + layerShearZ) * w;
          } else if (nf > 0) {
            const w = 0.72 * nf;
            dy = driftY * w;
            dz = driftZ * w;
          }
        }
      }
      const gs = grainScale[i]!;
      if (gs > 0) {
        // the grains of the run travel with it too; across the beam their cell is the beam width or the slice
        // thickness where those are coarser than the grain
        const gf = grainCells[i]!;
        const ug = uc * gf;
        const gLat = Math.min(1, gf / kernels.lateralCells[i]!);
        const gElv = Math.min(1, gf / kernels.elevationCells[i]!);
        re[i] =
          re[i]! +
          gs *
            grainCoef(
              ug + offset + GR_X,
              across[i]! * gLat + dy * 0.85 + ug * PATH_Y + GR_Y,
              elev[i]! * gElv + dz * 0.85 + ug * PATH_Z + GR_Z,
              latA,
              latB,
              latC,
            );
      }
      const qx = u + offset;
      const qy = across[i]! + dy + u * PATH_Y;
      const qz = elev[i]! + dz + u * PATH_Z;
      re[i] =
        re[i]! +
        sg *
          (latticeNoise3(qx, qy, qz, latA) +
            latticeNoise3(qx * R + PRB_X, qy * R + PRB_Y, qz * R + PRB_Z, latB) -
            1) *
          PHASOR_NORM;
      im[i] =
        im[i]! +
        sg *
          (latticeNoise3(qx + PIA_X, qy + PIA_Y, qz + PIA_Z, latC) +
            latticeNoise3(qx * R + PIB_X, qy * R + PIB_Y, qz * R + PIB_Z, latA) -
            1) *
          PHASOR_NORM;
    }
    a = b;
  }
  formEnvelopeLine(re, im, samples, kernels, amp, bufs.tmpRe, bufs.tmpIm);
}
