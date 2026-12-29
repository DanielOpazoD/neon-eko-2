import { BREATH_PERIOD_S } from '@/simulator/cardiac-cycle/respiration';
import { MMODE_DRIFT_PULSES as DRIFT_BINS, MMODE_PRF_HZ } from '../pulseTiming';
import type { ScenePhysics } from '../types';
import type { BeamFrame } from '@/simulator/probe/pose';
import type { HeartFrame } from '@/simulator/anatomy/heartFrame';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { latticeNoise3 } from '@/core/noise';
import { smoothstep } from '@/core/vec3';
import {
  filteredScattererPower,
  formEnvelopeLine,
  LINE_LATTICE_PATH,
  lateralFwhmMm,
  type LineKernels,
} from '../acoustic/psf';
import { SPECKLE_CARRIER_GAIN, SPECKLE_RESIDUAL_GAIN, speckleResidual } from '../acoustic/speckleTime';
import {
  BLOOD_DECORRELATION_CELLS,
  ELEVATION_FOCUS_CM,
  MYO_CARRIER_HALF_CM,
  GRAIN_OFFSET,
  PHASOR_IM_A,
  PHASOR_IM_B,
  PHASOR_NORM,
  PHASOR_RE_B,
  SCATTER_FREQ,
  SCATTER_FREQ_RATIO,
} from '../acoustic/acoustics';
import { grainCoef, torsoToHeartDir, type LineContext } from './beamMarch';
import { APICAL_BEAM_COS } from './mmodeBeam';

const [PRB_X, PRB_Y, PRB_Z] = PHASOR_RE_B;
const [PIA_X, PIA_Y, PIA_Z] = PHASOR_IM_A;
const [PIB_X, PIB_Y, PIB_Z] = PHASOR_IM_B;
const [GR_X, GR_Y, GR_Z] = GRAIN_OFFSET;
const [, PATH_Y, PATH_Z] = LINE_LATTICE_PATH;

// Separate the slow tissue/clutter clock from the kHz blood pulse ID. Its
// bounded displacement never jumps at a pulse counter wrap or beat change.
// The historical 128-bin sweep sets the maximum clutter speed in cells/s.
const DRIFT_RATE = (2 * Math.PI) / BREATH_PERIOD_S;
export function mmodeClutterClock(physics: ScenePhysics, bloodCells: number): number {
  return physics.timeS === undefined || physics.closedBeat
    ? bloodCells / BLOOD_DECORRELATION_CELLS
    : (DRIFT_BINS / DRIFT_RATE) * Math.sin(physics.timeS * DRIFT_RATE);
}

const driftYAt = (p: number) => 1.65 * (Math.cos(p) - 1) + 0.85 * Math.sin(2 * p);
const driftZAt = (p: number) => 1.65 * Math.sin(p) + 0.85 * (Math.cos(3 * p) - 1);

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

  /** A resolved ventricular wall stores X directly in the three coordinate
   * buffers. Other heart runs use NaN in along until their centre is known. */
  setWallMaterial(i: number, m: readonly [number, number, number]): void {
    this.along[i] = m[0];
    this.across[i] = m[1];
    this.elevation[i] = m[2];
  }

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
 * Ventricular wall speckle follows the 3D material coordinate X, independent
 * of the sampled run boundaries. Other moving structures (e.g. leaflets)
 * use a local axial coordinate relative to their run's centre.
 */
export function synthesizeMmodeLine(
  bufs: MmodeLineBuffers,
  ctx: Pick<LineContext, 'latA' | 'latB' | 'latC'> &
    Partial<Pick<LineContext, 'scene' | 'spec' | 'line' | 'speckleClock'>>,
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
  const residual = { re: 0, im: 0 };
  const axes = ctx.line?.heartAxes;
  const apical = (axes?.[2] ?? 0) < -APICAL_BEAM_COS;
  const clock = ctx.speckleClock;
  const focus = ctx.spec?.focusCm ?? ELEVATION_FOCUS_CM;
  const physics = ctx.scene?.physics;
  const lateralPitch = physics ? 10 / lateralFwhmMm(focus, focus, physics.frequencyMHz, physics.harmonics) : 0;
  const pitch = 1 / (2 * MYO_CARRIER_HALF_CM * (physics?.scatterElevationScale ?? 1));
  const pulseOnly = physics?.timeS === undefined && !physics?.closedBeat;

  // Keep respiratory shear slow. The unresolved chest-wall scatterers
  // also cycle on the pulse clock, sampled at continuous acquisition time
  // so a blood-counter wrap or a new beat cannot reset their phase.
  const liveTime = physics?.closedBeat ? undefined : physics?.timeS;
  const a1 = liveTime !== undefined
    ? liveTime * DRIFT_RATE
    : (2 * Math.PI * (pulse & (DRIFT_BINS - 1))) / DRIFT_BINS;
  const chestPhase = a1 + 2 * Math.PI * (liveTime ?? 0) * MMODE_PRF_HZ / DRIFT_BINS;
  const driftY = driftYAt(a1), driftZ = driftZAt(a1);
  const chestY = driftYAt(chestPhase), chestZ = driftZAt(chestPhase);
  // Unresolved shear within a resolution cell is faster than gross
  // respiratory displacement. Stagger the two transverse components in
  // time and rotate them with depth, leaving axial material motion intact.
  const shearY = liveTime === undefined ? 0 : Math.sin(liveTime * 2 * Math.PI * 5.3);
  const shearZ = liveTime === undefined ? 0 : Math.sin(liveTime * 2 * Math.PI * 7.1);
  // A second transverse motion for the near-field tissues and liver.
  // Stagger its phase by material depth so adjacent layers do not pause
  // or reverse together. Axial interfaces and flowing blood stay fixed.
  const crossY = liveTime === undefined ? 0 : Math.sin(liveTime * 2 * Math.PI * 8.7);
  const crossZ = liveTime === undefined ? 0 : Math.sin(liveTime * 2 * Math.PI * 11.3);
  let deepExtraY = 0;
  let deepExtraZ = 0;
  if (a1 !== 0) {
    deepExtraY = 0.45 * (Math.cos(4 * a1) - 1);
    deepExtraZ = 0.45 * Math.sin(5 * a1);
  }

  const refPower = filteredScattererPower(kernels.axial, dr, LINE_LATTICE_PATH);
  // The parietal sac itself is tethered. As the heart swings, the fluid
  // path to that fixed reflector changes and the received phases drift.
  const outerSac = ctx.scene?.heartPose.effusion ? st.lastIndexOf(Structure.PericardialEffusion) + 1 : 0;
  let fluidStart = outerSac;
  while (fluidStart && st[fluidStart - 1] === Structure.PericardialEffusion) fluidStart--;
  const throughFluid = outerSac && ti[outerSac] === Tissue.Pericardium
    ? smoothstep(0.3, 1.6, (outerSac - fluidStart) * dr) : 0;
  for (let a = 0; a < samples; ) {
    let b = a + 1;
    while (b < samples && st[b] === st[a] && ti[b] === ti[a]) b++;
    const stRun = st[a]!;
    const tiRun = ti[a]!;
    // A moving wall must not translate the whole blood scatterer lattice
    // by half a sample each time the cavity gains or loses a range cell.
    const centre = tiRun === Tissue.Blood ? 0 : (a + b) / 2;
    const offset = stRun * 7.31 + tiRun * 3.17;
    const isProtectedEdge =
      tiRun === Tissue.Blood ||
      tiRun === Tissue.Valve ||
      tiRun === Tissue.Pericardium ||
      stRun === Structure.Ivc ||
      stRun === Structure.TricuspidAnnulus ||
      stRun === Structure.MitralAnnulus;
    const isLvWall =
      tiRun === Tissue.Myocardium &&
      stRun >= Structure.LvWallSeptal &&
      stRun <= Structure.LvApex;
    const isWall = isLvWall || stRun === Structure.RvWall;
    // incoherentAt assumes LINE_LATTICE_PATH. Estimate dX/dr along the run
    // to account for increased coherent summation when the wall stretches.
    let scatterScale = 1;
    if (isWall && axes && b - a > 1 && Number.isFinite(along[a]!) && Number.isFinite(along[b - 1]!)) {
      const end = b - 1, span = (end - a) * dr;
      const dx = (along[end]! - along[a]!) / span;
      const dy = (across[end]! - across[a]!) / span;
      const dz = (elev[end]! - elev[a]!) / span;
      const du = dx * axes[0]! + dy * axes[1]! + dz * axes[2]!;
      const dv = (dx * axes[3]! + dy * axes[4]! + dz * axes[5]!) * lateralPitch / SCATTER_FREQ;
      const dw = (dx * axes[6]! + dy * axes[7]! + dz * axes[8]!) * pitch / SCATTER_FREQ;
      const actual = filteredScattererPower(kernels.axial, dr, [du, dv + du * PATH_Y, dw + du * PATH_Z]);
      // Match the resolved material carrier to the HIGH frame's lateral
      // integration (2% power correction across ventricular walls).
      scatterScale = Math.sqrt(1.02 * refPower / actual);
    }
    for (let i = a; i < b; i++) {
      const sg = sigma[i]! * scatterScale;
      if (sg === 0) continue;
      const material = isWall && Number.isFinite(along[i]!) && !!axes && !!clock;
      const isStatic = !material && !Number.isNaN(along[i]!);
      const uc = isStatic ? along[i]! : (i + 0.5 - centre) * dr;
      let dy = 0;
      let dz = 0;
      if (throughFluid && a === outerSac) {
        dy = throughFluid * (driftY + 0.46 * shearY);
        dz = throughFluid * (driftZ + 0.46 * shearZ);
      }
      if (a1 !== 0 && !isProtectedEdge && (!material || pulseOnly)) {
        if (isStatic) {
          const depthPhase = uc * 4.6;
          const staticShearY = 0.42 * (Math.cos(2 * a1 + depthPhase) - Math.cos(depthPhase));
          const staticShearZ = 0.42 * (Math.sin(3 * a1 - depthPhase * 1.13) + Math.sin(depthPhase * 1.13));
          dy = (stRun === Structure.ChestWall ? chestY : driftY) + staticShearY;
          dz = (stRun === Structure.ChestWall ? chestZ : driftZ) + staticShearZ;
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
      // The line PSF is calibrated for LINE_LATTICE_PATH. On a resolved
      // ventricular wall, project X onto the beam axes at a fixed focal pitch.
      // Neither the run centre nor a change of segment can slide its carrier.
      let axial = uc, lateral = across[i]!, through = elev[i]!;
      if (material) {
        const x = along[i]!, y = across[i]!, z = elev[i]!;
        axial = x * axes[0]! + y * axes[1]! + z * axes[2]!;
        lateral = (x * axes[3]! + y * axes[4]! + z * axes[5]!) * lateralPitch;
        through = (x * axes[6]! + y * axes[7]! + z * axes[8]!) * pitch;
        speckleResidual(clock, x, y, z, 0, residual);
      }
      if (liveTime !== undefined && !isProtectedEdge) {
        const angle = 3.8 * axial + offset;
        const shear = material ? 0.32 : tiRun === Tissue.Lung ? 0.90 : 0.72;
        const c = shear * Math.cos(angle), s = shear * Math.sin(angle);
        dy += c * shearY - s * shearZ;
        dz += s * shearY + c * shearZ;
        if (tiRun === Tissue.Liver || stRun === Structure.ChestWall || (apical && stRun === Structure.RvWall)) {
          const layer = 7.4 * axial - offset;
          const gain = tiRun === Tissue.Liver ? 0.95 : 0.8 * Math.max(0, Math.min(1, 7 - i * dr));
          const cy = gain * Math.cos(layer), cz = gain * Math.sin(layer);
          dy += cy * crossY + cz * crossZ;
          dz += cz * crossY - cy * crossZ;
        }
      }
      const phaseOffset = material ? 0 : offset;
      const gs = grainScale[i]!;
      if (material && gs > 0) {
        const x = along[i]!, y = across[i]!, z = elev[i]!;
        const gf = grainCells[i]!, gm = (gf - Math.min(gf, pitch)) * (through / pitch);
        re[i] = re[i]! + gs * grainCoef(
          x * gf - gm * axes[6]! + GR_X,
          y * gf - gm * axes[7]! + GR_Y,
          z * gf - gm * axes[8]! + GR_Z,
          latA, latB, latC,
        );
      } else if (gs > 0) {
        const gf = grainCells[i]!;
        const ug = axial * gf;
        const gLat = Math.min(1, gf / kernels.lateralCells[i]!);
        const gElv = Math.min(1, gf / kernels.elevationCells[i]!);
        re[i] = re[i]! + gs * grainCoef(
          ug + phaseOffset + GR_X,
          lateral * gLat + dy * 0.85 + ug * PATH_Y + GR_Y,
          through * gElv + dz * 0.85 + ug * PATH_Z + GR_Z,
          latA, latB, latC,
        );
      }
      const u = axial * SCATTER_FREQ;
      const qx = u + phaseOffset;
      const qy = lateral + dy + u * PATH_Y;
      const qz = through + dz + u * PATH_Z;
      let zr = (latticeNoise3(qx, qy, qz, latA) +
        latticeNoise3(qx * R + PRB_X, qy * R + PRB_Y, qz * R + PRB_Z, latB) - 1) * PHASOR_NORM;
      let zi = (latticeNoise3(qx + PIA_X, qy + PIA_Y, qz + PIA_Z, latC) +
        latticeNoise3(qx * R + PIB_X, qy * R + PIB_Y, qz * R + PIB_Z, latA) - 1) * PHASOR_NORM;
      if (material) {
        zr = SPECKLE_CARRIER_GAIN * zr + SPECKLE_RESIDUAL_GAIN * residual.re;
        zi = SPECKLE_CARRIER_GAIN * zi + SPECKLE_RESIDUAL_GAIN * residual.im;
      }
      re[i] = re[i]! + sg * zr;
      im[i] = im[i]! + sg * zi;
    }
    a = b;
  }
  // Resolve the loss of coherent return behind a strongly reflecting
  // lateral annular bundle and behind the fluid–sac boundary. Apply it
  // to the complex field (including pleural echoes) before the axial PSF.
  const hinge = ctx.line?.lateralHinge;
  if (hinge || throughFluid) {
    const start = Math.min(hinge ? Math.floor(hinge.depthCm / dr) : samples, throughFluid ? outerSac : samples);
    for (let i = start; i < samples; i++) {
      const r = (i + 0.5) * dr;
      let pressure = 1;
      if (hinge) {
        const d = r - hinge.depthCm;
        const spread = 1 / (1 + (d / 1.65) ** 2);
        pressure *= Math.exp(-2.8 * hinge.occupancy * spread * smoothstep(0.09, 0.34, d));
      }
      // Pleural reverberation already includes the transmitted pressure
      // along its own paths. The sac loss here applies to soft tissue.
      if (throughFluid && i >= outerSac && ti[i] !== Tissue.Lung) {
        const distal = smoothstep(0.06, 0.23, r - outerSac * dr);
        pressure *= Math.exp(-throughFluid * (0.75 + 0.85 * distal));
      }
      re[i] = re[i]! * pressure;
      im[i] = im[i]! * pressure;
    }
  }
  if (throughFluid) {
    // A slower path through the effusion delays the posterior return.
    // Model 2% excess travel time, proportional to the changing fluid
    // column. Shift complex pressure before the axial PSF, leaving the
    // anatomic coordinates and the leading fluid interface undisturbed.
    const delay = 0.02 * throughFluid * (outerSac - fluidStart);
    const whole = Math.floor(delay), mix = delay - whole;
    for (let i = samples - 1; i >= outerSac; i--) {
      const j = i - whole;
      re[i] = re[j]! + mix * (re[j - 1]! - re[j]!);
      im[i] = im[j]! + mix * (im[j - 1]! - im[j]!);
    }
  }
  formEnvelopeLine(re, im, samples, kernels, amp, bufs.tmpRe, bufs.tmpIm);
}
