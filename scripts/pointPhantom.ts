import { formEnvelope, sectorLineCos, type PsfKernels } from '../src/simulator/renderer/acoustic/psf';
import type { PolarFrameSpec } from '../src/simulator/renderer/types';

// Interpolate the two nearest half-amplitude crossings on either side of the main
// lobe. FWHM on a linear amplitude envelope is approximately −6.02 dB.
function fwhmMm(profile: Float32Array, stepMm: number): number {
  const peakValue = Math.max(...profile);
  if (!Number.isFinite(peakValue) || peakValue <= 0) throw new Error('Invalid point response');
  const peak = profile.indexOf(peakValue);
  const half = peakValue / 2;
  function crossing(direction: number): number {
    let inside = peak;
    for (let i = inside + direction; i >= 0 && i < profile.length; i += direction) {
      if (profile[i]! < half) {
        return inside + direction * (profile[inside]! - half) / (profile[inside]! - profile[i]!);
      }
      inside = i;
    }
    throw new Error('Half-maximum crossing outside the measured profile');
  }
  return (crossing(1) - crossing(-1)) * stepMm;
}

export function formPhantomEnvelope(
  spec: PolarFrameSpec, kernels: PsfKernels, re: Float32Array, im: Float32Array,
): Float32Array {
  const n = spec.lines * spec.samples;
  const envelope = new Float32Array(n);
  formEnvelope(re, im, spec.lines, spec.samples, kernels, envelope,
    new Float32Array(n), new Float32Array(n), sectorLineCos(spec.lines, spec.sectorRad));
  return envelope;
}

export function pointPhantom(spec: PolarFrameSpec, target: number, kernels: PsfKernels) {
  const { lines, samples } = spec;
  const n = lines * samples;
  const line = Math.floor(lines / 2);
  const re = new Float32Array(n);
  const im = new Float32Array(n);
  // A unit phasor with nonzero in-phase and quadrature components.
  re[line * samples + target] = 0.6;
  im[line * samples + target] = 0.8;
  const amp = formPhantomEnvelope(spec, kernels, re, im);
  const pitchMm = 10 * spec.depthCm / samples;
  const depthMm = (target + 0.5) * pitchMm;
  const axial = amp.subarray(line * samples, (line + 1) * samples);
  // Project the envelope along depth on each line, as the broadband DAS reference does.
  const lateral = Float32Array.from({ length: lines },
    (_, i) => Math.max(...amp.subarray(i * samples, (i + 1) * samples)));
  const lateralStepMm = depthMm * spec.sectorRad / lines;
  return {
    axial, lateral, axialStepMm: pitchMm, lateralStepMm, depthMm,
    widths: { axialMm: fwhmMm(axial, pitchMm), lateralMm: fwhmMm(lateral, lateralStepMm) },
  };
}
