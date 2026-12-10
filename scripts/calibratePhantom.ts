// Matched input for the two CPU receive PSFs. All metrics use linear, single-look envelope.
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { createRng } from '../src/core/random';
import { buildColeKernels, coleArray } from '../src/simulator/renderer/acoustic/colePsf';
import { buildPsfKernels } from '../src/simulator/renderer/acoustic/psf';
import { DEFAULT_ACQUISITION, polarSpecFor } from '../src/simulator/renderer/types';
import { formPhantomEnvelope, pointPhantom } from './pointPhantom';

const { values } = parseArgs({ options: { out: { type: 'string' } } });
const output = values.out;
if (output) mkdirSync(output, { recursive: true });

const frequencyMHz = 2.5;
const spec = polarSpecFor({
  ...DEFAULT_ACQUISITION, depthCm: 12, focusCm: 6, sectorDeg: 60, lineDensity: 'high', harmonics: false,
}, 'high');
const seeds = [101, 211, 307, 401, 503, 601, 701, 809, 907, 1009, 1103, 1201, 1301, 1409, 1511, 1601];
const pointSample = Math.round(spec.focusCm * spec.samples / spec.depthCm - 0.5);
const centreDepthMm = (pointSample + 0.5) * spec.depthCm * 10 / spec.samples;
const cystRadiusMm = 6;
const roiRadiusMm = 4;
const backgroundOffsetMm = 15;
const backgroundZMm = Math.sqrt(centreDepthMm ** 2 - backgroundOffsetMm ** 2);
const count = spec.lines * spec.samples;
const zeroInput = new Uint8Array(count);
const cystRoi: number[] = [];
const backgroundRoi: number[] = [];
for (let line = 0; line < spec.lines; line++) {
  const angle = ((line + 0.5) / spec.lines - 0.5) * spec.sectorRad;
  for (let sample = 0; sample < spec.samples; sample++) {
    const r = (sample + 0.5) * spec.depthCm * 10 / spec.samples;
    const x = r * Math.sin(angle);
    const z = r * Math.cos(angle);
    const index = line * spec.samples + sample;
    const centreDistance = Math.hypot(x, z - centreDepthMm);
    if (centreDistance <= cystRadiusMm) zeroInput[index] = 1;
    if (centreDistance <= roiRadiusMm) cystRoi.push(index);
    if (Math.hypot(Math.abs(x) - backgroundOffsetMm, z - backgroundZMm) <= roiRadiusMm) {
      backgroundRoi.push(index);
    }
  }
}

// Seeded independent I and Q, unit expected total power. The cyst is masked before filtering.
function cystPhantom(seed: number) {
  const rng = createRng(seed);
  const re = new Float32Array(count);
  const im = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const real = rng.gaussian() * Math.SQRT1_2;
    const imaginary = rng.gaussian() * Math.SQRT1_2;
    if (!zeroInput[i]) {
      re[i] = real;
      im[i] = imaginary;
    }
  }
  return { re, im };
}

function moments(samples: number[]) {
  if (samples.length === 0) throw new Error('Empty phantom ROI');
  let sum = 0;
  let sumSquares = 0;
  for (const value of samples) {
    if (!Number.isFinite(value) || value < 0) throw new Error('Invalid linear envelope');
    sum += value;
    sumSquares += value * value;
  }
  const mean = sum / samples.length;
  const meanSquare = sumSquares / samples.length;
  const variance = Math.max(0, meanSquare - mean * mean);
  return { n: samples.length, mean, variance, meanSquare };
}

const expectedRayleighSnr = Math.sqrt(Math.PI / (4 - Math.PI));
function regionMetrics(cyst: number[], background: number[]) {
  const c = moments(cyst);
  const b = moments(background);
  const sorted = [...background].sort((a, b) => a - b);
  // sigma fitted by the second moment. D is descriptive: pixels share PSF support.
  let empiricalCdfDistance = 0;
  for (let i = 0; i < sorted.length; i++) {
    const fittedCdf = -Math.expm1(-(sorted[i]! ** 2) / b.meanSquare);
    empiricalCdfDistance = Math.max(empiricalCdfDistance, fittedCdf - i / b.n, (i + 1) / b.n - fittedCdf);
  }
  return {
    cyst: c, background: b,
    contrastToNoise: (b.mean - c.mean) / Math.sqrt(c.variance + b.variance),
    backgroundSnr: b.mean / Math.sqrt(b.variance),
    fittedRayleighSigma: Math.sqrt(b.meanSquare / 2),
    empiricalCdfDistance,
  };
}

// First sampled local maximum bracketed by minima outside the central lobe on
// the +lateral side. Report the measured peak only if contrast to BOTH valleys
// reaches 3 dB and the peak exceeds the reporting floor of −70 dB.
function firstLateralLobe(profile: Float32Array, spacingMm: number) {
  const main = profile.indexOf(Math.max(...profile));
  const side = profile.subarray(main);
  let valleyBefore = 0;
  for (let i = 1; i < side.length - 1; i++) {
    if (side[i]! <= side[i - 1]! && side[i]! < side[i + 1]!) valleyBefore = i;
    if (!valleyBefore || side[i]! <= side[i - 1]! || side[i]! < side[i + 1]!) continue;
    let valleyAfter = i + 1;
    while (valleyAfter + 1 < side.length && side[valleyAfter + 1]! <= side[valleyAfter]!) valleyAfter++;
    const peak = side[i]!;
    const valley = Math.max(side[valleyBefore]!, side[valleyAfter]!);
    const levelDb = 20 * Math.log10(peak / side[0]!);
    if (levelDb >= -70 && peak >= valley * 10 ** (3 / 20)) {
      return { status: 'resolved', levelDb, offsetMm: i * spacingMm, valleyBeforeMm: valleyBefore * spacingMm };
    }
  }
  return { status: 'unresolved', levelDb: null, offsetMm: null, valleyBeforeMm: null };
}

function writeFloat32(name: string, array: Float32Array) {
  if (!output) return;
  const bytes = Buffer.allocUnsafe(array.length * 4);
  array.forEach((value, i) => bytes.writeFloatLE(value, i * 4));
  writeFileSync(join(output, name), bytes);
}

const csv = ['formador,eje,desplazamiento_mm,envolvente_lineal_normalizada'];
const failures: string[] = [];
const results = [];
for (const mode of ['lattice', 'cole'] as const) {
  const kernels = mode === 'lattice'
    ? buildPsfKernels(spec, frequencyMHz, false)
    : buildColeKernels(spec, frequencyMHz, false);
  const point = pointPhantom(spec, pointSample, kernels);
  const firstLobe = firstLateralLobe(point.lateral, point.lateralStepMm);
  for (const axis of ['axial', 'lateral'] as const) {
    const profile = point[axis];
    const max = Math.max(...profile);
    const centre = axis === 'axial' ? pointSample : Math.floor(spec.lines / 2);
    const spacing = axis === 'axial' ? point.axialStepMm : point.lateralStepMm;
    profile.forEach((amp, i) => csv.push([mode, axis, (i - centre) * spacing, amp / max].join(',')));
  }
  const allCyst: number[] = [];
  const allBackground: number[] = [];
  const realizations = seeds.map(seed => {
    const { re, im } = cystPhantom(seed);
    const envelope = formPhantomEnvelope(spec, kernels, re, im);
    if (seed === seeds[0]) {
      if (mode === 'lattice') {
        writeFloat32('entrada-i.f32le', re);
        writeFloat32('entrada-q.f32le', im);
      }
      writeFloat32('envolvente-' + mode + '.f32le', envelope);
    }
    const cyst = cystRoi.map(index => envelope[index]!);
    const background = backgroundRoi.map(index => envelope[index]!);
    allCyst.push(...cyst);
    allBackground.push(...background);
    return { seed, ...regionMetrics(cyst, background) };
  });
  const pooled = regionMetrics(allCyst, allBackground);
  if (!(pooled.contrastToNoise > 1)) failures.push(mode + ': cyst CNR below pilot threshold');
  if (!(Math.abs(pooled.backgroundSnr / expectedRayleighSnr - 1) < 0.08)) {
    failures.push(mode + ': pooled background SNR differs from Rayleigh by >= 8%');
  }
  if (!(pooled.empiricalCdfDistance < 0.06)) failures.push(mode + ': pooled Rayleigh CDF discrepancy >= 0.06');
  if (firstLobe.status !== 'resolved') failures.push(mode + ': expected lateral sidelobe unresolved at this setting');
  results.push({ mode, widths: point.widths, firstLateralSidelobe: firstLobe, pooled, realizations });
}

const report = {
  phantomVersion: 1, stage: 'CPU single-look PSF filtering of synthetic complex polar samples, linear amplitude.',
  spec, frequencyMHz, harmonics: false, referenceArray: coleArray(frequencyMHz, spec.focusCm),
  geometryMm: { pointDepth: centreDepthMm, cystRadius: cystRadiusMm, roiRadius: roiRadiusMm,
    cystCentreXZ: [0, centreDepthMm],
    backgroundCentresXZ: [[-backgroundOffsetMm, backgroundZMm], [backgroundOffsetMm, backgroundZMm]] },
  input: 'Gaussian I and Q with variance 0.5, exact zero inside the circular cyst. No receiver noise, gain, log compression, anatomical propagation or compounding.',
  seeds, expectedRayleighSnr, results, failures,
};
const json = JSON.stringify(report, null, 2) + '\n';
if (output) {
  writeFileSync(join(output, 'resultados.json'), json);
  writeFileSync(join(output, 'perfiles-puntuales.csv'), csv.join('\n') + '\n');
}
process.stdout.write(json);
if (failures.length) process.exitCode = 1;
