/** Analytic, single-velocity CPU phantom for the colour Kasai and pulsed-wave IQ paths. */
import { kasaiEstimate } from '../src/simulator/doppler/color/kasaiEstimator';
import { accumulatePulsedSpectrum, synthesizeIq } from '../src/simulator/doppler/spectral/pulsedIq';
import { SPECTRAL_BINS, spectralDefaultsFor } from '../src/simulator/doppler/spectral/spectrum';

// c = 1540 m/s, v_N = c·PRF/(4·f0). Enter the scale and the folded expectations
// independently of the production conversion and aliasing routines.
const acquisitions = [
  { frequencyMHz: 2.5, prfHz: 4000, nyquistMps: 0.616 },
  { frequencyMHz: 3.5, prfHz: 6000, nyquistMps: 0.66 },
];
const flows = [
  { angleDeg: 60, speedInNyquist: 1.25, expectedInNyquist: 0.625 },
  { angleDeg: 90, speedInNyquist: 1.25, expectedInNyquist: 0 },
  { angleDeg: 120, speedInNyquist: 1.25, expectedInNyquist: -0.625 },
  { angleDeg: 0, speedInNyquist: 0.96, expectedInNyquist: 0.96 },
  { angleDeg: 0, speedInNyquist: 1.04, expectedInNyquist: -0.96 },
  { angleDeg: 180, speedInNyquist: 0.96, expectedInNyquist: -0.96 },
  { angleDeg: 180, speedInNyquist: 1.04, expectedInNyquist: 0.96 },
];

// Regression budgets for this narrowband phantom. Colour includes receiver noise
// and transit jitter. PW reports the centre of the strongest discrete display bin.
const colorToleranceInNyquist = 0.02;
const peakToleranceBins = 2;
const iqTolerance = 1e-9;
const seed = 20261128;
const gridSize = 24;
const realizations = 4;
const pwPackets = 16;

function medianColorVelocity(axialMps: number, nyquistMps: number): number {
  const cells = gridSize ** 2;
  const axialVelocities = new Float32Array(cells).fill(axialMps);
  const spectralWidths = new Float32Array(cells);
  const bloodPowers = new Float32Array(cells).fill(1);
  const readings: number[] = [];
  for (let realization = 0; realization < realizations; realization++) {
    // Kasai synthesizes its own noisy eight-pulse IQ packets from these inputs.
    const { velocity } = kasaiEstimate(
      axialVelocities, spectralWidths, bloodPowers,
      0, 0, gridSize, gridSize, nyquistMps, 0,
      { seed, realization },
    );
    for (const v of velocity) {
      if (!Number.isFinite(v)) return NaN;
      readings.push(v);
    }
  }
  readings.sort((a, b) => a - b);
  const middle = readings.length / 2;
  return (readings[middle - 1]! + readings[middle]!) / 2;
}

function pwPeakVelocity(axialMps: number, nyquistMps: number, frequencyMHz: number): number {
  const spectrum = new Float32Array(SPECTRAL_BINS);
  const totalPower = new Float64Array(SPECTRAL_BINS);
  const settings = { ...spectralDefaultsFor('pw'), scaleMps: nyquistMps, wallFilterMps: 0 };
  // The beam-axis projection is the input. Isolate Doppler frequency from aperture
  // broadening. A 6 cm gate supports both requested PRFs without depth clipping.
  const samples = [{ v: axialMps, weight: 1, dispersion: 0 }];
  for (let packet = 0; packet < pwPackets; packet++) {
    accumulatePulsedSpectrum(samples, settings, frequencyMHz, seed, packet * 0.125, spectrum, 6);
    for (let bin = 0; bin < spectrum.length; bin++) {
      if (!Number.isFinite(spectrum[bin]!) || spectrum[bin]! < 0) return NaN;
      totalPower[bin]! += spectrum[bin]!;
    }
  }
  let peak = 0;
  for (let i = 1; i < totalPower.length; i++) {
    if (totalPower[i]! > totalPower[peak]!) peak = i;
  }
  if (totalPower[peak]! <= 0) return NaN;
  return nyquistMps * (1 - 2 * (peak + 0.5) / spectrum.length);
}

function maxIqError(axialMps: number, frequencyMHz: number, prfHz: number, expectedInNyquist: number) {
  const re = new Float64Array(32);
  const im = new Float64Array(32);
  const phaseRad = 0.37;
  synthesizeIq([{ velocityMps: axialMps, power: 1, phaseRad }], frequencyMHz, prfHz, 0, re, im);
  let maximum = 0;
  for (let p = 0; p < re.length; p++) {
    // Unit echo sampled once per pulse. A full Nyquist velocity advances phase by π.
    const angle = phaseRad + Math.PI * expectedInNyquist * p;
    maximum = Math.max(maximum, Math.hypot(re[p]! - Math.cos(angle), im[p]! - Math.sin(angle)));
  }
  return maximum;
}

const rows = acquisitions.flatMap(({ frequencyMHz, prfHz, nyquistMps }) =>
  flows.map(({ angleDeg, speedInNyquist, expectedInNyquist }) => {
    const speedMps = speedInNyquist * nyquistMps;
    const axialMps = speedMps * Math.cos(angleDeg * Math.PI / 180);
    const expectedMps = expectedInNyquist * nyquistMps;
    const kasaiMps = medianColorVelocity(axialMps, nyquistMps);
    const pwPeakMps = pwPeakVelocity(axialMps, nyquistMps, frequencyMHz);
    const iqError = maxIqError(axialMps, frequencyMHz, prfHz, expectedInNyquist);
    // Ordinary signed-axis differences make a wrong branch at Nyquist fail.
    const kasaiErrorMps = Math.abs(kasaiMps - expectedMps);
    const pwErrorMps = Math.abs(pwPeakMps - expectedMps);
    const kasaiToleranceMps = colorToleranceInNyquist * nyquistMps;
    const pwToleranceMps = peakToleranceBins * 2 * nyquistMps / SPECTRAL_BINS;
    const passed = kasaiErrorMps <= kasaiToleranceMps
      && pwErrorMps <= pwToleranceMps && iqError <= iqTolerance;
    return {
      frequencyMHz, prfHz, nyquistMps, speedMps, angleDeg, axialMps, expectedMps,
      kasaiMps, kasaiErrorMps, kasaiToleranceMps,
      pwPeakMps, pwErrorMps, pwToleranceMps, iqError, passed,
    };
  }),
);

const passed = rows.every(row => row.passed);
if (process.argv.includes('--json')) {
  console.log(JSON.stringify({
    reference: 'analytic narrowband CPU phantom', seed, gridSize, realizations, pwPackets,
    colorToleranceInNyquist, peakToleranceBins, iqTolerance, passed, rows,
  }, null, 2));
} else {
  console.log('Analytic Doppler phantom, velocities and absolute errors in m/s');
  console.table(rows.map(row => ({
    MHz: row.frequencyMHz, Hz: row.prfHz, degrees: row.angleDeg,
    axial: row.axialMps.toFixed(4), expected: row.expectedMps.toFixed(4),
    Kasai: row.kasaiMps.toFixed(4), errorKasai: row.kasaiErrorMps.toFixed(4),
    PW: row.pwPeakMps.toFixed(4), errorPW: row.pwErrorMps.toFixed(4),
    errorIQ: row.iqError.toExponential(1),
    result: row.passed ? 'PASS' : 'FAIL',
  })));
  console.log(`${rows.filter(row => row.passed).length}/${rows.length} cases inside regression budgets.`);
}
if (!passed) process.exitCode = 1;
