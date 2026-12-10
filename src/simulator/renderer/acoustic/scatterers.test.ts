import assert from 'node:assert/strict';
import test from 'node:test';
import { scattererPhasor, wavenumberRadPerCm } from './scatterers';

// Homogeneous weak scatterers, one fixed material realisation, no motion or display processing.
const frequencyMHz = 2.5;
const waveNumber = wavenumberRadPerCm(frequencyMHz, false);
const sliceSigmaCm = 0.12;

function echo(u: number, v: number, w: number, rangeCm: number) {
  const out = { re: 0, im: 0 };
  scattererPhasor(u, v, w, 1, 0, rangeCm, 0.04, 0.06, sliceSigmaCm, waveNumber, 971, 0, out);
  return out;
}

test('a tracked material gate preserves IQ at rest and reverses phase after a quarter wavelength of range travel', () => {
  const initialRangeCm = 7;
  const quarterWaveCm = 1540 / (frequencyMHz * 1e6) * 100 / 4;
  const fixed = echo(7, -0.8, 0, initialRangeCm);
  assert.deepEqual(echo(7, -0.8, 0, initialRangeCm), fixed);
  const moved = echo(7, -0.8, 0, initialRangeCm + quarterWaveCm);
  const magnitude = Math.hypot(fixed.re, fixed.im);
  assert.ok(magnitude > 0);
  assert.ok(Math.hypot(moved.re + fixed.re, moved.im + fixed.im) / magnitude < 1e-9);
});

test('out-of-plane IQ coherence follows the overlap of the Gaussian elevation profiles', () => {
  // For independent weak scatterers, normalized E[z(0)*conj(z(d))] equals
  // the autocorrelation of the amplitude weighting: exp(-d² / (4 sigma²)).
  // The tolerance allows for a finite field and the truncation of the elevation beam.
  for (const sigmaOffset of [0.5, 1, 2, 4]) {
    let crossReal = 0;
    let crossImag = 0;
    let basePower = 0;
    let movedPower = 0;
    for (let row = 0; row < 32; row++) {
      for (let col = 0; col < 32; col++) {
        // Disjoint axial/lateral gates through the same stationary medium.
        const u = 5 + row * 0.16;
        const v = -3 + col * 0.22;
        const a = echo(u, v, 0, u);
        const b = echo(u, v, sigmaOffset * sliceSigmaCm, u);
        crossReal += a.re * b.re + a.im * b.im;
        crossImag += a.im * b.re - a.re * b.im;
        basePower += a.re ** 2 + a.im ** 2;
        movedPower += b.re ** 2 + b.im ** 2;
      }
    }
    const scale = Math.sqrt(basePower * movedPower);
    const expected = Math.exp(-(sigmaOffset ** 2) / 4);
    const error = Math.hypot(crossReal / scale - expected, crossImag / scale);
    assert.ok(error < 0.07, `elevation offset ${sigmaOffset}σ: coherence error ${error}`);
  }
});
