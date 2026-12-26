import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { SPECTRAL_BINS, spectralRange, type SpectralSettings } from './spectrum';

export function tdiPreset(id: string, viewId: 'a4c' | 'rv-focused') {
  const core = new SimulatorCore(loadCaseById(id), baseInput());
  try {
    core.step(0.025, false);
    const aim = core.request({ kind: 'canonicalControl', viewId });
    assert.ok(aim?.kind === 'canonicalControl');
    return aim;
  } finally {
    core.dispose();
  }
}

/** Read the acquired modal ridge before display speckle. Keep zeros
 * under the wall filter to expose any interruption in a flank. */
export function tdiRidge(strip: SimulatorCore['spectralStrip'], settings: SpectralSettings) {
  const { data, head, phase, beatIndex } = strip;
  assert.ok(data);
  const { vMin, vMax } = spectralRange(settings);
  const dv = (vMax - vMin) / SPECTRAL_BINS;
  return (from: number, to: number, sign: number) => {
    const wave: number[] = [];
    for (let j = 0; j < head && beatIndex[j] === beatIndex[0]; j++) {
      if (phase[j]! < from || phase[j]! > to) continue;
      let power = 0.3, speed = 0;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = sign * (vMax - (b + 0.5) * dv);
        const p = data[j * SPECTRAL_BINS + b]!;
        if (v > settings.wallFilterMps && p > power) {
          speed = 100 * v;
          power = p;
        }
      }
      wave.push(speed);
    }
    return wave;
  };
}
