import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Structure } from '../anatomy/tissue';
import { extractRaContour } from './autoLaVolume';

test('RA planimetry closes between the hinges when the leaflet belly sags into the atrium', () => {
  const spec = { lines: 150, samples: 300, sectorRad: 1.4, depthCm: 16 };
  const labels = new Uint8Array(spec.lines * spec.samples);
  for (let l = 0; l < spec.lines; l++)
    for (let j = 0; j < spec.samples; j++) {
      const r = ((j + 0.5) * spec.depthCm) / spec.samples,
        a = ((l + 0.5) / spec.lines - 0.5) * spec.sectorRad;
      const x = r * Math.sin(a),
        y = r * Math.cos(a),
        k = l * spec.samples + j;
      if (y < 9 && Math.abs(x) < 2.05 && y > 5) labels[k] = Structure.RvCavity;
      if (y >= 9 && ((y - 9) / 3.4) ** 2 + (x / 2.05) ** 2 < 1) labels[k] = Structure.RaCavity;
      if (Math.abs(Math.abs(x) - 2.05) < 0.12 && Math.abs(y - 9) < 0.1)
        labels[k] = Structure.TricuspidAnnulus;
      if (Math.abs(x) < 1.72 && Math.abs(y - (9.5 - 0.1 * x * x)) < 0.05)
        labels[k] = Structure.TricuspidValve;
      if (Math.abs(x) < 0.35 && y > 12.4 && y < 14) labels[k] = Structure.Svc;
    }
  const trace = extractRaContour(labels, spec);
  assert(trace);
  const first = trace.contourCm[0]!,
    last = trace.contourCm.at(-1)!;
  assert(Math.abs(first.x - last.x) > 3.8, JSON.stringify([first, last]));
  assert(Math.max(first.y, last.y) < 9.18, JSON.stringify([first, last]));
  assert(
    Math.max(...trace.contourCm.map((p) => p.y)) < 12.5,
    String(Math.max(...trace.contourCm.map((p) => p.y))),
  );
  // The simulated fibrous hinge occupies 1–2 polar cells. Compare at the inner
  // insertion that the trace actually closes across, not across its outer thickness.
  const baseY = (first.y + last.y) / 2;
  const knownArea = 0.5 * Math.PI * 2.05 * 3.4 - 4.1 * (baseY - 9);
  assert(Math.abs(trace.areaCm2 - knownArea) < 0.2, String(trace.areaCm2));
});
