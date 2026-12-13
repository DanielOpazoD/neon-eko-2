import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { gunzipSync } from 'node:zlib';
import { extractPlaxAorticRoot } from './autoPlax';

test('Auto PLAX withholds the marginal sinus chord and recovers it on the wider sector of the same frame', async () => {
  // Physical WebGL2, Rodero severe AR, +4°, ED frame 63. Each gzip contains the acquired
  // polar structure IDs followed by native B-mode intensity; the probe and clock are identical.
  // Tamponade, Rodero at −4°, ED frame 76, retains one visible wall even at 100°.
  // Severe AR at 100°, ED frame 151 on return to centre. The edge runs along the
  // root with two noisy cells near one end and previously yielded a 3.42 cm chord.
  // Primary MR with Rodero, −4°, frame 98. Both centred sectors crop the sinus;
  // steering the same 100° sector in the same plane acquires both walls.
  // Tamponade, Rodero at centre and 20 cm, ED frame 9. The wider scan places
  // both walls of the widest sinus chord beyond the 40° half-aperture.
  for (const [file, degrees, lines, expectedCm, samples = 320, depthCm = 16] of [
    ['plax-tamponade-center-80', 80, 161, null, 358, 20],
    ['plax-tamponade-center-100', 100, 202, 3.04, 358, 20],
    ['plax-ar-80', 80, 161, null],
    ['plax-ar-100', 100, 202, 3.60],
    ['plax-ar-gap-80', 80, 161, null],
    ['plax-ar-gap-100', 100, 202, 3.72],
    ['plax-tamponade-root-edge-100', 100, 202, null],
    ['plax-ar-return-edge-100', 100, 202, null],
    ['plax-mvp-edge-80', 80, 161, null],
    ['plax-mvp-edge-100', 100, 202, null],
    ['plax-mvp-centered-100', 100, 202, 3.36],
  ] as const) {
    const bytes = gunzipSync(await readFile(new URL('./fixtures/' + file + '.bin.gz', import.meta.url)));
    const size = samples * lines;
    assert.equal(bytes.length, 2 * size);
    const spec = { lines, samples, sectorRad: degrees * Math.PI / 180, depthCm };
    const structure = Uint8Array.from(bytes.subarray(0, size));
    const display = Uint8ClampedArray.from(bytes.subarray(size));
    for (const mirrored of [false, true]) {
      if (mirrored) {
        for (let l = 0; l < Math.floor(lines / 2); l++) {
          const other = lines - 1 - l;
          for (const grid of [structure, display]) {
            const left = grid.slice(l * samples, (l + 1) * samples);
            grid.copyWithin(l * samples, other * samples, (other + 1) * samples);
            grid.set(left, other * samples);
          }
        }
      }
      // Changing the echo of the walls moves the best lumen chord to a different
      // station in the tamponade cine. Its largely unobserved sinus stays clipped.
      // The leading-edge reading at that station includes a thinner anterior wall.
      const images = file.startsWith('plax-tamponade-center')
        ? [display, Uint8ClampedArray.from(display, value => value * 0.85)]
        : [display];
      for (const [i, image] of images.entries()) {
        const segment = extractPlaxAorticRoot(structure, spec, image);
        const expected = i > 0 && expectedCm !== null ? 2.88 : expectedCm;
        if (expected === null) assert.equal(segment, null, file);
        else assert.ok(segment && Math.abs(segment.lengthCm - expected) < 0.04, file);
      }
    }
  }
});
