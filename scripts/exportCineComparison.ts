// Compare captures sampled on the same probe path and cardiac clock before tiling them.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFile, rename, rm } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { gunzipSync } from 'node:zlib';

const args = parseArgs({ options: { out: { type: 'string' } } }).values;
const dir = resolve(args.out ?? fileURLToPath(new URL('../docs/paso-1/cines/', import.meta.url)));
const ffmpeg = process.env.FFMPEG ?? 'ffmpeg';
const ffprobe = process.env.FFPROBE ?? 'ffprobe';
const names = ['analytic-lattice', 'analytic-cole', 'rodero-lattice', 'rodero-cole'];
type Trace = { frame: number; cineTimeS: number; acquisitionTimeS: number; cardiacPhase: number; beat: number; tiltOffsetDeg: number; probeControl?: object; fractionBetweenPresets?: number };
type Manifest = { trace: Trace[]; frames: number; fps: number; display: {width: number; height: number};
  sha256RawRgba: string; sha256Mp4: string; initialA4C: object; canonicalA5C: object; trajectory: object; settings: object; polar: { lines: number; samples: number };
  mask: {file: string} };
const manifests: Manifest[] = [];
for (const id of names) {
  const manifest = JSON.parse(await readFile(join(dir, id + '.json'), 'utf8')) as Manifest;
  const video = await readFile(join(dir, id + '.mp4'));
  assert.equal(createHash('sha256').update(video).digest('hex'), manifest.sha256Mp4, 'Encoded cine changed: ' + id);
  assert.equal(gunzipSync(await readFile(join(dir, manifest.mask.file))).length,
    manifest.frames * manifest.polar.lines * manifest.polar.samples, 'Incomplete polar structure maps: ' + id);
  manifests.push(manifest);
}
const baseline = manifests[0]!;
function clockAndProbe(m: Manifest) {
  return m.trace.map(t => [t.frame, t.cineTimeS, t.acquisitionTimeS, t.cardiacPhase, t.beat, t.tiltOffsetDeg, t.probeControl, t.fractionBetweenPresets]);
}
for (const m of manifests) {
  assert.deepEqual(m.initialA4C, baseline.initialA4C);
  assert.deepEqual(m.canonicalA5C, baseline.canonicalA5C);
  assert.deepEqual(m.trajectory, baseline.trajectory);
  if (m.trace[0]?.probeControl) {
    assert.deepEqual(m.trace[0].probeControl, m.initialA4C);
    assert.deepEqual(m.trace.at(-1)?.probeControl, m.canonicalA5C);
  }
  assert.deepEqual(m.settings, baseline.settings);
  assert.deepEqual(m.polar, baseline.polar);
  assert.deepEqual(m.display, baseline.display);
  assert.deepEqual(clockAndProbe(m), clockAndProbe(baseline));
  assert.equal(m.trace.length, baseline.frames);
}
assert.equal(new Set(manifests.map(m => m.sha256RawRgba)).size, 4, 'Image streams unexpectedly identical');

// Rows share anatomy (analytic above, Rodero below); columns share image formation (lattice left, COLE right).
const inputs = names.flatMap(id => ['-i', join(dir, id + '.mp4')]);
const file = join(dir, '.comparacion-' + process.pid + '.mp4');
try {
  execFileSync(ffmpeg, ['-v', 'error', '-y', '-nostdin', ...inputs, '-filter_complex',
    '[0:v][1:v]hstack=inputs=2[top];[2:v][3:v]hstack=inputs=2[bottom];[top][bottom]vstack=inputs=2[out]',
    '-map', '[out]', '-an', '-c:v', 'libx264', '-crf', '12', '-threads', '1', '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart', file]);
  const info = JSON.parse(execFileSync(ffprobe, ['-v', 'error', '-select_streams', 'v:0', '-count_frames',
    '-show_entries', 'stream=width,height,nb_read_frames', '-of', 'json', file], { encoding: 'utf8' })).streams[0];
  assert.equal(Number(info.nb_read_frames), baseline.frames);
  assert.equal(info.width, 2 * baseline.display.width);
  assert.equal(info.height, 2 * baseline.display.height);
  await rename(file, join(dir, 'comparacion-4-variantes.mp4'));
} finally {
  await rm(file, { force: true });
}
console.log('Cuatro secuencias independientes con controles, fases y tiempos coincidentes.');
