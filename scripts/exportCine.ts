// Export a matched beating-heart sweep through four production image pipelines.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdir, mkdtemp, readFile, rename, rm, writeFile, open } from 'node:fs/promises';
import { basename, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { gzipSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { CASE_INPUTS, loadCaseById } from '../src/cases';
import { Structure } from '../src/simulator/anatomy/tissue';
import { baseInput } from '../src/simulator/core/baseInput';
import { SimulatorCore } from '../src/simulator/core/simulatorCore';
import type { ProbeControl } from '../src/simulator/probe/pose';
import { easeInOut, lerpControl } from '../src/simulator/probe/interpolate';
import { ANATOMY_CHOICES, IMAGE_FORMATION_CHOICES, type AnatomyChoice, type ImageFormationChoice } from '../src/simulator/core/protocol';

const repo = fileURLToPath(new URL('../', import.meta.url));
const options = parseArgs({ options: { out: { type: 'string' }, variant: { type: 'string' }, trajectory: { type: 'string', default: 'tilt' } } }).values;
if (!['tilt', 'canonical'].includes(options.trajectory)) throw Error('Expected --trajectory tilt or canonical');
const betweenPresets = options.trajectory === 'canonical';
const output = resolve(options.out ?? join(repo, 'docs/paso-1/cines', betweenPresets ? 'entre-presets' : ''));
const caseId = 'normal-excellent-window';
const fps = 24;
const frames = betweenPresets ? 96 : 156;
const display = { width: 480, height: 400 };
const ffmpeg = process.env.FFMPEG ?? 'ffmpeg';
const ffprobe = process.env.FFPROBE ?? 'ffprobe';

// Each plateau lasts at least one beat. Only the tilt control changes throughout.
// The excursion beyond the +8° window and return lets the examiner judge loss and recovery.
const trajectory = [[0, 0], [1, 0], [2.5, 8], [4, 8], [4.75, 15], [5.5, 8], [6.5, 8]] as const;
function offsetAt(t: number): number {
  for (let i = 1; i < trajectory.length; i++) {
    const [end, to] = trajectory[i]!;
    if (t <= end) {
      const [start, from] = trajectory[i - 1]!;
      return from + (to - from) * (t - start) / (end - start);
    }
  }
  return trajectory[trajectory.length - 1]![1];
}

function encode(raw: string, dest: string, args: string[]) {
  execFileSync(ffmpeg, ['-v', 'error', '-nostdin', '-y', '-f', 'rawvideo', '-pixel_format', 'rgba',
    '-video_size', `${display.width}x${display.height}`, '-framerate', String(fps), '-i', raw, ...args, dest]);
}

// The path is relative to the app's public directory, just as in the browser worker.
async function fetchAsset(path: string): Promise<ArrayBuffer> {
  return Uint8Array.from(await readFile(join(repo, 'public', path))).buffer;
}

async function exportVariant(anatomy: AnatomyChoice, formation: ImageFormationChoice) {
  const id = `${anatomy}-${formation}`;
  const dir = await mkdtemp(join(output, `.${id}-`));
  try {
    const config = loadCaseById(caseId);
    const input = baseInput({ anatomy, imageFormation: formation, rendererBackend: 'procedural', quality: 'high',
      display, needStructure: true, modality: '2d' });
    const core = new SimulatorCore(config, input, { fetchAsset });
    const raw = join(dir, 'cine.rgba');
    const rgba = await open(raw, 'w');
    const labels: Uint8Array[] = [];
    const trace = [];
    const hash = createHash('sha256');
    const expectedAnatomy = anatomy === 'rodero' ? 'Rodero (CPU)' : 'analítica';
    const expectedImage = formation === 'cole' ? 'convolución' : 'red';
    const start = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
    const presetA5C = core.request({ kind: 'canonicalControl', viewId: 'a5c' });
    if (start?.kind !== 'canonicalControl' || presetA5C?.kind !== 'canonicalControl') throw Error('Canonical pose unavailable');
    let polar;
    try {
      await Promise.all([core.roderoReady(), core.coleReady()]);
      for (let index = 0; index < frames; index++) {
        const time = index / fps;
        const progress = easeInOut((time - 1) / 1.5);
        const probe: ProbeControl = betweenPresets
          ? lerpControl(start.control, presetA5C.control, progress)
          : { ...start.control, tiltDeg: start.control.tiltDeg + offsetAt(time) };
        if (index === 0) assert.deepEqual(probe, start.control, 'A4C start pose');
        if (betweenPresets && index === frames - 1) assert.deepEqual(probe, presetA5C.control, 'A5C end pose');
        core.setInput({ ...input, probe });
        const f = core.step(1 / fps);
        if (!f || f.frameId !== index + 1 || f.stats.backend !== 'procedural' || f.stats.anatomy !== expectedAnatomy ||
            f.stats.imagen !== expectedImage || f.stats.tier !== 'high' || f.rgba.byteLength !== display.width * display.height * 4 ||
            f.structure.length !== f.polar.lines * f.polar.samples ||
            Math.abs(f.timeS - (time + 1 / fps)) > 1e-8) throw Error(`Unexpected acquisition at ${id}[${index}]`);
        assert.deepEqual(f.acquisition?.probe, probe, 'Probe pose attached to the acquired frame');
        polar = f.polar;
        const pixels = new Uint8Array(f.rgba);
        const saved = await rgba.write(pixels);
        if (saved.bytesWritten !== pixels.length) throw Error('Incomplete raw frame');
        hash.update(pixels);
        labels.push(f.structure.slice());
        const count = (s: Structure) => f.structure.reduce((n, value) => n + Number(value === s), 0);
        trace.push({ frame: index, cineTimeS: time, acquisitionTimeS: f.timeS, cardiacPhase: f.phase, beat: f.beatIndex,
          tiltOffsetDeg: betweenPresets ? probe.tiltDeg - start.control.tiltDeg : offsetAt(time),
          ...(betweenPresets ? { probeControl: probe, fractionBetweenPresets: progress } : {}),
          aorticValve: count(Structure.AorticValve), aorticRoot: count(Structure.AorticRoot), lvot: count(Structure.Lvot) });
        core.recycle(f.rgba);
      }
    } finally {
      await rgba.close();
      core.dispose();
    }

    const movie = join(dir, id + '.mp4');
    encode(raw, movie, ['-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '12',
      '-threads', '1', '-pix_fmt', 'yuv420p', '-movflags', '+faststart']);
    const stream = JSON.parse(execFileSync(ffprobe, ['-v', 'error', '-select_streams', 'v:0', '-count_frames',
      '-show_entries', 'stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration', '-of', 'json', movie], { encoding: 'utf8' })).streams[0];
    if (Number(stream?.nb_read_frames) !== frames || stream.width !== display.width || stream.height !== display.height ||
        stream.codec_name !== 'h264' || stream.r_frame_rate !== fps + '/1' || Math.abs(Number(stream.duration) - frames / fps) > 0.001)
      throw Error('Encoded cine failed verification');

    // Lossless stills and polar masks keep quantitative work independent of the H.264 viewing copy.
    const stills = [{ name: id + '-a4c.png', index: 0 }, { name: id + (betweenPresets ? '-a5c.png' : '-tilt8.png'), index: betweenPresets ? frames - 1 : 72 }];
    for (const shot of stills) encode(raw, join(dir, shot.name),
      ['-vf', 'select=eq(n\\,' + shot.index + ')', '-frames:v', '1', '-update', '1']);
    const maskFile = id + '-structure.u8.gz';
    await writeFile(join(dir, maskFile), gzipSync(Buffer.concat(labels), { level: 6 }));
    const manifest = id + '.json';
    await writeFile(join(dir, manifest), JSON.stringify({
      caseId, seed: config.seed, anatomy, imageFormation: formation, actualBackend: 'procedural',
      actualAnatomy: expectedAnatomy, actualImageFormation: expectedImage, tier: input.quality, patient: input.patient,
      settings: input.settings, display, polar, fps, frames, stream, initialA4C: start.control, canonicalA5C: presetA5C.control,
      trajectory: betweenPresets
        ? { interpolator: 'lerpControl(A4C,A5C,easeInOut((time-1)/1.5))', rampStartS: 1, rampEndS: 2.5 }
        : { interpolator: 'linear in tilt; all other A4C controls fixed', knotsTimeSecOffsetDeg: trajectory },
      offsetReference: 'Playback t=0 is the first acquisition after one simulation tick of 1/fps.',
      mask: { file: maskFile, layout: 'uint8 [frame,line,sample] in native polar coordinates', labels: {
        aorticValve: Structure.AorticValve, aorticRoot: Structure.AorticRoot, lvot: Structure.Lvot } },
      stills, sha256RawRgba: hash.digest('hex'), sha256Mp4: createHash('sha256').update(await readFile(movie)).digest('hex'),
      ffmpeg: execFileSync(ffmpeg, ['-version'], { encoding: 'utf8' }).split('\n')[0], trace,
    }, null, 2) + '\n');
    for (const name of [basename(movie), ...stills.map(s => s.name), maskFile, manifest])
      await rename(join(dir, name), join(output, name));
    console.log(`${id}: ${frames} verified frames, ${frames / fps} s`);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

if (!CASE_INPUTS.some(c => c.id === caseId)) throw Error('Case missing in this revision');
const combinations = ANATOMY_CHOICES.flatMap(anatomy => IMAGE_FORMATION_CHOICES.map(formation => ({ anatomy, formation })));
const selected = combinations.filter(c => !options.variant || options.variant === `${c.anatomy}-${c.formation}`);
if (!selected.length) throw Error('Unknown variant: ' + options.variant);
await mkdir(output, { recursive: true });
for (const {anatomy, formation} of selected) await exportVariant(anatomy, formation);
