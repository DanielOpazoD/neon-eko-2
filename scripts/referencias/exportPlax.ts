// Normal PLAX from the CPU display chain, for side-by-side viewing with TU/e presentation images.
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { loadCaseById } from '../../src/cases';
import { baseInput } from '../../src/simulator/core/baseInput';
import { SimulatorCore } from '../../src/simulator/core/simulatorCore';

const out = new URL('../../docs/paso-1/referencias/PLAX-EKO/', import.meta.url);
const caseId = 'normal-excellent-window';
const model = loadCaseById(caseId);
if (model.id !== caseId) throw Error('Case not available');
const input = baseInput({ quality: 'high', rendererBackend: 'procedural', anatomy: 'analytic', imageFormation: 'lattice',
  modality: '2d', display: { width: 480, height: 400 } });
const core = new SimulatorCore(model, input);
try {
  const pose = core.request({ kind: 'canonicalControl', viewId: 'plax' });
  if (pose?.kind !== 'canonicalControl') throw Error('PLAX preset unavailable');
  core.setInput({ ...input, probe: pose.control });
  const f = core.step(1 / 30);
  if (!f || f.stats.backend !== 'procedural' || f.stats.anatomy !== 'analítica' || f.stats.imagen !== 'red' ||
      !input.settings.harmonics || f.rgba.byteLength !== f.width * f.height * 4) throw Error('Unexpected PLAX acquisition');
  const ffmpeg = process.env.FFMPEG ?? 'ffmpeg';
  const png = execFileSync(ffmpeg, ['-v', 'error', '-nostdin', '-f', 'rawvideo', '-pixel_format', 'rgba',
    '-video_size', `${f.width}x${f.height}`, '-i', 'pipe:0', '-frames:v', '1', '-c:v', 'png', '-f', 'image2pipe', 'pipe:1'],
    { input: Buffer.from(f.rgba), maxBuffer: 4 * 1024 * 1024 });
  const name = 'plax-normal-eco-armonica.png';
  await mkdir(out, { recursive: true });
  await writeFile(new URL(name, out), png);
  await writeFile(new URL('adquisicion.json', out), JSON.stringify({
    origin: 'EKO-OPENAI, simulated B-mode presentation frame', file: name, caseId, seed: model.seed,
    anatomy: f.stats.anatomy, imageFormation: f.stats.imagen, backend: f.stats.backend, quality: f.stats.tier,
    preset: 'plax', probe: pose.control, phase: f.phase, timeS: f.timeS, beat: f.beatIndex, inputStepS: 1 / 30,
    settings: input.settings, patient: input.patient, display: { width: f.width, height: f.height },
    polar: f.polar, sectorMapping: f.sector, sha256Png: createHash('sha256').update(png).digest('hex'),
    sha256RawRgba: createHash('sha256').update(Buffer.from(f.rgba)).digest('hex'),
  }, null, 2) + '\n');
  console.log(fileURLToPath(new URL(name, out)));
} finally {
  core.dispose();
}
