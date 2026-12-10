// Package the four isolated-tilt movies for a blinded reader; the coordinator retains the separate key.
// Usage: node scripts/packageBlindReading.mjs [new-output-directory]
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash, randomInt, randomUUID } from 'node:crypto';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = fileURLToPath(new URL('..', import.meta.url));
const source = join(repo, 'docs/paso-1/cines');
const output = resolve(process.argv[2] || join(repo, 'build', 'lectura-' + randomUUID()));
const ffmpeg = process.env.FFMPEG || 'ffmpeg';
const ffprobe = process.env.FFPROBE || 'ffprobe';
const ids = ['analytic-lattice', 'analytic-cole', 'rodero-lattice', 'rodero-cole'];
for (let i = ids.length - 1; i > 0; i--) {
  const j = randomInt(i + 1);
  [ids[i], ids[j]] = [ids[j], ids[i]];
}
const digest = file => createHash('sha256').update(readFileSync(file)).digest('hex');
const info = file => JSON.parse(execFileSync(ffprobe, ['-v', 'error', '-show_entries',
  'stream=codec_type,nb_frames,width,height:stream_tags:format_tags:chapter', '-of', 'json', file], { encoding: 'utf8' }));
const generic = new Set(['major_brand', 'minor_version', 'compatible_brands', 'encoder', 'language', 'handler_name', 'vendor_id']);
function cleanMetadata(meta) {
  const tags = [meta.format?.tags, ...meta.streams.map(s => s.tags)];
  return meta.chapters.length === 0 && tags.every(obj => Object.entries(obj || {}).every(([key, value]) =>
    generic.has(key) && !/rodero|cole|analytic|analític|lattice|convolu|\bred\b/i.test(value)));
}
function frameDigest(file) {
  return execFileSync(ffmpeg, ['-v', 'error', '-nostdin', '-i', file, '-map', '0:v:0', '-f', 'hash', '-hash', 'sha256', '-'], { encoding: 'utf8' }).trim();
}

const readerSheet = `LECTURA DE CINES · TSVI
Identificador de lector: __________________   Fecha: ____________
Abra los cines 01 a 04 en su orden numerado. Valore cada uno independientemente.
Anote en segundos cuándo reconoce por primera vez el tracto de salida del ventrículo
izquierdo (TSVI), en qué momento deja de distinguirlo y cuándo vuelve a reconocerlo.
Puede pausar o repetir el cine. Si un evento no ocurre o no puede identificarlo, anote
«no observado» o «incierto». Puede rechazar cualquier plano y explicar la razón.
Anote el hito visible en que basó su decisión.

Cine | ¿Acepta el plano? | TSVI visible (s) | Pérdida (s) | Recuperación (s) | Hito o motivo de rechazo
01   |                   |                  |             |               	   |
02   |                   |                  |             |               	   |
03   |                   |                  |             |               	   |
04   |                   |                  |             |               	   |

Observaciones: __________________________________________________________________
`;
mkdirSync(dirname(output), { recursive: true });
// Publish the finished zip/key together; each run has its own directory and random mapping.
const stage = mkdtempSync(join(dirname(output), '.lectura-'));
const temp = mkdtempSync(join(tmpdir(), 'eko-lectura-'));
try {
  const sheet = 'Hoja-de-lectura.txt';
  writeFileSync(join(temp, sheet), readerSheet, 'utf8');
  const rows = ids.map((id, index) => {
    const name = 'Cine-' + String(index + 1).padStart(2, '0') + '.mp4';
    const input = join(source, id + '.mp4');
    const neutral = join(temp, name);
    const manifest = JSON.parse(readFileSync(join(source, id + '.json'), 'utf8'));
    assert.equal(id, manifest.anatomy + '-' + manifest.imageFormation);
    assert.ok(manifest.trajectory.knotsTimeSecOffsetDeg, 'Only isolated-tilt movies are accepted');
    assert.equal(digest(input), manifest.sha256Mp4, 'Export hash mismatch: ' + id);
    const meta = info(input);
    assert.ok(meta.streams.length === 1 && meta.streams[0].codec_type === 'video');
    if (cleanMetadata(meta)) {
      copyFileSync(input, neutral);
    } else {
      execFileSync(ffmpeg, ['-v', 'error', '-nostdin', '-i', input, '-map', '0:v:0', '-c', 'copy',
        '-map_metadata', '-1', '-map_metadata:s:v', '-1', '-map_chapters', '-1', '-movflags', '+faststart', neutral]);
    }
    assert.ok(cleanMetadata(info(neutral)), 'Identifying metadata remains');
    assert.equal(frameDigest(input), frameDigest(neutral), 'Decoded pixels changed');
    return { name, id, sourceHash: manifest.sha256Mp4, readerHash: digest(neutral) };
  });
  const files = [sheet, ...rows.map(r => r.name)];
  for (const file of files) utimesSync(join(temp, file), new Date('2000-01-01T12:00:00Z'), new Date('2000-01-01T12:00:00Z'));
  const archive = join(stage, 'Cines-para-lectura.zip');
  execFileSync('zip', ['-X', '-q', '-0', archive, ...files], { cwd: temp });
  const check = join(temp, 'extraccion');
  execFileSync('unzip', ['-qq', archive, '-d', check]);
  assert.deepEqual(readdirSync(check).sort(), [...files].sort());
  for (const row of rows) assert.equal(digest(join(check, row.name)), row.readerHash);
  assert.equal(readFileSync(join(check, sheet), 'utf8'), readerSheet);
  const archiveHash = digest(archive);
  const key = ['cine_lector,variante_origen,sha256_origen,sha256_cine_lector,sha256_zip',
    ...rows.map(r => [r.name, r.id, r.sourceHash, r.readerHash, archiveHash].join(','))].join('\n') + '\n';
  writeFileSync(join(stage, 'Clave-solo-coordinador.csv'), key, { mode: 0o600 });
  renameSync(stage, output);
  console.log(output, '\nSHA-256 ZIP:', archiveHash);
} finally {
  rmSync(temp, { recursive: true, force: true });
  rmSync(stage, { recursive: true, force: true });
}
