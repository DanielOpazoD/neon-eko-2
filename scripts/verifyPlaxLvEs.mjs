// Re-read identical ED/ES frames with the correction; independently compare both production acquisitions.
import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { listCases } from '../src/cases/index.ts';
import { extractPlaxLvEsAtTransect, extractPlaxLvTransect } from '../src/simulator/measurements/autoPlax.ts';
import { sectorCmToPixel } from '../src/simulator/measurements/autoVolume.ts';

const [before, after, output, previousAnatomy] = process.argv.slice(2);
if (!output) throw Error('Indica la captura basal, la corregida y la carpeta de resultados.');
await mkdir(output, { recursive: true });
const csv = [], tracks = [], returns = [];
async function readTrack(root, key) {
  const dir = join(root, key);
  const [j, sectors] = await Promise.all([readFile(join(dir, 'captura.json'), 'utf8'), readFile(join(dir, 'sectores.gz'))]);
  const meta = JSON.parse(j), raw = gunzipSync(sectors);
  const { sector, polar, frames } = meta;
  const pixels = sector.width * sector.height, cells = polar.lines * polar.samples;
  assert.equal(raw.length, frames.length * (pixels + cells));
  const labels = id => {
    const i = frames.findIndex(f => f.id === id);
    assert(i >= 0);
    const first = i * (pixels + cells) + pixels;
    return raw.subarray(first, first + cells);
  };
  return { meta, raw, labels };
}
function clinical(s, id) {
  const result = s.result.plax;
  assert(result.ok);
  const c = result.calipers.find(c => c.measurementId === id);
  assert(c, id);
  return { a: c.aPx, b: c.bPx, cm: c.valueCm, frame: c.frameId };
}
function fixedFrames(track, ed, es) {
  const { polar, sector } = track.meta;
  const ref = extractPlaxLvTransect(track.labels(ed), polar, true)?.transect;
  assert(ref, 'Falta la perpendicular diastólica');
  const seg = extractPlaxLvEsAtTransect(track.labels(es), polar, ref);
  assert(seg, 'Faltan los dos bordes ventriculares');
  return { a: sectorCmToPixel(sector, seg.a), b: sectorCmToPixel(sector, seg.b), cm: seg.lengthCm, frame: es };
}
function delta(a, b, pxPerCm) {
  const angle = c => Math.atan2(c.b.y - c.a.y, c.b.x - c.a.x);
  const motion = k => Math.hypot(b[k].x - a[k].x, b[k].y - a[k].y) * 10 / pxPerCm;
  const theta = angle(a);
  const mx = (b.a.x + b.b.x - a.a.x - a.b.x) / 2;
  const my = (b.a.y + b.b.y - a.a.y - a.b.y) / 2;
  return {
    diametroMm: 10 * (b.cm - a.cm),
    anguloGrados: Math.acos(Math.min(1, Math.abs(Math.cos(theta - angle(b))))) * 180 / Math.PI,
    desplazamientoRectaMm: Math.abs(mx * Math.sin(theta) - my * Math.cos(theta)) * 10 / pxPerCm,
    extremoSeptalMm: motion('a'), extremoPosteriorMm: motion('b'),
  };
}
function agree(a, b) {
  assert.equal(a.frame, b.frame);
  for (const p of ['a', 'b']) for (const coord of ['x', 'y']) assert(Math.abs(a[p][coord] - b[p][coord]) < 0.001);
  assert(Math.abs(a.cm - b.cm) < 0.00001);
}
function sameRun(a, b) {
  for (const k of ['device', 'quality', 'ctrl', 'settings', 'frames', 'sector', 'polar']) assert.deepEqual(a[k], b[k], k);
}
function heldBeat(frames, s) {
  const groups = [];
  for (let i = s.first; i <= s.last; i++) {
    assert.equal(frames[i].tilt, s.degrees);
    if (i === s.first || frames[i - 1].beat !== frames[i].beat) groups.push([]);
    groups.at(-1).push(i);
  }
  assert(groups.length >= 3);
  return groups[1];
}
const coords = c => [c.a.x, c.a.y, c.b.x, c.b.y].map(v => v.toFixed(3)).join(' ');
for (const { id, title } of listCases()) for (const anatomy of ['analytic', 'rodero']) {
  const key = join(id, anatomy, 'plax');
  const [a, b, h] = await Promise.all([readTrack(before, key), readTrack(after, key),
    previousAnatomy ? readTrack(previousAnatomy, key) : null]);
  sameRun(a.meta, b.meta);
  assert(a.raw.equals(b.raw), key + ' cambió los píxeles o el mapa de tejidos');
  if (h) sameRun(a.meta, h.meta);
  const { frames, sector, viewStages } = a.meta;
  assert.match(a.meta.device, /ANGLE|WebGL/);
  assert.deepEqual(viewStages.map(s => s.degrees), [0, 4, -4, 0]);
  assert.deepEqual(frames[0].probe, frames.at(-1).probe);
  const byId = new Map(frames.map(f => [f.id, f]));
  const stages = [];
  for (const [index, s] of viewStages.entries()) {
    const t = b.meta.viewStages[index];
    for (const field of ['first', 'last', 'degrees']) assert.equal(s[field], t[field]);
    const beat = heldBeat(frames, s);
    const ed = clinical(s, 'lv-edd'), old = clinical(s, 'lv-esd');
    const newED = clinical(t, 'lv-edd'), current = clinical(t, 'lv-esd');
    assert.equal(ed.frame, newED.frame);
    const onOldFrame = fixedFrames(b, ed.frame, old.frame);
    agree(fixedFrames(b, newED.frame, current.frame), current);
    const fo = byId.get(old.frame), fc = byId.get(current.frame);
    for (const f of [byId.get(ed.frame), fo, fc]) {
      assert(f.i >= s.first && f.i <= s.last);
      assert.deepEqual(f.probe, frames[s.first].probe);
      assert.equal(f.beat, fc.beat);
    }
    assert(fc.phase <= fc.phaseMarks.mitralOpen);
    assert(Math.abs(fc.phase - fc.phaseMarks.endSystole) <= 0.1);
    assert(delta(newED, current, sector.pxPerCm).anguloGrados < 0.001, 'La perpendicular cambió dentro del latido');
    const d = delta(old, onOldFrame, sector.pxPerCm);
    const row = {
      caso: id, anatomia: anatomy, estacion: index, tilt: s.degrees, cuadroTD: ed.frame, cuadroTSOriginal: old.frame,
      faseOriginal: fo.phase, cuadroTSCorregido: current.frame, faseCorregida: fc.phase,
      aperturaMitral: fc.phaseMarks.mitralOpen, antesCm: old.cm, corregidoMismoCuadroCm: onOldFrame.cm,
      consolaCorregidaCm: current.cm, lineaAntesPx: coords(old), lineaCorregidaMismoCuadroPx: coords(onOldFrame),
      lineaConsolaCorregidaPx: coords(current), ...d,
    };
    if (h) {
      const hs = h.meta.viewStages[index], former = clinical(hs, 'lv-esd');
      assert.equal(former.frame, old.frame);
      assert.equal(clinical(hs, 'lv-edd').frame, ed.frame);
      const historical = fixedFrames(h, ed.frame, old.frame);
      const prev = delta(former, old, sector.pxPerCm), next = delta(historical, onOldFrame, sector.pxPerCm);
      for (const k of Object.keys(next)) { row['ajusteAuricularAntes_' + k] = prev[k]; row['ajusteAuricularDespues_' + k] = next[k]; }
    }
    csv.push(row);
    stages.push({ tilt: s.degrees, first: s.first, last: s.last, beat, ed: newED, old, onOldFrame, current,
      afterOpening: fo.phase > fo.phaseMarks.mitralOpen });
  }
  const first = stages[0], last = stages[3];
  const ret = (field, prefix) => Object.fromEntries(Object.entries(delta(first[field], last[field], sector.pxPerCm)).map(([k,v]) => [prefix+k,v]));
  returns.push({ caso: id, anatomia: anatomy, faseCentro: byId.get(first.current.frame).phase, faseRegreso: byId.get(last.current.frame).phase,
    ...ret('old', 'antes_'), ...ret('current', 'despues_') });
  tracks.push({ id, title, anatomy, frames: frames.length, stages });
}
function writeCsv(rows) {
  const keys = Object.keys(rows[0]);
  return [keys.join(','), ...rows.map(row => keys.map(k => typeof row[k] === 'number' ? +row[k].toFixed(6) : row[k]).join(','))].join('\n') + '\n';
}
await Promise.all([writeFile(join(output, 'comparacion.csv'), writeCsv(csv)),
  writeFile(join(output, 'regreso.csv'), writeCsv(returns)), writeFile(join(output, 'rectas.json'), JSON.stringify(tracks))]);
console.log(tracks.length + ' cines, ' + tracks.reduce((n,t) => n + t.frames, 0) + ' cuadros emparejados, ' + csv.length + ' posiciones.');
