// Reconstruct exactly the production RV trace for each saved WebGL2 acquisition.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { gunzipSync, gzipSync } from 'node:zlib';
import { listCases } from '../src/cases/index.ts';
import { simpsonBiplaneVolume } from '../src/clinical/formulas/index.ts';
import { discProfileFromContour } from '../src/simulator/measurements/simpson.ts';
import { extractChamberContour, sectorCmToPixel } from '../src/simulator/measurements/autoVolume.ts';

const [root, collateralBaseline, viewId = 'rv-focused', subset] = process.argv.slice(2);
const contoursOnly = collateralBaseline === '--contours';
assert(root && collateralBaseline, 'Indica la carpeta de FAC y la de las tomas de control anteriores.');
const read = p => JSON.parse(readFileSync(join(p, 'captura.json'), 'utf8'));
const controls = [];
const browserChecks = [];
// V8 versions can retain an extra vertex on a nearly straight segment. Compare
// the polylines in display pixels and keep the actual browser trace for frozen frames.
function boundaryError(points, other) {
  return Math.max(...points.map(p => Math.min(...other.map((a,i) => {
    const b = other[(i + 1) % other.length], dx = b.x - a.x, dy = b.y - a.y;
    const t = Math.max(0, Math.min(1, ((p.x-a.x)*dx + (p.y-a.y)*dy)/(dx*dx + dy*dy || 1)));
    return Math.hypot(p.x - a.x - t*dx, p.y - a.y - t*dy);
  }))));
}
function biplane(four, two, phase) {
  const a = discProfileFromContour(four[phase].contourPx, four[phase].sector.pxPerCm);
  const b = discProfileFromContour(two[phase].contourPx, two[phase].sector.pxPerCm);
  return simpsonBiplaneVolume(a.diametersCm, b.diametersCm, Math.max(a.longAxisCm, b.longAxisCm));
}
for (const { id } of listCases().filter(c => !subset || subset.split(',').includes(c.id))) for (const anatomy of ['analytic', 'rodero']) {
  const dir = join(root, contoursOnly ? '' : 'final', id, anatomy, viewId);
  const data = read(dir);
  const raw = gunzipSync(readFileSync(join(dir, 'sectores.gz')));
  const pixels = data.display.width * data.display.height;
  const stride = pixels + data.polar.lines * data.polar.samples;
  assert.equal(raw.length, data.frames.length * stride);
  const frozen = new Map(data.facStages.filter(s => s.result.ok).flatMap(s =>
    [s.result.ed, s.result.es].map(snap => [snap.frameId, snap.contourPx])));
  const tracks = data.frames.map((f, i) => {
    const labels = raw.subarray(i * stride + pixels, (i + 1) * stride);
    const ext = extractChamberContour(labels, data.polar, 'rv');
    let contour = ext?.contourCm.map(p => sectorCmToPixel(data.sector, p));
    if (frozen.has(f.id)) {
      const saved = frozen.get(f.id);
      assert(contour, id + '/' + anatomy + '/' + f.id);
      const distancePx = Math.max(boundaryError(contour,saved),boundaryError(saved,contour));
      browserChecks.push({id, anatomy, frame:f.id, distancePx});
      contour = saved;
    }
    return contour?.map(p => [Math.round(p.x * 10) / 10, Math.round(p.y * 10) / 10]) ?? null;
  });
  writeFileSync(join(dir, 'trazados.json.gz'), gzipSync(JSON.stringify(tracks)));
  if (contoursOnly) continue;
  const prev = {}, next = {};
  for (const view of ['a4c', 'a2c', 'ra-focused']) {
    const old = read(join(collateralBaseline, id, anatomy, view));
    const current = read(join(root, 'controles-final', id, anatomy, view));
    for (const field of ['ctrl', 'settings', 'sector', 'polar']) assert.deepEqual(current[field], old[field]);
    assert.deepEqual(old.frames.map(f => [f.t, f.phase, f.probe]),current.frames.map(f => [f.t, f.phase, f.probe]));
    prev[view] = old.measurements; next[view] = current.measurements;
  }
  const measures = views => {
    const four = views.a4c.vi, two = views.a2c.vi;
    const ai = views.a4c.ai, ad = views['ra-focused'].ad;
    assert(four.ok && two.ok && ai.ok && ad.ok, id + '/' + anatomy);
    const edMl = biplane(four,two,'ed'), esMl = biplane(four,two,'es');
    return { edMl, esMl, efPct:100*(1-esMl/edMl), aiCm2:ai.areaCm2, adCm2:ad.areaCm2 };
  };
  controls.push({ id, anatomy, before:measures(prev), after:measures(next) });
}
if (!contoursOnly) writeFileSync(join(root, 'controles-izquierdos-auriculares.json'), JSON.stringify(controls, null, 2) + '\n');
writeFileSync(join(root, 'reconstruccion.json'), JSON.stringify(browserChecks, null, 2) + '\n');
