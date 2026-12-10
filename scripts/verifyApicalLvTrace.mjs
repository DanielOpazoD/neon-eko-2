// Compare the clinical LV contour/volume on the complete stable A4C beat at each RV tilt.
import {readdir, readFile, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {extractChamberContour} from '../src/simulator/measurements/autoVolume.ts';

const [before, after, destination] = process.argv.slice(2);
const results = [];
for (const caseId of await readdir(before)) {
  for (const anatomy of ['analytic', 'rodero']) {
    const relative = join(caseId,anatomy,'a4c');
    const d = JSON.parse(await readFile(join(before,relative,'captura.json')));
    const {sector,polar} = d;
    const graySize = sector.width * sector.height, polarSize = polar.lines * polar.samples;
    const buffers = await Promise.all([before,after].map(async root =>
      gunzipSync(await readFile(join(root,relative,'sectores.gz')))));
    let paired = 0, both = 0, changed = 0, maxVol = 0, maxArea = 0;
    for (const stage of d.facStages) {
      const ids = Array.from({length: stage.last-stage.first-2},(_,j)=>stage.first+3+j);
      const beats = [...new Set(ids.map(i=>d.frames[i].beat))].sort((a,b)=>a-b);
      for (const i of ids.filter(i=>d.frames[i].beat===beats.at(-2))) {
        const start = i*(graySize+polarSize)+graySize;
        const [a,b] = buffers.map(buffer=>extractChamberContour(buffer.subarray(start,start+polarSize),polar,'lv'));
        paired++;
        if (Boolean(a)!==Boolean(b)) changed++;
        if (a && b) {
          both++;
          maxVol = Math.max(maxVol,Math.abs(a.volumeMl-b.volumeMl));
          maxArea = Math.max(maxArea,Math.abs(a.areaCm2-b.areaCm2));
        }
      }
    }
    results.push({caseId,anatomy,paired,both,changed,maxVol,maxArea});
  }
}
await writeFile(destination,JSON.stringify(results,null,2)+'\n');
