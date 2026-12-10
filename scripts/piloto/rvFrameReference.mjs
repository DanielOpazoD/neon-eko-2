// Recompute the same manual-reading frame with the application's own RV contour extractor.
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {extractChamberContour, sectorCmToPixel} from '../../src/simulator/measurements/autoVolume.ts';

const [folder,id] = process.argv.slice(2);
const acquisition=JSON.parse(await readFile(join(folder,'captura.json'),'utf8'));
const i=acquisition.frames.findIndex(f=>f.id===Number(id));
if(i<0)throw Error('El cuadro no pertenece a este cine.');
const {sector,polar}=acquisition;
const graySize=sector.width*sector.height, gap=polar.lines*polar.samples;
const start=i*(graySize+gap)+graySize;
const raw=gunzipSync(await readFile(join(folder,'sectores.gz')));
const contour=extractChamberContour(raw.subarray(start,start+gap),polar,'rv');
const result=contour && !contour.cutByDepth
  ? {areaCm2:contour.areaCm2,contourPx:contour.contourCm.map(p=>sectorCmToPixel(sector,p))}
  : {};
process.stdout.write(JSON.stringify(result));
