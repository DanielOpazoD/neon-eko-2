// Isolate a single motion term on the exact beam and phases of the recorded WebGL2 cine.
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { gunzipSync, gzipSync } from 'node:zlib';
import { loadCaseById } from '../src/cases';
import { buildCaseModels, REST_PATIENT } from '../src/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose, torsoToHeart } from '../src/simulator/anatomy/heartModel';
import { makeSample, Structure } from '../src/simulator/anatomy/tissue';
import { loadRoderoVolume } from '../src/simulator/anatomy/roderoAsset';
import { volumeHeart } from '../src/simulator/anatomy/volumeHeart';
import { cycleStateAt } from '../src/simulator/cardiac-cycle/cycleModel';
import { dot, v3 } from '../src/core/vec3';
import type { HeartClassifier } from '../src/simulator/anatomy/sceneClassifier';

const [root, subset] = process.argv.slice(2);
assert(root);
const ctAsset = await loadRoderoVolume(
  async (p) => Uint8Array.from(await readFile('public/' + p)).buffer,
);
for (const id of (
  subset || 'normal-excellent-window,pulmonary-hypertension-rv,pericardial-effusion-tamponade'
).split(',')) {
  const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0)),
    ct = volumeHeart(ctAsset, heart, ed);
  const q = makeSample();
  for (const anatomy of ['analytic', 'rodero'])
    for (const view of ['ra-focused', 'subcostal-4c']) {
      const dir = join(root, id, anatomy, view);
      const d = JSON.parse(await readFile(join(dir, 'captura.json'), 'utf8'));
      const bytes = gunzipSync(await readFile(join(dir, 'sectores.gz')));
      const p = d.polar,
        dr = p.depthCm / p.samples,
        da = p.sectorRad / p.lines;
      const n = p.samples * p.lines,
        gray = d.display.width * d.display.height;
      const masks: Uint8Array[] = [],
        rows = [];
      for (const [i, f] of d.frames.slice(0, 19).entries()) {
        const vec = (v: number[]) => v3(v[0]!, v[1]!, v[2]!);
        const o = torsoToHeart(heart.frame, vec(f.beam.origin));
        const local = (v: number[]) => [
          dot(vec(v), heart.frame.ex),
          dot(vec(v), heart.frame.ey),
          dot(vec(v), heart.frame.ez),
        ];
        const x = local(f.beam.lateral),
          y = local(f.beam.forward);
        const pose = computeHeartPose(heart, cycleStateAt(tables, f.phase));
        const source = (hp: typeof pose): HeartClassifier =>
          anatomy === 'rodero'
            ? ct.classifier({
                apparatus: hp,
                motion: { pose: hp, endDiastole: ed },
              })
            : (x, y, z, s) => classifyHeart(heart, hp, x, y, z, s);
        const actual = source(pose),
          reference = source({ ...pose, raCollapse: 0 });
        const neutral = new Uint8Array(n);
        const actualPts: [number, number][] = [],
          lost: [number, number][] = [];
        let area = 0,
          absent = 0,
          overlap = 0,
          union = 0,
          geometricArea = 0,
          effusionArea = 0,
          visibleArea = 0;
        for (let l = 0; l < p.lines; l++) {
          const th = (l + 0.5 - p.lines / 2) * da,
            s = Math.sin(th),
            c = Math.cos(th);
          const dir = x.map((v, k) => v * s + y[k]! * c);
          for (let j = 0; j < p.samples; j++) {
            const k = l * p.samples + j,
              r = (j + 0.5) * dr;
            const hx = o.x + dir[0]! * r,
              hy = o.y + dir[1]! * r,
              hz = o.z + dir[2]! * r;
            const label = bytes[i * (gray + n) + gray + k],
              w = r * dr * da;
            const predicted = actual(hx, hy, hz, q) && q.structure === Structure.RaCavity;
            // Hold the acquired acoustic window fixed in the paired experiment.
            // The pleural reverberation field does not provide an endocardial landmark.
            const visible = label !== Structure.Lung;
            const now = visible && predicted;
            const ref = visible && reference(hx, hy, hz, q) && q.structure === Structure.RaCavity;
            const shown = label === Structure.RaCavity;
            if (label === Structure.PericardialEffusion) effusionArea += w;
            if (predicted) geometricArea += w;
            if (now) visibleArea += w;
            if (now || shown) union += w;
            if (now && shown) overlap += w;
            if (now) actualPts.push([r * s, r * c]);
            if (ref) {
              neutral[k] = 1;
              area += w;
            }
            if (ref && !now) {
              absent += w;
              lost.push([r * s, r * c]);
            }
          }
        }
        const distances = lost
          .map(([x, y]) =>
            Math.sqrt(
              actualPts.reduce(
                (best, [xx, yy]) => Math.min(best, (x - xx) ** 2 + (y - yy) ** 2),
                Infinity,
              ),
            ),
          )
          .sort((a, b) => a - b);
        masks.push(neutral);
        rows.push({
          phase: f.phase,
          amplitude: pose.raCollapse,
          referenceAreaCm2: area,
          visibleEffusionCm2: effusionArea,
          indentationAreaCm2: absent,
          penetrationMm: 10 * (distances[Math.floor(distances.length * 0.98)] ?? 0),
          anatomyVisibleFraction: visibleArea / geometricArea,
          gpuIntersectionOverUnion: overlap / union,
        });
      }
      assert(
        rows.every((r) => r.anatomyVisibleFraction > 0 && r.gpuIntersectionOverUnion > 0.97),
        id + ' ' + anatomy + ' ' + view,
      );
      const hasEffusion = heart.anatomy.pericardium.effusionCm > 0;
      assert(rows.every(r => hasEffusion ? r.visibleEffusionCm2 > 0 : r.visibleEffusionCm2 === 0),
        id + ' ' + anatomy + ' ' + view + ' pericardio');
      await writeFile(join(dir, 'pared-neutra.gz'), gzipSync(Buffer.concat(masks)));
      await writeFile(join(dir, 'movimiento.json'), JSON.stringify(rows, null, 2) + '\n');
      console.log(
        id,
        anatomy,
        view,
        Math.max(...rows.map((r) => r.penetrationMm)).toFixed(1),
        Math.min(...rows.map((r) => r.gpuIntersectionOverUnion)).toFixed(3),
      );
    }
}
