// Independent uniform-grid integration in the heart frame and the actual navigator surfaces.
import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';
import { CASE_INPUTS, loadCaseById } from '../src/cases';
import { buildCaseModels, REST_PATIENT } from '../src/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose, heartAnchors } from '../src/simulator/anatomy/heartModel';
import { buildHeartMeshes } from '../src/simulator/anatomy/heartMesh';
import { makeSample, Structure } from '../src/simulator/anatomy/tissue';
import { loadRoderoVolume } from '../src/simulator/anatomy/roderoAsset';
import { volumeHeart } from '../src/simulator/anatomy/volumeHeart';
import { cycleStateAt } from '../src/simulator/cardiac-cycle/cycleModel';

const [out, subset, side = 'la'] = process.argv.slice(2);
assert(out, 'Indica la carpeta de salida.');
const volume = await loadRoderoVolume(
  async (p) => Uint8Array.from(await readFile('public/' + p)).buffer,
);
const right = side === 'ra';
const step = 0.16,
  min = right ? [-11.07, -9.11, -10.05] as const : [-8.03, -7.07, -9.09] as const,
  dims = right ? [109, 103, 110] as const : [101, 89, 77] as const;
const q = makeSample();
for (const { id } of CASE_INPUTS.filter((c) => !subset || subset.split(',').includes(c.id))) {
  const c = loadCaseById(id);
  const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
  const anchors = heartAnchors(heart);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const vh = volumeHeart(volume, heart, ed);
  for (const [mark, phase] of [
    ['ed', 0],
    ['es', ((right ? tables.timings.tricuspidOpenS : tables.timings.mitralOpenS) - 0.004) / tables.rrS],
  ] as const) {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    const ct = vh.classifier({ apparatus: pose, motion: { pose, endDiastole: ed } });
    const folder = join(out, id, '3d');
    await mkdir(folder, { recursive: true });
    const groups = right ? [] : buildHeartMeshes(heart, pose, {
      thorax,
      stepCm: 0.28,
      includeCoronaries: false,
      includeAorta: false,
    });
    const meshes = groups
      .filter((g) => ['left-atrium', 'la-cavity', 'pulmonary-veins', 'valves'].includes(g.id))
      .map((g) => ({
        id: g.id,
        positions: Array.from(g.positions, (v) => Math.round(v * 1000) / 1000),
        indices: Array.from(g.indices),
      }));
    const a = anchors.laPostN;
    for (const anatomy of ['analytic', 'rodero']) {
      const labels = new Uint8Array(dims[0] * dims[1] * dims[2]);
      const box = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
      let count = 0,
        edge = 0;
      for (let k = 0; k < dims[2]; k++)
        for (let j = 0; j < dims[1]; j++)
          for (let i = 0; i < dims[0]; i++) {
            const x = min[0] + i * step,
              y = min[1] + j * step,
              z = min[2] + k * step;
            const hit =
              anatomy === 'analytic' ? classifyHeart(heart, pose, x, y, z, q) : ct(x, y, z, q);
            if (!hit) continue;
            labels[(k * dims[1] + j) * dims[0] + i] = q.structure;
            if (q.structure !== (right ? Structure.RaCavity : Structure.LaCavity)) continue;
            count++;
            if (!i || !j || !k || i === dims[0] - 1 || j === dims[1] - 1 || k === dims[2] - 1)
              edge++;
            [x, y, z].forEach((v, axis) => {
              box.min[axis] = Math.min(box.min[axis]!, v);
              box.max[axis] = Math.max(box.max[axis]!, v);
            });
          }
      assert(!edge && count > 2000, 'La cavidad debe quedar dentro de la cuadrícula.');
      const ml = count * step ** 3;
      const mr = {
        id,
        anatomy,
        mark,
        phase,
        min,
        dims,
        step,
        ml,
        box,
        target: right ? c.anatomy.ra.volumeMl : c.anatomy.la.volumeMl,
        ap: right ? undefined : c.anatomy.la.apDiameterCm,
        bsa: Math.sqrt((c.demographics.heightCm * c.demographics.weightKg) / 3600),
        labels: right ? { ra: Structure.RaCavity, wall: Structure.RaWall, appendage: Structure.RaAppendage, svc: Structure.Svc, ivc: Structure.Ivc } : {
          la: Structure.LaCavity,
          wall: Structure.LaWall,
          pv: Structure.PulmonaryVein,
          appendage: Structure.LaAppendage,
        },
        posterior: right ? undefined : { n: a, offset: anchors.laPostD },
        swingX: pose.swingX,
      };
      await writeFile(join(folder, anatomy + '-' + mark + '.json'), JSON.stringify(mr) + '\n');
      if (!right) await writeFile(join(folder, anatomy + '-' + mark + '.gz'), gzipSync(labels));
      console.log(id, anatomy, mark, ml.toFixed(1));
    }
    if (!right) await writeFile(
      join(folder, 'navegador-' + mark + '.json.gz'),
      gzipSync(JSON.stringify(meshes)),
    );
  }
}
