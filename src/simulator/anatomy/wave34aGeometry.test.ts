import assert from 'node:assert/strict';
import { test } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { resolveClinicalAcquisition } from '@/simulator/windows/clinicalAcquisition';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { computeHeartPose } from './heartModel';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure as S, Tissue } from './tissue';

const pitch = 0.05;

// Sample the displayed plane in cm. Measure blood separately from the
// vascular wall, which carries the same structure ID in the classifier.
function section(models: ReturnType<typeof buildCaseModels>, view: string, phase: number) {
  const { heart, thorax, tables } = models;
  const { depthCm, sectorDeg, control } = resolveClinicalAcquisition(view, heart, thorax, tables);
  const { origin, lateral, forward } = beamFrameFromPose(poseFromControl(thorax, control), 1);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const classify = sceneClassifier({ heart, thorax, heartPose }, { skipNormals: true });
  const h = Math.round(depthCm / pitch), w = 2 * h;
  const grid = new Uint8Array(h * w), q = makeSample();
  const slope = Math.tan(sectorDeg * Math.PI / 360);
  for (let j = 1; j < h; j++) {
    const span = Math.floor(Math.min(j * slope, Math.sqrt(h * h - j * j)));
    for (let i = -span; i <= span; i++) {
      const x = i * pitch, y = j * pitch;
      classify(origin.x + x * lateral.x + y * forward.x,
        origin.y + x * lateral.y + y * forward.y, origin.z + x * lateral.z + y * forward.z, q);
      if (view !== 'suprasternal-arch' || q.tissue === Tissue.Blood) grid[j * w + h + i] = q.structure;
    }
  }
  const groups = (id: S, neighbours: S[]) => {
    const seen = new Uint8Array(grid.length);
    const areas: number[] = [];
    for (let k = grid.indexOf(id); k >= 0; k = grid.indexOf(id, k + 1)) {
      if (seen[k]) continue;
      const queue = [k];
      seen[k] = 1;
      let attached = false;
      for (const p of queue) {
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const v = p + w * dy + dx;
          if (neighbours.includes(grid[v]!)) attached = true;
          if (grid[v] === id && !seen[v]) {
            seen[v] = 1;
            queue.push(v);
          }
        }
      }
      assert.ok(attached, `${view} φ=${phase} detached component of ${queue.length} samples`);
      areas.push(queue.length * pitch * pitch);
    }
    return areas;
  };
  return { grid, groups };
}

for (const { id } of listCases()) {
  test(`34A · ${id} · patent appendage, attached papillary heads and three arch branches`, () => {
    const models = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const { timings: t, rrS, endSystoleS } = models.tables;
    const la = section(models, 'a2c', (t.mitralOpenS + t.eAccelS) / rrS);
    assert.ok(la.groups(S.LaAppendage, [S.LaCavity]).some(area => area > 0.5), 'A2C ostium');
    for (const phase of [0, endSystoleS / rrS]) {
      const pm = section(models, 'psax-pm', phase);
      const areas = pm.groups(S.PapillaryMuscle,
        [S.LvWallAnterior, S.LvWallLateral, S.LvWallSeptal, S.LvWallInferior]);
      assert.ok(areas.filter(area => area > 0.4).length >= 2, `PSAX-PM φ=${phase} sections ${areas}`);
    }
    const arch = section(models, 'suprasternal-arch', (t.ejectionStartS + t.ejectionEndS) / (2 * rrS));
    for (const branch of [S.BrachiocephalicArtery, S.LeftCommonCarotid, S.LeftSubclavian]) {
      const area = arch.grid.filter(s => s === branch).length * pitch * pitch;
      assert.ok(area > 0.45, `branch ${branch} blood area ${area} cm²`);
    }
  });
}
