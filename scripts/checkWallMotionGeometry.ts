// Inspect rendered-model geometry independently of the case score, over a nominal analytic beat at rest.
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { listCases, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose, type HeartModel, type HeartPose } from '@/simulator/anatomy/heartModel';
import { aha17FromCode, RV_GROOVE_ANTERIOR_RAD, RV_GROOVE_INFERIOR_RAD } from '@/simulator/anatomy/lvSegments';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';

const file = process.argv[2] ?? 'build/motilidad/geometria.json';
const myocardialWall = new Set([Structure.LvWallSeptal, Structure.LvWallAnterior, Structure.LvWallLateral,
  Structure.LvWallInferior, Structure.LvApex]);
const septalAzimuth = (RV_GROOVE_ANTERIOR_RAD + RV_GROOVE_INFERIOR_RAD) / 2;
const median = (values: number[]) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)]!;
const round = (num: number) => Math.round(num * 1000) / 1000;

function wall(heart: HeartModel, pose: HeartPose, segment: 7 | 10) {
  const z = pose.zAnn + 0.50 * pose.lengthNow;
  const sample = makeSample();
  const endo: number[] = [], thickness: number[] = [];
  for (const offset of [-6, -3, 0, 3, 6]) {
    const az = septalAzimuth + (((segment === 7 ? 90 : 270) - 180 + offset) * Math.PI / 180);
    let start: number | undefined, end: number | undefined;
    for (let i = 0; i <= 800; i++) {
      const r = i / 100;
      const inside = classifyHeart(heart, pose, r * Math.cos(az), r * Math.sin(az), z, sample) &&
        myocardialWall.has(sample.structure);
      if (inside && start === undefined) start = r;
      if (start !== undefined && !inside) { end = r; break; }
    }
    assert.ok(start !== undefined && end !== undefined && end > start, 'ambos bordes deben estar presentes');
    const mid = (start + end) / 2;
    assert.ok(classifyHeart(heart, pose, mid * Math.cos(az), mid * Math.sin(az), z, sample));
    assert.equal(aha17FromCode(sample.segment), segment, 'identidad anatómica del rayo');
    endo.push(start); thickness.push(end - start);
  }
  return { endocardialRadiusCm: round(median(endo)), thicknessCm: round(median(thickness)) };
}

const rows = listCases().map(c => {
  const { heart, tables } = buildCaseModels(loadCaseById(c.id), REST_PATIENT);
  const endSystole = tables.endSystoleS / tables.rrS;
  const phases = Array.from({ length: 13 }, (_, i) => i * endSystole / 12);
  const material = phases.map(phase => {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    return { phase: round(phase), anterior: wall(heart, pose, 7), inferior: wall(heart, pose, 10) };
  });
  const ed = material[0]!, es = material.at(-1)!;
  const changes = (key: 'anterior' | 'inferior') => ({
    inwardMm: round((ed[key].endocardialRadiusCm - es[key].endocardialRadiusCm) * 10),
    thickeningPct: round((es[key].thicknessCm / ed[key].thicknessCm - 1) * 100),
  });
  return { id: c.id, anterior: changes('anterior'), inferior: changes('inferior'), material };
});
mkdirSync(dirname(file), { recursive: true });
writeFileSync(file, JSON.stringify(rows, null, 2) + '\n');
const entry = (id: string) => rows.find(r => r.id === id)!;
const focal = entry('inferior-rwma'), normal = entry('normal-excellent-window'), global = entry('hfref-severe-mr');
assert.ok(focal.inferior.inwardMm < focal.anterior.inwardMm * 0.5);
assert.ok(focal.inferior.thickeningPct < focal.anterior.thickeningPct * 0.5);
assert.ok(global.inferior.thickeningPct < normal.inferior.thickeningPct && global.anterior.thickeningPct < normal.anterior.thickeningPct);
console.table(rows.map(r => ({ caso: r.id, 'seg 7 (mm)': r.anterior.inwardMm, 'seg 10 (mm)': r.inferior.inwardMm,
  'engrosamiento 7 (%)': r.anterior.thickeningPct, 'engrosamiento 10 (%)': r.inferior.thickeningPct })));
