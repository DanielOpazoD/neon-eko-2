// Audit the delivered fixed beam on each recorded ejection image. Reconstruct its three
// spatial samples independently of the placement search; compare with the actual polar pixels.
import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { listCases, loadCaseById } from '../src/cases';
import { add, dot, scale } from '../src/core/vec3';
import { buildCaseModels } from '../src/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '../src/simulator/anatomy/heartModel';
import { heartDirToTorso, torsoToHeart } from '../src/simulator/anatomy/heartFrame';
import { loadRoderoVolume } from '../src/simulator/anatomy/roderoAsset';
import { volumeHeart } from '../src/simulator/anatomy/volumeHeart';
import { makeSample, Tissue } from '../src/simulator/anatomy/tissue';
import { cycleStateAt } from '../src/simulator/cardiac-cycle/cycleModel';
import type { FrameAcquisition } from '../src/simulator/core/protocol';
import { buildFlowParams, sampleFlow } from '../src/simulator/doppler/flow-primitives/flowField';
import { insideLvot, lvotSectionAt, ventricularBlood } from '../src/simulator/doppler/lvotSection';
import { beamFrameFromPose, poseFromControl } from '../src/simulator/probe/pose';
import { computeGroundTruth } from '../src/simulator/hemodynamics/groundTruth';
type CineRow = {
  phase: number;
  ejection: boolean;
  time: number;
  backend: string;
  polarGate: number[] | null;
  outletAlongBeamCm: number | null;
  renderFrameMs?: number;
};
interface RecordPW {
  id: string;
  anatomy: string;
  browserGpu: string;
  acquisition: FrameAcquisition;
  trace: null | { value: number; findings: { level: string; message: string }[] };
  errors: string[];
  rows: CineRow[];
  notice: string;
}
const [before, after, out, ...ids] = process.argv.slice(2);
if (!before || !after || !out) throw Error('Uso: (antes | --serie) después salida [casos]');
const series =
  before === '--serie'
    ? [['serie', after] as const]
    : [['antes', before] as const, ['despues', after] as const];
const cases = listCases().filter((c) => !ids.length || ids.includes(c.id));
assert.ok(cases.length && ids.every((id) => cases.some((c) => c.id === id)));
const asset = await loadRoderoVolume(
  async (path) => Uint8Array.from(await readFile(join('public', path))).buffer,
);
const median = (a: number[]) => {
  const s = a.toSorted((x, y) => x - y),
    n = s.length;
  return n ? (s[(n - 1) >> 1]! + s[n >> 1]!) / 2 : null;
};
const rows = [];
for (const { id } of cases) {
  for (const anatomy of ['analytic', 'rodero']) {
    for (const [version, root] of series) {
      const raw: RecordPW = JSON.parse(await readFile(join(root, anatomy, id, 'medicion.json'), 'utf8'));
      assert.equal(raw.id, id);
      assert.equal(raw.anatomy, anatomy);
      assert.equal(raw.browserGpu, 'ok');
      assert.deepEqual(raw.errors, []);
      const a = raw.acquisition,
        c = loadCaseById(id);
      assert.equal(a.caseId, id);
      assert.equal(a.anatomy, anatomy);
      const ejection = raw.rows.filter((r) => r.ejection);
      assert.ok(ejection.length >= 4);
      assert.ok(raw.rows.every((r) => r.backend === 'webgl2-procedural'));
      const pw = a.modality === 'pw';
      const { heart, tables, thorax } = buildCaseModels(c, a.patient),
        ed = computeHeartPose(heart, cycleStateAt(tables, 0));
      const atlas = anatomy === 'rodero' && pw ? volumeHeart(asset, heart, ed) : undefined;
      const flow = buildFlowParams(c, heart, tables, thorax, atlas);
      const beam = beamFrameFromPose(poseFromControl(thorax, a.probe)),
        t = a.cursorThetaRad;
      const ray = add(scale(beam.forward, Math.cos(t)), scale(beam.lateral, Math.sin(t)));
      const points = [-0.5, 0, 0.5].map((end) =>
        torsoToHeart(
          heart.frame,
          add(beam.origin, scale(ray, a.gateDepthCm + end * a.spectral.gateLengthCm)),
        ),
      );
      const sample = makeSample(),
        v = { vx: 0, vy: 0, vz: 0, present: 0, dispersion: 0 };
      const angles: number[] = [],
        distances: number[] = [],
        midDistances: number[] = [],
        imageDistances: number[] = [];
      let maxSpeed = 0,
        peakAngle: number | null = null,
        centreInTract = 0,
        wholeTract = 0,
        wholeBlood = 0,
        centreAtPeak = false;
      for (const img of pw ? ejection : []) {
        assert.ok(
          img.polarGate && img.polarGate.every((n) => Number.isInteger(n)),
          'El cine debe conservar la máscara polar',
        );
        const pose = computeHeartPose(heart, cycleStateAt(tables, img.phase, flow.flowPeaks));
        const native = atlas?.classifier({ motion: { pose, endDiastole: ed }, apparatus: pose });
        const hits = points.map((p, i) => {
          const hit = native
            ? native(p.x, p.y, p.z, sample)
            : classifyHeart(heart, pose, p.x, p.y, p.z, sample);
          const sect = lvotSectionAt(flow, pose, p);
          const blood = hit && sample.tissue === Tissue.Blood && ventricularBlood(sample.structure);
          if (i === 1 && sect) {
            distances.push(-sect.axialCm);
            const fraction =
              (img.phase - a.phaseMarks.ejectionStart) /
              (a.phaseMarks.ejectionEnd - a.phaseMarks.ejectionStart);
            if (fraction >= 0.3 && fraction <= 0.7) midDistances.push(-sect.axialCm);
            if (blood) {
              sampleFlow(flow, tables, pose, img.phase, p.x, p.y, p.z, v, sample.structure);
              const speed = Math.hypot(v.vx, v.vy, v.vz);
              const axial = dot(ray, heartDirToTorso(heart.frame, { x: v.vx, y: v.vy, z: v.vz }));
              if (v.present && speed > 0.05 && axial > 0) {
                const angle = (Math.acos(Math.min(1, axial / speed)) * 180) / Math.PI;
                angles.push(angle);
                if (speed > maxSpeed) {
                  maxSpeed = speed;
                  peakAngle = angle;
                  centreAtPeak = insideLvot(sect, Boolean(flow.lvotObstruction?.dynamic));
                }
              }
            }
          }
          return blood && insideLvot(sect, Boolean(flow.lvotObstruction?.dynamic));
        });
        centreInTract += Number(hits[1]);
        wholeTract += Number(hits.every(Boolean));
        wholeBlood += Number(img.polarGate!.every(ventricularBlood));
        if (img.outletAlongBeamCm !== null) imageDistances.push(img.outletAlongBeamCm);
      }
      const quality = raw.trace?.findings.some((f) => f.level === 'invalid')
        ? 'invalid'
        : raw.trace?.findings.some((f) => f.level === 'warn')
          ? 'warn'
          : raw.trace
            ? 'ok'
            : 'sin VTI';
      const truth = computeGroundTruth(c, tables).lvot.vtiCm;
      // Integrate the axial velocity physically present at the fixed gate over ejection,
      // independently of the saved trace and of its numerical reference.
      let projectedVtiCm: number | null = null;
      if (pw && flow.lvotObstruction?.dynamic) {
        const { ejectionStartS, ejectionEndS } = tables.timings;
        const dt = (ejectionEndS - ejectionStartS) / 96;
        projectedVtiCm = 0;
        const p = points[1]!;
        for (let i = 0; i < 96; i++) {
          const phase = (ejectionStartS + (i + 0.5) * dt) / tables.rrS;
          const pose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
          const native = atlas?.classifier({ motion: { pose, endDiastole: ed }, apparatus: pose });
          const hit = native
            ? native(p.x, p.y, p.z, sample)
            : classifyHeart(heart, pose, p.x, p.y, p.z, sample);
          if (!hit || sample.tissue !== Tissue.Blood || !ventricularBlood(sample.structure)) continue;
          sampleFlow(flow, tables, pose, phase, p.x, p.y, p.z, v, sample.structure);
          const axial = dot(ray, heartDirToTorso(heart.frame, { x: v.vx, y: v.vy, z: v.vz }));
          if (v.present) projectedVtiCm += Math.max(0, axial) * dt * 100;
        }
      }
      rows.push({
        version,
        id,
        anatomy,
        quality,
        pw,
        vtiCm: raw.trace?.value ?? null,
        modelVtiCm: truth,
        projectedVtiCm,
        medianRenderMs: median(
          raw.rows.flatMap((r) => (typeof r.renderFrameMs === 'number' ? [r.renderFrameMs] : [])),
        ),
        frames: ejection.length,
        wholeBlood,
        centreInTract,
        wholeTract,
        centreAtPeak,
        peakAngle,
        medianAngle: median(angles),
        midDistanceCm: median(midDistances),
        imageOutletCm: median(imageDistances),
        distanceRange: distances.length ? [Math.min(...distances), Math.max(...distances)] : null,
        findings: raw.trace?.findings.filter((f) => f.level !== 'ok').map((f) => f.message) ?? [
          raw.notice,
        ],
      });
    }
  }
}
assert.equal(rows.length, cases.length * 2 * series.length);
await mkdir(out, { recursive: true });
await writeFile(join(out, 'comparacion.json'), JSON.stringify(rows, null, 2) + '\n');
const fields = [
  'version',
  'id',
  'anatomy',
  'quality',
  'pw',
  'vtiCm',
  'modelVtiCm',
  'projectedVtiCm',
  'medianRenderMs',
  'frames',
  'wholeBlood',
  'centreInTract',
  'wholeTract',
  'centreAtPeak',
  'peakAngle',
  'midDistanceCm',
  'imageOutletCm',
] as const;
await writeFile(
  join(out, 'comparacion.csv'),
  [
    fields.join(','),
    ...rows.map((r) =>
      fields.map((k) => (typeof r[k] === 'number' ? Number(r[k]).toFixed(3) : (r[k] ?? ''))).join(','),
    ),
  ].join('\n') + '\n',
);
for (const [v] of series)
  for (const a of ['analytic', 'rodero']) {
    const rr = rows.filter((r) => r.version === v && r.anatomy === a);
    console.log(
      v,
      a,
      JSON.stringify({
        pw: rr.filter((r) => r.pw).length,
        trace: rr.filter((r) => r.vtiCm !== null).length,
        adequate: rr.filter((r) => r.quality === 'ok').length,
        atPeak: rr.filter((r) => r.centreAtPeak).length,
        angleMedian: median(rr.flatMap((r) => (r.peakAngle === null ? [] : [r.peakAngle]))),
      }),
    );
  }
