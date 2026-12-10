// Capture in the candidate and baseline trees with the same script. See docs/paso-2/mediciones.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { gunzipSync, gzipSync } from 'node:zlib';
import type { ProbeControl } from '@/simulator/probe/pose';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { cross, dot, normalize, v3 } from '@/core/vec3';
import { biplaneVolume } from '@/education/report';
import { anchorsCached } from '@/simulator/anatomy/anchors';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { ROOT_EXCURSION } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartPose';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { polygonAreaCm2 } from '@/simulator/measurements/autoVolume';
import type { Measurement } from '@/simulator/measurements/types';
import { polarToPixel } from '@/simulator/renderer/scanConvert';
import { canonicalBeam, getViewTarget } from '@/simulator/windows/viewTargets';

const args = process.argv.slice(3);
const plaxPanel = args.includes('--plax-panel');
const cohorts = plaxPanel ? CASE_INPUTS.map(c => ({ id: c.id, views: ['plax'] })) : [
  { id: 'normal-excellent-window', views: ['a4c', 'a2c', 'plax'] },
  { id: 'hfref-severe-mr', views: ['a4c', 'a2c'] },
  { id: 'aortic-stenosis-severe', views: ['plax', 'psax-av'] },
];
// Optionally replay the six control values from an archived acquisition to isolate anatomical changes.
const poseFile = process.env.EKO_MEASUREMENT_POSES;
const reference = poseFile ? JSON.parse(gunzipSync(await readFile(poseFile)).toString()) as {
  cases: Record<string, {probe: ProbeControl}>;
} : null;
const out = resolve(process.argv[2] ?? 'work/measurement-capture');
// Optional scenario keys after the output directory support focused acquisition during tuning.
const requested = new Set(args.filter(arg => arg !== '--plax-panel'));
const sha = (data: Uint8Array) => createHash('sha256').update(data).digest('hex');
const display = { width: 640, height: 480 };
const valves = new Set<number>([Structure.AorticValve, Structure.MitralAnterior, Structure.MitralPosterior, Structure.TricuspidValve]);
const pools = new Set<number>([Structure.LvCavity, Structure.RvCavity, Structure.LaCavity, Structure.RaCavity, Structure.Lvot, Structure.AorticRoot, Structure.AscendingAorta]);
const walls = new Set<number>([Structure.LvWallSeptal, Structure.LvWallLateral, Structure.LvWallAnterior, Structure.LvWallInferior, Structure.LvApex, Structure.RvWall, Structure.LaWall, Structure.RaWall]);
function family(a: number, b: number) {
  if (a === b) return null;
  if ((valves.has(a) && pools.has(b)) || (valves.has(b) && pools.has(a))) return 'valvas';
  if ((a === Structure.AorticRoot || b === Structure.AorticRoot) && !(pools.has(a) && pools.has(b))) return 'aorta';
  if ((pools.has(a) && walls.has(b)) || (pools.has(b) && walls.has(a))) return 'endocardio';
  return null;
}

function profiles(f: SimOutput) {
  const { lines, samples, depthCm, sectorRad } = f.polar;
  const image = new Uint8Array(f.rgba);
  const list = [];
  function bilinear(x: number, y: number) {
    const ix = Math.floor(x), iy = Math.floor(y);
    const idx = 4 * (iy * f.width + ix);
    const a = image[idx]! * (1 - (x - ix)) + image[idx + 4]! * (x - ix);
    const b = image[idx + 4 * f.width]! * (1 - (x - ix)) + image[idx + 4 * f.width + 4]! * (x - ix);
    return a * (1 - (y - iy)) + b * (y - iy);
  }
  for (let l = 2; l < lines - 2; l += 4) {
    const theta = ((l + 0.5) / lines - 0.5) * sectorRad;
    const dx = Math.sin(theta) * (f.sector.invertLR ? -1 : 1), dy = Math.cos(theta);
    for (let s = 1; s < samples; s++) {
      const i = l * samples + s, tissue = family(f.structure[i - 1]!, f.structure[i]!);
      if (!tissue) continue;
      const { x, y } = polarToPixel(f.sector, s / samples * depthCm, theta);
      if (x < 10 || y < 10 || x + 10 >= f.width || y + 10 >= f.height) continue;
      const levels = [];
      // ±8 pixels, radial step 0.5 px, mild tangential averaging to limit the influence of a single speckle.
      for (let j = -16; j <= 16; j++) {
        const px = x + j * 0.5 * dx, py = y + j * 0.5 * dy;
        const intensity = (bilinear(px - dy, py + dx) + 2 * bilinear(px, py) + bilinear(px + dy, py - dx)) / 4;
        levels.push(Math.round(intensity * 100) / 100);
      }
      list.push({ id: [f.frameId, l, s].join('/'), tissue, levels });
    }
  }
  return list;
}

// Same geometric protocol as anatomy/aorticOpening.test. This measures anatomic area independently
// of the grayscale display and its local speckle. It is not a reader's trace or an effective flow area.
function valvePlanimetry(id: string) {
  const { heart, tables, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
  const flow = tables.aorticFlowMlps;
  let peak = 0;
  for (let i = 1; i < flow.length; i++) if (flow[i]! > flow[peak]!) peak = i;
  const phase = (peak + 0.5) / flow.length;
  const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const A = anchorsCached(heart), sample = makeSample();
  const { normal } = canonicalBeam(getViewTarget('psax-av'), heart, thorax);
  const n = normalize(v3(dot(normal, heart.frame.ex), dot(normal, heart.frame.ey), dot(normal, heart.frame.ez)));
  const u = normalize(cross(Math.abs(n.y) < 0.9 ? v3(0, 1, 0) : v3(1, 0, 0), n)), v = cross(n, u);
  const dPhi = 2 * Math.PI / 96, slices = [];
  for (let t = 0.2; t <= pose.valves.aortic.hComm + 0.1; t += 0.025) {
    let area = 0;
    for (let i = 0; i < 96; i++) {
      const phi = (i + 0.5) * dPhi, cosine = Math.cos(phi), sine = Math.sin(phi);
      let r = 0;
      for (; r < 2; r += 0.01) {
        const x = A.avCenter.x + pose.swingX + A.avAxis.x * t + (u.x * cosine + v.x * sine) * r;
        const y = A.avCenter.y + A.avAxis.y * t + (u.y * cosine + v.y * sine) * r;
        const z = A.avCenter.z + pose.zAnn * ROOT_EXCURSION + A.avAxis.z * t + (u.z * cosine + v.z * sine) * r;
        if (classifyHeart(heart, pose, x, y, z, sample) && sample.tissue === Tissue.Valve) break;
      }
      area += 0.5 * r * r * dPhi;
    }
    slices.push({ t, area });
  }
  return { phase, minimumAreaCm2: Math.min(...slices.map(s => s.area)), slices };
}

await mkdir(out, { recursive: true });
const cases: Record<string, unknown> = {}, biplane: Record<string, unknown> = {};
for (const { id, views } of cohorts) for (const formation of ['lattice', 'cole'] as const) {
  const measurements: Measurement[] = [];
  for (const view of views) {
    const key = [id, view, formation].join('__');
    if (requested.size && !requested.has(key)) continue;
    const c = loadCaseById(id);
    const input = baseInput({ modality: '2d', anatomy: 'analytic', quality: 'low', rendererBackend: 'procedural', imageFormation: formation, display, needStructure: true });
    const core = new SimulatorCore(c, input, { fetchAsset: async (path) => Uint8Array.from(await readFile(join('public', path))).buffer });
    try {
      await core.coleReady();
      const control = core.request({ kind: 'canonicalControl', viewId: view });
      assert(control?.kind === 'canonicalControl');
      if (reference) assert(reference.cases[key], 'Missing reference pose for ' + key);
      const probe = reference ? reference.cases[key]!.probe : control.control;
      core.setInput({ ...input, probe });
      const frames = [], rays = [];
      for (let i = 0; i < 38; i++) {
        const f = core.step(0.035);
        assert(f && f.frameId === i + 1 && f.stats.backend === 'procedural' && f.stats.anatomy === 'analítica');
        assert.equal(f.stats.imagen, formation === 'cole' ? 'convolución' : 'red');
        assert.equal(f.structure.length, f.polar.lines * f.polar.samples);
        assert.equal(f.segment.length, f.structure.length);
        assert.deepEqual(f.acquisition?.probe, probe);
        frames.push({ frame: f.frameId, phase: f.phase, timeS: f.timeS, beat: f.beatIndex, sector: f.sector, polar: f.polar,
          geometry: sha(f.structure), segments: sha(f.segment), rgba: sha(new Uint8Array(f.rgba)) });
        if (i % 6 === 0) rays.push(...profiles(f));
        core.recycle(f.rgba);
      }
      let result: unknown = null;
      if (view === 'plax') {
        const response = core.request({ kind: 'autoPlax' });
        assert(response?.kind === 'autoPlax');
        if (response.result.ok) {
          if (!plaxPanel) assert.equal(response.result.calipers.length, 7);
          result = response.result.calipers.map(({ measurementId, valueCm, aPx, bPx, frameId, phase, timeS, sector }) =>
            ({ measurementId, valueCm, aPx, bPx, frameId, phase, timeS, sector }));
        } else {
          assert(plaxPanel, JSON.stringify(response));
          result = { rejected: response.result.reason };
        }
      } else if (view === 'a4c' || view === 'a2c') {
        const response = core.request({ kind: 'autoChamberVolume', chamber: 'lv' });
        assert(response?.kind === 'autoChamberVolume' && response.result.ok, JSON.stringify(response));
        const { edvMl, esvMl, svMl, efPct, ed, es } = response.result;
        const contours = [];
        for (const [bucket, snap] of [['ed', ed], ['es', es]] as const) {
          const measurementId = bucket === 'ed' ? 'lv-edv-simpson' : 'lv-esv-simpson';
          const { frameId, phase, timeS, contourPx, volumeMl, areaCm2, longAxisCm, sector } = snap;
          contours.push({ bucket, frameId, phase, timeS, contourPx, areaCm2, longAxisCm, sector, polygonCm2: polygonAreaCm2(contourPx, sector.pxPerCm) });
          measurements.push({ id: key + bucket, measurementId, kind: 'volume', label: measurementId, value: volumeMl, units: 'mL',
            modality: '2d', createdAt: '2000-01-01T00:00:00Z', frameId, phase, timeS, sourceViewId: view, viewScore: snap.viewScore,
            imageQualityScore: snap.gainScore, userAssisted: true, referenceGuidelineIds: [], geometry: contourPx, captureSector: sector });
        }
        result = { edvMl, esvMl, svMl, efPct, contours };
      }
      cases[key] = { id, view, formation, probe, frames, result };
      await writeFile(join(out, key + '.json.gz'), gzipSync(JSON.stringify(rays)));
      console.log(key, frames.length, rays.length);
    } finally { core.dispose(); }
  }
  if (measurements.length === 4) {
    const ed = biplaneVolume(measurements, 'lv-edv-simpson'), es = biplaneVolume(measurements, 'lv-esv-simpson');
    assert(ed && es);
    biplane[id + '__' + formation] = { ed, es, efPct: (ed.volumeMl - es.volumeMl) / ed.volumeMl * 100 };
  }
}
if (requested.size) assert.equal(Object.keys(cases).length, requested.size, 'Unknown scenario key');
await writeFile(join(out, 'acquisition.json.gz'), gzipSync(JSON.stringify({ cases, biplane, valve: valvePlanimetry('aortic-stenosis-severe') })));
