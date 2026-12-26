import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl, type ProbeControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type Scene } from './types';

export function median(values: number[]): number {
  assert.ok(values.length, 'empty calcific shadow mask');
  const sorted = [...values].sort((a, b) => a - b);
  const mid = (sorted.length - 1) / 2;
  return (sorted[Math.floor(mid)]! + sorted[Math.ceil(mid)]!) / 2;
}

/** Matched acquisition. Only the target's mineral excess is disabled in the counterfactual. */
export function calcificShadowControl(
  caseId: string,
  viewId: string,
  phase: number,
  maneuver: Partial<Pick<ProbeControl, 'tiltDeg' | 'rotationDeg' | 'rockDeg'>> = {},
  harmonics = DEFAULT_ACQUISITION.harmonics,
) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const control = canonicalControl(getViewTarget(viewId)!, heart, thorax);
  const beam = beamFrameFromPose(poseFromControl(thorax, {
    ...control,
    tiltDeg: control.tiltDeg + (maneuver.tiltDeg ?? 0),
    rotationDeg: control.rotationDeg + (maneuver.rotationDeg ?? 0),
    rockDeg: control.rockDeg + (maneuver.rockDeg ?? 0),
  }));
  const acq = { ...DEFAULT_ACQUISITION, harmonics, persistence: 0 };
  const spec = polarSpecFor(acq, 'high');
  const scene = { heart, heartPose, thorax, physics: scenePhysicsFor(c, acq) };
  const mac = caseId === 'hfpef-concentric-lvh';
  const ms = caseId === 'mitral-stenosis-severe';
  const target = (id: number) => mac ? id === Structure.MitralAnnulus
    : ms ? id === Structure.MitralAnterior || id === Structure.MitralPosterior
    : id === Structure.AorticValve;

  function render(testHeartClassifier?: Scene['testHeartClassifier']) {
    const frame = allocPolarFrame(spec);
    new ProceduralSliceRenderer().render({ ...scene, testHeartClassifier }, beam, spec, 0, frame);
    const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(frame, acq, createConsoleState(c.seed), u8);
    return { frame, u8 };
  }
  const on = render();
  const off = render((x, y, z, sample) => {
    const ok = classifyHeart(heart, heartPose, x, y, z, sample);
    if (ok && target(sample.structure)) {
      if (mac && sample.mineralFraction > 0) {
        const mv = heartPose.valves.mitral;
        assert.ok((x - mv.cx) * mv.ux + (y - mv.cy) * mv.uy < 0, 'MAC reached the anterior curtain');
      }
      sample.mineralFraction = 0;
    }
    return ok;
  });
  assert.deepEqual(on.frame.structure, off.frame.structure);
  assert.deepEqual(on.frame.tissue, off.frame.tissue);

  const classify = sceneClassifier(scene);
  const s = makeSample();
  const rays: { li: number; start: number; last: number; n: number; deltaDb: number }[] = [];
  const cells: { i: number; li: number; deltaDb: number }[] = [];
  const targetGray: number[] = [];
  const dr = spec.depthCm / spec.samples;
  for (let li = 0; li < spec.lines; li++) {
    const base = li * spec.samples;
    const theta = -spec.sectorRad / 2 + spec.sectorRad * (li + 0.5) / spec.lines;
    const ct = Math.cos(theta), sn = Math.sin(theta);
    const dx = beam.forward.x * ct + beam.lateral.x * sn;
    const dy = beam.forward.y * ct + beam.lateral.y * sn;
    const dz = beam.forward.z * ct + beam.lateral.z * sn;
    let start = -1, last = -1, n = 0, end = spec.samples;
    // Use every aortic cusp intersection, including the identical healthy control.
    // In MS and MAC, the deposit covers only part of the leaflets or annulus.
    let eligible = !ms && !mac;
    for (let j = 0; j < spec.samples; j++) {
      const i = base + j;
      const t = on.frame.tissue[i]!, st = on.frame.structure[i]!;
      if (t === Tissue.None || t === Tissue.Lung || t === Tissue.Bone || t === Tissue.Cartilage ||
          t === Tissue.Spine || st === Structure.None || st === Structure.Lung ||
          st === Structure.Rib || st === Structure.Sternum || st === Structure.Spine) {
        end = j;
        break;
      }
      if (!target(st)) continue;
      if (ms || mac) {
        const r = (j + 0.5) * dr;
        classify(beam.origin.x + dx * r, beam.origin.y + dy * r, beam.origin.z + dz * r, s);
        assert.equal(s.structure, st);
        if (mac && s.mineralFraction === 0) continue;
        if (s.mineralFraction > 0) eligible = true;
      }
      if (start < 0) start = j;
      last = j;
      n++;
      targetGray.push(on.u8[i]!);
    }
    if (!eligible || last < 0) continue;
    // First obstacle terminates the path. Equal weight per ray even when the distal 2 cm is clipped.
    const losses: number[] = [];
    for (let j = last + Math.ceil(0.5 / dr); j < end && (j - last) * dr <= 2.5; j++) {
      const i = base + j;
      const deltaDb = 20 * Math.log10(off.frame.transmission[i]! / on.frame.transmission[i]!);
      losses.push(deltaDb);
      cells.push({ i, li, deltaDb });
    }
    if (losses.length) rays.push({ li, start, last, n, deltaDb: median(losses) });
  }
  return { on, off, spec, rays, cells, targetGray, medianDb: median(rays.map(r => r.deltaDb)) };
}
