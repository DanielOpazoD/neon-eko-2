import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { loadCaseById } from '@/cases';
import { aorticCuspTip } from '@/simulator/anatomy/aorticValve';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { loadRoderoVolume } from '@/simulator/anatomy/roderoAsset';
import { makeSample, Tissue } from '@/simulator/anatomy/tissue';
import { volumeHeart } from '@/simulator/anatomy/volumeHeart';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { dot, scale, sub } from '@/core/vec3';
import { heartDirToTorso, heartToTorso } from '@/simulator/anatomy/heartFrame';
import { baseInput } from '@/simulator/core/baseInput';
import type { CineBuffer } from '@/simulator/core/cineBuffer';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { buildFlowParams, sampleFlow } from '../flow-primitives/flowField';
import { aorticRegurgitantFrame } from '../flow-primitives/regurgitantJets';
import { colorBoxForView } from './colorDoppler';

test('severe AR reaches the receiving side of the native cusp tips at the end of diastole', async () => {
  const c = loadCaseById('aortic-regurgitation-severe');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const volume = await loadRoderoVolume(
    async (name) => Uint8Array.from(await readFile(join('public', name))).buffer,
  );
  const atlas = volumeHeart(volume, heart, ed);
  const flow = buildFlowParams(c, heart, tables, thorax, atlas);
  const off = { ...flow, enabled: { ...flow.enabled, 'ar-jet': false } };
  // At ED the material map is the identity. Start from the CT hinge and the actual
  // cusp profile, independently of the flow's registration and of any probe plane.
  const warp = atlas.aorticWarp(ed);
  assert.ok(warp);
  const scale = Math.hypot(warp.m[0]!, warp.m[1]!, warp.m[2]!);
  const height = aorticCuspTip(ed.valves.aortic, ed.valves.root, 0).t;
  const native = atlas.classifier({ apparatus: ed, motion: { pose: ed, endDiastole: ed } });
  for (const distance of [0.1, 0.25]) {
    const [x, y, z] = warp.centre.map((v, i) => v + warp.axis[i]! * (height / scale - distance)) as [
      number,
      number,
      number,
    ];
    const tissue = makeSample();
    native(x, y, z, tissue);
    assert.equal(tissue.tissue, Tissue.Blood);
    // Holding tissue still isolates switch-off of the local flow from valve motion.
    for (const phase of [0, 0.28]) {
      const velocities = [flow, off].map((params) => {
        const out = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
        sampleFlow(params, tables, ed, phase, x, y, z, out, tissue.structure);
        return out;
      });
      const [a, b] = velocities;
      const towardLv = -(
        (a!.vx - b!.vx) * warp.axis[0] +
        (a!.vy - b!.vy) * warp.axis[1] +
        (a!.vz - b!.vz) * warp.axis[2]
      );
      const expected = sampleTable(tables.arFlowMlps, phase) / (100 * flow.arEroCm2);
      assert.ok(
        Math.abs(towardLv - expected) < 0.03,
        `${distance} cm, phase ${phase}: ${towardLv} vs ${expected} m/s`,
      );
    }
  }
});

test('PLAX colour shows the AR neck within the 20 % its vena contracta is scored with', () => {
  const c = loadCaseById('aortic-regurgitation-severe');
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const truth = computeGroundTruth(c).regurgitation.ar!.expectedVenaContractaCm!;
  const base = baseInput();
  const box = colorBoxForView('plax', base.settings.depthCm, (base.settings.sectorDeg * Math.PI) / 180);
  const core = new SimulatorCore(
    c,
    baseInput({
      modality: 'color',
      probe: canonicalControl(getViewTarget('plax'), heart, thorax),
      display: { width: 480, height: 380 },
      color: { ...base.color, ...box },
    }),
  );
  const cine = (core as unknown as { cine: CineBuffer }).cine;
  const median = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1]!;
  const widths: number[] = [];
  let last = -1;
  // Sample ~6 beats at low tier (~12 high-flow diastolic frames) so single-pixel 1 mm grid flips do not skew the median.
  for (let i = 0; i < 260; i++) {
    core.step(0.025);
    const f = cine.newest;
    if (i < 8 || !f?.colorVel || f.frameId === last) continue;
    last = f.frameId;
    const flow = f.tables.arFlowMlps;
    const jet = aorticRegurgitantFrame(f.flow, f.scene.heartPose);
    // the frames where the jet carries at least 60 % of its peak flow
    if (!jet || sampleTable(flow, f.phase) < 0.6 * Math.max(...flow)) continue;
    const { beam: b, spec } = f;
    const centre = heartToTorso(f.scene.heart.frame, { ...jet.centre, x: jet.centre.x + f.scene.heartPose.swingX });
    const p = sub(centre, b.origin);
    const d = heartDirToTorso(f.scene.heart.frame, scale(jet.axis, -1));
    const len = Math.hypot(dot(d, b.lateral), dot(d, b.forward));
    const dl = dot(d, b.lateral) / len, df = dot(d, b.forward) / len;
    const coloured = (lat: number, fwd: number) => {
      const li = Math.floor((Math.atan2(lat, fwd) / spec.sectorRad + 0.5) * spec.lines);
      const si = Math.floor((Math.hypot(lat, fwd) / spec.depthCm) * spec.samples);
      return li >= 0 && li < spec.lines && si >= 0 && si < spec.samples &&
        Number.isFinite(f.colorVel![li * spec.samples + si]);
    };
    // the colour run across the jet 1–4 mm past the cusp tips, bridging single-sample gaps
    const across: number[] = [];
    for (let a = 0.1; a <= 0.401; a += 0.05) {
      const lat = dot(p, b.lateral) + dl * a, fwd = dot(p, b.forward) + df * a;
      if (!coloured(lat, fwd)) continue;
      let w = 0.01;
      for (const s of [-1, 1])
        for (let x = 0.01; x < 2; x += 0.01) {
          const at = (e: number) => coloured(lat - s * df * e, fwd + s * dl * e);
          if (!at(x) && !at(x + 0.03)) break;
          w += 0.01;
        }
      across.push(w);
    }
    if (across.length >= 3) widths.push(median(across));
  }
  core.dispose();
  // 0.70 against 0.77 cm at the low tier (0.70–0.76 over the tiers)
  assert.ok(widths.length >= 4, `${widths.length} frames with a neck`);
  const w = median(widths);
  assert.ok(Math.abs(w - truth) / truth <= 0.2, `neck ${w.toFixed(2)} cm against ${truth.toFixed(2)} cm`);
});
