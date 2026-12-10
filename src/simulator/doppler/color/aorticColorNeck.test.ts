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
import { buildFlowParams, sampleFlow } from '../flow-primitives/flowField';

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
