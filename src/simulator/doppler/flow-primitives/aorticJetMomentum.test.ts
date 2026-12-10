import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { add, cross, dot, normalize, scale, v3 } from '@/core/vec3';
import { aorticCuspTip } from '@/simulator/anatomy/aorticValve';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, ROOT_EXCURSION } from '@/simulator/anatomy/heartModel';
import { loadRoderoVolume } from '@/simulator/anatomy/roderoAsset';
import { volumeHeart } from '@/simulator/anatomy/volumeHeart';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { buildFlowParams, FLOW_MASK_AR_JET, sampleFlow, type FlowSample } from './flowField';
import { sampleRegurgitantJets } from './regurgitantJets';

test('the free AR jet preserves its axial momentum as it entrains blood downstream of its vena contracta', async (t) => {
  const scenario = loadCaseById('aortic-regurgitation-severe');
  const { heart, tables, thorax } = buildCaseModels(scenario, REST_PATIENT);
  const volume = await loadRoderoVolume(async path => Uint8Array.from(await readFile('public/' + path)).buffer);
  const ct = volumeHeart(volume, heart, computeHeartPose(heart, cycleStateAt(tables, 0)));
  const failures: string[] = [];
  for (const anatomy of [undefined, ct]) {
    const flow = buildFlowParams(scenario, heart, tables, thorax, anatomy);
    for (const phase of [0.55, 0.8]) {
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
      const tip = aorticCuspTip(pose.valves.aortic, pose.valves.root, 0).t;
      const native = anatomy?.aorticTipFrame(pose, tip);
      if (anatomy) assert.ok(native);
      const axis = native?.axis ?? flow.avAxis;
      const origin = native
        ? add(native.centre, v3(-pose.swingX, 0, 0))
        : add(add(flow.avCenter, scale(axis, tip)), v3(0, 0, ROOT_EXCURSION * pose.zAnn));
      const a = normalize(cross(axis, v3(0, 1, 0)));
      const b = cross(axis, a);
      const neckSpeed = sampleTable(tables.arFlowMlps, phase) / (100 * flow.arEroCm2);
      const sample: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
      const speed = (x: number, y: number, z: number) => {
        sample.vx = sample.vy = sample.vz = sample.present = sample.dispersion = 0;
        sampleRegurgitantJets(flow, tables, pose, phase, x, y, z, sample, FLOW_MASK_AR_JET);
        return -dot(axis, { x: sample.vx, y: sample.vy, z: sample.vz });
      };
      const neck = add(origin, scale(axis, -0.2));
      const measured = speed(neck.x, neck.y, neck.z);
      assert.ok(Math.abs(measured - neckSpeed) < 1e-5);
      const centre = add(origin, scale(axis, -3));
      const layer = add(centre, scale(a, 0.65));
      speed(layer.x, layer.y, layer.z);
      assert.ok((sample.mixingWidthMps ?? 0) > 0.25);
      assert.ok(sample.mixingWidthMps! < neckSpeed / 2);
      // Reuse the same sample as the production colour loop. Returning to the
      // orifice, a closed source or blood beyond the jet must clear its width.
      for (const [point, at] of [[neck, phase], [layer, 0.2], [add(origin, scale(axis, -6.2)), phase]] as const) {
        sampleFlow(flow, tables, pose, at, point.x + pose.swingX, point.y, point.z, sample);
        assert.equal(sample.mixingWidthMps, 0);
      }
      // The distal taper ends at 5.9 cm. An independent background flow must keep
      // its own spectral width as regurgitant velocity vanishes, including at the cutoff.
      for (const distance of [5.89, 5.95]) {
        const point = add(origin, scale(axis, -distance));
        const background: FlowSample = { vx: 0.35, vy: 0, vz: 0, dispersion: 0.04, present: 1 };
        sampleRegurgitantJets(flow, tables, pose, phase, point.x, point.y, point.z, background, FLOW_MASK_AR_JET);
        assert.equal(background.dispersion, 0.04);
        assert.ok((background.mixingWidthMps ?? 0) < 0.001);
      }
      // Independent quadrature of velocity sampled from the full source over transverse 6 × 6 cm planes.
      // The distal chamber-mixing taper starts at 4.3 cm. The jet bends slightly relative to the fixed planes.
      const distances = [0.2, 1, 1.5, 2, 2.5, 3, 4];
      const sections = distances.map(distance => {
        const c = add(origin, scale(axis, -distance));
        const step = 0.06;
        let sum = 0;
        let weightedU = 0, weightedV = 0, weightedRadiusSquared = 0;
        for (let i = 0; i < 100; i++) {
          const u = (i + 0.5) * step - 3;
          for (let j = 0; j < 100; j++) {
            const v = (j + 0.5) * step - 3;
            const axial = speed(c.x + u * a.x + v * b.x, c.y + u * a.y + v * b.y, c.z + u * a.z + v * b.z);
            const flux = axial * axial * step * step;
            sum += flux;
            weightedU += flux * u;
            weightedV += flux * v;
            weightedRadiusSquared += flux * (u * u + v * v);
          }
        }
        const radius = Math.sqrt(weightedRadiusSquared / sum - (weightedU / sum) ** 2 - (weightedV / sum) ** 2);
        return { flux: sum, radius };
      });
      const ratios = sections.map(s => s.flux / sections[0]!.flux);
      const rmsRadii = sections.map(s => s.radius);
      if (process.env.EKO_JET_MOMENTUM_REPORT)
        t.diagnostic(JSON.stringify({ anatomy: anatomy ? 'rodero' : 'analytic', phase, neckSpeed, measured, distances, ratios, rmsRadii }));
      // Test the near field before transition to the mixed profile. A rigid
      // cylinder has the same RMS radius here even if a bent jet moves its centroid.
      assert.ok(rmsRadii[2]! > 1.025 * rmsRadii[0]!, 'The jet should widen measurably within 1.5 cm of the orifice');
      if (ratios.some(value => Math.abs(value - 1) > 0.05))
        failures.push((anatomy ? 'Rodero' : 'Analytic') + ' phase ' + phase + ': ' + ratios.join(', '));
    }
  }
  assert.deepEqual(failures, []);
});
