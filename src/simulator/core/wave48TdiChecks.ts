import assert from 'node:assert/strict';
import type { TestContext } from 'node:test';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore } from '@/app/store';
import { listCases, loadCaseById } from '@/cases';
import { add, scale } from '@/core/vec3';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { mitralAnnulusDistance } from '@/simulator/anatomy/mitralValve';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { tdiAnchor, tdiOffset } from '@/simulator/doppler/spectral/tdiTracking';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { runAutoStripMeasure } from '@/ui/display/autoMeasurementRunners';
import { baseInput } from './baseInput';
import { SimulatorCore } from './simulatorCore';

export async function runTdiChecks(t: TestContext) {
  const original = useSimStore.getState();
  const originalHud = useHudStore.getState().hud;
  const send = frameBus.request;
  try {
    for (const { id } of listCases()) {
      const c = loadCaseById(id);
      const core = new SimulatorCore(c, baseInput());
      try {
        core.step(0.025, false);
        let sessionEpoch = 0;
        for (const viewId of ['a4c', 'rv-focused'] as const) {
          const aim = core.request({ kind: 'canonicalControl', viewId });
          assert.ok(aim?.kind === 'canonicalControl', id);
          const probe = aim.control;
          core.setInput(baseInput({ probe, sessionEpoch: ++sessionEpoch }));
          core.step(0.025, false);
          const { heart, thorax, tables } = core.models;
          const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
          const beam = beamFrameFromPose(poseFromControl(thorax, probe));
          const sites = viewId === 'a4c' ? (['septal', 'lateral'] as const) : (['rv'] as const);
          for (const site of sites) {
            const rv = site === 'rv';
            const label = id + ' ' + site;
            const preset: typeof aim.rvTdi = rv ? aim.rvTdi : aim.a4cTdi?.[site];
            assert.ok(preset, label);
            const target = rv ? 'rv-s-prime' : site === 'septal' ? 'tdi-septal' : 'tdi-lateral';
            const guided = core.request({ kind: 'autoDopplerTarget', target });
            assert.ok(guided?.kind === 'autoDopplerTarget' && guided.result.ok, label);
            const { rCm, thetaRad, gateLengthCm } = guided.result;
            assert.equal(gateLengthCm, 0.5);
            assert.equal(rCm, preset.gateDepthCm, label);
            assert.equal(thetaRad, preset.cursorThetaRad, label);
            const dir = add(scale(beam.forward, Math.cos(thetaRad)), scale(beam.lateral, Math.sin(thetaRad)));
            const p = torsoToHeart(heart.frame, add(beam.origin, scale(dir, rCm)));
            const sample = makeSample();
            const wall = rv
              ? Structure.RvWall
              : site === 'septal'
                ? Structure.LvWallSeptal
                : Structure.LvWallLateral;
            assert.ok(classifyHeart(heart, ed, p.x, p.y, p.z, sample), label);
            assert.equal(sample.structure, wall, label);
            if (!rv) {
              assert.ok(mitralAnnulusDistance(p.x, p.y, p.z, ed.valves.mitral, 0) <= 1, label);
              const anchor = tdiAnchor(heart, tables, beam.origin, dir, rCm);
              assert.ok(anchor, label);
              const { ejectionStartS, ejectionEndS, mitralOpenS, eAccelS } = tables.timings;
              for (const time of [(ejectionStartS + ejectionEndS) / 2, mitralOpenS + eAccelS]) {
                const pose = computeHeartPose(heart, cycleStateAt(tables, time / tables.rrS));
                const depth = rCm + tdiOffset(anchor, pose);
                const hit = [-0.2, 0, 0.2].some((offset) => {
                  const point = torsoToHeart(heart.frame, add(beam.origin, scale(dir, depth + offset)));
                  return classifyHeart(heart, pose, point.x, point.y, point.z, sample) && sample.structure === wall;
                });
                assert.ok(hit, label + ' lost the wall at ' + time + ' s');
              }
              if (id !== 'pericardial-effusion-tamponade' || site !== 'lateral') continue;
            }

            const inp = baseInput({
              probe,
              modality: 'tdi',
              ...preset,
              sessionEpoch,
              display: { width: 480, height: 380 },
            });
            core.setInput(inp);
            const hud = core.step(0.1)!;
            assert.equal(hud.gate?.peakFlowStructure, wall, label);
            if (rv) {
              const angle = hud.gate?.flowAngleDeg;
              assert.ok(angle != null && angle < 20, label + ' ' + angle + '°');
            } else {
              const systole = core.step(0.1)!.gate!;
              assert.ok(systole.trackedDepthCm! < rCm - 0.25, label);
              assert.equal(systole.structure, wall, label);
            }
            for (let i = rv ? 1 : 2; i < 16; i++) core.step(0.1, false, { render2d: false });
            const measure = rv ? 'rv-s-prime' : 'tdi-e-prime';
            const result = core.request({ kind: 'autoMeasureStrip', target: measure });
            assert.ok(
              result?.kind === 'autoMeasureStrip' && result.result.ok && result.result.target === measure,
              label,
            );
            const speed =
              100 *
              (result.result.target === 'rv-s-prime'
                ? result.result.sPrime.velocityMps
                : -result.result.ePrime.velocityMps);
            const expected = rv ? c.physiology.sPrimeTricuspidCmps : c.physiology.ePrimeLateralCmps;
            t.diagnostic(`${label} ${hud.gate?.flowAngleDeg?.toFixed(2)}° · ${speed.toFixed(2)} cm/s`);
            assert.ok(Math.abs(speed / expected - 1) <= 0.1, label + ' ' + speed + ' cm/s');
            if (id === 'aortic-regurgitation-severe') assert.ok(speed >= 11.5, label);

            if (id === 'pericardial-effusion-tamponade') {
              core.setInput({ ...inp, frozen: true });
              const frozen = core.step(0.025)!;
              frameBus.request = async (req) => core.request(req);
              useSimStore.setState({
                caseId: id,
                sessionEpoch: frozen.acquisition!.sessionEpoch,
                mode: 'sandbox',
                modality: 'tdi',
                frozen: true,
                measurements: [],
              });
              useHudStore.getState().setHud(frozen);
              const saved = await runAutoStripMeasure(measure, { tdiSite: 'lateral' });
              assert.ok(saved.ok, JSON.stringify(saved));
              const record = useSimStore.getState().measurements.at(-1);
              assert.equal(record?.measurementId, rv ? 'rv-s-prime' : 'e-prime-lateral');
              assert.equal(record?.derived?.gradientMmHg, undefined);
            }
          }
        }
      } finally {
        core.dispose();
      }
    }
  } finally {
    frameBus.request = send;
    useSimStore.setState(original, true);
    useHudStore.getState().setHud(originalHud);
  }
}
