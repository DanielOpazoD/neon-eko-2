import assert from 'node:assert/strict';
import { it } from 'node:test';
import { useSimStore } from '@/app/store';
import { baseInput } from '@/simulator/core/baseInput';
import type { AutoPlaxSuccess } from '@/simulator/measurements/autoPlax';
import { compareLvotCuts, widerLvotCut, type LvotCut } from '@/simulator/measurements/lvotSweep';
import { nudgedControl, steerSectorInPlane, type ProbeControl } from '@/simulator/probe/pose';
import { acquireGuidedPlaxSweep, recoverGuidedPlaxRoot } from './guidedPlaxSweep';

function observed(probe: ProbeControl, diameter: number): LvotCut {
  return {probe, acquisitionKey:'estudio', minCm:diameter, maxCm:diameter, lowerRepeatCm:diameter, upperRepeatCm:diameter,
    measuredCm:diameter, beats:2, minRrS:0.8, maxRrS:0.8, cellCm:0.1};
}
function batch(cut: LvotCut): AutoPlaxSuccess {
  return {ok:true, calipers:[], edFrameId:1, midSysFrameId:2, esFrameId:3, edOffset:0, lvotSweep:{status:'single',cut}};
}

it('compares only repeated cuts from the same physical fan, acquisition and RR', () => {
  const centre = observed(baseInput().probe, 2), small = observed(nudgedControl(centre.probe, 4, 0),1.45);
  assert(widerLvotCut(centre, small));
  for (const bad of [{...small, beats:1}, {...small, acquisitionKey:'otro'}, {...small, minRrS:0.54},
    {...small, probe:nudgedControl(centre.probe,4,6)}, {...small, measuredCm:2.0}]) {
    assert.equal(widerLvotCut(centre,bad), false);
  }
  const single = {status:'single' as const,cut:centre};
  const partial = compareLvotCuts(single,[small]);
  assert.equal(partial.status, 'partial');
  assert.equal(compareLvotCuts(partial,[small]).status, 'partial');
  assert.equal(compareLvotCuts(partial,[observed(nudgedControl(centre.probe,-4,0),1.93)]).status, 'compared');
});

it('acquires the far side of a newly found wider cut and returns to its actual probe position', async () => {
  const saved = useSimStore.getState(), base = baseInput().probe;
  try {
    useSimStore.setState({probe:base, frozen:false, patient:baseInput().patient, measurements:[]});
    const angles: number[] = [];
    const acquire = async () => { angles.push(useSimStore.getState().probe.tiltDeg - base.tiltDeg); return true; };
    const preview = async () => {
      const p = useSimStore.getState().probe, delta = p.tiltDeg - base.tiltDeg;
      return batch(observed(p, delta === -4 ? 2.01 : delta === -8 ? 1.89 : 1.4));
    };
    const peers = await acquireGuidedPlaxSweep(batch(observed(base,1.45)),() => true,acquire,preview,() => {});
    assert.deepEqual(angles,[-4,4,-8,-4]);
    assert.equal(peers?.length,4);
    assert.equal(useSimStore.getState().measurements.length,0);
  } finally { useSimStore.setState(saved); }
});

it('leaves the learner in control when they move the probe during a guided fan', async () => {
  const saved = useSimStore.getState(), base = baseInput().probe;
  try {
    useSimStore.setState({probe:base, frozen:false, patient:baseInput().patient, measurements:[]});
    const acquire = async () => { useSimStore.getState().setProbe({rockDeg:base.rockDeg+7}); return true; };
    const peers = await acquireGuidedPlaxSweep(batch(observed(base,2)), () => true, acquire,
      async () => { throw Error('No se debe medir tras una maniobra del usuario'); }, () => {});
    assert.equal(peers,null);
    assert.equal(useSimStore.getState().probe.rockDeg, base.rockDeg+7);
    assert.equal(useSimStore.getState().measurements.length,0);
  } finally { useSimStore.setState(saved); }
});

it('keeps a complete sinus from an electronically steered PLAX acquisition', async () => {
  const saved = useSimStore.getState();
  const p = baseInput().probe;
  const first = { ...batch(observed(p, 2)), aorticRootClipped: true, aorticRootClipSide: 1 as const };
  const caliper = { measurementId: 'aortic-root' } as AutoPlaxSuccess['calipers'][number];
  const recovered = { ...batch(observed(p, 2)), calipers: [caliper] };
  try {
    useSimStore.setState({ probe: p, frozen: false, patient: baseInput().patient, settings: { ...saved.settings, sectorDeg: 100 } });
    let acquired = false;
    const result = await recoverGuidedPlaxRoot(first, () => true, async () => {
      acquired = true;
      assert.deepEqual(useSimStore.getState().probe, steerSectorInPlane(p, 14));
      return true;
    }, async () => recovered, () => {});
    assert.equal(acquired, true);
    assert.equal(result, recovered);
    assert.deepEqual(useSimStore.getState().probe, steerSectorInPlane(p, 14));
  } finally {
    useSimStore.setState(saved);
  }
});

it('restores the original PLAX acquisition if steering loses a previously measured structure', async () => {
  const saved = useSimStore.getState();
  const p = baseInput().probe;
  const root = { measurementId: 'aortic-root' } as AutoPlaxSuccess['calipers'][number];
  const la = { measurementId: 'la-ap' } as AutoPlaxSuccess['calipers'][number];
  const first = {
    ...batch(observed(p, 2)), aorticRootClipped: true, aorticRootClipSide: -1 as const, calipers: [la],
  };
  try {
    useSimStore.setState({ probe: p, frozen: false, patient: baseInput().patient, settings: { ...saved.settings, sectorDeg: 100 } });
    const acquired: ProbeControl[] = [];
    const result = await recoverGuidedPlaxRoot(first, () => true, async () => {
      acquired.push(useSimStore.getState().probe);
      return true;
    }, async () => acquired.length === 1 ? { ...first, calipers: [root] } : first, () => {});
    assert.deepEqual(acquired, [steerSectorInPlane(p, -14), p]);
    assert.equal(result, first);
  } finally {
    useSimStore.setState(saved);
  }
});

it('counts the PLAX the sweep and the root framing tilt to as the app\'s, when the learner was already on PLAX', async () => {
  // the fast path: no PLAX preset ran, so only the sweep can mark the view; its +4° plane reached PLAX 85–88 by hand
  const saved = useSimStore.getState(), base = baseInput().probe;
  try {
    for (const run of ['sweep', 'root'] as const) {
      useSimStore.setState({ probe: base, frozen: false, patient: baseInput().patient, measurements: [], presetViews: [],
        handViewProgress: { plax: 70 }, viewProgress: { plax: 70 }, openingView: null, freedPresetPose: null,
        settings: { ...saved.settings, sectorDeg: 100 } });
      // what App.tsx does with each analysed frame
      const acquire = async () => {
        const s = useSimStore.getState();
        s.recordViewScore('plax', 88, s.probe);
        return true;
      };
      if (run === 'sweep') {
        const preview = async () => batch(observed(useSimStore.getState().probe, 2));
        assert.ok(await acquireGuidedPlaxSweep(batch(observed(base, 2)), () => true, acquire, preview, () => {}));
      } else {
        const first = { ...batch(observed(base, 2)), aorticRootClipped: true, aorticRootClipSide: 1 as const };
        await recoverGuidedPlaxRoot(first, () => true, acquire, async () => first, () => {});
      }
      const s = useSimStore.getState();
      assert.deepEqual(s.presetViews, ['plax'], run);
      assert.equal(s.handViewProgress.plax, 70, run);
    }
  } finally {
    useSimStore.setState(saved);
  }
});
