import assert from 'node:assert/strict';
import { after, describe, it } from 'node:test';
import { evaluateCapture } from '@/app/measurementCapture';
import { loadCaseById } from '@/cases';
import type { CaseDefinition } from '@/cases/schema';
import { makeAfTestCase } from '@/cases/testFixtures';
import { evaluateTechnique } from '@/education/technique';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, heartAnchors } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { buildBeatTables, cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import {
  buildFlowParams,
  prepareClutterContext,
  sampleClutterAxialVelocity,
  sampleFlow,
  sampleTissueVelocity,
} from '@/simulator/doppler/flow-primitives/flowField';
import {
  spectralDefaultsFor,
  SPECTRAL_BINS,
} from '@/simulator/doppler/spectral/spectrum';
import { CineBuffer, type CineFrame } from '@/simulator/core/cineBuffer';
import { routeSimRequest, type RequestRouterCtx } from '@/simulator/core/requestRouter';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { scaleForRange } from './autoScale';
import { handleStripRequest, type StripRequestState } from './stripRequestHandler';
import { valveClickSignal } from '@/simulator/doppler/spectral/valveClicks';
import { MEASUREMENT_SPECS } from '@/simulator/measurements/protocol';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

function coreAtView(caseOrId: string | CaseDefinition, viewId: string) {
  const c = typeof caseOrId === 'string' ? loadCaseById(caseOrId) : caseOrId;
  const base: SimInput = {
    ...baseInput(),
    modality: '2d',
    quality: 'low',
    rendererBackend: 'procedural',
    display: { width: 480, height: 380 },
  };
  const core = new SimulatorCore(c, base);
  const { heart, thorax } = core.models;
  const ctrl = canonicalControl(getViewTarget(viewId), heart, thorax);
  const inp: SimInput = { ...base, probe: ctrl };
  core.setInput(inp);
  return { core, inp, truth: core.truth };
}

function specById(id: string) {
  const spec = MEASUREMENT_SPECS.find((m) => m.id === id);
  assert.ok(spec, `missing spec ${id}`);
  return spec;
}

describe('Pure strip-signal auto-measurements (Mitral E/A/TD, TDI e′, TR Vmax, M-mode TAPSE)', () => {
  // Strictly read-only 2D cine scouts: never switch modality, never present, never freeze, never mutate probe.
  // Used exclusively for pure-2D queries (`autoDopplerTarget`, `trWindow`, and 2D `wrong-modality` rejection).
  const scoutPool = new Map<string, ReturnType<typeof coreAtView>>();
  function scout2d(caseId: string, viewId: string, steps = 18) {
    const key = `${caseId}|${viewId}|${steps}`;
    let entry = scoutPool.get(key);
    if (!entry) {
      entry = coreAtView(caseId, viewId);
      for (let i = 0; i < steps; i++) entry.core.step(0.05, false);
      scoutPool.set(key, entry);
    }
    return entry;
  }

  let cachedPhApicalTr: {
    aligned: SimInput;
    truth: ReturnType<typeof coreAtView>['truth'];
    gate: { thetaRad: number; rCm: number };
  } | null = null;
  function getPhApicalTr() {
    if (!cachedPhApicalTr) {
      const scout = scout2d('pulmonary-hypertension-rv', 'a4c', 18);
      const aim = scout.core.request({ kind: 'trWindow', window: 'apical' });
      assert.ok(aim?.kind === 'trWindow');
      const aligned: SimInput = { ...scout.inp, probe: aim.aim.control };
      const { core, truth } = coreAtView('pulmonary-hypertension-rv', 'a4c');
      try {
        core.setInput(aligned);
        for (let i = 0; i < 20; i++) core.step(0.05, false);
        core.step(0.1, false);
        const gate = core.request({ kind: 'autoDopplerTarget', target: 'tr-cw' });
        assert.ok(gate?.kind === 'autoDopplerTarget' && gate.result.ok, 'apical ' + JSON.stringify(gate));
        cachedPhApicalTr = {
          aligned,
          truth,
          gate: { thetaRad: gate.result.thetaRad, rCm: gate.result.rCm },
        };
      } finally {
        core.dispose();
      }
    }
    return cachedPhApicalTr;
  }

  after(() => {
    for (const { core } of scoutPool.values()) core.dispose();
    scoutPool.clear();
  });

  it('traces the entire CW mitral filling with either polarity and withholds both mitral results on AR', () => {
    for (const [id, view, target] of [
      ['mitral-stenosis-severe','a4c','mitral-cw'], ['aortic-regurgitation-severe','a3c','av-cw'],
    ] as const) {
      const useScout = id === 'mitral-stenosis-severe';
      const {core, inp} = coreAtView(id, view);
      try {
        const aimSource = useScout ? scout2d(id, view, 20).core : core;
        if (!useScout) for (let i=0;i<20;i++) core.step(0.05,false);
        const aim=aimSource.request({kind:'autoDopplerTarget',target});
        assert(aim?.kind==='autoDopplerTarget' && aim.result.ok);
        const base={...inp,modality:'cw' as const,cursorThetaRad:aim.result.thetaRad,gateDepthCm:aim.result.rCm};
        for (const invert of [false,true]) {
          core.setInput({...base,spectral:{...spectralDefaultsFor('cw'),invert,scaleMps:4.5,
            baselineShiftMps:invert?-1.25:1.25}});
          core.step(0.05,false,{render2d:false});
          const partial=core.request({kind:'autoMeasureStrip',target:'mitral-mean-gradient'});
          assert(partial?.kind==='autoMeasureStrip' && !partial.result.ok);
          for (let i=0;i<25;i++) core.step(0.10,false,{render2d:false});
          const ar = core.request({ kind: 'autoMeasureStrip', target: 'ar-pht' });
          assert(ar?.kind === 'autoMeasureStrip');
          if (target === 'av-cw') {
            assert(ar.result.ok && ar.result.target === 'ar-pht' && ar.result.pht, JSON.stringify(ar.result));
            assert.equal(ar.result.vmax.velocityMps > 0, !invert);
          } else {
            assert(!ar.result.ok && ar.result.reason === 'unconfirmed-aortic-regurgitation', JSON.stringify(ar.result));
          }
          const res=core.request({kind:'autoMeasureStrip',target:'mitral-mean-gradient'});
          assert(res?.kind==='autoMeasureStrip');
          if(target==='av-cw') {
            assert(!res.result.ok && res.result.reason==='aortic-regurgitation');
            const pht=core.request({kind:'autoMeasureStrip',target:'mitral-pht'});
            assert(pht?.kind==='autoMeasureStrip' && !pht.result.ok && pht.result.reason==='aortic-regurgitation');
          } else {
            const m=res.result;
            assert(m.ok && m.target==='mitral-mean-gradient');
            assert(m.velocitiesMps.every(v=>invert?v<=0:v>=0));
            assert(m.meanGradientMmHg>8 && m.meanGradientMmHg<13);
            assert(m.fillingTimeS>0.25 && m.fillingTimeS<0.6 && m.rrS>0.7 && m.rrS<0.95);
            assert(m.velocitiesMps.length>35);
          }
        }
      } finally {core.dispose();}
    }
  });

  it('measures Mitral E, A, and DT on sinus rhythm and omits A wave cleanly in Atrial Fibrillation', () => {
    // 1. Sinus rhythm (normal): detects E, A, and DT cleanly
    {
      const tgt = scout2d('normal-excellent-window', 'a4c').core.request({
        kind: 'autoDopplerTarget',
        target: 'mitral-inflow',
      });
      assert.equal(tgt?.kind, 'autoDopplerTarget');
      assert.equal(tgt.result.ok, true);
      if (!tgt.result.ok) return;

      const { core, inp, truth } = coreAtView('normal-excellent-window', 'a4c');
      try {
        const pwInp: SimInput = {
          ...inp,
          modality: 'pw',
          cursorThetaRad: tgt.result.thetaRad,
          gateDepthCm: tgt.result.rCm,
          spectral: {
            ...spectralDefaultsFor('pw'),
            baselineShiftMps: tgt.result.recommendedBaselineShiftMps ?? 0.25,
          },
        };
        core.setInput(pwInp);
        for (let i = 0; i < 23; i++) core.step(0.10, false, { render2d: false });
        let out = core.step(0.05, true);
        assert.ok(out);

        core.setInput({ ...pwInp, frozen: true });
        out = core.step(0.05);
        assert.ok(out);

        const res = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
        assert.equal(res?.kind, 'autoMeasureStrip');
        assert.equal(
          res.result.ok,
          true,
          `normal mitral-inflow should succeed: ${res.result.ok ? '' : res.result.message}`,
        );
        if (!res.result.ok || res.result.target !== 'mitral-inflow') return;

        const eErr = Math.abs(Math.abs(res.result.e.velocityMps) - truth.mitral.ePeakMps) / truth.mitral.ePeakMps;
        assert.ok(
          eErr < 0.2,
          `normal mitral E ${Math.abs(res.result.e.velocityMps).toFixed(2)} vs truth ${truth.mitral.ePeakMps.toFixed(2)}`,
        );
        assert.ok(res.result.a, 'sinus rhythm should detect A wave');
        const aErr =
          Math.abs(Math.abs(res.result.a!.velocityMps) - truth.mitral.aPeakMps!) /
          truth.mitral.aPeakMps!;
        assert.ok(
          aErr < 0.25,
          `normal mitral A ${Math.abs(res.result.a!.velocityMps).toFixed(2)} vs truth ${truth.mitral.aPeakMps!.toFixed(2)}`,
        );
        assert.ok(res.result.dt, 'should compute E-wave deceleration time');
        assert.ok(
          res.result.dt!.dtMs > 110 && res.result.dt!.dtMs < 320,
          `normal mitral DT plausible (${res.result.dt!.dtMs.toFixed(0)} ms vs truth ${truth.mitral.decelerationTimeMs} ms)`,
        );
      } finally {
        core.dispose();
      }
    }

    // 2. Atrial fibrillation: detects E wave, and omits A wave strictly from signal (no phantom A wave!)
    {
      const { core, inp, truth } = coreAtView(makeAfTestCase(), 'a4c');
      try {
        for (let i = 0; i < 18; i++) core.step(0.05, false);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
        assert.equal(tgt?.kind, 'autoDopplerTarget');
        assert.equal(tgt.result.ok, true);
        if (!tgt.result.ok) return;

        const pwInp: SimInput = {
          ...inp,
          modality: 'pw',
          cursorThetaRad: tgt.result.thetaRad,
          gateDepthCm: tgt.result.rCm,
          spectral: {
            ...spectralDefaultsFor('pw'),
            scaleMps: 1.5,
            baselineShiftMps: 0.35,
          },
        };
        core.setInput(pwInp);
        for (let i = 0; i < 24; i++) core.step(0.10, false, { render2d: false });
        core.step(0.10, true);
        core.setInput({ ...pwInp, frozen: true });
        core.step(0.05);

        const res = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
        assert.equal(res?.kind, 'autoMeasureStrip');
        assert.equal(
          res.result.ok,
          true,
          `AF mitral-inflow should succeed: ${res.result.ok ? '' : res.result.message}`,
        );
        if (!res.result.ok || res.result.target !== 'mitral-inflow') return;
        const eErr = Math.abs(Math.abs(res.result.e.velocityMps) - truth.mitral.ePeakMps) / truth.mitral.ePeakMps;
        assert.ok(
          eErr < 0.25,
          `AF mitral E ${Math.abs(res.result.e.velocityMps).toFixed(2)} vs truth ${truth.mitral.ePeakMps.toFixed(2)}`,
        );
        assert.equal(res.result.a, null, 'Atrial fibrillation must not emit a phantom A wave');
      } finally {
        core.dispose();
      }
    }
  });

  it('reads the short DT of the restrictive HFrEF inflow: the slope ends at A onset', () => {
    // at 88 bpm the A wave starts 70 ms after the E peak, with E still at half its peak: fitting through the fused A
    // plateau read 189–218 ms (not restrictive). Timing pinned (47 steps, 100 mm/s → 151 ms): over freeze times the
    // reading spans 132–165 ms. The A wave is found only at some timings, so it is not asserted here.
    const tgt = scout2d('hfref-severe-mr', 'a4c').core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
    assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
    const { core, inp, truth } = coreAtView('hfref-severe-mr', 'a4c');
    try {
      const pwInp: SimInput = {
        ...inp,
        modality: 'pw',
        cursorThetaRad: tgt.result.thetaRad,
        gateDepthCm: tgt.result.rCm,
        spectral: {
          ...spectralDefaultsFor('pw'),
          baselineShiftMps: tgt.result.recommendedBaselineShiftMps ?? 0.25,
          sweepSpeedMmPerS: 100,
        },
      };
      core.setInput(pwInp);
      // Preserve the exact 0.90s warmup + 2.35s sweep clock alignment (32 * 0.10 + 0.05 = 3.25s)
      for (let i = 0; i < 32; i++) core.step(0.10, false, { render2d: false });
      core.step(0.05, true);
      core.setInput({ ...pwInp, frozen: true });
      core.step(0.05);
      const res = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
      assert.ok(
        res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'mitral-inflow',
        JSON.stringify(res?.kind === 'autoMeasureStrip' ? res.result : res),
      );
      const { dt } = res.result;
      const dtTruth = truth.mitral.decelerationTimeMs;
      assert.ok(
        dt && dt.dtMs < 160 && Math.abs(dt.dtMs - dtTruth) / dtTruth < 0.15,
        `HFrEF DT ${dt?.dtMs.toFixed(0)} ms vs truth ${dtTruth} ms`,
      );
    } finally {
      core.dispose();
    }
  });

  it('withholds the apical mitral E/A/DT, or reads it within 10 %, when the PW gate holds the severe AR jet', () => {
    const { core, inp, truth } = coreAtView('aortic-regurgitation-severe', 'a4c');
    try {
      for (let i = 0; i < 18; i++) core.step(0.05, false);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
      const pw: SimInput = {
        ...inp,
        modality: 'pw',
        cursorThetaRad: tgt.result.thetaRad,
        gateDepthCm: tgt.result.rCm,
        spectral: { ...spectralDefaultsFor('pw'), baselineShiftMps: tgt.result.recommendedBaselineShiftMps ?? 0.25 },
      };
      core.setInput(pw);
      for (let i = 0; i < 23; i++) core.step(0.10, false, { render2d: false });
      core.step(0.05, true);
      core.setInput({ ...pw, frozen: true });
      core.step(0.05);
      // Before the check this gate read E 1.13, A 0.95, DT 255 against 0.85, 0.65, 175 (0.85, 0.62, 177 without the jet).
      const res = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
      assert(res?.kind === 'autoMeasureStrip');
      if (res.result.ok) {
        assert(res.result.target === 'mitral-inflow' && res.result.a && res.result.dt);
        const within = (value: number, ref: number) => Math.abs(Math.abs(value) - ref) <= 0.1 * ref;
        assert(within(res.result.e.velocityMps, truth.mitral.ePeakMps), JSON.stringify(res.result));
        assert(within(res.result.a.velocityMps, truth.mitral.aPeakMps!), JSON.stringify(res.result));
        assert(within(res.result.dt.dtMs, truth.mitral.decelerationTimeMs), JSON.stringify(res.result));
      } else {
        assert.equal(res.result.reason, 'aortic-regurgitation');
        assert.equal(res.result.message, 'IAo contamina el flujo mitral: aleja el volumen de muestra del chorro.');
        const pht = core.request({ kind: 'autoMeasureStrip', target: 'mitral-pht' });
        assert(pht?.kind === 'autoMeasureStrip' && !pht.result.ok && pht.result.reason === 'aortic-regurgitation');
      }
    } finally {
      core.dispose();
    }
  });

  it('measures TDI septal and lateral e′ accurately on normal, HFrEF, pulmonary hypertension and inferior-infarct cases', () => {
    const errors: number[] = [];
    for (const [caseId, targets] of [
      ['normal-excellent-window', [['tdi-septal', 'e-prime-septal'], ['tdi-lateral', 'e-prime-lateral']]],
      // the low e′: read on the rim of the dense band, 7 dB down its skirt, they came out +11 % (HFrEF) and +13 %
      // (pulmonary hypertension, septal); on the band itself, within 3 %
      ['hfref-severe-mr', [['tdi-septal', 'e-prime-septal'], ['tdi-lateral', 'e-prime-lateral']]],
      ['pulmonary-hypertension-rv', [['tdi-septal', 'e-prime-septal']]],
      // the regional term must leave the walls the four-chamber gates sample (AHA 3 and 6) at the declared e′
      ['inferior-rwma', [['tdi-septal', 'e-prime-septal'], ['tdi-lateral', 'e-prime-lateral']]],
    ] as const) {
      const useScout = caseId !== 'inferior-rwma';
      let localScout: ReturnType<typeof coreAtView> | null = null;
      const aimed = (() => {
        try {
          const scout = useScout ? scout2d(caseId, 'a4c') : (localScout = coreAtView(caseId, 'a4c'));
          if (!useScout) for (let i = 0; i < 18; i++) scout.core.step(0.05, false);
          return targets.map(([target, specId]) => {
            const tgt = scout.core.request({ kind: 'autoDopplerTarget', target });
            assert.equal(tgt?.kind, 'autoDopplerTarget');
            assert.equal(tgt.result.ok, true);
            return { target, specId, tgt };
          });
        } finally {
          localScout?.core.dispose();
        }
      })();

      for (const { target, specId, tgt } of aimed) {
        if (tgt?.kind !== 'autoDopplerTarget' || !tgt.result.ok) continue;
        const { core, inp, truth } = coreAtView(caseId, 'a4c');
        try {
          const tdiInp: SimInput = {
            ...inp,
            modality: 'tdi',
            cursorThetaRad: tgt.result.thetaRad,
            gateDepthCm: tgt.result.rCm,
            spectral: spectralDefaultsFor('tdi'),
          };
          core.setInput(tdiInp);
          for (let i = 0; i < 23; i++) core.step(0.10, false, { render2d: false });
          let out = core.step(0.05, true);
          core.setInput({ ...tdiInp, frozen: true });
          out = core.step(0.05);
          assert.ok(out);

          const res = core.request({ kind: 'autoMeasureStrip', target: 'tdi-e-prime' });
          assert.equal(res?.kind, 'autoMeasureStrip');
          assert.equal(
            res.result.ok,
            true,
            `${caseId} ${target} autoMeasureStrip should succeed: ${res.result.ok ? '' : res.result.message}`,
          );
          if (!res.result.ok || res.result.target !== 'tdi-e-prime') continue;

          const measuredCmps = Math.abs(res.result.ePrime.velocityMps) * 100;
          const truthCmps =
            target === 'tdi-septal' ? truth.mitral.ePrimeSeptalCmps : truth.mitral.ePrimeLateralCmps;
          const relErr = measuredCmps / truthCmps - 1;
          errors.push(relErr);
          // −2.7 to +2.9 % on these seven; a +10 % bias of the low e′ fails
          assert.ok(
            Math.abs(relErr) < 0.08,
            `${caseId} ${target} measured ${measuredCmps.toFixed(2)} cm/s vs truth ${truthCmps.toFixed(2)} cm/s`,
          );

          // the θ badge and the e′ grade read the same angle: the wall's motion after mitral opening
          assert.ok(out.gate?.phaseAngleDeg?.diastole != null, `${caseId} ${target}: no diastolic wall angle`);
          assert.equal(out.gate.flowAngleDeg, out.gate.phaseAngleDeg.diastole);
          const tq = evaluateTechnique(specById(specId), {
            modality: 'tdi',
            viewId: out.view?.bestViewId ?? 'a4c',
            viewScore: out.view?.score ?? 90,
            phase: out.phase,
            phaseMarks: out.acquisition?.phaseMarks ?? null,
            gate: out.gate,
            userAssisted: true,
          });
          assert.equal(
            tq.findings.some((f) => f.level === 'invalid'),
            false,
            `${caseId} ${specId} invalid findings: ${tq.findings.map((f) => f.message).join('; ')}`,
          );
        } finally {
          core.dispose();
        }
      }
    }
    // nor biased across them: on the rim the median read +8 %, on the band −0.5 %
    const sorted = errors.sort((a, b) => a - b);
    const median = (sorted[(sorted.length - 1) >> 1]! + sorted[sorted.length >> 1]!) / 2;
    assert.equal(errors.length, 7);
    assert.ok(Math.abs(median) <= 0.03, `median e′ bias ${(median * 100).toFixed(1)} %`);
  });

  it('marks the late subaortic spectral crest and rejects a fast valvular or atrial return on the same scale', () => {
    for (const id of ['hocm-sam', 'aortic-stenosis-severe', 'mvp-primary-mr']) {
      const { core, inp } = coreAtView(id, 'a5c');
      try {
        core.step(0.05, false);
        const plan = core.request({ kind: 'lvotSurvey', view: 'a5c' });
        assert.ok(plan?.kind === 'lvotSurvey');
        const isDynamic = id === 'hocm-sam';
        const gate = plan.aim.cwGate;
        const mr = id==='mvp-primary-mr' ? core.request({kind:'canonicalControl',viewId:'a4c',focus:'mr'}) : null;
        const base = {
          ...inp,
          modality: 'cw' as const,
          probe: isDynamic ? plan.aim.control : mr?.kind==='canonicalControl' ? mr.control : inp.probe,
          cursorThetaRad: isDynamic ? gate.thetaRad : mr ? 0 : (-3.85 * Math.PI) / 180,
          gateDepthCm: gate.depthCm,
        };
        for (const invert of [false, true]) {
          core.setInput({
            ...base,
            spectral: {
              ...spectralDefaultsFor('cw'),
              invert,
              scaleMps: 4.5,
              baselineShiftMps: invert ? 2 : -2,
              sweepSpeedMmPerS: 25,
            },
          });
          for (let i = 0; i < 24; i++) core.step(0.10, false, { render2d: false });
          const raw = core.request({ kind: 'autoTraceBeat' });
          const response = core.request({
            kind: 'autoMeasureStrip',
            target: 'lvot-peak-velocity',
            checkScale: true,
          });
          assert.ok(raw?.kind === 'autoTraceBeat' && raw.result.ok && raw.result.vmaxMps > 3, id);
          assert.ok(response?.kind === 'autoMeasureStrip');
          const r = response.result;
          if (isDynamic) {
            assert.ok(r.ok && r.target === 'lvot-peak-velocity', JSON.stringify(r));
            assert.ok(r.peakFraction > 0.6 && Math.abs(r.vmax.velocityMps) > 3.6);
            assert.equal(Math.sign(r.vmax.velocityMps), invert ? 1 : -1);
            assert.ok(Math.abs(raw.result.vmaxMps - Math.abs(r.vmax.velocityMps)) < 0.09);
            assert.equal(r.vmax.peakGradientMmHg, 4 * r.vmax.velocityMps ** 2);
          } else {
            assert.ok(!r.ok && r.reason === 'mixed-lvot', JSON.stringify(r));
            assert.match(r.message, id === 'mvp-primary-mr' ? /aurícula izquierda/ : /flujo aórtico/);
          }
        }
        if (isDynamic) {
          core.setInput({
            ...base,
            spectral: { ...spectralDefaultsFor('cw'), scaleMps: 1.2, baselineShiftMps: 0 },
          });
          for (let i = 0; i < 24; i++) core.step(0.10, false, { render2d: false });
          const clipped = core.request({
            kind: 'autoMeasureStrip',
            target: 'lvot-peak-velocity',
            checkScale: true,
          });
          assert.ok(clipped?.kind === 'autoMeasureStrip' && !clipped.result.ok);
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('withholds TR Vmax when the beam crosses a fast aortic jet in a model with no tricuspid jet', () => {
    const c = loadCaseById('aortic-stenosis-severe');
    const noTr = { ...c, hemodynamics: { ...c.hemodynamics, trPresent: false } };
    const { core, inp } = coreAtView(noTr, 'a5c');
    try {
      for (let i = 0; i < 24; i++) core.step(0.05, false);
      const target = core.request({ kind: 'autoDopplerTarget', target: 'av-cw' });
      assert.ok(target?.kind === 'autoDopplerTarget' && target.result.ok);
      core.setInput({
        ...inp,
        modality: 'cw',
        cursorThetaRad: target.result.thetaRad,
        gateDepthCm: target.result.rCm,
        spectral: { ...spectralDefaultsFor('cw'), scaleMps: 4, baselineShiftMps: -1 },
      });
      for (let i = 0; i < 24; i++) core.step(0.10, false, { render2d: false });
      const ao = core.request({ kind: 'autoTraceBeat', outflow: 'aortic' });
      assert.ok(ao?.kind === 'autoTraceBeat' && ao.result.ok && ao.result.vmaxMps > 4);
      const tr = core.request({ kind: 'autoMeasureStrip', target: 'tr-vmax' });
      assert.ok(tr?.kind === 'autoMeasureStrip' && !tr.result.ok);
    } finally {
      core.dispose();
    }
  });

  it('measures TR Vmax in pulmonary hypertension CW and TAPSE excursion in M-mode', () => {
    // 1. TR Vmax in PH (truth ≈ 3.77 m/s)
    {
      const { aligned: apicalAligned, truth, gate: apicalGate } = getPhApicalTr();
      for (const window of ['apical', 'parasternal'] as const) {
        const { core, inp } = coreAtView('pulmonary-hypertension-rv', 'a4c');
        try {
          let aligned = apicalAligned;
          let gate = apicalGate;
          if (window === 'parasternal') {
            const aim = scout2d('pulmonary-hypertension-rv', 'a4c').core.request({ kind: 'trWindow', window });
            assert.ok(aim?.kind === 'trWindow');
            aligned = { ...inp, probe: aim.aim.control };
            core.setInput(aligned);
            for (let i = 0; i < 20; i++) core.step(0.05, false);
            core.step(0.1, false);
            const found = core.request({ kind: 'autoDopplerTarget', target: 'tr-cw' });
            assert.ok(
              found?.kind === 'autoDopplerTarget' && found.result.ok,
              window + ' ' + JSON.stringify(found),
            );
            gate = { thetaRad: found.result.thetaRad, rCm: found.result.rCm };
          }
          for (const deviation of [0, 14]) {
            core.setInput({
              ...aligned,
              modality: 'cw',
              cursorThetaRad: gate.thetaRad + (deviation * Math.PI) / 180,
              gateDepthCm: gate.rCm,
              spectral: {
                ...spectralDefaultsFor('cw'),
                scaleMps: 3,
                baselineShiftMps: -1.5,
                invert: window === 'parasternal',
                ...(window === 'parasternal' ? { baselineShiftMps: 1.5 } : {}),
              },
            });
            for (let i = 0; i < 20; i++) core.step(0.10, false, { render2d: false });
            const res = core.request({ kind: 'autoMeasureStrip', target: 'tr-vmax' });
            assert.ok(res?.kind === 'autoMeasureStrip');
            assert.equal(
              res.result.ok,
              deviation === 0,
              window + ' ' + deviation + ' ' + JSON.stringify(res.result),
            );
            if (res.result.ok && res.result.target === 'tr-vmax') {
              const truthTr = truth.rightHeart.trVmaxMps!;
              assert.ok(Math.abs(Math.abs(res.result.vmax.velocityMps) / truthTr - 1) < 0.1);
            }
          }
        } finally {
          core.dispose();
        }
      }
    }

    // 2. Honest rejection when called on wrong modality (2D) + TAPSE in normal A4C (truth ≈ 2.2 cm)
    {
      const scout = scout2d('normal-excellent-window', 'a4c');
      for (const target of [
        'mitral-inflow',
        'tdi-e-prime',
        'tr-vmax',
        'ar-pht',
        'mitral-pht',
        'tapse',
      ] as const) {
        const r = scout.core.request({ kind: 'autoMeasureStrip', target });
        assert.equal(r?.kind, 'autoMeasureStrip');
        assert.equal(r.result.ok, false);
        if (!r.result.ok) assert.equal(r.result.reason, 'wrong-modality');
      }

      const tgt = scout.core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
      assert.equal(tgt?.kind, 'autoDopplerTarget');
      assert.equal(tgt.result.ok, true);
      if (!tgt.result.ok) return;

      const { core, inp, truth } = coreAtView('normal-excellent-window', 'a4c');
      try {
        const mmInp: SimInput = {
          ...inp,
          rendererBackend: 'atlas',
          modality: 'm-mode',
          cursorThetaRad: tgt.result.thetaRad,
          gateDepthCm: tgt.result.rCm,
        };
        core.setInput(mmInp);
        for (let i = 0; i < 48; i++) core.step(0.05, false);
        let out = core.step(0.05, true);
        core.setInput({ ...mmInp, frozen: true });
        out = core.step(0.05);
        assert.ok(out);

        const res = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
        assert.equal(res?.kind, 'autoMeasureStrip');
        assert.equal(
          res.result.ok,
          true,
          `normal TAPSE should succeed: ${res.result.ok ? '' : res.result.message}`,
        );
        if (!res.result.ok || res.result.target !== 'tapse') return;
        const relErr =
          Math.abs(res.result.tapseCm - truth.rightHeart.tapseCm) / truth.rightHeart.tapseCm;
        assert.ok(
          relErr < 0.25,
          `normal TAPSE ${res.result.tapseCm.toFixed(2)} cm vs truth ${truth.rightHeart.tapseCm.toFixed(2)} cm`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('grades a CW diastolic measurement on the inflow, not on the faster systolic jet the line also crosses', () => {
    // MVP A4C mitral line: the MR jet runs ~38° off the beam in systole, the inflow ~4° in diastole
    const { core, inp } = coreAtView('mvp-primary-mr', 'a4c');
    try {
      for (let i = 0; i < 18; i++) core.step(0.05, false);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-cw' });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
      core.setInput({
        ...inp,
        modality: 'cw',
        cursorThetaRad: tgt.result.thetaRad,
        gateDepthCm: tgt.result.rCm,
        spectral: spectralDefaultsFor('cw'),
      });
      for (let i = 0; i < 5; i++) core.step(0.05, false, { render2d: false });
      const out = core.step(0.05, true);
      assert.ok(out);
      const halves = out.gate?.phaseAngleDeg;
      assert.ok(
        halves?.diastole != null && halves.systole != null && halves.diastole < 10 && halves.systole > 30,
        JSON.stringify(halves),
      );
      const alignment = (id: string) =>
        evaluateCapture(specById(id), out, 'cw', null, {})?.findings.find((f) => f.code === 'alignment')?.level;
      for (const id of ['mitral-e', 'mitral-pht', 'mitral-vti']) assert.equal(alignment(id), 'ok', id);
      assert.equal(alignment('mr-vmax'), 'invalid');
    } finally {
      core.dispose();
    }
  });

  it('still catches a deliberately misaligned TDI e′ and CW inflow after a probe slide', () => {
    // normal A4C with the probe slid 3.5 cm: each one-click aim re-finds its target on a worse line
    const { core, inp } = coreAtView('normal-excellent-window', 'a4c');
    try {
      const probe = { ...inp.probe, u: inp.probe.u - 3.5 };
      delete probe.grip;
      const aim = (target: 'tdi-lateral' | 'mitral-cw') => {
        core.setInput({ ...inp, probe });
        for (let i = 0; i < 18; i++) core.step(0.05, false);
        const tgt = core.request({ kind: 'autoDopplerTarget', target });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok, `${target}: ${JSON.stringify(tgt)}`);
        return tgt.result;
      };
      const run = (modality: 'tdi' | 'cw', thetaRad: number, rCm: number) => {
        core.setInput({ ...inp, probe, modality, cursorThetaRad: thetaRad, gateDepthCm: rCm, spectral: spectralDefaultsFor(modality) });
        for (let i = 0; i < 5; i++) core.step(0.05, false, { render2d: false });
        const out = core.step(0.05, true);
        assert.ok(out?.gate?.phaseAngleDeg);
        return out;
      };
      const level = (id: string, out: NonNullable<ReturnType<typeof run>>, modality: string) =>
        evaluateCapture(specById(id), out, modality, null, {})?.findings.find((f) => f.code === 'alignment')?.level;

      // lateral e′: the wall moves ~26° off the beam (the strip reads ~12 % low)
      const tdi = aim('tdi-lateral');
      const e = run('tdi', tdi.thetaRad, tdi.rCm);
      const eAngle = e.gate!.phaseAngleDeg!.diastole!;
      assert.ok(eAngle > 20 && eAngle <= 32, `e′ wall angle ${eAngle.toFixed(1)}°`);
      assert.equal(level('e-prime-lateral', e, 'tdi'), 'warn');

      // CW mitral line turned 8° off the re-aimed inflow: graded on the inflow (~28°), not hidden by the half split
      const cw = aim('mitral-cw');
      const m = run('cw', cw.thetaRad + (8 * Math.PI) / 180, cw.rCm);
      const inflow = m.gate!.phaseAngleDeg!.diastole!;
      assert.ok(inflow > 20 && inflow <= 32, `inflow angle ${inflow?.toFixed(1)}°`);
      assert.equal(level('mitral-e', m, 'cw'), 'warn');
      assert.equal(level('mitral-pht', m, 'cw'), 'warn');
    } finally {
      core.dispose();
    }
  });

  it('keeps the CW jet when the display depth is cut above it: CW has no range gate', () => {
    // PH TR through the apical window: the aimed jet lies at ~11 cm, below a 10 cm image.
    {
      const { aligned, gate } = getPhApicalTr();
      const { thetaRad, rCm } = gate;
      const { core } = coreAtView('pulmonary-hypertension-rv', 'a4c');
      try {
        const trAt = (depthCm: number) => {
          core.setInput({
            ...aligned,
            modality: 'cw',
            cursorThetaRad: thetaRad,
            gateDepthCm: Math.min(rCm, depthCm),
            settings: { ...aligned.settings, depthCm },
            spectral: { ...spectralDefaultsFor('cw'), scaleMps: 3, baselineShiftMps: -1.5 },
          });
          for (let i = 0; i < 20; i++) core.step(0.10, false, { render2d: false });
          const res = core.request({ kind: 'autoMeasureStrip', target: 'tr-vmax' });
          assert.ok(res?.kind === 'autoMeasureStrip');
          assert.ok(
            res.result.ok && res.result.target === 'tr-vmax',
            `depth ${depthCm}: ${JSON.stringify(res.result)}`,
          );
          return Math.abs(res.result.vmax.velocityMps);
        };
        const deep = trAt(16);
        const shallow = trAt(10);
        assert.ok(
          Math.abs(shallow / deep - 1) < 0.02,
          `TR Vmax ${shallow.toFixed(2)} m/s at 10 cm vs ${deep.toFixed(2)} at 16 cm`,
        );
      } finally {
        core.dispose();
      }
    }

    // Severe AS through A5C: the aortic CW peak survives a 10 cm depth, and the CW angle badge
    // still reports the jet past the image bottom (not the LVOT above it).
    {
      const { core, inp } = coreAtView('aortic-stenosis-severe', 'a5c');
      try {
        for (let i = 0; i < 24; i++) core.step(0.05, false);
        const target = core.request({ kind: 'autoDopplerTarget', target: 'av-cw' });
        assert.ok(target?.kind === 'autoDopplerTarget' && target.result.ok);
        const { thetaRad, rCm } = target.result;
        const vmaxAt = (depthCm: number) => {
          core.setInput({
            ...inp,
            modality: 'cw',
            cursorThetaRad: thetaRad,
            gateDepthCm: Math.min(rCm, depthCm),
            settings: { ...inp.settings, depthCm },
            spectral: { ...spectralDefaultsFor('cw'), scaleMps: 6 },
          });
          for (let i = 0; i < 24; i++) core.step(0.10, false, { render2d: false });
          const angleDeg = core.step(0.05, true)?.gate?.flowAngleDeg;
          assert.ok(typeof angleDeg === 'number', `depth ${depthCm}: no CW angle badge`);
          const ao = core.request({ kind: 'autoTraceBeat', outflow: 'aortic' });
          assert.ok(ao?.kind === 'autoTraceBeat');
          assert.ok(ao.result.ok, `depth ${depthCm}: ${JSON.stringify(ao.result)}`);
          return { vmax: ao.result.vmaxMps, angleDeg };
        };
        const deep = vmaxAt(16);
        const shallow = vmaxAt(10);
        assert.ok(
          Math.abs(shallow.vmax / deep.vmax - 1) < 0.03,
          `AS Vmax ${shallow.vmax.toFixed(2)} m/s at 10 cm vs ${deep.vmax.toFixed(2)} at 16 cm`,
        );
        assert.ok(
          Math.abs(shallow.angleDeg - deep.angleDeg) < 1,
          `CW angle ${shallow.angleDeg.toFixed(1)}° at 10 cm vs ${deep.angleDeg.toFixed(1)}° at 16 cm`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('preserves Grade I E < A separation, flags PW aliasing honestly, and measures MS PHT, AR PHT, and holosystolic MR', () => {
    // 1. Grade I impaired relaxation (pulmonary-hypertension-rv: E = 0.60, A = 0.70, DT = 220 ms)
    {
      const tgt = scout2d('pulmonary-hypertension-rv', 'a4c').core.request({
        kind: 'autoDopplerTarget',
        target: 'mitral-inflow',
      });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
      if (!tgt || tgt.kind !== 'autoDopplerTarget' || !tgt.result.ok) return;

      const { core, inp, truth } = coreAtView('pulmonary-hypertension-rv', 'a4c');
      try {
        core.setInput({
          ...inp,
          modality: 'pw',
          cursorThetaRad: tgt.result.thetaRad,
          gateDepthCm: tgt.result.rCm,
          spectral: { ...spectralDefaultsFor('pw'), scaleMps: 1.5, baselineShiftMps: 0.35 },
        });
        for (let i = 0; i < 25; i++) core.step(0.10, false, { render2d: false });
        const res = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
        assert.ok(
          res?.kind === 'autoMeasureStrip' &&
            res.result.ok &&
            res.result.target === 'mitral-inflow',
          `PH Grade I mitral-inflow should succeed: ${JSON.stringify(res)}`,
        );
        if (!res || res.kind !== 'autoMeasureStrip' || !res.result.ok || res.result.target !== 'mitral-inflow') return;
        const eAbs = Math.abs(res.result.e.velocityMps);
        assert.ok(res.result.a, 'Grade I sinus rhythm must detect dominant A wave');
        const aAbs = Math.abs(res.result.a!.velocityMps);
        assert.ok(aAbs > eAbs, `Grade I must preserve E < A (got E=${eAbs.toFixed(2)}, A=${aAbs.toFixed(2)})`);
        assert.ok(
          res.result.dt && res.result.dt.dtMs >= 165 && res.result.dt.dtMs <= 300,
          `Grade I DT should match prolonged relaxation (~${truth.mitral.decelerationTimeMs} ms, got ${res.result.dt?.dtMs.toFixed(0)})`,
        );
      } finally {
        core.dispose();
      }
    }

    // 2. Severe mitral stenosis: PW aliases honestly, while CW mitral-pht yields accurate E, PHT, and MVA
    {
      const tgt = scout2d('mitral-stenosis-severe', 'a4c', 20).core.request({
        kind: 'autoDopplerTarget',
        target: 'mitral-inflow',
      });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
      if (!tgt || tgt.kind !== 'autoDopplerTarget' || !tgt.result.ok) return;

      const { core, inp, truth } = coreAtView('mitral-stenosis-severe', 'a4c');
      try {
        // PW at depth-limited Nyquist aliases a 2.05 m/s rheumatic jet
        core.setInput({
          ...inp,
          modality: 'pw',
          cursorThetaRad: tgt.result.thetaRad,
          gateDepthCm: tgt.result.rCm,
          spectral: { ...spectralDefaultsFor('pw'), scaleMps: 1.6, baselineShiftMps: 0.35 },
        });
        for (let i = 0; i < 25; i++) core.step(0.10, false, { render2d: false });
        const pwRes = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
        assert.ok(
          pwRes?.kind === 'autoMeasureStrip' && !pwRes.result.ok && pwRes.result.reason === 'aliased',
          `Severe MS PW should flag aliasing honestly, got ${JSON.stringify(pwRes)}`,
        );

        // CW mitral-pht resolves full 2.05 m/s jet and ~200 ms PHT (MVA ≈ 1.1 cm²)
        core.setInput({
          ...inp,
          modality: 'cw',
          cursorThetaRad: tgt.result.thetaRad,
          gateDepthCm: tgt.result.rCm,
          spectral: { ...spectralDefaultsFor('cw'), scaleMps: 3.5, baselineShiftMps: 0.8 },
        });
        for (let i = 0; i < 25; i++) core.step(0.10, false, { render2d: false });
        const cwRes = core.request({ kind: 'autoMeasureStrip', target: 'mitral-pht' });
        assert.ok(
          cwRes?.kind === 'autoMeasureStrip' && cwRes.result.ok && cwRes.result.target === 'mitral-pht',
          `Severe MS CW mitral-pht should succeed: ${JSON.stringify(cwRes)}`,
        );
        if (!cwRes || cwRes.kind !== 'autoMeasureStrip' || !cwRes.result.ok || cwRes.result.target !== 'mitral-pht') return;
        const eAbs = Math.abs(cwRes.result.e.velocityMps);
        assert.ok(
          Math.abs(eAbs - truth.mitral.ePeakMps) / truth.mitral.ePeakMps < 0.15,
          `MS CW E ${eAbs.toFixed(2)} vs truth ${truth.mitral.ePeakMps.toFixed(2)}`,
        );
        assert.ok(cwRes.result.pht, 'MS CW should compute PHT');
        const expectedPht = truth.mitral.decelerationTimeMs * 0.29;
        assert.ok(
          Math.abs(cwRes.result.pht!.phtMs - expectedPht) / expectedPht < 0.18,
          `MS CW PHT ${cwRes.result.pht!.phtMs.toFixed(0)} ms vs truth ${expectedPht.toFixed(0)} ms`,
        );
        assert.ok(
          cwRes.result.pht!.mvaCm2 > 0.85 && cwRes.result.pht!.mvaCm2 < 1.35,
          `MS CW MVA ${cwRes.result.pht!.mvaCm2.toFixed(2)} cm² vs 1.10 cm²`,
        );
      } finally {
        core.dispose();
      }
    }

    // 3. Severe AR: LVOT PW flags aliasing honestly; CW ar-pht recovers diastolic Vmax and short PHT
    {
      const { core, inp, truth } = coreAtView('aortic-regurgitation-severe', 'a5c');
      try {
        for (let i = 0; i < 18; i++) core.step(0.05, false);
        const lvotTgt = core.request({ kind: 'autoDopplerTarget', target: 'lvot' });
        assert.ok(lvotTgt?.kind === 'autoDopplerTarget' && lvotTgt.result.ok);
        if (lvotTgt && lvotTgt.kind === 'autoDopplerTarget' && lvotTgt.result.ok) {
          core.setInput({
            ...inp,
            modality: 'pw',
            cursorThetaRad: lvotTgt.result.thetaRad,
            gateDepthCm: lvotTgt.result.rCm,
            spectral: spectralDefaultsFor('pw'),
          });
          for (let i = 0; i < 23; i++) core.step(0.10, false, { render2d: false });
          const aliasRes = core.request({ kind: 'autoTraceBeat' });
          assert.ok(
            aliasRes?.kind === 'autoTraceBeat' && !aliasRes.result.ok && aliasRes.result.reason === 'aliased',
            `Hyperdynamic AR LVOT PW at ±1 m/s should flag aliasing, got ${JSON.stringify(aliasRes)}`,
          );
        }

        const avTgt = core.request({ kind: 'autoDopplerTarget', target: 'av-cw' });
        assert.ok(avTgt?.kind === 'autoDopplerTarget' && avTgt.result.ok);
        if (!avTgt || avTgt.kind !== 'autoDopplerTarget' || !avTgt.result.ok) return;
        core.setInput({
          ...inp,
          modality: 'cw',
          cursorThetaRad: avTgt.result.thetaRad,
          gateDepthCm: avTgt.result.rCm,
          spectral: { ...spectralDefaultsFor('cw'), scaleMps: 5.5, baselineShiftMps: 1.0 },
        });
        for (let i = 0; i < 25; i++) core.step(0.10, false, { render2d: false });
        const arRes = core.request({ kind: 'autoMeasureStrip', target: 'ar-pht' });
        assert.ok(
          arRes?.kind === 'autoMeasureStrip' && arRes.result.ok && arRes.result.target === 'ar-pht',
          `Severe AR CW ar-pht should succeed: ${JSON.stringify(arRes)}`,
        );
        if (!arRes || arRes.kind !== 'autoMeasureStrip' || !arRes.result.ok || arRes.result.target !== 'ar-pht') return;
        const vmax = Math.abs(arRes.result.vmax.velocityMps);
        assert.ok(
          vmax > 3.2 && vmax < truth.regurgitation.ar!.vmaxMps * 1.15,
          `AR CW Vmax ${vmax.toFixed(2)} m/s vs truth ${truth.regurgitation.ar!.vmaxMps.toFixed(2)} m/s`,
        );
        assert.ok(arRes.result.pht, 'AR CW should compute PHT');
        assert.ok(
          Math.abs(arRes.result.pht!.phtMs - truth.regurgitation.ar!.phtMs) /
            truth.regurgitation.ar!.phtMs <
            0.25,
          `AR CW PHT ${arRes.result.pht!.phtMs.toFixed(0)} ms vs truth ${truth.regurgitation.ar!.phtMs.toFixed(0)} ms`,
        );
      } finally {
        core.dispose();
      }
    }

    // 4. Holosystolic CW MR trace on hfref-severe-mr captures true peak and full MR VTI
    {
      const { core, inp, truth } = coreAtView('hfref-severe-mr', 'a4c');
      try {
        const target=core.request({kind:'canonicalControl',viewId:'a4c',focus:'mr'});
        assert.ok(target?.kind==='canonicalControl');
        // The centre ray now crosses the patient's systolic coaptation.
        core.setInput({
          ...inp,
          modality: 'cw',
          probe: target.control,
          cursorThetaRad: 0,
          gateDepthCm: 9.5,
          spectral: { ...spectralDefaultsFor('cw'), scaleMps: 6.5, baselineShiftMps: 0 },
        });
        for (let i = 0; i < 25; i++) core.step(0.10, false, { render2d: false });
        const mrRes = core.request({ kind: 'autoTraceBeat', window: 'holosystolic' });
        assert.ok(
          mrRes?.kind === 'autoTraceBeat' && mrRes.result.ok,
          `Holosystolic CW MR trace should succeed: ${JSON.stringify(mrRes)}`,
        );
        if (!mrRes || mrRes.kind !== 'autoTraceBeat' || !mrRes.result.ok) return;
        assert.ok(
          Math.abs(mrRes.result.vmaxMps - truth.regurgitation.mr!.vmaxMps) /
            truth.regurgitation.mr!.vmaxMps <
            0.12,
          `MR holosystolic Vmax ${mrRes.result.vmaxMps.toFixed(2)} vs truth ${truth.regurgitation.mr!.vmaxMps.toFixed(2)}`,
        );
        assert.ok(
          Math.abs(mrRes.result.vtiCm - truth.regurgitation.mr!.vtiCm) /
            truth.regurgitation.mr!.vtiCm <
            0.15,
          `MR holosystolic VTI ${mrRes.result.vtiCm.toFixed(1)} vs truth ${truth.regurgitation.mr!.vtiCm.toFixed(1)}`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('keeps flow fields, TDI/clutter velocities, and valve clicks locked to hp.swingX in cardiac tamponade', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const tables = buildBeatTables(60 / c.rhythm.heartRateBpm, c.physiology, c.rhythm, c.hemodynamics);
    const flow = buildFlowParams(c, heart, tables, thorax);
    const A = heartAnchors(heart);

    // At phase = 0.25 (mid-systole), sin(2*pi*0.25) = +1 so swingX reaches its positive peak (+0.45 cm)
    const phSys = 0.25;
    const hpSys = computeHeartPose(heart, cycleStateAt(tables, phSys));
    assert.ok(Math.abs(hpSys.swingX) > 0.25, `tamponade swingX should be substantial (${hpSys.swingX})`);

    // Flow centerline of LVOT must peak at avCenter.x + swingX rather than un-swung avCenter.x
    const fAtSwung = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    const fAtOffset = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    const tPlane = -0.5;
    const cx = A.avCenter.x + tPlane * A.avAxis.x;
    const cy = A.avCenter.y + tPlane * A.avAxis.y;
    const cz = A.avCenter.z + hpSys.zAnn * 0.85 + tPlane * A.avAxis.z;
    sampleFlow(flow, tables, hpSys, phSys, cx + hpSys.swingX, cy, cz, fAtSwung, Structure.Lvot);
    sampleFlow(flow, tables, hpSys, phSys, cx - hpSys.swingX, cy, cz, fAtOffset, Structure.Lvot);
    const spdSwung = Math.hypot(fAtSwung.vx, fAtSwung.vy, fAtSwung.vz);
    const spdOpp = Math.hypot(fAtOffset.vx, fAtOffset.vy, fAtOffset.vz);
    assert.ok(
      spdSwung > spdOpp + 0.05,
      `LVOT centerline velocity must peak on swung heart (${spdSwung.toFixed(2)} vs opposite ${spdOpp.toFixed(2)})`,
    );

    // TDI lateral mitral annulus velocity at swung coordinate matches un-swung baseline
    const tdiSwung = sampleTissueVelocity(
      heart,
      tables,
      phSys,
      A.mvCenter.x + A.mvR + hpSys.swingX,
      A.mvCenter.y,
      hpSys.zAnn + 0.3,
      Structure.LvWallLateral,
      hpSys.swingX,
    );
    const tdiRef = sampleTissueVelocity(
      heart,
      tables,
      phSys,
      A.mvCenter.x + A.mvR,
      A.mvCenter.y,
      hpSys.zAnn + 0.3,
      Structure.LvWallLateral,
      0,
    );
    assert.ok(Math.abs(tdiSwung.vz - tdiRef.vz) < 1e-6);

    // Color clutter velocity tracks swung myocardial wall identically
    const clutterCtx = prepareClutterContext(heart, tables, hpSys, phSys, flow.flowPeaks);
    const clutterCtxRef = prepareClutterContext(heart, tables, { ...hpSys, swingX: 0 }, phSys, flow.flowPeaks);
    const vWallSwung = sampleClutterAxialVelocity(
      clutterCtx,
      heart,
      A.mvCenter.x + A.mvR + hpSys.swingX,
      A.mvCenter.y,
      hpSys.zAnn + 0.3,
      Tissue.Myocardium,
      Structure.LvWallLateral,
      0,
      0,
      -1,
    );
    const vWallRef = sampleClutterAxialVelocity(
      clutterCtxRef,
      heart,
      A.mvCenter.x + A.mvR,
      A.mvCenter.y,
      hpSys.zAnn + 0.3,
      Tissue.Myocardium,
      Structure.LvWallLateral,
      0,
      0,
      -1,
    );
    assert.ok(Math.abs(vWallSwung - vWallRef) < 1e-6);

    // Valve click signal at aortic opening tracks hp.swingX identically to an un-swung heart
    const avOpenS = tables.timings.ejectionStartS;
    const hpOpen = computeHeartPose(heart, cycleStateAt(tables, avOpenS / tables.rrS));
    const hpNoSwing = { ...hpOpen, swingX: 0 };
    const probeX = A.avCenter.x + A.avR + 0.45;
    const probeZ = A.avCenter.z + hpOpen.zAnn * 0.85;
    const clickOnSwung = valveClickSignal(
      heart,
      hpOpen,
      tables,
      avOpenS,
      [A.avCenter.x + hpOpen.swingX, A.avCenter.y, probeZ],
      { x: 0, y: 0, z: -1 },
    );
    const clickRimSwung = valveClickSignal(
      heart,
      hpOpen,
      tables,
      avOpenS,
      [probeX + hpOpen.swingX, A.avCenter.y, probeZ],
      { x: 0, y: 0, z: -1 },
    );
    const clickRimRef = valveClickSignal(
      heart,
      hpNoSwing,
      tables,
      avOpenS,
      [probeX, A.avCenter.y, probeZ],
      { x: 0, y: 0, z: -1 },
    );
    const clickFar = valveClickSignal(
      heart,
      hpOpen,
      tables,
      avOpenS,
      [A.avCenter.x + hpOpen.swingX + A.avR + 1.2, A.avCenter.y, probeZ],
      { x: 0, y: 0, z: -1 },
    );
    assert.ok(
      clickOnSwung.weight > 0.8 && clickOnSwung.weight > clickFar.weight * 3,
      `AV opening click must lock onto swung annulus (${clickOnSwung.weight.toFixed(2)} vs far ${clickFar.weight.toFixed(2)})`,
    );
    assert.ok(
      Math.abs(clickRimSwung.weight - clickRimRef.weight) < 1e-6,
      `AV click rim decay must track hp.swingX identically (${clickRimSwung.weight.toFixed(4)} vs ${clickRimRef.weight.toFixed(4)})`,
    );
  });

  it('Phase 2 spectral physics: calcified clicks boost amplitude, low CW wall filter leaks baseline clutter, and HPRF unwraps deep stenotic PW', () => {
    // 1. Calcified aortic valve click (aortic-stenosis-severe) is louder than normal aortic valve click
    const calcClick = (caseId: string) => {
      const c = loadCaseById(caseId);
      const { heart } = buildCaseModels(c, REST_PATIENT);
      const tables = buildBeatTables(60 / c.rhythm.heartRateBpm, c.physiology, c.rhythm, c.hemodynamics);
      const A = heartAnchors(heart);
      const avOpenS = tables.timings.ejectionStartS;
      const hp = computeHeartPose(heart, cycleStateAt(tables, avOpenS / tables.rrS));
      return valveClickSignal(
        heart,
        hp,
        tables,
        avOpenS,
        [A.avCenter.x + hp.swingX, A.avCenter.y, A.avCenter.z + hp.zAnn * 0.85],
        { x: 0, y: 0, z: -1 },
      ).weight;
    };
    const wNorm = calcClick('normal-excellent');
    const wAs = calcClick('aortic-stenosis-severe');
    assert.ok(
      wAs > wNorm * 1.25,
      `calcified AS valve click (${wAs.toFixed(2)}) must exceed normal valve click (${wNorm.toFixed(2)})`,
    );

    // 2. Lowering CW wall filter below myocardial velocities surfaces baseline wall-motion clutter
    {
      const { core, inp } = coreAtView('normal-excellent', 'a4c');
      try {
        const measureBaselineBand = (wallFilterMps: number) => {
          core.setInput({
            ...inp,
            modality: 'cw',
            cursorThetaRad: 0.0,
            gateDepthCm: 9.0,
            spectral: { ...spectralDefaultsFor('cw'), scaleMps: 2.0, wallFilterMps },
          });
          let peakBand = 0;
          const span = 4.0;
          for (let i = 0; i < 20; i++) {
            core.step(0.05, false, { render2d: false });
            const st = core.spectralStrip;
            if (!st.data || st.head === 0) continue;
            const cIdx = (st.head - 1) % st.cols;
            const col = st.data.subarray(cIdx * SPECTRAL_BINS, (cIdx + 1) * SPECTRAL_BINS);
            let sum = 0;
            let n = 0;
            for (let b = 0; b < col.length; b++) {
              const v = 2.0 - ((b + 0.5) / col.length) * span;
              if (Math.abs(v) <= 0.14) {
                sum += col[b]!;
                n++;
              }
            }
            if (n > 0) peakBand = Math.max(peakBand, sum / n);
          }
          return peakBand;
        };
        const cleanWf = measureBaselineBand(0.2);
        const lowWf = measureBaselineBand(0.02);
        assert.ok(
          lowWf > cleanWf + 0.15,
          `lowering CW wall filter to 2 cm/s must surface baseline myocardial clutter (low=${lowWf.toFixed(3)} vs default=${cleanWf.toFixed(3)})`,
        );
      } finally {
        core.dispose();
      }
    }

    // 3. HPRF PW on mitral-stenosis-severe raises deep Nyquist and measures ~2.0 m/s inflow without aliasing
    {
      const mvTgt = scout2d('mitral-stenosis-severe', 'a4c', 20).core.request({
        kind: 'autoDopplerTarget',
        target: 'mitral-inflow',
      });
      assert.ok(mvTgt?.kind === 'autoDopplerTarget' && mvTgt.result.ok);
      if (!mvTgt || mvTgt.kind !== 'autoDopplerTarget' || !mvTgt.result.ok) return;
      const { core, inp } = coreAtView('mitral-stenosis-severe', 'a4c');
      try {
        core.setInput({
          ...inp,
          modality: 'pw',
          cursorThetaRad: mvTgt.result.thetaRad,
          gateDepthCm: mvTgt.result.rCm,
          spectral: { ...spectralDefaultsFor('pw'), scaleMps: 2.4, baselineShiftMps: 0.6, hprf: true },
        });
        for (let i = 0; i < 22; i++) core.step(0.10, false, { render2d: false });
        const out = core.step(0.10, true);
        assert.ok(
          out?.spectralRange && out.spectralRange.vMax >= 2.4,
          `HPRF PW should expand displayed Nyquist above 2.4 m/s, got ${JSON.stringify(out?.spectralRange)}`,
        );
        const mvHprf = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
        assert.ok(
          mvHprf?.kind === 'autoMeasureStrip' && mvHprf.result.ok,
          `HPRF PW should unwrap mitral stenosis inflow without aliasing: ${JSON.stringify(mvHprf)}`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('prevents autoStripScale / detectSpectralAliasing deadlock near Nyquist in pulsed modes', () => {
    const pwAcq = {
      modality: 'pw' as const,
      gateDepthCm: 9,
      depthCm: 16,
      frequencyMHz: 2.5,
      aliasing: true,
      color: DEFAULT_COLOR,
      spectral: { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 0 },
    };
    const bin = (2 * pwAcq.spectral.scaleMps) / SPECTRAL_BINS;
    // 1. scaleForRange uses a 4-bin interior margin for pulsed modes (while CW keeps +bin)
    const nearNyquistPw = scaleForRange('pw', 0.1, 1.0 - 2 * bin, pwAcq)!;
    assert.equal(
      nearNyquistPw.currentFits,
      false,
      'PW peak within 4 edge bins of Nyquist must report currentFits=false',
    );
    const comfortablePw = scaleForRange('pw', 0.1, 1.0 - 6 * bin, pwAcq)!;
    assert.equal(
      comfortablePw.currentFits,
      true,
      'PW peak cleanly inside the 4-bin Nyquist margin should report currentFits=true',
    );
    const cwAcq = { ...pwAcq, modality: 'cw' as const, aliasing: false };
    assert.equal(scaleForRange('cw', 0.1, 1.0 + 0.5 * bin, cwAcq)!.currentFits, true);

    // 2. scaleOnStrip verifies detectSpectralAliasing over the rendered target window, forces currentFits=false,
    //    AND expands the recommended setup to genuinely open Nyquist on the aliased side.
    const cols = 60;
    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const phase = new Float32Array(cols);
    const beat = new Uint32Array(cols).fill(1);
    const time = new Float64Array(cols);
    const ranges = new Float32Array(cols * 2);
    const marks = {
      ejectionStart: 0.1,
      ejectionEnd: 0.4,
      endSystole: 0.4,
      mitralOpen: 0.5,
      eEnd: 0.78,
      aStart: 0.84,
      aEnd: 0.98,
      hasAWave: true,
    };
    for (let c = 0; c < cols; c++) {
      phase[c] = c / cols;
      time[c] = 1 + c * 0.015;
      // Unfolded velocityRanges stays well inside scaleMps - 4*bin so recommendStripScale alone reports currentFits=true
      ranges[2 * c] = -0.2;
      ranges[2 * c + 1] = 0.8;
      // Inject genuine bilateral Nyquist wrap strictly inside the diastolic mitral window (ph in [0.55, 0.70])
      if (phase[c]! >= 0.55 && phase[c]! <= 0.7) {
        for (let b = 0; b < 4; b++) strip[c * SPECTRAL_BINS + b] = 0.9;
        for (let b = SPECTRAL_BINS - 4; b < SPECTRAL_BINS; b++) strip[c * SPECTRAL_BINS + b] = 0.9;
      }
    }
    const state: StripRequestState = {
      stripKind: 'spectral',
      acquired: pwAcq,
      velocityRanges: ranges,
      stripSpectral: strip,
      stripMmode: null,
      mmodeSamples: 0,
      stripCols: cols,
      displayCols: cols,
      stripHead: cols - 2,
      stripPhase: phase,
      stripBeatIndex: beat,
      stripSampleTime: time,
    };
    const mitralScale = handleStripRequest(state, { kind: 'autoStripScale', target: 'mitral-inflow' }, marks);
    assert.ok(mitralScale?.kind === 'autoStripScale' && mitralScale.setup);
    assert.equal(
      mitralScale.setup.currentFits,
      false,
      'rendered bilateral aliasing in mitral window must force autoStripScale currentFits=false',
    );
    assert.ok(
      mitralScale.setup.scaleMps + mitralScale.setup.baselineShiftMps >
        pwAcq.spectral.scaleMps + pwAcq.spectral.baselineShiftMps + 0.15,
      `expanded aliased setup must open positive Nyquist above current +1.0 m/s, got ${JSON.stringify(mitralScale.setup)}`,
    );

    // When baseline is already shifted maximally (+0.78*scale) and still aliases, scaleMps itself must grow
    // (scaleMps=1.3, shift=+1.014 keeps |vMin|=0.286 above detectSpectralAliasing's 0.23 m/s clutter guard).
    const shiftedAcq = {
      ...pwAcq,
      gateDepthCm: 5.5,
      spectral: { ...pwAcq.spectral, scaleMps: 1.3, baselineShiftMps: 1.014 },
    };
    const shiftedRanges = new Float32Array(cols * 2);
    for (let c = 0; c < cols; c++) {
      shiftedRanges[2 * c] = -0.1;
      shiftedRanges[2 * c + 1] = 2.0;
    }
    const shiftedMitral = handleStripRequest(
      { ...state, acquired: shiftedAcq, velocityRanges: shiftedRanges },
      { kind: 'autoStripScale', target: 'mitral-inflow' },
      marks,
    );
    assert.ok(shiftedMitral?.kind === 'autoStripScale' && shiftedMitral.setup);
    assert.equal(shiftedMitral.setup.currentFits, false);
    assert.ok(
      shiftedMitral.setup.scaleMps > shiftedAcq.spectral.scaleMps,
      `maximally shifted aliased PW must raise scaleMps > ${shiftedAcq.spectral.scaleMps}, got ${shiftedMitral.setup.scaleMps}`,
    );

    // Diastolic wrap must NOT invalidate systolic LVOT fit (e.g. AR wrap outside ejection)
    const lvotScale = handleStripRequest(state, { kind: 'autoStripScale', target: 'lvot' }, marks);
    assert.ok(lvotScale?.kind === 'autoStripScale' && lvotScale.setup);
    assert.equal(
      lvotScale.setup.currentFits,
      true,
      'diastolic wrap outside systolic window must not falsely force LVOT currentFits=false',
    );

    // 3. Exact phase guards: IVRT wrap (< mitralOpen) must NOT flag mitral-inflow; severe AR edge wrap
    //    at ejectionStart/ejectionEnd (within ±0.02 trim) must NOT falsely reject LVOT even with explicit start/end.
    const edgeStrip = new Float32Array(cols * SPECTRAL_BINS);
    const lvotRanges = new Float32Array(cols * 2);
    for (let c = 0; c < cols; c++) {
      const ph = phase[c]!;
      lvotRanges[2 * c] = -0.75;
      lvotRanges[2 * c + 1] = 0.1;
      // Paint clean LVOT systolic ejection below baseline (-0.75 m/s) across [0.10, 0.40]
      if (ph >= marks.ejectionStart && ph <= marks.ejectionEnd) {
        const bLo = Math.round(((1.0 - -0.12) / 2.0) * SPECTRAL_BINS);
        const bHi = Math.round(((1.0 - -0.75) / 2.0) * SPECTRAL_BINS);
        for (let b = bLo; b <= bHi; b++) edgeStrip[c * SPECTRAL_BINS + b] = 0.85;
      }
      // Inject AR wrap strictly on ejection border/pre-post edges (ph <= 0.105 or ph >= 0.395) and IVRT (0.45..0.495)
      if (
        (ph >= 0.06 && ph <= marks.ejectionStart + 0.005) ||
        (ph >= marks.ejectionEnd - 0.005 && ph <= 0.495)
      ) {
        for (let b = 0; b < 4; b++) edgeStrip[c * SPECTRAL_BINS + b] = 0.9;
        for (let b = SPECTRAL_BINS - 4; b < SPECTRAL_BINS; b++) edgeStrip[c * SPECTRAL_BINS + b] = 0.9;
      }
    }
    const edgeState: StripRequestState = { ...state, stripSpectral: edgeStrip, velocityRanges: lvotRanges };
    const mitralIvrtOnly = handleStripRequest(edgeState, { kind: 'autoStripScale', target: 'mitral-inflow' }, marks);
    assert.ok(mitralIvrtOnly?.kind === 'autoStripScale' && mitralIvrtOnly.setup);
    assert.equal(
      mitralIvrtOnly.setup.currentFits,
      true,
      'IVRT wrap strictly before marks.mitralOpen must not falsely invalidate mitral-inflow',
    );
    const lvotEdgeAr = handleStripRequest(edgeState, { kind: 'autoStripScale', target: 'lvot' }, marks);
    assert.ok(lvotEdgeAr?.kind === 'autoStripScale' && lvotEdgeAr.setup);
    assert.equal(
      lvotEdgeAr.setup.currentFits,
      true,
      'AR edge wrap within ±0.02 of ejection bounds must not falsely invalidate LVOT',
    );
    // Explicit start/end path (autoTraceBeat with outflow:'lvot') with pre-ejection/post-closure AR wrap
    // outside [ejStart+0.02, ejEnd-0.02] must NOT falsely trigger scaleOnStrip aliasing.
    const padArStrip = new Float32Array(cols * SPECTRAL_BINS);
    for (let c = 0; c < cols; c++) {
      const ph = phase[c]!;
      if (ph >= marks.ejectionStart && ph <= marks.ejectionEnd) {
        const bLo = Math.round(((1.0 - -0.12) / 2.0) * SPECTRAL_BINS);
        const bHi = Math.round(((1.0 - -0.75) / 2.0) * SPECTRAL_BINS);
        for (let b = bLo; b <= bHi; b++) padArStrip[c * SPECTRAL_BINS + b] = 0.85;
      }
      // 1 border col inside ejection (c=6, ph=0.10) + pre/post AR wrap at c=5 (ph=0.083) & c=25 (ph=0.417):
      // autoTraceBeat pads ±1 col into [5..25], which has 3 wrapped cols outside [ejStart+0.02, ejEnd-0.02].
      if (ph >= 0.08 && ph <= marks.ejectionStart + 0.005 || (ph > marks.ejectionEnd && ph <= 0.44)) {
        for (let b = 0; b < 4; b++) padArStrip[c * SPECTRAL_BINS + b] = 0.9;
        for (let b = SPECTRAL_BINS - 4; b < SPECTRAL_BINS; b++) padArStrip[c * SPECTRAL_BINS + b] = 0.9;
      }
    }
    const lvotTraceClean = handleStripRequest(
      { ...edgeState, stripSpectral: padArStrip },
      { kind: 'autoTraceBeat', outflow: 'lvot' },
      marks,
    );
    assert.ok(
      lvotTraceClean?.kind === 'autoTraceBeat' && lvotTraceClean.result.ok,
      `LVOT autoTraceBeat with edge AR wrap only should succeed cleanly: ${JSON.stringify(lvotTraceClean)}`,
    );
  });

  it('synthesizes target phase in requestRouter for TDI without prior full-beat cine and guards mitral-inflow against closed IVRT leaflets', () => {
    // 1. Mitral inflow requested when cine stops in IVRT (mitral valve still closed, dist <= 0.14)
    for (const caseId of ['normal-excellent-window', 'hfref-severe-mr'] as const) {
      const { core, inp, truth } = coreAtView(caseId, 'a4c');
      try {
        const pm = core.phaseMarks();
        core.step(0.03, false);
        while (core.currentPhase < pm.mitralOpen - 0.04) core.step(0.03, false);
        assert.ok(core.currentPhase < pm.mitralOpen, `${caseId}: expected IVRT phase before mitralOpen`);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok, `${caseId} IVRT mitral-inflow target failed`);
        core.setInput({
          ...inp,
          modality: 'pw',
          cursorThetaRad: tgt.result.thetaRad,
          gateDepthCm: tgt.result.rCm,
          spectral: { ...spectralDefaultsFor('pw'), baselineShiftMps: tgt.result.recommendedBaselineShiftMps ?? 0.25 },
        });
        for (let i = 0; i < 24; i++) core.step(0.10, false, { render2d: false });
        const res = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
        assert.ok(
          res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'mitral-inflow',
          `${caseId} IVRT mitral-inflow measure failed: ${JSON.stringify(res)}`,
        );
        const err = Math.abs(Math.abs(res.result.e.velocityMps) / truth.mitral.ePeakMps - 1);
        assert.ok(err < 0.12, `${caseId} IVRT mitral E error ${(err * 100).toFixed(1)}%`);
      } finally {
        core.dispose();
      }
    }

    // 2. AF phaseMarks with hasAWave:false & aStart:0, plus IVRT frame closer to desiredPhase must NOT shadow a valid open-diastole frame
    {
      const { core, inp } = coreAtView(makeAfTestCase(), 'a4c');
      try {
        for (let i = 0; i < 20; i++) core.step(0.05, false);
        core.step(0.05);
        const rawPm = core.phaseMarks();
        const afZeroAStart = { ...rawPm, hasAWave: false, aStart: 0, aEnd: 0 };
        const realCine = (core as unknown as { cine: CineBuffer }).cine;
        const frames: CineFrame[] = [];
        for (let off = -(realCine.length - 1); off <= 0; off++) {
          const f = realCine.select(off);
          if (f) frames.push(f);
        }
        const desiredAf =
          afZeroAStart.mitralOpen + 0.42 * (Math.min(afZeroAStart.eEnd, 1) - afZeroAStart.mitralOpen);
        const openFrame = frames.find(
          (f) => f.phase >= afZeroAStart.mitralOpen + 0.04 && f.phase <= Math.min(afZeroAStart.eEnd, 0.96),
        );
        const ivrtBase = frames[0]!;
        assert.ok(openFrame, 'AF cine should have an open-diastole frame');

        // Put openFrame farther from desiredAf (~0.10 away) and a synthetic IVRT frame closer (~0.02 past mitralOpen, closer to desiredAf)
        const shadowedCine = new CineBuffer(8);
        const openClone: CineFrame = {
          ...openFrame,
          phase: Math.min(afZeroAStart.eEnd - 0.01, desiredAf + 0.09),
          acquisition: { ...openFrame.acquisition, phaseMarks: afZeroAStart },
        };
        const ivrtClone: CineFrame = {
          ...ivrtBase,
          // Corrupted structure (all zeros) so if IVRT shadowed openFrame, targeting would fail
          structure: new Uint8Array(ivrtBase.structure.length),
          phase: afZeroAStart.mitralOpen + 0.01,
          acquisition: { ...ivrtBase.acquisition, phaseMarks: afZeroAStart },
        };
        shadowedCine.capture(openClone);
        shadowedCine.capture(ivrtClone);
        const routerCtx = {
          flow: openClone.flow,
          input: inp,
          displayedFrame: ivrtClone,
          display: null,
          frame: null,
          heart: openClone.scene.heart,
          thorax: openClone.scene.thorax,
          tables: openClone.tables,
          experimental: null as never,
          mirrorLevel: 0,
          cine: shadowedCine,
          strips: null as never,
          prepareFrozenColor: () => {},
          phaseMarks: () => afZeroAStart,
          sceneAt: () => openClone.scene,
          getExplainTracer: () => null as never,
        } satisfies RequestRouterCtx;
        for (const target of ['mitral-inflow', 'tdi-septal', 'tdi-lateral'] as const) {
          const resp = routeSimRequest({ kind: 'autoDopplerTarget', target }, routerCtx);
          assert.ok(
            resp?.kind === 'autoDopplerTarget' && resp.result.ok,
            `AF aStart=0 with IVRT frame in cine must select openFrame for ${target}: ${JSON.stringify(resp)}`,
          );
        }
      } finally {
        core.dispose();
      }
    }

    // 3. TDI (septal, lateral, RV S') requested after a single 2D frame (no full-beat cine)
    for (const [caseId, viewId, entries] of [
      ['pericardial-effusion-tamponade', 'a4c', [['tdi-septal', 'tdi-e-prime'], ['tdi-lateral', 'tdi-e-prime']]],
      ['hocm-sam', 'a4c', [['tdi-lateral', 'tdi-e-prime']]],
      ['hocm-sam', 'rv-focused', [['rv-s-prime', 'rv-s-prime']]],
      ['aortic-regurgitation-severe', 'a4c', [['tdi-lateral', 'tdi-e-prime']]],
      ['mitral-stenosis-severe', 'rv-focused', [['rv-s-prime', 'rv-s-prime']]],
      ['aortic-stenosis-severe', 'rv-focused', [['rv-s-prime', 'rv-s-prime']]],
    ] as const) {
      const { core, inp, truth } = coreAtView(caseId, viewId);
      try {
        core.step(0.05, false);
        const aimed = entries.map(([target, measureTarget]) => {
          const tgt = core.request({ kind: 'autoDopplerTarget', target });
          assert.ok(
            tgt?.kind === 'autoDopplerTarget' && tgt.result.ok,
            `${caseId} ${target} single-frame target failed`,
          );
          return { target, measureTarget, thetaRad: tgt.result.thetaRad, rCm: tgt.result.rCm };
        });
        for (let idx = 0; idx < aimed.length; idx++) {
          const { target, measureTarget, thetaRad, rCm } = aimed[idx]!;
          if (idx > 0) core.setInput(inp);
          core.setInput({
            ...inp,
            modality: 'tdi',
            cursorThetaRad: thetaRad,
            gateDepthCm: rCm,
            spectral: spectralDefaultsFor('tdi'),
          });
          for (let i = 0; i < 23; i++) core.step(0.10, false, { render2d: false });
          const res = core.request({ kind: 'autoMeasureStrip', target: measureTarget });
          assert.ok(
            res?.kind === 'autoMeasureStrip' && res.result.ok,
            `${caseId} ${target} single-frame TDI measure failed: ${JSON.stringify(res)}`,
          );
          const vMps =
            res.result.target === 'tdi-e-prime'
              ? res.result.ePrime.velocityMps
              : res.result.target === 'rv-s-prime'
                ? res.result.sPrime.velocityMps
                : 0;
          const measuredCmps = Math.abs(vMps) * 100;
          const truthCmps =
            target === 'tdi-septal'
              ? truth.mitral.ePrimeSeptalCmps
              : target === 'tdi-lateral'
                ? truth.mitral.ePrimeLateralCmps
                : truth.rightHeart.sPrimeCmps;
          const relErr = Math.abs(measuredCmps / truthCmps - 1);
          assert.ok(
            relErr < 0.15,
            `${caseId} ${target} single-frame TDI ${measuredCmps.toFixed(2)} vs truth ${truthCmps.toFixed(2)} cm/s (${(relErr * 100).toFixed(1)}%)`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });
});
