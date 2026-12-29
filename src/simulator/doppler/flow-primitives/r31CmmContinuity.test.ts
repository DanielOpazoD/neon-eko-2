import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { normalizeCase } from '@/cases/normalizeCase';
import { makeAfTestCase } from '@/cases/testFixtures';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartPose';
import { Structure } from '@/simulator/anatomy/tissue';
import { buildBeatTables, cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { CardiacClock } from '@/simulator/cardiac-cycle/clock';
import { baseInput } from '@/simulator/core/baseInput';
import { buildChainedBeatTables } from '@/simulator/core/beatChaining';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import type { StripCtx } from '@/simulator/core/stripEngine';
import { sampleCmmLineVelocity } from '@/simulator/core/strip/cmmVelocitySampler';
import { buildFlowParams, sampleFlow } from './flowField';
import {
  conventionalPropagation,
  flowPropagationCmps,
  INFLOW_CORE_CM,
  inflowAxial,
  inflowFlow,
  inflowTailFadeCapPhase,
} from './jetProfiles';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

describe('R31.2: Color M-mode beat-wrap continuity & Vp invariance', () => {
  const modelCache = new Map<string, ReturnType<typeof buildCaseModels>>();
  function cachedCaseModels(c: ReturnType<typeof loadCaseById>) {
    const key = `${c.id}|${c.rhythm.type}|${c.rhythm.heartRateBpm}|${c.seed}`;
    let m = modelCache.get(key);
    if (!m) {
      m = buildCaseModels(c, REST_PATIENT);
      modelCache.set(key, m);
    }
    return m;
  }

  it('dissipates distal mitral & tricuspid inflow smoothly below 1 cm/s across phase 0.999 -> 0.000 in all cases and stress beats', () => {
    const hfref = loadCaseById('hfref-severe-mr');
    const af = makeAfTestCase();
    const scenarios = [
      ...CASE_INPUTS.map((ci) => ({ label: ci.id, c: loadCaseById(ci.id), rrS: undefined as number | undefined })),
      { label: 'af-nominal', c: af, rrS: undefined },
      { label: 'af-short-125bpm', c: af, rrS: 0.48 },
      { label: 'af-long-63bpm', c: af, rrS: 0.95 },
      ...[90, 100, 110, 120].map((hr) => ({
        label: `hfref-${hr}bpm`,
        c: normalizeCase({ ...hfref, rhythm: { ...hfref.rhythm, heartRateBpm: hr } }),
        rrS: undefined,
      })),
    ];

    for (const { label, c, rrS } of scenarios) {
      const { heart, tables: baseTables, thorax } = cachedCaseModels(c);
      const tables =
        rrS !== undefined
          ? buildBeatTables(rrS, c.physiology, c.rhythm, c.hemodynamics)
          : baseTables;
      const flow = buildFlowParams(c, heart, tables, thorax);
      const zAnn999 = c.physiology.mapseCm * sampleTable(tables.longitudinal, 0.999);
      const zAnn000 = c.physiology.mapseCm * sampleTable(tables.longitudinal, 0.0);

      for (const zr of [2.8, 4.8, 5.8, 6.8]) {
        const ax999 = inflowAxial(zr, heart.lv.lengthCm - zAnn999, flow.mvAreaCm2 < 2.2);
        const ax000 = inflowAxial(zr, heart.lv.lengthCm - zAnn000, flow.mvAreaCm2 < 2.2);
        const q999 = inflowFlow(
          tables,
          0.999,
          zr,
          flow.inflowWaveCmps,
          tables.mitralFlowMlps,
          flow.inflowTailFadeCapPhase,
        );
        const q000 = inflowFlow(
          tables,
          0.0,
          zr,
          flow.inflowWaveCmps,
          tables.mitralFlowMlps,
          flow.inflowTailFadeCapPhase,
        );
        const v999 = (q999 / flow.mvAreaCm2) * ax999;
        const v000 = (q000 / flow.mvAreaCm2) * ax000;
        assert.equal(v000, 0, `${label} zr=${zr}: expected 0 cm/s at phase 0.000, got ${v000}`);
        assert.ok(
          Math.abs(v999 - v000) < 1.0,
          `${label} zr=${zr}: mitral wrap jump ${v999.toFixed(2)} -> ${v000.toFixed(2)} cm/s must be < 1 cm/s`,
        );

        // Default O(1) cap path (when maxFadePhase is omitted) must also stay < 1 cm/s
        const qDef999 = inflowFlow(tables, 0.999, zr, flow.inflowWaveCmps);
        const vDef999 = (qDef999 / flow.mvAreaCm2) * ax999;
        assert.ok(
          vDef999 < 1.0,
          `${label} zr=${zr}: default-cap wrap velocity ${vDef999.toFixed(2)} cm/s must be < 1 cm/s`,
        );
      }

      // Verify sampleFlow on LV mitral axis matches smooth dissipation at phase 0.999 -> 0.000
      const hp999 = computeHeartPose(heart, cycleStateAt(tables, 0.999));
      const hp000 = computeHeartPose(heart, cycleStateAt(tables, 0.0));
      const fs999 = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
      const fs000 = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
      for (const zr of [2.8, 4.8, 5.8]) {
        if (zr >= hp999.lengthNow - 0.5) continue;
        sampleFlow(
          flow,
          tables,
          hp999,
          0.999,
          flow.mvCenter.x + hp999.swingX,
          flow.mvCenter.y,
          hp999.zAnn + zr,
          fs999,
          Structure.LvCavity,
        );
        sampleFlow(
          flow,
          tables,
          hp000,
          0.0,
          flow.mvCenter.x + hp000.swingX,
          flow.mvCenter.y,
          hp000.zAnn + zr,
          fs000,
          Structure.LvCavity,
        );
        // Ignore holodiastolic AR jet in aortic-regurgitation-severe (which runs across QRS by design)
        if (flow.arEroCm2 === 0) {
          const vzJumpCmps = Math.abs(fs999.vz - fs000.vz) * 100;
          assert.ok(
            vzJumpCmps < 1.0,
            `${label} sampleFlow zr=${zr}: LV centerline wrap jump ${vzJumpCmps.toFixed(2)} cm/s must be < 1 cm/s`,
          );
        }
      }

      // Tricuspid distal inflow wrap continuity
      for (const zr of [2.5, 3.5, 4.5]) {
        const qTv999 = inflowFlow(
          tables,
          0.999,
          zr,
          flow.inflowWaveCmps,
          tables.tricuspidFlowMlps,
          flow.inflowTailFadeCapPhase,
        );
        const qTv000 = inflowFlow(
          tables,
          0.0,
          zr,
          flow.inflowWaveCmps,
          tables.tricuspidFlowMlps,
          flow.inflowTailFadeCapPhase,
        );
        const tvJump = Math.abs(qTv999 - qTv000) / flow.tvAreaCm2;
        assert.ok(
          tvJump < 1.0,
          `${label} TV zr=${zr}: tricuspid wrap jump ${tvJump.toFixed(2)} cm/s must be < 1 cm/s`,
        );
      }
    }
  });

  it('keeps leaflet-tip inflow (zr <= INFLOW_CORE_CM) bit-exact invariant and leaves zero early-systole residual', () => {
    const hfref = loadCaseById('hfref-severe-mr');
    const af = makeAfTestCase();
    const cases = [
      { label: 'normal-excellent-window', c: loadCaseById('normal-excellent-window'), rrS: undefined },
      { label: 'hfref-severe-mr', c: hfref, rrS: undefined },
      { label: 'mitral-stenosis-severe', c: loadCaseById('mitral-stenosis-severe'), rrS: undefined },
      { label: 'pericardial-effusion-tamponade', c: loadCaseById('pericardial-effusion-tamponade'), rrS: undefined },
      { label: 'af-nominal', c: af, rrS: undefined },
      { label: 'af-short-125bpm', c: af, rrS: 0.48 },
    ];

    for (const { label, c, rrS } of cases) {
      const { heart, tables: baseTables, thorax } = cachedCaseModels(c);
      const tables =
        rrS !== undefined
          ? buildBeatTables(rrS, c.physiology, c.rhythm, c.hemodynamics)
          : baseTables;
      const flow = buildFlowParams(c, heart, tables, thorax);

      // 1. Exact 0.000 delta at zr <= INFLOW_CORE_CM across the full cycle -> exact E, A, DT, VTI invariance
      let vtiRef = 0;
      let vtiGot = 0;
      let peakRef = 0;
      let peakGot = 0;
      const N = 400;
      const dt = tables.rrS / N;
      for (const zr of [0, 0.8, 1.2, INFLOW_CORE_CM]) {
        for (let i = 0; i < N; i++) {
          const ph = i / N;
          const refMv = sampleTable(tables.mitralFlowMlps, ph);
          const gotMv = inflowFlow(
            tables,
            ph,
            zr,
            flow.inflowWaveCmps,
            tables.mitralFlowMlps,
            flow.inflowTailFadeCapPhase,
          );
          assert.equal(gotMv, refMv, `${label} MV zr=${zr} ph=${ph}: leaflet-tip flow drifted`);
          const refTv = sampleTable(tables.tricuspidFlowMlps, ph);
          const gotTv = inflowFlow(
            tables,
            ph,
            zr,
            flow.inflowWaveCmps,
            tables.tricuspidFlowMlps,
            flow.inflowTailFadeCapPhase,
          );
          assert.equal(gotTv, refTv, `${label} TV zr=${zr} ph=${ph}: tricuspid leaflet-tip flow drifted`);
          if (zr === 1.2) {
            vtiRef += (refMv / flow.mvAreaCm2) * dt;
            vtiGot += (gotMv / flow.mvAreaCm2) * dt;
            peakRef = Math.max(peakRef, refMv / flow.mvAreaCm2);
            peakGot = Math.max(peakGot, gotMv / flow.mvAreaCm2);
          }
        }
      }
      assert.equal(vtiGot, vtiRef, `${label}: mitral VTI must be 100% invariant`);
      assert.equal(peakGot, peakRef, `${label}: mitral peak velocity must be 100% invariant`);

      // 2. No spurious inflow after MVC. Between QRS and closure only
      // the previous A wave can still enter at the leaflet tips.
      for (let ph = 0.01; ph <= 0.25; ph += 0.005) {
        for (const zr of [1.5, 2.8, 4.8, 5.8, 6.8]) {
          const qMv = inflowFlow(
            tables,
            ph,
            zr,
            flow.inflowWaveCmps,
            tables.mitralFlowMlps,
            flow.inflowTailFadeCapPhase,
          );
          const terminal = zr <= INFLOW_CORE_CM && ph < tables.timings.mvcS / tables.rrS;
          assert.equal(
            qMv,
            terminal ? sampleTable(tables.mitralFlowMlps, ph) : 0,
            `${label} ph=${ph.toFixed(3)} zr=${zr}: spurious early-systole mitral inflow ${qMv}`,
          );
        }
      }
    }
  });

  it('preserves analytical Vp within < 3% across all clinical cases including 100 bpm HFrEF tachycardia', () => {
    const hfref = loadCaseById('hfref-severe-mr');
    const af = makeAfTestCase();
    const cases = [
      ...CASE_INPUTS.map((ci) => ({ label: ci.id, c: loadCaseById(ci.id) })),
      { label: 'af-nominal', c: af },
      {
        label: 'hfref-90bpm',
        c: normalizeCase({ ...hfref, rhythm: { ...hfref.rhythm, heartRateBpm: 90 } }),
      },
      {
        label: 'hfref-100bpm',
        c: normalizeCase({ ...hfref, rhythm: { ...hfref.rhythm, heartRateBpm: 100 } }),
      },
    ];

    for (const { label, c } of cases) {
      const { heart, tables, thorax } = cachedCaseModels(c);
      const flow = buildFlowParams(c, heart, tables, thorax);
      const vpTruth = flowPropagationCmps(c);
      const vpUnfaded = conventionalPropagation(
        tables,
        c.physiology.mapseCm,
        heart.lv.lengthCm,
        flow.mvAreaCm2,
        flow.inflowWaveCmps,
        0,
      );
      const vpFaded = conventionalPropagation(
        tables,
        c.physiology.mapseCm,
        heart.lv.lengthCm,
        flow.mvAreaCm2,
        flow.inflowWaveCmps,
        flow.inflowTailFadeCapPhase,
      );
      const vpDefaultCap = conventionalPropagation(
        tables,
        c.physiology.mapseCm,
        heart.lv.lengthCm,
        flow.mvAreaCm2,
        flow.inflowWaveCmps,
      );

      assert.ok(Number.isFinite(vpFaded), `${label}: conventionalPropagation returned NaN`);
      assert.ok(
        Math.abs(vpFaded - vpTruth) / vpTruth < 0.03,
        `${label}: faded Vp (${vpFaded.toFixed(2)}) drifted > 3% from truth (${vpTruth})`,
      );
      assert.ok(
        Math.abs(vpFaded - vpUnfaded) / vpUnfaded < 0.005,
        `${label}: faded Vp (${vpFaded.toFixed(2)}) diverged from un-faded (${vpUnfaded.toFixed(2)})`,
      );
      assert.equal(vpDefaultCap, vpFaded, `${label}: conventionalPropagation default cap mismatch`);
      assert.ok(
        (flow.inflowTailFadeCapPhase ?? 0) > 0 &&
          flow.inflowTailFadeCapPhase ===
            inflowTailFadeCapPhase(
              tables,
              c.physiology.mapseCm,
              heart.lv.lengthCm,
              flow.mvAreaCm2,
              flow.inflowWaveCmps,
            ),
        `${label}: flow.inflowTailFadeCapPhase must match inflowTailFadeCapPhase`,
      );
    }
  });

  it('eliminates vertical CMM strip wrap cliffs while keeping A4C beam Vp accurate (< 15% error) including HFrEF 100 bpm and extreme tachycardia', () => {
    const hfref = loadCaseById('hfref-severe-mr');
    const asSevere = loadCaseById('aortic-stenosis-severe');
    const stripCases = [
      { label: 'hfref-88bpm', c: hfref, checkVp: true },
      { label: 'hfref-100bpm', c: normalizeCase({ ...hfref, rhythm: { ...hfref.rhythm, heartRateBpm: 100 } }), checkVp: true },
      { label: 'hfref-115bpm', c: normalizeCase({ ...hfref, rhythm: { ...hfref.rhythm, heartRateBpm: 115 } }), checkVp: false },
      { label: 'hfref-125bpm', c: normalizeCase({ ...hfref, rhythm: { ...hfref.rhythm, heartRateBpm: 125 } }), checkVp: false },
      { label: 'hfref-140bpm', c: normalizeCase({ ...hfref, rhythm: { ...hfref.rhythm, heartRateBpm: 140 } }), checkVp: false },
      { label: 'as-100bpm', c: normalizeCase({ ...asSevere, rhythm: { ...asSevere.rhythm, heartRateBpm: 100 } }), checkVp: false },
      { label: 'as-150bpm', c: normalizeCase({ ...asSevere, rhythm: { ...asSevere.rhythm, heartRateBpm: 150 } }), checkVp: false },
      { label: 'normal-65bpm', c: loadCaseById('normal-excellent-window'), checkVp: true },
      { label: 'mitral-stenosis', c: loadCaseById('mitral-stenosis-severe'), checkVp: true },
      { label: 'tamponade-108bpm', c: loadCaseById('pericardial-effusion-tamponade'), checkVp: true },
    ] as const;

    for (const { label, c, checkVp } of stripCases) {
      const init = baseInput({
        modality: '2d',
        quality: 'low',
        rendererBackend: 'procedural',
        display: { width: 480, height: 360 },
      });
      const core = new SimulatorCore(c, init);
      try {
        const { heart, thorax } = core.models;
        const probe = canonicalControl(getViewTarget('a4c')!, heart, thorax);
        const inp = { ...init, probe };
        core.setInput(inp);
        for (let i = 0; i < 16; i++) core.step(0.05, false);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok, `${label}: target failed`);
        const rTips = tgt.result.rCm;
        const theta = tgt.result.thetaRad;
        core.setInput({
          ...inp,
          modality: 'cmm',
          cursorThetaRad: theta,
          gateDepthCm: rTips,
          spectral: { ...inp.spectral, sweepSpeedMmPerS: 100 },
        });
        // Warm the M-mode phase-bin cache (>= 95% traced) then record until a complete post-warmup
        // beat wrap sits cleanly inside [120, written - 8] (immune to host CPU-budget & phase jitter).
        const findCompleteWrapT = (st: NonNullable<SimulatorCore['mmodeStrip']>): number => {
          const w = Math.min(st.cols, st.head);
          const colAt = (t: number): number => (st.head >= st.cols ? (st.head + t) % st.cols : t);
          let found = -1;
          for (let t = 120; t <= w - 8; t++) {
            if (st.phase[colAt(t)]! < st.phase[colAt(t - 1)]! - 0.5) found = t;
          }
          return found;
        };
        let warmed = false;
        let postWarmSteps = 0;
        const beatSteps = Math.ceil((60 / c.rhythm.heartRateBpm) / 0.10) + 3;
        for (let i = 0; i < 200; i++) {
          core.step(0.10, false, { render2d: false });
          const st = core.mmodeStrip;
          if (!st) continue;
          if (!warmed && st.traced >= st.bins) warmed = true;
          else if (warmed && ++postWarmSteps >= beatSteps && findCompleteWrapT(st) >= 120) break;
        }

        const strip = core.mmodeStrip!;
        const internals = core as unknown as {
          strips: { stripCmm: Float32Array | null };
          stripCtx(): StripCtx;
          cine: { newest: { spec: any; beam: any } };
        };
        const cmmBuf = internals.strips.stripCmm!;
        const cmmSamples = Math.floor(cmmBuf.length / strip.cols);
        const d = inp.settings.depthCm;

        // 1. Check CMM strip edge columns across the latest complete beat wrap (ring-buffer safe)
        const written = Math.min(strip.cols, strip.head);
        const colAt = (t: number): number =>
          strip.head >= strip.cols ? (strip.head + t) % strip.cols : t;
        const wrapT = findCompleteWrapT(strip);
        assert.ok(wrapT >= 120, `${label}: expected a complete beat wrap in CMM strip`);
        const winStart = wrapT - 120;
        const winEnd = Math.min(written - 1, wrapT + 6);
        const sApex = Math.max(0, Math.floor(((rTips - 5.5) / d) * cmmSamples));
        const sTips = Math.min(cmmSamples - 1, Math.floor((rTips / d) * cmmSamples));
        const lastTCounts = new Map<number, number>();
        let rowsWithFlow = 0;
        let rowsEndingAtWrap = 0;
        for (let s = sApex; s <= sTips; s++) {
          let lastT = -1;
          for (let t = winStart; t <= winEnd; t++) {
            const v = cmmBuf[s * strip.cols + colAt(t)]!;
            if (Number.isFinite(v) && v > 0.05) lastT = t;
          }
          if (lastT >= 0) {
            rowsWithFlow++;
            lastTCounts.set(lastT, (lastTCounts.get(lastT) ?? 0) + 1);
            if (lastT === wrapT - 1 || lastT === wrapT) rowsEndingAtWrap++;
          }
        }
        assert.ok(rowsWithFlow >= 35, `${label}: expected populated LV inflow rows, got ${rowsWithFlow}`);
        const maxSameCol = Math.max(...lastTCounts.values());
        assert.ok(
          maxSameCol / rowsWithFlow < 0.5,
          `${label}: vertical cliff detected (${maxSameCol}/${rowsWithFlow} = ${((100 * maxSameCol) / rowsWithFlow).toFixed(1)}% rows end on same col)`,
        );
        assert.equal(
          rowsEndingAtWrap,
          0,
          `${label}: expected 0 rows terminating at beat-wrap column ${colAt(wrapT - 1)}, got ${rowsEndingAtWrap}`,
        );

        // 2. Measure A4C CMM beam Vp (+4 cm beyond leaflet tips) where diastole fits a 4 cm Vp horizon
        if (checkVp) {
          const ctx = internals.stripCtx();
          const tBeat = ctx.tables;
          const { spec, beam } = internals.cine.newest;
          const S = spec.samples;
          const siTips = Math.max(0, Math.min(S - 1, Math.round((rTips / spec.depthCm) * S - 0.5)));
          const si4 = Math.max(0, Math.min(S - 1, Math.round(((rTips - 4.0) / spec.depthCm) * S - 0.5)));
          const lineAmp = new Float32Array(S);
          const lineSt = new Uint8Array(S);
          const lineTr = new Float32Array(S);
          const lineTi = new Uint8Array(S);
          const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
          const tm = tBeat.timings;
          const t0 = tm.mitralOpenS;
          const eEnd = Math.min(
            tBeat.rrS,
            t0 + 0.5,
            tm.hasAWave ? Math.max(tm.aStartS, t0 + tm.eAccelS + 0.05) : Infinity,
          );
          const vTipsSeries: number[] = [];
          const v4Series: number[] = [];
          const ts: number[] = [];
          let vTips = 0;
          for (let t = t0; t < tBeat.rrS; t += 0.002) {
            const ph = t / tBeat.rrS;
            const scene = ctx.scene(ph);
            ctx.procedural.renderMmodeLine(scene, beam, spec, S, theta, 0, lineAmp, lineSt, lineTr, lineTi);
            const cmm = sampleCmmLineVelocity(beam, spec, ph, theta, scene, S, lineSt, lineTr, lineTi, ctx, fs);
            const vt = Number.isFinite(cmm.velocity[siTips]) ? cmm.velocity[siTips]! : 0;
            const v4c = Number.isFinite(cmm.velocity[si4]) ? cmm.velocity[si4]! : 0;
            if (t <= eEnd) vTips = Math.max(vTips, vt);
            vTipsSeries.push(vt);
            v4Series.push(v4c);
            ts.push(t);
          }
          const iso = 0.5 * vTips;
          let tTips50 = -1;
          let t450 = -1;
          for (let i = 0; i < ts.length; i++) {
            if (tTips50 < 0 && vTipsSeries[i]! >= iso) tTips50 = ts[i]!;
            if (t450 < 0 && v4Series[i]! >= iso) t450 = ts[i]!;
          }
          const measVp = tTips50 >= 0 && t450 > tTips50 ? 4.0 / (t450 - tTips50) : Number.NaN;
          const truthVp = flowPropagationCmps(c);
          assert.ok(
            Number.isFinite(measVp) && Math.abs(measVp - truthVp) / truthVp < 0.15,
            `${label}: measured A4C CMM Vp (${measVp.toFixed(1)} cm/s) drifted >= 15% from truth (${truthVp} cm/s)`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('prevents fade-cap collapse across 40 chained AFib beats and intermediate tachycardic HFrEF/AS beats', () => {
    // 1. 40 real chained AFib beats (CardiacClock + buildChainedBeatTables), including ultra-short beats (~391 ms)
    const af = makeAfTestCase();
    const { heart: afHeart, tables: nomAf, thorax: afThorax } = cachedCaseModels(af);
    const clock = new CardiacClock(af.rhythm, af.seed);
    let prev = nomAf;
    let timeS = 0;
    for (let beat = 0; beat < 40; beat++) {
      const cur = clock.current;
      const bt = buildChainedBeatTables(af, cur, timeS, false, prev, nomAf);
      prev = bt;
      const flow = buildFlowParams(af, afHeart, bt, afThorax);
      const capMs = (flow.inflowTailFadeCapPhase ?? 0) * bt.rrS * 1000;
      assert.ok(
        capMs >= 7.9,
        `AFib beat ${beat} (rr=${(bt.rrS * 1000).toFixed(0)}ms): fade cap collapsed to ${capMs.toFixed(2)} ms`,
      );
      const zAnn999 = af.physiology.mapseCm * sampleTable(bt.longitudinal, 0.999);
      for (const zr of [2.8, 4.8, 5.8, 6.8]) {
        const ax = inflowAxial(zr, afHeart.lv.lengthCm - zAnn999, flow.mvAreaCm2 < 2.2);
        const v999 =
          (inflowFlow(bt, 0.999, zr, flow.inflowWaveCmps, bt.mitralFlowMlps, flow.inflowTailFadeCapPhase) /
            flow.mvAreaCm2) *
          ax;
        const v000 =
          (inflowFlow(bt, 0.0, zr, flow.inflowWaveCmps, bt.mitralFlowMlps, flow.inflowTailFadeCapPhase) /
            flow.mvAreaCm2) *
          ax;
        assert.equal(v000, 0, `AFib beat ${beat} zr=${zr}: expected 0 at phase 0.000`);
        assert.ok(
          v999 < 3.0,
          `AFib beat ${beat} (rr=${(bt.rrS * 1000).toFixed(0)}ms) zr=${zr}: v999=${v999.toFixed(2)} cm/s >= 3 cm/s`,
        );
      }
      // Verify analytical Vp invariance whenever faded Vp is defined
      const vpFaded = conventionalPropagation(
        bt,
        af.physiology.mapseCm,
        afHeart.lv.lengthCm,
        flow.mvAreaCm2,
        flow.inflowWaveCmps,
        flow.inflowTailFadeCapPhase,
      );
      if (Number.isFinite(vpFaded)) {
        const vpUnfaded = conventionalPropagation(
          bt,
          af.physiology.mapseCm,
          afHeart.lv.lengthCm,
          flow.mvAreaCm2,
          flow.inflowWaveCmps,
          0,
        );
        assert.ok(
          Math.abs(vpFaded - vpUnfaded) / vpUnfaded < 0.03,
          `AFib beat ${beat}: faded Vp (${vpFaded.toFixed(2)}) drifted from un-faded (${vpUnfaded.toFixed(2)})`,
        );
      }
      // Verify tricuspid inflow uses RV diastole cap independently of mitral Vp cap
      const hp999 = computeHeartPose(afHeart, cycleStateAt(bt, 0.999));
      const hp000 = computeHeartPose(afHeart, cycleStateAt(bt, 0.0));
      const tv999 = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
      const tv000 = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
      sampleFlow(
        flow,
        bt,
        hp999,
        0.999,
        flow.tvCenter.x + hp999.swingX,
        flow.tvCenter.y,
        flow.tvCenter.z + hp999.tvZ + 3.0,
        tv999,
        Structure.RvCavity,
      );
      sampleFlow(
        flow,
        bt,
        hp000,
        0.0,
        flow.tvCenter.x + hp000.swingX,
        flow.tvCenter.y,
        flow.tvCenter.z + hp000.tvZ + 3.0,
        tv000,
        Structure.RvCavity,
      );
      assert.ok(
        Math.abs(tv999.vz - tv000.vz) * 100 < 3.0,
        `AFib beat ${beat}: RV tricuspid wrap jump ${(Math.abs(tv999.vz - tv000.vz) * 100).toFixed(2)} cm/s >= 3 cm/s`,
      );
      timeS += cur.rrS + 1e-4;
      clock.advance(cur.rrS + 1e-4);
    }

    // 2. Tachycardic HFrEF (100, 115, 125, 140 bpm) & AS (100, 150 bpm): zero cap collapse & < 1 cm/s wrap jump
    const hfref = loadCaseById('hfref-severe-mr');
    const asSevere = loadCaseById('aortic-stenosis-severe');
    const tachyCases = [
      ...[100, 115, 125, 140].map((hr) => ({
        label: `hfref-${hr}bpm`,
        c: normalizeCase({ ...hfref, rhythm: { ...hfref.rhythm, heartRateBpm: hr } }),
      })),
      ...[100, 150].map((hr) => ({
        label: `as-${hr}bpm`,
        c: normalizeCase({ ...asSevere, rhythm: { ...asSevere.rhythm, heartRateBpm: hr } }),
      })),
    ];
    for (const { label, c } of tachyCases) {
      const { heart, tables, thorax } = cachedCaseModels(c);
      const flow = buildFlowParams(c, heart, tables, thorax);
      const capMs = (flow.inflowTailFadeCapPhase ?? 0) * tables.rrS * 1000;
      assert.ok(capMs >= 7.9, `${label}: fade cap collapsed to ${capMs.toFixed(2)} ms`);
      const zAnn999 = c.physiology.mapseCm * sampleTable(tables.longitudinal, 0.999);
      for (const zr of [2.8, 4.8, 5.8, 6.8]) {
        const ax = inflowAxial(zr, heart.lv.lengthCm - zAnn999, flow.mvAreaCm2 < 2.2);
        const v999 =
          (inflowFlow(
            tables,
            0.999,
            zr,
            flow.inflowWaveCmps,
            tables.mitralFlowMlps,
            flow.inflowTailFadeCapPhase,
          ) /
            flow.mvAreaCm2) *
          ax;
        assert.ok(v999 < 1.0, `${label} zr=${zr}: v999=${v999.toFixed(2)} cm/s must be < 1 cm/s`);
      }
      const vpFaded = conventionalPropagation(
        tables,
        c.physiology.mapseCm,
        heart.lv.lengthCm,
        flow.mvAreaCm2,
        flow.inflowWaveCmps,
        flow.inflowTailFadeCapPhase,
      );
      if (Number.isFinite(vpFaded)) {
        const vpTruth = flowPropagationCmps(c);
        assert.ok(
          Math.abs(vpFaded - vpTruth) / vpTruth < 0.03,
          `${label}: faded Vp (${vpFaded.toFixed(2)}) drifted > 3% from truth (${vpTruth})`,
        );
      }
    }
  });

  it('guards defensively against non-positive or non-finite waveCmps, rrS, phase, zr, and maxFadePhase', () => {
    const c = loadCaseById('hfref-severe-mr');
    const { heart, tables, thorax } = cachedCaseModels(c);
    const flow = buildFlowParams(c, heart, tables, thorax);
    const badRrTables = { ...tables, rrS: 0 };
    const negRrTables = { ...tables, rrS: -0.5 };
    const nanRrTables = { ...tables, rrS: Number.NaN };

    for (const wave of [0, -20, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      assert.equal(inflowFlow(tables, 0.75, 4.5, wave), 0);
      assert.equal(inflowTailFadeCapPhase(tables, c.physiology.mapseCm, heart.lv.lengthCm, flow.mvAreaCm2, wave), 0);
    }
    for (const badTables of [badRrTables, negRrTables, nanRrTables]) {
      assert.equal(inflowFlow(badTables, 0.75, 4.5, flow.inflowWaveCmps), 0);
      assert.equal(
        inflowTailFadeCapPhase(badTables, c.physiology.mapseCm, heart.lv.lengthCm, flow.mvAreaCm2, flow.inflowWaveCmps),
        0,
      );
    }
    assert.equal(inflowFlow(tables, Number.NaN, 4.5, flow.inflowWaveCmps), 0);
    assert.equal(inflowFlow(tables, Number.POSITIVE_INFINITY, 4.5, flow.inflowWaveCmps), 0);
    assert.equal(inflowFlow(tables, 0.75, Number.NaN, flow.inflowWaveCmps), 0);

    // NaN / Infinity maxFadePhase falls back cleanly to default cap; negative clamps to 0 (un-faded, finite)
    const qDefault = inflowFlow(tables, 0.999, 5.8, flow.inflowWaveCmps);
    const qNanCap = inflowFlow(tables, 0.999, 5.8, flow.inflowWaveCmps, tables.mitralFlowMlps, Number.NaN);
    const qInfCap = inflowFlow(tables, 0.999, 5.8, flow.inflowWaveCmps, tables.mitralFlowMlps, Number.POSITIVE_INFINITY);
    const qNegCap = inflowFlow(tables, 0.999, 5.8, flow.inflowWaveCmps, tables.mitralFlowMlps, -0.5);
    const qZeroCap = inflowFlow(tables, 0.999, 5.8, flow.inflowWaveCmps, tables.mitralFlowMlps, 0);
    assert.equal(qNanCap, qDefault);
    assert.equal(qInfCap, qDefault);
    assert.equal(qNegCap, qZeroCap);
    assert.ok(Number.isFinite(qNanCap) && Number.isFinite(qNegCap) && qNanCap < 1.0);
  });
});
