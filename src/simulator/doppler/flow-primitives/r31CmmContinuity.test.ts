import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { normalizeCase } from '@/cases/normalizeCase';
import { makeAfTestCase } from '@/cases/testFixtures';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartPose';
import { Structure } from '@/simulator/anatomy/tissue';
import { buildBeatTables, cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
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
      const { heart, tables: baseTables, thorax } = buildCaseModels(c, REST_PATIENT);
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
      const { heart, tables: baseTables, thorax } = buildCaseModels(c, REST_PATIENT);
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

      // 2. Zero spurious residual diastolic inflow during early systole (phase = 0.01..0.25)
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
          assert.equal(
            qMv,
            0,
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
      const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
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

  it('eliminates vertical CMM strip wrap cliffs while keeping A4C beam Vp accurate (< 15% error) including HFrEF 100 bpm', () => {
    const hfref = loadCaseById('hfref-severe-mr');
    const hfref100 = normalizeCase({ ...hfref, rhythm: { ...hfref.rhythm, heartRateBpm: 100 } });
    const stripCases = [
      { label: 'hfref-88bpm', c: hfref, checkCliff: true },
      { label: 'hfref-100bpm', c: hfref100, checkCliff: false },
      { label: 'normal-65bpm', c: loadCaseById('normal-excellent-window'), checkCliff: true },
      { label: 'mitral-stenosis', c: loadCaseById('mitral-stenosis-severe'), checkCliff: true },
      { label: 'tamponade-108bpm', c: loadCaseById('pericardial-effusion-tamponade'), checkCliff: true },
    ] as const;

    for (const { label, c, checkCliff } of stripCases) {
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const probe = canonicalControl(getViewTarget('a4c')!, heart, thorax);
      const inp = baseInput({
        probe,
        modality: '2d',
        quality: 'low',
        rendererBackend: 'procedural',
        display: { width: 480, height: 360 },
      });
      const core = new SimulatorCore(c, inp);
      try {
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
        for (let i = 0; i < 110; i++) core.step(0.032);

        const strip = core.mmodeStrip!;
        const internals = core as unknown as {
          strips: { stripCmm: Float32Array | null };
          stripCtx(): StripCtx;
          cine: { newest: { spec: any; beam: any } };
        };
        const cmmBuf = internals.strips.stripCmm!;
        const cmmSamples = Math.floor(cmmBuf.length / strip.cols);
        const cols = Math.min(strip.cols, strip.head);
        const d = inp.settings.depthCm;

        // 1. Check CMM strip edge columns across the beat wrap: zero vertical cliff
        if (checkCliff) {
          let wc = -1;
          for (let col = 1; col < cols; col++) {
            if (strip.phase[col]! < strip.phase[col - 1]! - 0.5) wc = col;
          }
          assert.ok(wc > 40, `${label}: expected a beat wrap in CMM strip`);
          const winStart = Math.max(0, wc - 120);
          const winEnd = Math.min(cols - 1, wc + 8);
          const sApex = Math.max(0, Math.floor(((rTips - 5.5) / d) * cmmSamples));
          const sTips = Math.min(cmmSamples - 1, Math.floor((rTips / d) * cmmSamples));
          const lastColCounts = new Map<number, number>();
          let rowsWithFlow = 0;
          let rowsEndingAtWrap = 0;
          for (let s = sApex; s <= sTips; s++) {
            let lastCol = -1;
            for (let col = winStart; col <= winEnd; col++) {
              const v = cmmBuf[s * strip.cols + col]!;
              if (Number.isFinite(v) && v > 0.05) lastCol = col;
            }
            if (lastCol >= 0) {
              rowsWithFlow++;
              lastColCounts.set(lastCol, (lastColCounts.get(lastCol) ?? 0) + 1);
              if (Math.abs(lastCol - (wc - 1)) <= 1) rowsEndingAtWrap++;
            }
          }
          assert.ok(rowsWithFlow >= 35, `${label}: expected populated LV inflow rows, got ${rowsWithFlow}`);
          const maxSameCol = Math.max(...lastColCounts.values());
          assert.ok(
            maxSameCol / rowsWithFlow < 0.5,
            `${label}: vertical cliff detected (${maxSameCol}/${rowsWithFlow} = ${((100 * maxSameCol) / rowsWithFlow).toFixed(1)}% rows end on same col)`,
          );
          assert.equal(
            rowsEndingAtWrap,
            0,
            `${label}: expected 0 rows terminating at beat-wrap column ${wc - 1}, got ${rowsEndingAtWrap}`,
          );
        }

        // 2. Measure A4C CMM beam Vp (+4 cm beyond leaflet tips)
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
      } finally {
        core.dispose();
      }
    }
  });
});
