import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { Structure } from '@/simulator/anatomy/tissue';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { spectralDefaultsFor, spectralDisplayLevel } from '@/simulator/doppler/spectral/spectrum';

const [out, raw] = process.argv.slice(2);
assert(out, 'Especifica un archivo JSON de salida.');
if (raw) mkdirSync(raw, { recursive: true });
const rows = [];
for (const { id } of CASE_INPUTS) {
  for (const target of ['mitral-inflow', 'tdi-septal', 'tdi-lateral', 'rv-s-prime', 'tapse'] as const) {
    const view = target === 'tapse' || target === 'rv-s-prime' ? 'rv-focused' : 'a4c';
    const inp = baseInput({ display: { width: 480, height: 380 }, needStructure: true });
    const core = new SimulatorCore(loadCaseById(id), inp);
    try {
      const p = core.request({ kind: 'canonicalControl', viewId: view });
      assert(p?.kind === 'canonicalControl');
      inp.probe = p.control;
      core.setInput(inp);
      for (let i = 0; i < 23; i++) core.step(0.05, false);
      const gate = core.request({ kind: 'autoDopplerTarget', target });
      assert(gate?.kind === 'autoDopplerTarget' && gate.result.ok);
      const g = gate.result;
      const spectral = spectralDefaultsFor(g.modality === 'tdi' ? 'tdi' : 'pw');
      if (g.recommendedBaselineShiftMps !== undefined)
        spectral.baselineShiftMps = g.recommendedBaselineShiftMps;
      const input = {
        ...inp,
        modality: g.modality,
        cursorThetaRad: g.thetaRad,
        gateDepthCm: g.rCm,
        spectral,
      };
      core.setInput(input);
      const acquired: Pick<SimOutput, 'polar' | 'structure' | 'phase' | 'beatIndex' | 'timeS'>[] = [];
      for (let i = 0; i < 50; i++) {
        const frame = core.step(0.05);
        assert(frame);
        acquired.push({
          polar: frame.polar,
          structure: frame.structure.slice(),
          phase: frame.phase,
          beatIndex: frame.beatIndex,
          timeS: frame.timeS,
        });
        core.recycle(frame.rgba);
      }
      core.setInput({ ...input, frozen: true });
      const f = core.step(0.05);
      assert(f?.acquisition);
      const m = core.request({
        kind: 'autoMeasureStrip',
        target: target.startsWith('tdi')
          ? 'tdi-e-prime'
          : target === 'tapse'
            ? 'tapse'
            : target === 'rv-s-prime'
              ? 'rv-s-prime'
              : 'mitral-inflow',
      });
      assert(m?.kind === 'autoMeasureStrip');
      const ss = core.spectralStrip,
        mm = core.mmodeStrip;
      const marks = f.acquisition.phaseMarks;
      const measured = m.result;
      const landmarks = measured.ok
        ? measured.target === 'mitral-inflow'
          ? [measured.e, ...(measured.a ? [measured.a] : [])]
          : measured.target === 'rv-s-prime'
            ? [measured.sPrime]
            : measured.target === 'tdi-e-prime'
              ? [measured.ePrime]
              : measured.target === 'tapse'
                ? [measured.ed, measured.es]
                : []
        : [];
      const siteAtPeak = landmarks.map((point) => {
        const col = Math.floor((point.xPx * ss.cols) / f.strip.width);
        const phase = (mm?.phase ?? ss.phase)[col]!;
        const frames = mm ? acquired : acquired.filter((frame) => frame.beatIndex === ss.beatIndex[col]);
        const sampleTime = ss.sampleTimeS[col]!;
        const pick = frames.reduce((best, frame) =>
          Math.abs(frame.timeS - sampleTime) < Math.abs(best.timeS - sampleTime) ? frame : best,
        );
        const z = 'depthCm' in point ? point.depthCm : g.rCm;
        const right = target === 'rv-s-prime' || target === 'tapse';
        const desired: number[] =
          target === 'mitral-inflow'
            ? [Structure.LvCavity]
            : right
              ? [Structure.RvWall, Structure.TricuspidAnnulus]
              : [
                  Structure.MitralAnnulus,
                  target === 'tdi-septal' ? Structure.LvWallSeptal : Structure.LvWallLateral,
                ];
        const { lines, samples, depthCm, sectorRad } = pick.polar;
        const l0 = Math.floor((g.thetaRad / sectorRad + 0.5) * lines),
          s0 = Math.floor((z / depthCm) * samples);
        let distance = Infinity;
        for (let l = 0; l < lines; l++)
          for (let s = 0; s < samples; s++) {
            if (!desired.includes(pick.structure[l * samples + s]!)) continue;
            const r = ((s + 0.5) / samples) * depthCm,
              theta = ((l + 0.5) / lines - 0.5) * sectorRad;
            distance = Math.min(
              distance,
              Math.hypot(
                r * Math.sin(theta) - z * Math.sin(g.thetaRad),
                r * Math.cos(theta) - z * Math.cos(g.thetaRad),
              ),
            );
          }
        return {
          column: col,
          phase,
          observedPhase: pick.phase,
          observedStructure: pick.structure[l0 * samples + s0],
          distanceToTargetMm: 10 * distance,
        };
      });
      rows.push({
        id,
        target,
        view,
        gate: g,
        site: f.gate,
        phaseMarks: marks,
        strip: f.strip,
        samplePhases: Array.from(mm?.phase ?? ss.phase),
        beats: Array.from(ss.beatIndex),
        siteAtPeak,
        samples: mm?.samples ?? 256,
        cols: mm?.cols ?? ss.cols,
        measured: m.result,
      });
      if (raw) {
        const values = mm?.grey ?? ss.display;
        assert(values);
        // the stored display is the unclamped 0 dB level: as painted at 0 dB (the gain of these runs)
        const grey = mm ? mm.grey : Uint8Array.from(values, (v) => Math.round(spectralDisplayLevel(v, 0) * 255));
        writeFileSync(join(raw, id + '-' + target + '.bin'), grey);
        if (!mm && ss.data)
          writeFileSync(
            join(raw, id + '-' + target + '-spectrum.bin'),
            Uint8Array.from(ss.data, (v) => Math.round(v * 255)),
          );
      }
    } finally {
      core.dispose();
    }
  }
  console.log(
    id,
    rows
      .slice(-5)
      .map((r) => (r.measured.ok ? r.measured.target : r.measured.reason))
      .join(' '),
  );
}
assert.equal(rows.length, CASE_INPUTS.length * 5);
for (const row of rows) {
  const m = row.measured;
  if (row.target === 'mitral-inflow' && row.id === 'mitral-stenosis-severe') {
    assert(!m.ok && m.reason === 'aliased');
  } else if (row.target === 'mitral-inflow' && row.id === 'pericardial-effusion-tamponade') {
    assert(!m.ok && m.reason === 'fused-waves');
  } else {
    assert(m.ok, row.id + ' ' + row.target);
    if (m.target === 'mitral-inflow' && row.id === 'hfref-severe-mr') assert.equal(m.a, null);
    if (m.target === 'tapse') assert(m.ed.xPx < m.es.xPx && m.ed.depthCm > m.es.depthCm);
  }
}
writeFileSync(out, JSON.stringify(rows) + '\n');
