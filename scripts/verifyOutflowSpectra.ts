import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { spectralDefaultsFor, spectralDisplayLevel } from '@/simulator/doppler/spectral/spectrum';

const [output, filter] = process.argv.slice(2);
assert(output, 'Indica un directorio para las tiras adquiridas.');
mkdirSync(output, { recursive: true });
const rows = [];
const adaptive = process.env.EKO_ADAPT_SPECTRA === '1';
for (const { id } of CASE_INPUTS.filter((c) => !filter || filter.split(',').includes(c.id))) {
  const scenarios = [
    { mode: 'pw', test: 'habitual' },
    { mode: 'cw', test: 'habitual' },
  ] as { mode: 'pw' | 'cw'; test: string; scale?: number; invert?: boolean }[];
  if (id === 'aortic-stenosis-severe') {
    scenarios.push(
      { mode: 'cw', test: 'recortada', scale: 1.5 },
      { mode: 'cw', test: 'recortada-invertida', scale: 1.5, invert: true },
      { mode: 'cw', test: 'escala-amplia', scale: 6 },
      { mode: 'cw', test: 'amplia-invertida', scale: 6, invert: true },
    );
  }
  for (const scenario of scenarios) {
    const { mode, test } = scenario;
    const base = baseInput({ display: { width: 480, height: 400 }, needStructure: true, quality: 'low' });
    const core = new SimulatorCore(loadCaseById(id), base);
    try {
      const p = core.request({ kind: 'canonicalControl', viewId: 'a5c' });
      assert(p?.kind === 'canonicalControl');
      const input = { ...base, probe: p.control };
      core.setInput(input);
      for (let i = 0; i < 30; i++) core.step(0.05, false);
      const g =
        mode === 'pw'
          ? core.request({ kind: 'autoLvotGate' })
          : core.request({ kind: 'autoDopplerTarget', target: 'av-cw' });
      assert(
        g && (g.kind === 'autoLvotGate' || g.kind === 'autoDopplerTarget') && g.result.ok,
        id + ' ubicación ' + mode,
      );
      const spectral = {
        ...spectralDefaultsFor(mode),
        baselineShiftMps: mode === 'pw' ? -0.25 : -1.5,
        ...(scenario.scale === undefined ? {} : { scaleMps: scenario.scale, baselineShiftMps: 0 }),
        invert: scenario.invert ?? false,
      };
      let acq = {
        ...input,
        modality: mode,
        spectral,
        cursorThetaRad: g.result.thetaRad,
        gateDepthCm: g.result.rCm,
      };
      core.setInput(acq);
      for (let i = 0; i < 70; i++) core.step(0.05, false);
      const outflow = mode === 'pw' ? 'lvot' : 'aortic';
      const original = core.request({ kind: 'autoTraceBeat', outflow });
      assert(original?.kind === 'autoTraceBeat');
      const adjustments = [];
      if (adaptive) {
        const proposed = core.request({ kind: 'autoStripScale', target: outflow });
        assert(proposed?.kind === 'autoStripScale' && proposed.setup);
        const next = proposed.setup;
        adjustments.push(next);
        acq = {
          ...acq,
          settings: { ...acq.settings, frequencyMHz: next.frequencyMHz },
          spectral: {
            ...acq.spectral,
            scaleMps: next.scaleMps,
            baselineShiftMps: next.baselineShiftMps,
            hprf: false,
          },
        };
        core.setInput(acq);
        for (let i = 0; i < 70; i++) core.step(0.05, false);
      }
      core.setInput({ ...acq, frozen: true });
      const f = core.step(0.05);
      assert(f?.acquisition);
      const r = core.request({ kind: 'autoTraceBeat', outflow });
      assert(r?.kind === 'autoTraceBeat');
      const ss = core.spectralStrip;
      assert(ss.data && ss.display);
      const failure =
        !adaptive && test.startsWith('recortada')
          ? 'clipped-envelope'
          : mode === 'cw' && id === 'mvp-primary-mr'
            ? 'mixed-jet'
            : mode === 'cw' && id === 'hocm-sam'
              ? 'subvalvular-flow'
              : mode === 'pw' &&
                  (id === 'hocm-sam' ||
                    (!adaptive && ['aortic-regurgitation-severe', 'aortic-stenosis-severe'].includes(id)))
                ? 'aliased'
                : undefined;
      assert.equal(r.result.ok ? undefined : r.result.reason, failure, id + ' ' + mode + ' ' + test);
      if (id === 'aortic-stenosis-severe' && mode === 'cw' && !failure) {
        assert(
          r.result.ok &&
            r.result.vmaxMps > 4 &&
            r.result.vmaxMps < 4.5 &&
            r.result.meanGradientMmHg > 40 &&
            r.result.meanGradientMmHg < 46,
        );
      }
      const unlabelled = core.request({ kind: 'autoTraceBeat' });
      assert(unlabelled?.kind === 'autoTraceBeat');
      // The two-click protocol VTI and the one-click button must agree on the same systolic interval.
      if (unlabelled.result.ok) {
        const curve = unlabelled.result;
        const x0 = curve.x0,
          x1 = x0 + (curve.velocitiesMps.length - 1) * curve.pixelsPerColumn;
        const selected = core.request({ kind: 'autoTrace', outflow, x0, x1 });
        assert(selected?.kind === 'autoTrace');
        assert.equal(
          selected.failure?.reason,
          r.result.ok ? undefined : r.result.reason,
          id + ' intervalo ' + test,
        );
        assert.equal(selected.velocitiesMps.length > 1, r.result.ok);
      }
      const spansBeats = core.request({ kind: 'autoTrace', outflow, x0: 0, x1: base.display.width - 1 });
      assert(spansBeats?.kind === 'autoTrace' && spansBeats.failure?.reason === 'incomplete-beat');
      const prefix = join(output, id + '-' + mode + '-' + test);
      writeFileSync(
        prefix + '.signal',
        Buffer.from(ss.data.buffer, ss.data.byteOffset, ss.data.byteLength),
      );
      writeFileSync(
        prefix + '.gray',
        // the stored display is the unclamped 0 dB level: as painted at 0 dB (the gain of these runs)
        Uint8Array.from(ss.display, (x) => Math.round(255 * spectralDisplayLevel(x, 0))),
      );
      rows.push({
        id,
        mode,
        test,
        gate: g.result,
        strip: f.strip,
        phaseMarks: f.acquisition.phaseMarks,
        spectral: acq.spectral,
        initialSpectral: spectral,
        adjustments,
        initial: original.result,
        cols: ss.cols,
        head: ss.head,
        phase: Array.from(ss.phase),
        beat: Array.from(ss.beatIndex),
        time: Array.from(ss.sampleTimeS),
        measured: r.result,
      });
      console.log(
        id,
        mode,
        test,
        r.result.ok
          ? [
              r.result.vtiCm.toFixed(1),
              r.result.vmaxMps.toFixed(2),
              r.result.meanGradientMmHg.toFixed(1),
            ].join(' ')
          : r.result.reason,
      );
    } finally {
      core.dispose();
    }
  }
}
writeFileSync(join(output, 'medidas.json'), JSON.stringify(rows) + '\n');
