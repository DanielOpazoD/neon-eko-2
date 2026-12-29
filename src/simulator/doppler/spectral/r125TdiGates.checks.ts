import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { spectralDefaultForView } from '@/app/store/acquisitionSlice';
import { baseInput } from '@/simulator/core/baseInput';
import { computePhaseMarks } from '@/simulator/core/beatChaining';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { supportedWavePeak } from '@/simulator/core/strip/denseWavePeak';
import { autoMeasureRvSPrime, autoMeasureTdiEPrime } from '@/simulator/core/strip/autoMeasureTdi';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { tdiPreset, tdiRidge } from './r125TdiStrip';
import { SPECTRAL_BINS, spectralDefaultsFor, spectralDisplayLevel, spectralRange } from './spectrum';

type Site = 'septal' | 'lateral' | 'rv';

test('30B · the first a′ column supports a fused e′ crest without diluting its measured velocity', () => {
  const n = 480, crest = 334, s = spectralDefaultsFor('tdi');
  const { vMin, vMax } = spectralRange(s);
  const dv = (vMax - vMin) / SPECTRAL_BINS;
  const strip = new Float32Array(n * SPECTRAL_BINS);
  const phase = Float32Array.from({ length: n }, (_, i) => i / n);
  const marks = {
    ejectionStart: 0.08, ejectionEnd: 0.5, endSystole: 0.5, mitralOpen: 0.6,
    aStart: (crest + 0.5) / n, aEnd: 0.98, eEnd: 0.85, hasAWave: true,
  };
  for (let i = crest - 6; i <= crest + 1; i++) {
    const peak = 0.135 - 0.017 * Math.abs(i - crest);
    const bin = Math.floor((vMax + peak) / dv);
    strip.set([0.6, 1, 0.6], i * SPECTRAL_BINS + bin - 1);
  }
  const r = autoMeasureTdiEPrime(
    strip, n, n, n, phase, new Uint32Array(n).fill(1), Float64Array.from(phase, p => 1 + p), s, marks, 'tdi',
  );
  assert.ok(r.ok && r.target === 'tdi-e-prime');
  assert.equal(r.ePrime.xPx, crest + 0.5);
  assert.ok(Math.abs(r.ePrime.velocityMps + 0.135) < dv);
});

function preset(id: string, site: Site) {
  const aim = tdiPreset(id, site === 'rv' ? 'rv-focused' : 'a4c');
  const gate = site === 'rv' ? aim.rvTdi : aim.a4cTdi?.[site];
  assert.ok(gate);
  return { probe: aim.control, ...gate };
}

function measureE(id: string) {
  const core = new SimulatorCore(loadCaseById(id), baseInput());
  try {
    const { heart, thorax } = core.models;
    const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
    core.setInput(baseInput({ probe }));
    core.step(0.025, false);
    const target = 'mitral-inflow';
    const gate = core.request({ kind: 'autoDopplerTarget', target });
    assert.ok(gate?.kind === 'autoDopplerTarget' && gate.result.ok);
    core.setInput(baseInput({
      probe, modality: 'pw', gateDepthCm: gate.result.rCm, cursorThetaRad: gate.result.thetaRad,
      spectral: { ...spectralDefaultsFor('pw'), ...spectralDefaultForView('pw', 'a4c', id, 'mitral') },
    }));
    for (let i = 0; i < 10; i++) core.step(0.1, false, { render2d: false });
    const r = core.request({ kind: 'autoMeasureStrip', target });
    assert.ok(r?.kind === 'autoMeasureStrip' && r.result.ok && r.result.target === target, JSON.stringify(r));
    return 100 * Math.abs(r.result.e.velocityMps);
  } finally {
    core.dispose();
  }
}

function tissueStrip(
  id: string, site: Site, gate: ReturnType<typeof preset>, axial: number, lateral: number, harmonics = true,
) {
  // Translate the fixed gate in the original beam basis, then re-aim the ray.
  // Repositioning the gate at each phase would instead track a material point.
  const r = gate.gateDepthCm + axial;
  const input = baseInput({
    probe: gate.probe, modality: 'tdi', display: { width: 480, height: 380 },
    settings: { ...baseInput().settings, harmonics },
    gateDepthCm: Math.hypot(r, lateral), cursorThetaRad: gate.cursorThetaRad + Math.atan2(lateral, r),
  });
  const core = new SimulatorCore(loadCaseById(id), input);
  try {
    for (let i = 0; i < 10; i++) core.step(0.1, false, { render2d: false });
    const { data, display, head, cols, phase, beatIndex, sampleTimeS } = core.spectralStrip;
    assert.ok(data && display && head > 200 && head < cols);
    const rv = site === 'rv';
    const target = rv ? 'rv-s-prime' : 'tdi-e-prime';
    const measure = () => core.request({ kind: 'autoMeasureStrip', target });
    const m = measure();
    assert.ok(m?.kind === 'autoMeasureStrip' && m.result.ok && m.result.target === target, JSON.stringify(m));
    const reading = m.result.target === 'tdi-e-prime' ? m.result.ePrime : m.result.sPrime;
    const peak = 100 * Math.abs(reading.velocityMps);
    const image = display.slice();
    display.fill(0);
    assert.deepEqual(measure(), m);
    const { tables } = core.models;
    const marks = computePhaseMarks(tables);
    const auto = rv ? autoMeasureRvSPrime : autoMeasureTdiEPrime;
    const direct = (paint: Float32Array) => auto(
      data, cols, cols, head, phase, beatIndex, sampleTimeS, input.spectral, marks, 'tdi', paint,
    );
    assert.deepEqual(direct(display), direct(image));

    // No separate LV a′ or S′ console measurements exist. Read the acquired
    // modal ridge through each phase window, rejecting isolated noise spikes.
    const { vMin, vMax } = spectralRange(input.spectral);
    const dv = (vMax - vMin) / SPECTRAL_BINS;
    const readRidge = tdiRidge(core.spectralStrip, input.spectral);
    function ridge(from: number, to: number, sign: number) {
      const band = readRidge(from, to, sign);
      const i = supportedWavePeak(band, 0, band.length - 1, dv * 100, 0.28);
      return i < 0 ? 0 : band[i]!;
    }

    if (rv) {
      // The wall filter must leave a dark central ±0.5 cm/s even on the high-power RV wall.
      let total = 0, count = 0, interior = 0;
      for (let j = 0; j < head; j++) {
        const systole = phase[j]! >= marks.ejectionStart && phase[j]! <= marks.ejectionEnd;
        for (let b = 0; b < SPECTRAL_BINS; b++) {
          const v = vMax - (b + 0.5) * dv;
          const k = j * SPECTRAL_BINS + b;
          if (Math.abs(v) < 0.005) {
            total += spectralDisplayLevel(image[k]!, 0);
            count++;
          }
          if (!axial && !lateral && systole && v > 0.02 && data[k]! > 0.35) {
            assert.ok(spectralDisplayLevel(image[k]!, 0) >= 40 / 255, 'RV TDI interior pinhole');
            interior++;
          }
        }
      }
      if (!axial && !lateral) assert.ok(interior > 100, 'missing RV S′ ridge');
      assert.ok(total / count < 0.03, 'bright RV baseline');
    } else if (id === 'normal-excellent-window' && !axial && !lateral) {
      for (const sign of [1, -1]) {
        assert.ok(ridge(0, marks.ejectionStart, sign) >= 1.5, 'biphasic IVCT');
        assert.ok(ridge(marks.ejectionEnd, marks.mitralOpen, sign) >= 1.5, 'biphasic IVRT');
      }
    }
    return {
      peak, a: rv ? 0 : ridge(marks.aStart, marks.aEnd, -1),
      s: rv ? peak : ridge(marks.ejectionStart, marks.ejectionEnd, 1),
      data, image,
    };
  } finally {
    core.dispose();
  }
}

test('30B · TDI fixed gates, ±2 mm, clinical separation, E/e′, T₁₁ and display independence', () => {
  const normal = 'normal-excellent-window';
  const eByCase = new Map<string, number>();
  const verify = (id: string, site: Site) => {
    const ph = loadCaseById(id).physiology;
    const rv = site === 'rv';
    if (!rv && !eByCase.has(id)) eByCase.set(id, measureE(id));
    const expected = rv ? ph.sPrimeTricuspidCmps : site === 'septal' ? ph.ePrimeSeptalCmps : ph.ePrimeLateralCmps;
    const gate = preset(id, site);
    const center = tissueStrip(id, site, gate, 0, 0);
    if (id === normal) {
      const fundamental = tissueStrip(id, site, gate, 0, 0, false);
      assert.deepEqual(fundamental.data, center.data, 'TDI signal changes with B-mode THI');
      assert.deepEqual(fundamental.image, center.image, 'TDI texture changes with B-mode THI');
    }
    for (const [dr, dl] of [[0, 0], [0.2, 0], [-0.2, 0], [0, 0.2], [0, -0.2]] as const) {
      const v = dr || dl ? tissueStrip(id, site, gate, dr, dl) : center;
      const label = JSON.stringify({ id, site, dr, dl, peak: v.peak, a: v.a, s: v.s });
      assert.ok(Math.abs(v.peak / expected - 1) < 0.15, label);
      assert.ok(Math.abs(v.peak - center.peak) < 0.8 && Math.abs(v.s - center.s) < 0.8, label);
      if (!rv) {
        const eOverEPrime = eByCase.get(id)! / v.peak;
        assert.ok(Math.abs(eOverEPrime / (100 * ph.ePeakMps / expected) - 1) < 0.2, label);
        assert.ok(v.a > 1 && Math.abs(v.a - center.a) < 0.8 && v.s > 2, label);
      }
    }
    return center;
  };
  const septal = verify(normal, 'septal'), lateral = verify(normal, 'lateral');
  const preserved = verify('hfpef-concentric-lvh', 'septal'), reduced = verify('hfref-severe-mr', 'septal');
  assert.ok(lateral.peak > septal.peak && septal.peak > preserved.peak && preserved.peak > reduced.peak);
  assert.ok(septal.s > preserved.s && preserved.s > reduced.s);
  const normalRv = verify(normal, 'rv'), phRv = verify('pulmonary-hypertension-rv', 'rv');
  assert.ok(normalRv.peak > phRv.peak);
  // Near-tied basal candidates in HFpEF and a swinging heart in tamponade
  // challenge coverage of S′ at a shifted gate even with a visible wall at ED.
  verify('hfpef-concentric-lvh', 'rv');
  verify('pericardial-effusion-tamponade', 'rv');
});
