import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput, SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { SPECTRAL_BINS, spectralDefaultsFor, spectralDisplayLevel, spectralRange } from '@/simulator/doppler/spectral/spectrum';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

/** Median display grey (0 dB gain) in `[bandLo, bandHi]` m/s per strip column, with its cardiac phase. */
function bandGreyByColumn(
  core: SimulatorCore,
  spectral: ReturnType<typeof spectralDefaultsFor>,
  bandLo: number,
  bandHi: number,
): { phase: number; grey: number }[] {
  const st = core.spectralStrip!;
  const { vMin, vMax } = spectralRange(spectral);
  const out: { phase: number; grey: number }[] = [];
  for (let col = 0; col < Math.min(st.cols, st.head); col++) {
    const vals: number[] = [];
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * (vMax - vMin);
      if (v >= bandLo && v <= bandHi) vals.push(spectralDisplayLevel(st.display![col * SPECTRAL_BINS + b]!, 0));
    }
    vals.sort((a, b) => a - b);
    out.push({ phase: st.phase[col]!, grey: vals[vals.length >> 1]! * 255 });
  }
  return out;
}

function phaseMean(cols: readonly { phase: number; grey: number }[], lo: number, hi: number): number {
  const g = cols.filter((c) => c.phase >= lo && c.phase < hi).map((c) => c.grey);
  assert.ok(g.length > 5, `columns in ${lo}-${hi}`);
  return g.reduce((s, x) => s + x, 0) / g.length;
}

/** Median display grey (0 dB gain) of the flow-free +0.2..+0.5 m/s band, per strip column, with the column's phase. */
function lvotBandByColumn() {
  const c = loadCaseById('normal-excellent');
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const base: SimInput = {
    ...baseInput(),
    probe: canonicalControl(getViewTarget('a5c'), heart, thorax),
    modality: '2d',
    quality: 'high',
    rendererBackend: 'procedural',
    display: { width: 480, height: 380 },
  };
  const core = new SimulatorCore(c, base);
  try {
    for (let i = 0; i < 18; i++) core.step(0.05);
    const res = core.request({ kind: 'autoDopplerTarget', target: 'lvot' });
    assert.ok(res?.kind === 'autoDopplerTarget' && res.result.ok, 'one-click LVOT gate');
    const tg = res.result;
    const spectral = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: -0.4 };
    core.setInput({ ...base, modality: 'pw', spectral, cursorThetaRad: tg.thetaRad, gateDepthCm: tg.rCm });
    for (let i = 0; i < 64; i++) core.step(0.05);
    return bandGreyByColumn(core, spectral, 0.2, 0.5);
  } finally {
    core.dispose();
  }
}

describe('LVOT PW background haze', () => {
  it('stays on through the beat: the sample volume is judged on the LVOT section, not on the label that flips under it', () => {
    const cols = lvotBandByColumn();
    const early = phaseMean(cols, 0.12, 0.22);
    const mid = phaseMean(cols, 0.3, 0.55);
    const late = phaseMean(cols, 0.7, 0.9);
    // before: early systole and mid-diastole black (≈0), the +12 dB band only from mid-ejection to early diastole
    assert.ok(early > 8 && late > 8, `haze present outside mid-ejection (early ${early.toFixed(1)}, late ${late.toFixed(1)})`);
    // within 3 dB of the 42 dB display range (≈18/255)
    assert.ok(Math.abs(early - late) < 18 && Math.abs(mid - late) < 18,
      `no step in the haze (early ${early.toFixed(1)}, mid ${mid.toFixed(1)}, late ${late.toFixed(1)} /255)`);
  });

  it('does not leak LVOT diffuse haze into MS A5C or HOCM A4C mitral PW gates from peripheral taps', () => {
    for (const [caseId, viewId] of [
      ['mitral-stenosis-severe', 'a5c'],
      ['hocm-sam', 'a4c'],
    ] as const) {
      const c = loadCaseById(caseId);
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const base: SimInput = {
        ...baseInput(),
        probe: canonicalControl(getViewTarget(viewId), heart, thorax),
        modality: '2d',
        quality: 'low',
        rendererBackend: 'procedural',
        display: { width: 480, height: 380 },
      };
      const core = new SimulatorCore(c, base);
      try {
        for (let i = 0; i < 18; i++) core.step(0.05);
        const res = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
        assert.ok(res?.kind === 'autoDopplerTarget' && res.result.ok, `${caseId} ${viewId} mitral-inflow target`);
        const spectral = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 0.4 };
        core.setInput({
          ...base,
          modality: 'pw',
          spectral,
          cursorThetaRad: res.result.thetaRad,
          gateDepthCm: res.result.rCm,
        });
        for (let i = 0; i < 64; i++) core.step(0.05);
        // Diffuse LVOT haze spreads evenly across every velocity bin: flow-free bins stay dark when gate center is outside LVOT
        const diaNeg = phaseMean(bandGreyByColumn(core, spectral, -0.5, -0.2), 0.55, 0.92);
        const sysPos = phaseMean(bandGreyByColumn(core, spectral, 0.4, 0.7), 0.12, 0.35);
        assert.ok(
          diaNeg < 3 && sysPos < 3,
          `${caseId} ${viewId} mitral PW must stay free of LVOT haze (diaNeg=${diaNeg.toFixed(1)}, sysPos=${sysPos.toFixed(1)} /255)`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('does not leak LVOT diffuse haze from HPRF ghost gates in MS A5C mitral PW', () => {
    const c = loadCaseById('mitral-stenosis-severe');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const base: SimInput = {
      ...baseInput(),
      probe: canonicalControl(getViewTarget('a5c'), heart, thorax),
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
    };
    const core = new SimulatorCore(c, base);
    try {
      for (let i = 0; i < 18; i++) core.step(0.05);
      const res = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(res?.kind === 'autoDopplerTarget' && res.result.ok, 'MS A5C mitral-inflow target');
      const spectral = { ...spectralDefaultsFor('pw'), hprf: true, scaleMps: 2.8, baselineShiftMps: 0 };
      core.setInput({
        ...base,
        modality: 'pw',
        spectral,
        cursorThetaRad: res.result.thetaRad,
        gateDepthCm: res.result.rCm,
      });
      let out: SimOutput | null = null;
      for (let i = 0; i < 64; i++) out = core.step(0.05) ?? out;
      assert.equal(out?.strip.hprfActive, true, 'HPRF ghost gates must be active at 2.8 m/s');
      const diaNeg = phaseMean(bandGreyByColumn(core, spectral, -1.8, -0.8), 0.55, 0.92);
      const sysPos = phaseMean(bandGreyByColumn(core, spectral, 0.8, 1.8), 0.12, 0.35);
      assert.ok(
        diaNeg < 3 && sysPos < 3,
        `MS A5C HPRF mitral PW must stay free of LVOT haze (diaNeg=${diaNeg.toFixed(1)}, sysPos=${sysPos.toFixed(1)} /255)`,
      );
    } finally {
      core.dispose();
    }
  });

  it('keeps HOCM pre-SAM proximal LVOT PW haze stable across blood phases in guided A5C and A3C', () => {
    for (const viewId of ['a5c', 'a3c'] as const) {
      const c = loadCaseById('hocm-sam');
      const inp: SimInput = {
        ...baseInput(),
        modality: '2d',
        quality: 'low',
        rendererBackend: 'procedural',
        display: { width: 480, height: 380 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        core.step(0.05);
        const aim = core.request({ kind: 'canonicalControl', viewId, focus: 'lvot-pw' });
        assert.ok(aim?.kind === 'canonicalControl', `hocm-sam guided ${viewId} aim`);
        const depthCm =
          aim.minDepthCm && inp.settings.depthCm < aim.minDepthCm
            ? Math.min(30, 2 * Math.ceil(aim.minDepthCm / 2))
            : inp.settings.depthCm;
        const viewInp: SimInput = { ...inp, probe: aim.control, settings: { ...inp.settings, depthCm } };
        core.setInput(viewInp);
        for (let i = 0; i < 36; i++) core.step(0.05);
        const gate = core.request({ kind: 'autoLvotGate', ejectionCine: true });
        assert.ok(gate?.kind === 'autoLvotGate' && gate.result.ok, `hocm-sam guided ${viewId} LVOT gate`);
        const spectral = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: -0.4 };
        core.setInput({
          ...viewInp,
          modality: 'pw',
          spectral,
          cursorThetaRad: gate.result.thetaRad,
          gateDepthCm: gate.result.rCm,
        });
        let out: SimOutput | null = null;
        for (let i = 0; i < 64; i++) out = core.step(0.05) ?? out;
        assert.equal(out?.gate?.pwEjection?.samSite, 'proximal', `hocm-sam ${viewId} must stay proximal to SAM`);
        const cols = bandGreyByColumn(core, spectral, 0.2, 0.5);
        const early = phaseMean(cols, 0.12, 0.22);
        const mid = phaseMean(cols, 0.3, 0.55);
        const late = phaseMean(cols, 0.7, 0.9);
        assert.ok(
          early > 8 && mid > 8 && late > 8,
          `hocm-sam ${viewId} pre-SAM LVOT haze must stay present across the beat (early=${early.toFixed(1)}, mid=${mid.toFixed(1)}, late=${late.toFixed(1)})`,
        );
        assert.ok(
          Math.abs(early - late) < 18 && Math.abs(mid - late) < 18,
          `hocm-sam ${viewId} pre-SAM LVOT haze must have no mid-beat step (early=${early.toFixed(1)}, mid=${mid.toFixed(1)}, late=${late.toFixed(1)})`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('keeps MS A5C mitral PW free of late-systolic LVOT haze at r = 8.78, 9.00, 9.20 cm and keeps 1-click LVOT PW stable across cases', () => {
    const ms = loadCaseById('mitral-stenosis-severe');
    const { heart, thorax } = buildCaseModels(ms, REST_PATIENT);
    const msBase: SimInput = {
      ...baseInput(),
      probe: canonicalControl(getViewTarget('a5c'), heart, thorax),
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
    };
    const msCore = new SimulatorCore(ms, msBase);
    try {
      for (let i = 0; i < 18; i++) msCore.step(0.05);
      const res = msCore.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(res?.kind === 'autoDopplerTarget' && res.result.ok, 'MS A5C mitral target');
      const spectral = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 0.4 };
      for (const rCm of [8.78, 9.0, 9.2]) {
        msCore.setInput({
          ...msBase,
          modality: 'pw',
          spectral,
          cursorThetaRad: res.result.thetaRad,
          gateDepthCm: rCm,
        });
        for (let i = 0; i < 64; i++) msCore.step(0.05);
        const sysCols = bandGreyByColumn(msCore, spectral, 0.4, 0.7);
        const lateSys = phaseMean(sysCols, 0.25, 0.45);
        const diaNeg = phaseMean(bandGreyByColumn(msCore, spectral, -0.5, -0.2), 0.55, 0.9);
        assert.ok(
          lateSys < 3 && diaNeg < 3,
          `MS A5C r=${rCm.toFixed(2)} cm must have no late-systolic LVOT haze (lateSys=${lateSys.toFixed(1)}, diaNeg=${diaNeg.toFixed(1)} /255)`,
        );
      }
    } finally {
      msCore.dispose();
    }

    // 1-click LVOT PW haze remains stable across representative cases (no mid-beat step from moving pose)
    for (const caseId of [
      'mitral-stenosis-severe',
      'mvp-primary-mr',
      'inferior-rwma',
      'aortic-stenosis-severe',
    ] as const) {
      const c = loadCaseById(caseId);
      const inp: SimInput = {
        ...baseInput(),
        modality: '2d',
        quality: 'low',
        rendererBackend: 'procedural',
        display: { width: 480, height: 380 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        core.step(0.05);
        const aim = core.request({ kind: 'canonicalControl', viewId: 'a5c', focus: 'lvot-pw' });
        assert.ok(aim?.kind === 'canonicalControl', `${caseId} canonical A5C lvot-pw aim`);
        const depthCm =
          aim.minDepthCm && inp.settings.depthCm < aim.minDepthCm
            ? Math.min(30, 2 * Math.ceil(aim.minDepthCm / 2))
            : inp.settings.depthCm;
        const viewInp: SimInput = { ...inp, probe: aim.control, settings: { ...inp.settings, depthCm } };
        core.setInput(viewInp);
        for (let i = 0; i < 36; i++) core.step(0.05);
        const gate = core.request({ kind: 'autoLvotGate', ejectionCine: true });
        assert.ok(gate?.kind === 'autoLvotGate' && gate.result.ok, `${caseId} 1-click LVOT gate`);
        const spectral = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: -0.4 };
        core.setInput({
          ...viewInp,
          modality: 'pw',
          spectral,
          cursorThetaRad: gate.result.thetaRad,
          gateDepthCm: gate.result.rCm,
        });
        for (let i = 0; i < 64; i++) core.step(0.05);
        const cols = bandGreyByColumn(core, spectral, 0.2, 0.5);
        const early = phaseMean(cols, 0.12, 0.22);
        const mid = phaseMean(cols, 0.3, 0.55);
        const late = phaseMean(cols, 0.7, 0.9);
        assert.ok(
          early > 8 && mid > 8 && late > 8 && Math.abs(early - late) < 18 && Math.abs(mid - late) < 18,
          `${caseId} 1-click LVOT PW haze must stay stable (early=${early.toFixed(1)}, mid=${mid.toFixed(1)}, late=${late.toFixed(1)})`,
        );
      } finally {
        core.dispose();
      }
    }
  });
});
