import test from 'node:test';
import assert from 'node:assert/strict';
import { colorPisaAliasingVelocityMps } from '@/clinical/formulas';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { DEFAULT_SPECTRAL } from '@/simulator/doppler/spectral/spectrum';
import { DEFAULT_ACQUISITION, type PolarFrameSpec } from '@/simulator/renderer/types';
import type { SimInput } from './protocol';
import { loadCaseById } from '@/cases';
import { sameAcquisitionPose } from '@/simulator/measurements/acquisitionPose';
import { gripAt, nudgedControl } from '@/simulator/probe/pose';
import { SimulatorCore } from './simulatorCore';
import {
  classifyDopplerAngle,
  DOPPLER_ANGLE_OK_DEG,
  DOPPLER_ANGLE_WARN_DEG,
} from '@/education/technique';
import {
  acquisitionSettingsKey,
  analysisSettingsKey,
  artifactOverridesKey,
  colorAcquisitionKey,
  colorCpuAcquisitionKey,
  colorGeometryKey,
  patientKey,
  persistenceSettingsKey,
  resolveFrozenColorSettings,
  resolveFrozenDisplaySettings,
  simInputKey,
  stripAcquisitionKey,
} from './acquisitionKeys';

const SPEC: PolarFrameSpec = {
  lines: 112,
  samples: 256,
  sectorRad: Math.PI / 2,
  depthCm: 16,
  focusCm: 8,
  elevationSamples: 1,
};

function makeInput(overrides: Partial<SimInput> = {}): SimInput {
  return {
    probe: { u: 3, v: 0.5, rotationDeg: 20, tiltDeg: 0, rockDeg: 0, pressure: 0.7 },
    patient: { position: 'left-lateral', respiration: 'expiration', headElevationDeg: 0 },
    settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
    modality: 'color',
    frozen: false,
    cineOffset: 0,
    color: { ...DEFAULT_COLOR },
    spectral: { ...DEFAULT_SPECTRAL },
    cursorThetaRad: 0,
    gateDepthCm: 8,
    quality: 'auto',
    display: { width: 640, height: 480 },
    rendererBackend: 'atlas',
    artifactOverrides: null,
    ...overrides,
  };
}

test('colorAcquisitionKey excludes presentation-only showVariance and palette while tracking acquisition changes', () => {
  const base = { ...DEFAULT_COLOR, showVariance: true, palette: 'vivid' as const };
  const noVar = { ...DEFAULT_COLOR, showVariance: false, palette: 'vivid' as const };
  assert.equal(
    colorAcquisitionKey(base),
    colorAcquisitionKey(noVar),
    'toggling showVariance must not invalidate Kasai acquisition shading',
  );
  for (const palette of ['vivid', 'classic', 'variance', 'ice-fire'] as const) {
    assert.equal(
      colorAcquisitionKey(base),
      colorAcquisitionKey({ ...base, palette }),
      `switching palette to ${palette} must not invalidate Kasai acquisition shading`,
    );
  }

  for (const patch of [
    { scaleMps: 0.9 },
    { baselineShiftMps: 0.2 },
    { wallFilterMps: 0.1 },
    { gainDb: 4 },
    { persistence: 0.6 },
    { smoothing: 0.2 },
    { invert: true },
    { boxRMinCm: 3 },
  ]) {
    assert.notEqual(
      colorAcquisitionKey(base),
      colorAcquisitionKey({ ...base, ...patch }),
      `acquisition change ${JSON.stringify(patch)} must invalidate colorAcquisitionKey`,
    );
  }
});

test('resolveFrozenColorSettings keeps acquisition controls locked while applying live palette, showVariance, invert, and clamped baselineShift', () => {
  const acquired = {
    ...DEFAULT_COLOR,
    scaleMps: 0.68,
    baselineShiftMps: 0,
    wallFilterMps: 0.06,
    gainDb: 0,
    invert: false,
    showVariance: true,
    palette: 'vivid' as const,
  };
  const live = {
    ...acquired,
    scaleMps: 1.2,
    baselineShiftMps: 0.3,
    wallFilterMps: 0.14,
    gainDb: 10,
    invert: true,
    showVariance: false,
    palette: 'ice-fire' as const,
  };
  const resolved = resolveFrozenColorSettings(acquired, live);
  assert.equal(resolved.scaleMps, 0.68, 'scale stays locked to acquired frame');
  assert.equal(resolved.wallFilterMps, 0.06, 'wall filter stays locked to acquired frame');
  assert.equal(resolved.gainDb, 0, 'gain stays locked to acquired frame');
  // invert is a colour-map change, applied in freeze and cine review as on a scanner: the stored velocities carry the
  // acquired sign, so the painters negate them
  assert.equal(resolved.invert, true, 'invert follows live when frozen');
  assert.equal(resolved.flipSign, true, 'painters negate the stored velocities');
  assert.equal(resolveFrozenColorSettings(acquired, { ...live, invert: false }).flipSign, false);
  // the PISA read-out reads the inverted map: v_a moves to the other colour edge, N + shift
  assert.ok(Math.abs(colorPisaAliasingVelocityMps(resolved) - (0.68 + 0.3)) < 1e-9);
  assert.ok(
    Math.abs(colorPisaAliasingVelocityMps(resolveFrozenColorSettings(acquired, { ...live, invert: false })) - (0.68 - 0.3)) < 1e-9,
  );
  assert.equal(resolved.showVariance, false, 'postprocess showVariance updates immediately when frozen');
  assert.equal(resolved.palette, 'ice-fire', 'postprocess palette updates immediately when frozen');
  assert.equal(resolved.baselineShiftMps, 0.3, 'postprocess baselineShift updates immediately when frozen');

  // Extreme live baseline shift (from a higher live scale) is safely clamped to ±0.85 * acquired.scaleMps
  const clamped = resolveFrozenColorSettings(acquired, { ...live, baselineShiftMps: 0.95 });
  assert.ok(
    Math.abs(clamped.baselineShiftMps - 0.85 * 0.68) < 1e-6,
    `frozen baseline shift must clamp to ±0.85*acqScale, got ${clamped.baselineShiftMps}`,
  );
});

test('stripAcquisitionKey isolates modality-relevant controls and CMM presentation controls so strip history is not wiped', () => {
  const pw = makeInput({ modality: 'pw' });
  const pwColorChanged = makeInput({
    modality: 'pw',
    color: { ...DEFAULT_COLOR, gainDb: 8, scaleMps: 1.1 },
  });
  assert.equal(
    stripAcquisitionKey(pw),
    stripAcquisitionKey(pwColorChanged),
    'changing Color Doppler controls must not reset PW spectral strip history',
  );

  const pwScaleChanged = makeInput({
    modality: 'pw',
    spectral: { ...DEFAULT_SPECTRAL, scaleMps: 1.6 },
  });
  assert.notEqual(stripAcquisitionKey(pw), stripAcquisitionKey(pwScaleChanged));

  // the spectral gain post-processes the painted strip, as the reject does: a gain step keeps the strip
  for (const patch of [{ gainDb: 6 }, { gainDb: -10 }, { reject: 0.3 }]) {
    const changed = makeInput({ modality: 'pw', spectral: { ...DEFAULT_SPECTRAL, ...patch } });
    assert.equal(stripAcquisitionKey(pw), stripAcquisitionKey(changed), `${JSON.stringify(patch)} reset the PW strip`);
    assert.notEqual(simInputKey(pw), simInputKey(changed), `${JSON.stringify(patch)} must still reach the worker`);
  }

  const cmm = makeInput({ modality: 'cmm' });
  const cmmSpectralChanged = makeInput({
    modality: 'cmm',
    spectral: { ...DEFAULT_SPECTRAL, gateLengthCm: 0.8, gainDb: 6 },
  });
  assert.equal(
    stripAcquisitionKey(cmm),
    stripAcquisitionKey(cmmSpectralChanged),
    'changing PW spectral controls must not reset CMM strip history',
  );

  const cmmPresentationChanged = makeInput({
    modality: 'cmm',
    color: { ...DEFAULT_COLOR, palette: 'ice-fire', showVariance: false },
  });
  assert.equal(
    stripAcquisitionKey(cmm),
    stripAcquisitionKey(cmmPresentationChanged),
    'changing CMM palette or showVariance must repaint without resetting CMM strip history',
  );

  // the colour M-mode baseline and invert are applied when the strip is painted: a step keeps the strip and still reaches the worker
  for (const patch of [{ baselineShiftMps: -0.2 }, { invert: true }]) {
    const changed = makeInput({ modality: 'cmm', color: { ...DEFAULT_COLOR, ...patch } });
    assert.equal(stripAcquisitionKey(cmm), stripAcquisitionKey(changed), `${JSON.stringify(patch)} reset the CMM strip`);
    assert.notEqual(simInputKey(cmm), simInputKey(changed), `${JSON.stringify(patch)} must still reach the worker`);
  }
  // the scale, wall filter and gain change the acquired colour: they still restart it
  for (const patch of [{ scaleMps: 0.4 }, { wallFilterMps: 0.1 }, { gainDb: 6 }]) {
    const changed = makeInput({ modality: 'cmm', color: { ...DEFAULT_COLOR, ...patch } });
    assert.notEqual(stripAcquisitionKey(cmm), stripAcquisitionKey(changed), `${JSON.stringify(patch)} kept the CMM strip`);
  }
});

test('simInputKey detects every field change deterministically without JSON.stringify', () => {
  const a = makeInput();
  const b = makeInput();
  assert.equal(simInputKey(a), simInputKey(b));

  assert.notEqual(simInputKey(a), simInputKey(makeInput({ frozen: true })));
  assert.notEqual(simInputKey(a), simInputKey(makeInput({ cineOffset: -3 })));
  assert.notEqual(simInputKey(a), simInputKey(makeInput({ needSegments: true })));
  assert.notEqual(simInputKey(a), simInputKey(makeInput({ needStructure: false })));
  assert.notEqual(
    simInputKey(a),
    simInputKey(makeInput({ sessionEpoch: 4 })),
    'a new session reaches the worker even when the pose and the controls did not change',
  );
  assert.notEqual(
    simInputKey(a),
    simInputKey(makeInput({ paused: true })),
    'pausing and waking reach the worker',
  );
  assert.notEqual(
    simInputKey(a),
    simInputKey(makeInput({ hintViewId: 'a2c' })),
    'a new target view reaches the worker, whose hints lead to it',
  );
  assert.notEqual(
    simInputKey(a),
    simInputKey(makeInput({ color: { ...DEFAULT_COLOR, showVariance: false } })),
    'simInputKey must still transmit presentation toggles to worker',
  );
  assert.notEqual(
    simInputKey(a),
    simInputKey(makeInput({ color: { ...DEFAULT_COLOR, palette: 'ice-fire' } })),
    'simInputKey must transmit palette changes to worker',
  );
  assert.notEqual(
    simInputKey(a),
    simInputKey(
      makeInput({
        artifactOverrides: { sideLobe: 0.5, mirror: 0, beamWidth: 0, clutter: 0 },
      }),
    ),
  );

  const g1 = colorGeometryKey(a.probe, a.color, 2.5, true, 1, SPEC);
  const g2 = colorGeometryKey(a.probe, { ...a.color, gainDb: 8 }, 2.5, true, 1, SPEC);
  assert.equal(g1, g2, 'gain change must not invalidate colorGeometryKey');
  assert.notEqual(
    colorCpuAcquisitionKey(a.probe, a.color, 2.5, true, 1, SPEC),
    colorCpuAcquisitionKey(a.probe, { ...a.color, gainDb: 8 }, 2.5, true, 1, SPEC),
  );
  assert.notEqual(
    simInputKey(a),
    simInputKey(makeInput({ spectral: { ...DEFAULT_SPECTRAL, reject: 0.24 } })),
    'simInputKey must transmit spectral.reject postprocess updates to worker',
  );
  assert.equal(
    stripAcquisitionKey(makeInput({ modality: 'pw', spectral: { ...DEFAULT_SPECTRAL, reject: 0 } })),
    stripAcquisitionKey(makeInput({ modality: 'pw', spectral: { ...DEFAULT_SPECTRAL, reject: 0.3 } })),
    'spectral.reject is presentation-only and must not wipe PW/CW/TDI strip history',
  );
  assert.notEqual(patientKey(a.patient), patientKey({ ...a.patient, respiration: 'inspiration' }));
  assert.equal(artifactOverridesKey(null), 'none');
});

test('classifyDopplerAngle enforces canonical 20° / 32° clinical thresholds', () => {
  assert.equal(DOPPLER_ANGLE_OK_DEG, 20);
  assert.equal(DOPPLER_ANGLE_WARN_DEG, 32);
  assert.equal(classifyDopplerAngle(0), 'ok');
  assert.equal(classifyDopplerAngle(20), 'ok');
  assert.equal(classifyDopplerAngle(21), 'warn');
  assert.equal(classifyDopplerAngle(32), 'warn');
  assert.equal(classifyDopplerAngle(33), 'invalid');
  assert.equal(classifyDopplerAngle(28, 30), 'ok');
  assert.equal(classifyDopplerAngle(42, 30), 'warn');
  assert.equal(classifyDopplerAngle(43, 30), 'invalid');
});

test('frames with matching dials retain their actual orientation in caches and acquisition matching', () => {
  const input = makeInput({ modality: '2d', quality: 'low', rendererBackend: 'procedural' });
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), input);
  try {
    const acquisition = core.step(1 / 30)?.acquisition;
    assert.ok(acquisition);
    const twistFirst = nudgedControl(nudgedControl(input.probe, 0, 60), 25, 0);
    const tiltFirst = nudgedControl(nudgedControl(input.probe, 25, 0), 0, 60);
    assert.equal(twistFirst.rotationDeg, tiltFirst.rotationDeg);
    assert.equal(twistFirst.tiltDeg, tiltFirst.tiltDeg);
    assert.notEqual(simInputKey({ ...input, probe: twistFirst }), simInputKey({ ...input, probe: tiltFirst }));
    assert.equal(sameAcquisitionPose({ ...acquisition, probe: twistFirst }, { ...acquisition, probe: tiltFirst }), false);

    const grip = gripAt(input.probe);
    const q = grip.orientation;
    const antipodal = { ...grip, orientation: { x: -q.x, y: -q.y, z: -q.z, w: -q.w } };
    assert.equal(sameAcquisitionPose(acquisition, { ...acquisition, probe: { ...input.probe, grip: antipodal } }), true);
  } finally {
    core.dispose();
  }
});

test('a PW high-PRF toggle reaches the worker and starts a newly calibrated strip', () => {
  const pw = makeInput({ modality: 'pw' });
  const highPrf = { ...pw, spectral: { ...pw.spectral, hprf: true } };
  assert.notEqual(simInputKey(pw), simInputKey(highPrf));
  assert.notEqual(stripAcquisitionKey(pw), stripAcquisitionKey(highPrf));
  assert.equal(
    stripAcquisitionKey({ ...pw, modality: 'cw' }),
    stripAcquisitionKey({ ...highPrf, modality: 'cw' }),
  );
});

test('analysisSettingsKey omits tintMap, invertLR, sri, edgeEnhance, and persistence while keeping HD Write-Zoom and acquisition settings', () => {
  const base = { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] };
  const baseAnalysis = analysisSettingsKey(base);
  const baseAcq = acquisitionSettingsKey(base);

  for (const tintMap of ['gray', 'cool-blue', 'sepia', 'amber'] as const) {
    const next = { ...base, tintMap };
    assert.equal(
      analysisSettingsKey(next),
      baseAnalysis,
      `switching tintMap to ${tintMap} must not invalidate analysisSettingsKey`,
    );
    if (tintMap !== base.tintMap) {
      assert.notEqual(
        acquisitionSettingsKey(next),
        baseAcq,
        `switching tintMap to ${tintMap} must still change acquisitionSettingsKey`,
      );
      assert.notEqual(simInputKey(makeInput({ settings: base })), simInputKey(makeInput({ settings: next })));
    }
  }

  for (const patch of [
    { invertLR: !base.invertLR },
    { sri: 0.9 },
    { edgeEnhance: 0.6 },
    { persistence: 0.75 },
  ]) {
    const next = { ...base, ...patch };
    assert.equal(
      analysisSettingsKey(next),
      baseAnalysis,
      `toggling ${JSON.stringify(patch)} must not invalidate analysisSettingsKey`,
    );
    assert.notEqual(
      acquisitionSettingsKey(next),
      baseAcq,
      `toggling ${JSON.stringify(patch)} must still change acquisitionSettingsKey`,
    );
    assert.notEqual(simInputKey(makeInput({ settings: base })), simInputKey(makeInput({ settings: next })));
  }

  // HD Write-Zoom alters the polar grid (`polarSpecFor`) and must stay in analysisSettingsKey
  for (const zoom of [1.5, 2.0]) {
    assert.notEqual(
      analysisSettingsKey({ ...base, zoom }),
      baseAnalysis,
      `zoom=${zoom} must invalidate analysisSettingsKey`,
    );
  }

  for (const patch of [
    { gainDb: base.gainDb + 6 },
    { depthCm: 20 },
    { sectorDeg: 60 },
    { dynamicRangeDb: 50 },
    { grayMap: 'vivid' as const },
    { harmonics: !base.harmonics },
    { spatialCompound: 0 },
    { powerDb: -6 },
    { tgcDb: [3, 0, 0, 0, 0, 0, 0, 0] },
  ]) {
    assert.notEqual(
      analysisSettingsKey({ ...base, ...patch }),
      baseAnalysis,
      `acquisition change ${JSON.stringify(patch)} must invalidate analysisSettingsKey`,
    );
  }
});

test('persistenceSettingsKey tracks pre-grayMap console/echo settings and excludes grayMap, tintMap, invertLR, and persistence', () => {
  const base = { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] };
  const baseKey = persistenceSettingsKey(base);

  for (const patch of [
    { grayMap: 'vivid' as const },
    { grayMap: 'high-contrast' as const },
    { tintMap: 'sepia' as const },
    { invertLR: !base.invertLR },
    { persistence: 0.8 },
  ]) {
    assert.equal(
      persistenceSettingsKey({ ...base, ...patch }),
      baseKey,
      `post-persistence change ${JSON.stringify(patch)} must not invalidate persistenceSettingsKey`,
    );
  }

  for (const patch of [
    { gainDb: base.gainDb + 6 },
    { tgcDb: [4, 0, 0, 0, 0, 0, 0, 0] },
    { dynamicRangeDb: 45 },
    { powerDb: -6 },
    { frequencyMHz: 1.75 },
    { harmonics: !base.harmonics },
    { focusCm: 12 },
    { sri: 0.8 },
    { spatialCompound: 0.9 },
    { edgeEnhance: 0.5 },
    { depthCompensationDbPerCmMHz: 0.9 },
    { harmonicScatterElevation: true },
  ]) {
    assert.notEqual(
      persistenceSettingsKey({ ...base, ...patch }),
      baseKey,
      `pre-grayMap change ${JSON.stringify(patch)} must invalidate persistenceSettingsKey`,
    );
  }
});

test('resolveFrozenDisplaySettings keeps acquisition controls locked while applying live gain, TGC, DR, grayMap, and tintMap', () => {
  const acquired = {
    ...DEFAULT_ACQUISITION,
    depthCm: 16,
    sectorDeg: 80,
    focusCm: 9,
    frequencyMHz: 2.5,
    harmonics: true,
    powerDb: -6,
    gainDb: -3,
    tgcDb: [0, 0, 0, 0, 0, 0, 0, 0],
    dynamicRangeDb: 70,
    grayMap: 'clinical' as const,
    tintMap: 'gray' as const,
  };
  const live = {
    ...acquired,
    depthCm: 22,
    sectorDeg: 60,
    focusCm: 14,
    frequencyMHz: 1.75,
    harmonics: false,
    powerDb: 0,
    gainDb: 6,
    tgcDb: [4, 2, 0, 0, -2, -4, 0, 0],
    dynamicRangeDb: 45,
    grayMap: 'vivid' as const,
    tintMap: 'sepia' as const,
  };
  const resolved = resolveFrozenDisplaySettings(acquired, live);
  assert.equal(resolved.depthCm, 16);
  assert.equal(resolved.sectorDeg, 80);
  assert.equal(resolved.focusCm, 9);
  assert.equal(resolved.frequencyMHz, 2.5);
  assert.equal(resolved.harmonics, true);
  assert.equal(resolved.powerDb, -6);

  assert.equal(resolved.gainDb, 6);
  assert.deepEqual(resolved.tgcDb, [4, 2, 0, 0, -2, -4, 0, 0]);
  assert.notEqual(resolved.tgcDb, live.tgcDb, 'tgcDb should be defensively cloned');
  assert.equal(resolved.dynamicRangeDb, 45);
  assert.equal(resolved.grayMap, 'vivid');
  assert.equal(resolved.tintMap, 'sepia');
});

test('stripAcquisitionKey makes CW depth-invariant within 24 cm while preserving focus, range, Track 3 power, and non-CW sensitivity', () => {
  const cw = makeInput({
    modality: 'cw',
    gateDepthCm: 10,
    settings: { ...DEFAULT_ACQUISITION, depthCm: 16, frequencyMHz: 2.5 },
    spectral: { ...DEFAULT_SPECTRAL, powerDb: 0 },
  });
  const cw18 = { ...cw, settings: { ...cw.settings, depthCm: 18 } };
  assert.equal(
    stripAcquisitionKey(cw),
    stripAcquisitionKey(cw18),
    'CW depth 16 -> 18 cm (gate 10 cm, powerDb 0) must keep the same stripAcquisitionKey',
  );
  assert.notEqual(simInputKey(cw), simInputKey(cw18), '2D depth change must still reach the worker');

  // Non-limited reduced power at 2.5 MHz remains invariant when dopplerSignalPowerGain is unchanged
  const cwMinus6_16 = { ...cw, spectral: { ...cw.spectral, powerDb: -6 } };
  const cwMinus6_18 = { ...cw18, spectral: { ...cw18.spectral, powerDb: -6 } };
  assert.equal(stripAcquisitionKey(cwMinus6_16), stripAcquisitionKey(cwMinus6_18));

  // Track 3 / TI-coupled CW config (1.5 MHz, gate 7 cm, -3 dB): 2D depth alters dopplerSignalPowerGain
  const cwTrack3_12 = makeInput({
    modality: 'cw',
    gateDepthCm: 7,
    settings: { ...DEFAULT_ACQUISITION, depthCm: 12, frequencyMHz: 1.5 },
    spectral: { ...DEFAULT_SPECTRAL, powerDb: -3 },
  });
  const cwTrack3_24 = { ...cwTrack3_12, settings: { ...cwTrack3_12.settings, depthCm: 24 } };
  assert.notEqual(
    stripAcquisitionKey(cwTrack3_12),
    stripAcquisitionKey(cwTrack3_24),
    'CW depth change under Track 3 / TI power coupling must invalidate stripAcquisitionKey',
  );

  // Shrinking display depth below gateDepthCm shifts CW focus (Math.min(depthCm, gateDepthCm))
  const cwShort = { ...cw, settings: { ...cw.settings, depthCm: 8 } };
  assert.notEqual(
    stripAcquisitionKey(cw),
    stripAcquisitionKey(cwShort),
    'CW depth shrinking below gateDepthCm must invalidate stripAcquisitionKey',
  );

  // Expanding display depth beyond 24 cm extends CW receive range (Math.max(depthCm, 24))
  const cw24 = { ...cw, settings: { ...cw.settings, depthCm: 24 } };
  const cw28 = { ...cw, settings: { ...cw.settings, depthCm: 28 } };
  assert.equal(stripAcquisitionKey(cw), stripAcquisitionKey(cw24));
  assert.notEqual(
    stripAcquisitionKey(cw24),
    stripAcquisitionKey(cw28),
    'CW depth > 24 cm must invalidate stripAcquisitionKey',
  );

  // Non-CW strip modalities keep raw depthCm sensitivity
  for (const modality of ['pw', 'tdi', 'm-mode', 'cmm'] as const) {
    const a = makeInput({ modality, gateDepthCm: 8, settings: { ...DEFAULT_ACQUISITION, depthCm: 16 } });
    const b = { ...a, settings: { ...a.settings, depthCm: 18 } };
    assert.notEqual(stripAcquisitionKey(a), stripAcquisitionKey(b), `${modality} must remain depth-sensitive`);
  }
});
