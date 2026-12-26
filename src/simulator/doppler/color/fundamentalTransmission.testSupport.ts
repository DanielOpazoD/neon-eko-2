import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { colorGeometryKey } from '@/simulator/core/acquisitionKeys';
import { ColorFieldDriver } from '@/simulator/core/colorFieldDriver';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { GLSL_DOPPLER_AUTOCORR_FRAG, GLSL_DOPPLER_SPATIAL_FRAG } from '@/simulator/renderer/gpu/glslDoppler';
import { GLSL_PASS_A_MAIN, GLSL_PASS_B_MAIN, GLSL_PASS_L_MAIN, GLSL_PASS_P_MAIN } from '@/simulator/renderer/gpu/glslPasses';
import { allocPacked, packScene, PARAM_OFFSET } from '@/simulator/renderer/gpu/paramLayout';
import { glslMirrors } from '@/simulator/renderer/gpu/shaderMirrors';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { buildFlowParams } from '../flow-primitives/flowField';
import { colorBloodPower, colorBoxForView, colorCellVolumeRatio, colorPowerHeadroom, DEFAULT_COLOR } from './colorDoppler';

/** The same contact loss, steering, packet and anatomy, including off-axis calcific deposits. */
export function verifyFundamentalTransmission(): void {
  for (const [id, view, phase, contact] of [
    ['normal-excellent-window', 'plax', 0.23, 1],
    ['aortic-stenosis-severe', 'a5c', 0.22, 0.84],
  ] as const) {
    const c = loadCaseById(id);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, heart, tables, thorax);
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
    const probe = canonicalControl(getViewTarget(view), heart, thorax);
    const beam = beamFrameFromPose(poseFromControl(thorax, probe), contact);
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'high');
    assert.ok(spec.elevationSamples > 1);
    const color = { ...DEFAULT_COLOR, ...colorBoxForView(view, spec.depthCm, spec.sectorRad) };
    function acquire(harmonics: boolean) {
      const settings = { ...DEFAULT_ACQUISITION, harmonics, harmonicScatterElevation: true };
      const { frequencyMHz } = settings;
      const scene = { heart, thorax, heartPose, physics: scenePhysicsFor(c, settings) };
      const frame = allocPolarFrame(spec);
      const renderer = new ProceduralSliceRenderer();
      renderer.render(scene, beam, spec, phase, frame);
      const n = spec.samples, line = new Float32Array(n);
      renderer.renderMmodeLine(scene, beam, spec, n, 0, 0, new Float32Array(n), new Uint8Array(n),
        new Float32Array(n), new Uint8Array(n), 5, line);
      const driver = new ColorFieldDriver();
      driver.resize(spec.lines * spec.samples);
      const field = driver.step({ frame, scene, heart, flow, tables, beam, spec, phase, probe, color, frequencyMHz,
        harmonics, modelVersion: 1, timeS: 0, frameIntervalS: 1 / 30, seed: c.seed });
      const key = colorGeometryKey(probe, color, frequencyMHz, harmonics, 1, spec);
      const packed = allocPacked();
      packScene(scene, beam, spec, packed);
      assert.equal(packed.data[PARAM_OFFSET.F_DOPPLER!], Math.fround(frequencyMHz));
      return { frame, line, field, key, atten: packed.data[PARAM_OFFSET.F_ATTEN!] };
    }
    const on = acquire(true), off = acquire(false);
    assert.notEqual(on.atten, off.atten);
    assert.ok(on.frame.transmission.some((v, i) => v !== off.frame.transmission[i]));
    assert.equal(on.key, off.key);
    assert.notEqual(on.key, colorGeometryKey(probe, color, DEFAULT_ACQUISITION.frequencyMHz + 1, true, 1, spec));
    assert.ok(on.frame.dopplerTransmission?.some(t => t > 0 && t < 1));
    assert.deepEqual(on.frame.dopplerTransmission, off.frame.dopplerTransmission);
    assert.ok(on.line.some(t => t > 0 && t < 1));
    assert.deepEqual(on.line, off.line);
    assert.ok(on.field.vel!.some(Number.isFinite), id);
    // The raw Float32 bytes include every validity sentinel (NaN).
    for (const k of ['vel', 'variance', 'power'] as const) {
      assert.deepEqual(new Uint8Array(on.field[k]!.buffer), new Uint8Array(off.field[k]!.buffer), k);
    }
  }
  // Guard the independent side-plane, soft-path, contact and G-buffer channels.
  assert.match(GLSL_PASS_A_MAIN, /txSide = elevSideWeightAt\(0\.0, r\)/);
  assert.match(GLSL_PASS_L_MAIN, /txNp = .*F_DOPPLER \* dr/);
  assert.match(GLSL_PASS_L_MAIN, /mineralAttenNp\(txMineralCm, F_DOPPLER\)/);
  assert.match(GLSL_PASS_P_MAIN, /P\(LINE_DROP_BASE \+ li\) \* txSoft/);
  assert.match(GLSL_PASS_B_MAIN, /dopplerTr = mineral\.y/);
  for (const s of [GLSL_DOPPLER_AUTOCORR_FRAG, GLSL_DOPPLER_SPATIAL_FRAG]) {
    assert.match(s, /texelFetch\(uGbufEnv, ivec2\(si, li\), 0\)\.b/);
    assert.doesNotMatch(s, /HARM|F_ATTEN/);
  }
  const mirrors = glslMirrors([GLSL_DOPPLER_AUTOCORR_FRAG]);
  const volume = mirrors.find(m => m.tsName === 'colorCellVolumeRatio')?.glsl;
  const power = mirrors.find(m => m.tsName === 'colorBloodPower')?.glsl;
  const headroom = mirrors.find(m => m.tsName === 'colorPowerHeadroom')?.glsl;
  assert.ok(volume && power && headroom);
  for (const r of [0.2, 4, 10.25, 13.5, 16, 22]) for (const t of [0, 0.05, 0.33, 0.95, 2, 4]) {
    assert.equal(volume(r), colorCellVolumeRatio(r));
    assert.equal(power(t, r), colorBloodPower(t, r));
    for (const f of [1.75, 2.5, 3.5]) {
      assert.equal(Math.fround(Number(headroom(t, r, f))), Math.fround(colorPowerHeadroom(t, r, f)));
    }
  }
}
