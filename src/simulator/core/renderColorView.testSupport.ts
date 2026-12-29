import assert from 'node:assert/strict';
import { A5C_COLOR_FRAMING_TILT_DEG } from '@/app/store/acquisitionSlice';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import {
  allocColorField, colorBoxForView, colorSpectralWidthMps, computeColorField, DEFAULT_COLOR, overlayColorField,
} from '@/simulator/doppler/color/colorDoppler';
import { colorLinePhaseOffset, wrapPhase } from '@/simulator/doppler/color/colorSweep';
import { buildFlowParams } from '@/simulator/doppler/flow-primitives/flowField';
import {
  beamFrameFromPose, framePlaxOutflow, nudgedControl, plaxSurveyOffsetDeg, poseFromControl, steerSectorInPlane,
} from '@/simulator/probe/pose';
import { colorFrameTimeS, colorReceiveLines } from '@/simulator/renderer/frameRate';
import { computeDopplerBoxBounds } from '@/simulator/renderer/gpu/deferredDoppler';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { buildScanLut, computeSectorMapping, scanConvertLut } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { focusMitralRegurgitation } from '@/simulator/windows/mitralRegurgitationFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { ColorFieldDriver, sampleColorFlowBox } from './colorFieldDriver';

export const W = 868, H = 810;
export type View = 'plax' | 'a4c' | 'psax-av' | 'a5c' | 'a3c' | 'suprasternal-arch';

// Keep the R129 console, sweep time and native raster. Independent acquisitions
// cannot bridge a missing neck by persisting color from an earlier frame.
export function renderColorView(id: string, view: View, phase: number, survey?: 80 | 100, focusMr = false) {
  const c = loadCaseById(id);
  assert.equal(c.id, id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);
  const acq = { ...DEFAULT_ACQUISITION, depthCm: view === 'a4c' ? 18 : 16,
    sectorDeg: view === 'a4c' ? 100 : survey ?? 80 };
  const spec = polarSpecFor(acq, 'high');
  const base = canonicalControl(getViewTarget(view), heart, thorax);
  const initial = survey ? framePlaxOutflow(base, survey) : view === 'a4c' ? steerSectorInPlane(base, -6)
    : view === 'a5c' ? nudgedControl(base, A5C_COLOR_FRAMING_TILT_DEG, 0) : base;
  const probe = focusMr ? focusMitralRegurgitation(initial, heart, thorax, tables, flow) : initial;
  const beam = beamFrameFromPose(poseFromControl(thorax, probe));
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const scene = { heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, acq) };
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render(scene, beam, spec, phase, frame);
  const color = { ...DEFAULT_COLOR, scaleMps: 0.66, persistence: 0,
    ...colorBoxForView(view, spec.depthCm, spec.sectorRad, plaxSurveyOffsetDeg(probe), c.anatomy.rv.basalDiameterCm) };
  const driver = new ColorFieldDriver();
  driver.resize(frame.tissue.length);
  const context = {
    frame, scene, heart, flow, tables, beam, spec, phase, probe, color, frequencyMHz: acq.frequencyMHz,
    harmonics: acq.harmonics, modelVersion: 1, timeS: 0, frameIntervalS: 1 / 30, seed: c.seed,
    sweepS: colorFrameTimeS(acq, color),
  };
  const { vel, variance, power } = driver.step(context);
  assert.ok(vel && variance && power);
  // Reconstruct the actual swept D1 upload using the independent box
  // sampler. A common CPU estimator isolates sampling parity from shader
  // arithmetic, tested separately below.
  const checkDeferredBox = () => {
    const b = computeDopplerBoxBounds(spec, color);
    const phases = Float64Array.from({ length: b.boxH }, (_, j) =>
      wrapPhase(phase + colorLinePhaseOffset(j + b.liMin, b.liMin, b.liMax, context.sweepS, tables.rrS,
        colorReceiveLines(color))));
    const n = b.boxW * b.boxH;
    const raw = new Float32Array(n * 4);
    const disp = new Float32Array(n), vPerp = new Float32Array(n), mixingWidth = new Float32Array(n);
    sampleColorFlowBox(context, b, 0, phases, raw, undefined, { disp, vPerp, mixingWidth });
    const replay = allocColorField(vel.length);
    computeColorField(frame, color, null, (_idx, li, si, o) => {
      const g = (li - b.liMin) * b.boxW + si - b.siMin;
      o.v = raw[g * 4]!;
      o.present = raw[g * 4 + 2]!;
      o.vWall = raw[g * 4 + 3]!;
      o.disp = disp[g]!;
      o.vPerp = vPerp[g]!;
      o.mixingWidthMps = mixingWidth[g]!;
      if (o.present) {
        const depth = (si + 0.5) * spec.depthCm / spec.samples;
        const width = colorSpectralWidthMps(o.v, o.disp, o.vPerp, depth, o.mixingWidthMps);
        assert.equal(raw[g * 4 + 1], Math.fround(width));
      }
    }, replay, acq, { seed: c.seed, realization: 0 });
    let velMax = 0, varMax = 0, compared = 0;
    for (let i = 0; i < vel.length; i++) {
      assert.equal(Number.isFinite(vel[i]), Number.isFinite(replay.vel[i]));
      if (!Number.isFinite(vel[i])) continue;
      velMax = Math.max(velMax, Math.abs(vel[i]! - replay.vel[i]!));
      varMax = Math.max(varMax, Math.abs(variance[i]! - replay.variance[i]!));
      compared++;
    }
    assert.ok(compared > 1000);
    assert.deepEqual({ velMax, varMax }, { velMax: 0, varMax: 0 });
    return { compared, velMax, varMax };
  };
  const gray = new Uint8ClampedArray(vel.length);
  applyConsole(frame, acq, createConsoleState(c.seed), gray);
  const sector = computeSectorMapping(spec, W, H, false);
  const lut = buildScanLut(spec, sector);
  const rgba = new Uint8ClampedArray(W * H * 4);
  scanConvertLut(gray, lut, rgba, acq.tintMap);
  overlayColorField(rgba, lut, vel, variance, color, power, acq.tintMap, gray, frame.tissue);

  return { heart, tables, flow, spec, beam, hp, scene, frame, color, vel, sector, lut, rgba, checkDeferredBox };
}
