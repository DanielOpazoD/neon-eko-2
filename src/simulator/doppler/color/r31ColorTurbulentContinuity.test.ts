import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { aliasVelocity } from '@/clinical/formulas';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import {
  ColorFieldDriver,
  HeartFrameBeam,
  sampleColorFlowBox,
  type ColorUpdateContext,
} from '@/simulator/core/colorFieldDriver';
import { buildFlowParams } from '@/simulator/doppler/flow-primitives/flowField';
import {
  aorticRegurgitantFrame,
  mitralRegurgitantOrigin,
} from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import {
  attenuationFrequencyMHz,
  elementPhaseK,
  glslFloat,
  steeringGain,
} from '@/simulator/renderer/acoustic/acoustics';
import { computeDopplerBoxBounds } from '@/simulator/renderer/gpu/deferredDoppler';
import {
  dopplerDefinesGlsl,
  GLSL_DOPPLER_SHADE_FRAG,
} from '@/simulator/renderer/gpu/glslDoppler';
import { glslMirrors } from '@/simulator/renderer/gpu/shaderMirrors';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import {
  allocPolarFrame,
  DEFAULT_ACQUISITION,
  polarSpecFor,
  type Scene,
} from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  COLOR_THRESHOLD,
  colorBloomSamples,
  colorBoxForView,
  colorDepthSnrFactor,
  DEFAULT_COLOR,
  DOPPLER_SHADOW_TRANSMISSION,
  relativeTransmission,
  type ColorSettings,
} from './colorDoppler';
import {
  BLOOD_SNR_KNEE,
  BLOOD_SNR_RELIABLE,
  CLUTTER_BLOOD_RATIO_POW,
  CLUTTER_SIGMA_V_MPS,
  VALVE_CLUTTER_RATIO_POW,
  colorPacketStrength,
  colorPacketStrength2d,
  colorSpectralWidthMps,
  kasaiEstimate,
  NOISE_COHERENCE,
  NOISE_POWER,
  TURB_SOFT_PASSBAND_HI,
  TURB_SOFT_PASSBAND_LO,
  TURB_SOFT_RAW_FLOOR_SNR,
  TURB_SOFT_SNR_HI,
} from './kasaiEstimator';
import {
  colorGainNoiseAt,
  colorGainNoiseProbability,
  type ColorNoiseCell,
} from './colorGainNoise';
import {
  adaptiveTemporalStep,
  applyColorSpatialFilter,
  encodeColorBreakthroughPower,
} from './spatiotemporalFilter';

test('R31.3: colorPacketStrength2d removes the rawPower=0.20 turbulent cliff while keeping CMM colorPacketStrength, clutter, and low-passband blood untouched', () => {
  // CMM's colorPacketStrength retains its exact original hard gate at rawPower = 0.20
  assert.equal(colorPacketStrength(0.199, 0.4, 1, 0.7, COLOR_THRESHOLD), 0);
  assert.ok(Math.abs(colorPacketStrength(0.2, 0.4, 1, 0.7, COLOR_THRESHOLD) - Math.sqrt(0.2)) < 1e-12);

  // 2D Color smooth turbulent entry eliminates the 0.000 -> 0.447 cliff for high-passband broadband blood
  const at12 = colorPacketStrength2d(0.12, 0.4, 1, 0.7, COLOR_THRESHOLD);
  const at16 = colorPacketStrength2d(0.16, 0.4, 1, 0.7, COLOR_THRESHOLD);
  const at199 = colorPacketStrength2d(0.199, 0.4, 1, 0.7, COLOR_THRESHOLD);
  const at200 = colorPacketStrength2d(0.2, 0.4, 1, 0.7, COLOR_THRESHOLD);
  assert.equal(at12, 0, 'power at/below 6x noise floor stays 0');
  assert.ok(at16 >= COLOR_THRESHOLD, `expected smooth entry above threshold at 0.16, got ${at16}`);
  assert.ok(Math.abs(at200 - at199) < 0.003, `cliff at 0.20 must be eliminated (${at199} -> ${at200})`);
  assert.equal(at200, colorPacketStrength(0.2, 0.4, 1, 0.7, COLOR_THRESHOLD));

  // Strictly monotonic in rawPower, gain, passband, and coherence
  for (let i = 1; i <= 50; i++) {
    const pPrev = colorPacketStrength2d((i - 1) * 0.006, 0.38, 1, 0.68, COLOR_THRESHOLD);
    const pCurr = colorPacketStrength2d(i * 0.006, 0.38, 1, 0.68, COLOR_THRESHOLD);
    assert.ok(pCurr >= pPrev - 1e-12, `non-monotonic in rawPower at step ${i}: ${pPrev} -> ${pCurr}`);
  }
  for (const rawPow of [0.14, 0.17, 0.19, 0.25]) {
    let prevG = 0;
    for (const g of [0.25, 0.5, 1, 1.5, 4]) {
      const v = colorPacketStrength2d(rawPow, 0.38, g, 0.68, COLOR_THRESHOLD);
      assert.ok(v >= prevG - 1e-12, `non-monotonic in gain at rawPow=${rawPow}, g=${g}`);
      prevG = v;
    }
    let prevP = 0;
    for (const pb of [0, 0.3, 0.55, 0.6, 0.65, 0.8, 1]) {
      const v = colorPacketStrength2d(rawPow, 0.38, 1, pb, COLOR_THRESHOLD);
      assert.ok(v >= prevP - 1e-12, `non-monotonic in passband at rawPow=${rawPow}, pb=${pb}`);
      prevP = v;
    }
  }

  // Strict gating: tissue clutter (passband=0), wall-filtered blood (passband<=0.55), coherent flow, and strong echoes are identical to baseline
  for (const rawPow of [0, 0.05, 0.12, 0.16, 0.18, 0.199, 0.2, 0.35]) {
    for (const gain of [0.25, 1, 4, 10]) {
      // Tissue/valve clutter (passband = 0)
      assert.equal(
        colorPacketStrength2d(rawPow, 0.3, gain, 0, COLOR_THRESHOLD),
        colorPacketStrength(rawPow, 0.3, gain, 0, COLOR_THRESHOLD),
      );
      // Wall-filtered slow blood (passband <= TURB_SOFT_PASSBAND_LO)
      assert.equal(
        colorPacketStrength2d(rawPow, 0.3, gain, TURB_SOFT_PASSBAND_LO, COLOR_THRESHOLD),
        colorPacketStrength(rawPow, 0.3, gain, TURB_SOFT_PASSBAND_LO, COLOR_THRESHOLD),
      );
      // Coherent flow (coherence >= NOISE_COHERENCE)
      assert.equal(
        colorPacketStrength2d(rawPow, NOISE_COHERENCE, gain, 0.8, COLOR_THRESHOLD),
        colorPacketStrength(rawPow, NOISE_COHERENCE, gain, 0.8, COLOR_THRESHOLD),
      );
    }
  }

  // At 0 dB, no incoherent blood sample with passband <= 0.60 and rawPower < 0.20 crosses COLOR_THRESHOLD
  for (const pb of [0, 0.4, 0.55, 0.58, 0.6]) {
    for (const rp of [0.14, 0.16, 0.18, 0.199]) {
      const s = colorPacketStrength2d(rp, 0.35, 1, pb, COLOR_THRESHOLD);
      assert.ok(s < COLOR_THRESHOLD, `passband=${pb}, rawPower=${rp} must stay below threshold, got ${s}`);
    }
  }
});

test('R31.3: CPU colorPacketStrength2d and WebGL2 GLSL_DOPPLER_SHADE_FRAG share exact constants and evaluate 1:1 identically', () => {
  const defs = dopplerDefinesGlsl();
  for (const def of [
    `#define TURB_SOFT_PASSBAND_LO ${glslFloat(TURB_SOFT_PASSBAND_LO)}`,
    `#define TURB_SOFT_PASSBAND_HI ${glslFloat(TURB_SOFT_PASSBAND_HI)}`,
    `#define TURB_SOFT_SNR_HI ${glslFloat(TURB_SOFT_SNR_HI)}`,
    `#define TURB_SOFT_RAW_FLOOR_SNR ${glslFloat(TURB_SOFT_RAW_FLOOR_SNR)}`,
    `#define BLOOD_SNR_KNEE ${glslFloat(BLOOD_SNR_KNEE)}`,
    `#define BLOOD_SNR_RELIABLE ${glslFloat(BLOOD_SNR_RELIABLE)}`,
  ]) {
    assert.ok(defs.includes(def), `missing Doppler GLSL define: ${def}`);
  }
  assert.ok(
    GLSL_DOPPLER_SHADE_FRAG.includes(
      'power = colorPacketStrength2d(rawPow, coherence, uGainLin, passband, COLOR_THRESHOLD);',
    ),
    'Pass D2 must compute power via mirrored colorPacketStrength2d',
  );

  const mirror = glslMirrors([GLSL_DOPPLER_SHADE_FRAG]).find((m) => m.glslName === 'colorPacketStrength2d');
  assert.ok(mirror?.glsl, mirror?.reason ?? 'colorPacketStrength2d GLSL mirror missing');

  let maxDiff = 0;
  for (const rawPower of [0, 0.02, 0.08, 0.11, 0.12, 0.14, 0.155, 0.16, 0.175, 0.19, 0.199, 0.2, 0.35]) {
    for (const coherence of [0.1, 0.35, 0.49, 0.5, 0.75]) {
      for (const gain of [0.25, 0.5, 1, 1.41, 4, 10]) {
        for (const passband of [0, 0.35, 0.55, 0.6, 0.65, 0.85, 1]) {
          const cpu = colorPacketStrength2d(rawPower, coherence, gain, passband, COLOR_THRESHOLD);
          const gpu = mirror.glsl(rawPower, coherence, gain, passband, COLOR_THRESHOLD) as number;
          maxDiff = Math.max(maxDiff, Math.abs(cpu - gpu));
        }
      }
    }
  }
  assert.ok(maxDiff < 1e-6, `CPU vs GLSL colorPacketStrength2d diverged: maxDiff=${maxDiff}`);
});

test('R31.3: pure receiver noise at +20 dB stays 0% written and myocardial clutter stays untouched under colorPacketStrength2d', () => {
  const nL = 16;
  const nS = 16;
  const n = nL * nS;
  for (const rel of [0, 0.01]) {
    let written = 0;
    for (let realization = 0; realization < 12; realization++) {
      const k = kasaiEstimate(
        new Float32Array(n).fill(3.5),
        new Float32Array(n).fill(colorSpectralWidthMps(3.5, 0.3, 0.3, 11)),
        new Float32Array(n).fill(rel),
        0,
        0,
        nL,
        nS,
        0.68,
        0.2,
        { realization, seed: 7 },
        new Float32Array(n).fill(1),
      );
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(k.velocity[i]!)) continue;
        if (colorPacketStrength2d(k.power[i]!, k.coherence[i]!, 10, k.passband[i]!, COLOR_THRESHOLD) >= COLOR_THRESHOLD) {
          written++;
        }
      }
    }
    assert.equal(written, 0, `pure noise (rel=${rel}) at +20 dB wrote ${written} cells`);
  }

  // Moving myocardium clutter has passband === 0 in Kasai, so 2D Color produces identical strength to baseline
  const clutter = kasaiEstimate(
    new Float32Array(n).fill(0.08),
    new Float32Array(n).fill(CLUTTER_SIGMA_V_MPS),
    new Float32Array(n).fill(CLUTTER_BLOOD_RATIO_POW),
    0,
    0,
    nL,
    nS,
    0.68,
    0.2,
    { realization: 2, seed: 314 },
    new Float32Array(n).fill(0.5),
  );
  for (let i = 0; i < n; i++) {
    assert.equal(clutter.passband[i], 0);
    for (const gain of [1, 4]) {
      assert.equal(
        colorPacketStrength2d(clutter.power[i]!, clutter.coherence[i]!, gain, clutter.passband[i]!, COLOR_THRESHOLD),
        colorPacketStrength(clutter.power[i]!, clutter.coherence[i]!, gain, clutter.passband[i]!, COLOR_THRESHOLD),
      );
    }
  }
});

interface CaseMetric {
  fastTotal: number;
  fastDropBefore: number;
  fastDropAfter: number;
  slowBeforePct: number;
  slowAfterPct: number;
  tissueBefore: number;
  tissueAfter: number;
  shadowBefore: number;
  shadowAfter: number;
  vcBeforePx: number;
  vcAfterPx: number;
  pisaBeforePx: number;
  pisaAfterPx: number;
}

/**
 * Evaluate exact BEFORE (`colorPacketStrength`) vs AFTER (`computeColorField` using `colorPacketStrength2d`)
 * on a canonical rendered high-quality polar frame for the same speckle realization.
 */
function compareBeforeAfter(
  caseId: string,
  viewId: string,
  phase: number,
  opts: { scaleMps?: number; gainDb?: number; invert?: boolean; depthCm?: number } = {},
): CaseMetric {
  const caseDef = loadCaseById(caseId);
  const models = buildCaseModels(caseDef, REST_PATIENT);
  const flow = buildFlowParams(caseDef, models.heart, models.tables, models.thorax);
  const ctrl = canonicalControl(getViewTarget(viewId), models.heart, models.thorax);
  const beam = beamFrameFromPose(poseFromControl(models.thorax, ctrl));
  const acq = { ...DEFAULT_ACQUISITION, ...(opts.depthCm ? { depthCm: opts.depthCm } : {}) };
  const spec = polarSpecFor(acq, 'high');
  const box = colorBoxForView(viewId, spec.depthCm, spec.sectorRad);
  const color: ColorSettings = {
    ...DEFAULT_COLOR,
    ...box,
    scaleMps: opts.scaleMps ?? 0.66,
    gainDb: opts.gainDb ?? 0,
    persistence: 0,
    invert: opts.invert ?? false,
  };
  const hp = computeHeartPose(models.heart, cycleStateAt(models.tables, phase, flow.flowPeaks));
  const scene: Scene = {
    heart: models.heart,
    thorax: models.thorax,
    heartPose: hp,
    physics: scenePhysicsFor(caseDef, acq),
  };
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render(scene, beam, spec, phase, frame);

  // AFTER: live production ColorFieldDriver -> computeColorField (realization = 0)
  const driver = new ColorFieldDriver();
  driver.resize(spec.lines * spec.samples);
  const ctx: ColorUpdateContext = {
    frame,
    scene,
    heart: models.heart,
    flow,
    tables: models.tables,
    beam,
    spec,
    phase,
    probe: ctrl,
    color,
    frequencyMHz: acq.frequencyMHz,
    harmonics: acq.harmonics,
    modelVersion: 1,
    timeS: 0,
    frameIntervalS: 1 / 30,
    seed: caseDef.seed,
  };
  const afterVel = driver.step(ctx).vel!;

  // BEFORE: identical Kasai realization = 0 shaded with legacy colorPacketStrength
  const bnd = computeDopplerBoxBounds(spec, color);
  const nL = bnd.liMax - bnd.liMin + 1;
  const nS = bnd.siMax - bnd.siMin + 1;
  const nBox = nL * nS;
  const bloomSamples = colorBloomSamples(color.gainDb);
  const raw = new Float32Array(nBox * 4);
  sampleColorFlowBox(
    { frame, scene, heart: models.heart, flow, tables: models.tables, beam, spec, phase, color },
    bnd,
    bloomSamples,
    new Float64Array(nL).fill(phase),
    raw,
  );
  const cellV = new Float32Array(nBox).fill(NaN);
  const cellSigmaV = new Float32Array(nBox);
  const cellRel = new Float32Array(nBox);
  const bloodMask = new Float32Array(nBox);
  const cellClass = new Float32Array(nBox);
  const half = spec.sectorRad / 2;
  const steerK = elementPhaseK(acq.frequencyMHz);
  const attenFreqMHz = attenuationFrequencyMHz(acq.frequencyMHz, acq.harmonics);

  for (let li = bnd.liMin; li <= bnd.liMax; li++) {
    const gs = steeringGain(
      Math.fround(Math.sin(-half + (spec.sectorRad * (li + 0.5)) / spec.lines)),
      steerK,
      steerK,
    );
    const steerPow = gs * gs;
    for (let si = bnd.siMin; si <= bnd.siMax; si++) {
      const idx = li * spec.samples + si;
      const g = (li - bnd.liMin) * nS + (si - bnd.siMin);
      const tissue = frame.tissue[idx]!;
      const r = ((si + 0.5) / spec.samples) * spec.depthCm;
      const relTrans = relativeTransmission(frame.transmission[idx] ?? 0, r, acq);
      if (relTrans < DOPPLER_SHADOW_TRANSMISSION) continue;
      const depthSnr = colorDepthSnrFactor(r, attenFreqMHz);
      let isBlood = tissue === Tissue.Blood;
      if (!isBlood && bloomSamples > 0) {
        for (let d = 1; d <= bloomSamples && !isBlood; d++) {
          if (
            (si >= d && frame.tissue[idx - d] === Tissue.Blood) ||
            (si + d < spec.samples && frame.tissue[idx + d] === Tissue.Blood)
          ) {
            isBlood = true;
          }
        }
        if (!isBlood && li > 0 && frame.tissue[idx - spec.samples] === Tissue.Blood) isBlood = true;
        if (!isBlood && li < spec.lines - 1 && frame.tissue[idx + spec.samples] === Tissue.Blood) isBlood = true;
      }
      const isClutter = tissue === Tissue.Myocardium || tissue === Tissue.Valve;
      if (isBlood && raw[g * 4 + 2]! >= 0.5) {
        cellV[g] = color.invert ? -raw[g * 4]! : raw[g * 4]!;
        cellSigmaV[g] = raw[g * 4 + 1]!;
        cellRel[g] = Math.min(1, relTrans) * depthSnr * steerPow;
        bloodMask[g] = 1;
        cellClass[g] = 1;
      } else if (isClutter && Math.abs(raw[g * 4 + 3]!) > 1e-4) {
        const clutterPow = tissue === Tissue.Valve ? VALVE_CLUTTER_RATIO_POW : CLUTTER_BLOOD_RATIO_POW;
        cellV[g] = color.invert ? -raw[g * 4 + 3]! : raw[g * 4 + 3]!;
        cellSigmaV[g] = CLUTTER_SIGMA_V_MPS;
        cellRel[g] = Math.min(1, relTrans) * depthSnr * clutterPow * steerPow;
        bloodMask[g] = 0;
        cellClass[g] = 0.5;
      }
    }
  }

  const kasai = kasaiEstimate(
    cellV,
    cellSigmaV,
    cellRel,
    bnd.liMin,
    bnd.siMin,
    nL,
    nS,
    color.scaleMps,
    color.wallFilterMps,
    { realization: 0, seed: caseDef.seed },
    cellClass,
    { samples: spec.samples, lines: spec.lines, depthCm: spec.depthCm, sectorRad: spec.sectorRad },
  );
  const total = spec.lines * spec.samples;
  const rawVel = new Float32Array(total).fill(NaN);
  const rawVar = new Float32Array(total);
  const rawPow = new Float32Array(total);
  const beforeVel = new Float32Array(total).fill(NaN);
  const beforeVar = new Float32Array(total);
  const beforePow = new Float32Array(total);
  const gainLin = 10 ** (color.gainDb / 20);
  const tIn = {
    isBloodValid: true,
    hasCurr: false,
    vCurr: 0,
    varCurr: 0,
    powCurr: 0,
    hasPrev: false,
    vPrev: 0,
    varPrev: 0,
    powPrev: 0,
    scaleMps: color.scaleMps,
    baselineShiftMps: color.baselineShiftMps,
    persistence: 0,
    smoothing: color.smoothing,
    colorThreshold: COLOR_THRESHOLD,
  };
  const tOut = { valid: false, vel: NaN, variance: 0, power: 0 };

  for (let li = bnd.liMin; li <= bnd.liMax; li++) {
    for (let si = bnd.siMin; si <= bnd.siMax; si++) {
      const g = (li - bnd.liMin) * nS + (si - bnd.siMin);
      if (cellClass[g]! < 0.25 || Number.isNaN(cellV[g]!)) continue;
      const kv = kasai.velocity[g]!;
      if (Number.isNaN(kv)) continue;
      const pw = colorPacketStrength(kasai.power[g]!, kasai.coherence[g]!, gainLin, kasai.passband[g]!, COLOR_THRESHOLD);
      if (pw < COLOR_THRESHOLD) continue;
      tIn.hasCurr = true;
      tIn.vCurr = aliasVelocity(kv, color.scaleMps, color.baselineShiftMps);
      tIn.varCurr = kasai.variance[g]!;
      tIn.powCurr = pw;
      adaptiveTemporalStep(tIn, tOut);
      if (tOut.valid) {
        const idx = li * spec.samples + si;
        rawVel[idx] = tOut.vel;
        rawVar[idx] = tOut.variance;
        rawPow[idx] = tOut.power;
      }
    }
  }
  applyColorSpatialFilter({
    samples: spec.samples,
    liMin: bnd.liMin,
    liMax: bnd.liMax,
    siMin: bnd.siMin,
    siMax: bnd.siMax,
    scaleMps: color.scaleMps,
    baselineShiftMps: color.baselineShiftMps,
    smoothing: color.smoothing,
    bloodMask,
    cellClass,
    gainDb: color.gainDb,
    srcVel: rawVel,
    srcVar: rawVar,
    srcPow: rawPow,
    dstVel: beforeVel,
    dstVar: beforeVar,
    dstPow: beforePow,
  });

  // Mirror Pass 4 (overgain receiver noise) so gainDb > 8 tissue comparison stays exact
  const noiseShare = colorGainNoiseProbability(color.gainDb);
  if (noiseShare > 0) {
    const cell: ColorNoiseCell = { phase: 0, variance: 0 };
    const noisePower = encodeColorBreakthroughPower(1, false, color.gainDb);
    for (let li = bnd.liMin; li <= bnd.liMax; li++) {
      for (let si = bnd.siMin; si <= bnd.siMax; si++) {
        const idx = li * spec.samples + si;
        if (!Number.isNaN(beforeVel[idx]!) || frame.tissue[idx] === Tissue.Blood) continue;
        const r = ((si + 0.5) / spec.samples) * spec.depthCm;
        const relTrans = relativeTransmission(frame.transmission[idx] ?? 0, r, acq);
        if (relTrans < DOPPLER_SHADOW_TRANSMISSION) continue;
        if (!colorGainNoiseAt(li, si, noiseShare, { realization: 0, seed: caseDef.seed }, cell)) continue;
        beforeVel[idx] = color.baselineShiftMps + (color.scaleMps * cell.phase) / Math.PI;
        beforeVar[idx] = cell.variance;
        beforePow[idx] = noisePower;
      }
    }
  }

  const hb = new HeartFrameBeam(models.heart, beam, spec);
  const arFrame = caseId === 'aortic-regurgitation-severe' ? aorticRegurgitantFrame(flow, hp) : null;
  const mrOrig = caseId.includes('mr') ? mitralRegurgitantOrigin(flow, hp) : null;
  const dr = spec.depthCm / spec.samples;

  let fastTotal = 0;
  let fastDropBefore = 0;
  let fastDropAfter = 0;
  let slowTotal = 0;
  let slowBefore = 0;
  let slowAfter = 0;
  let tissueBefore = 0;
  let tissueAfter = 0;
  let shadowBefore = 0;
  let shadowAfter = 0;
  const vcBefore = new Set<number>();
  const vcAfter = new Set<number>();
  let pisaBeforeCm = 0;
  let pisaAfterCm = 0;

  for (let li = bnd.liMin; li <= bnd.liMax; li++) {
    hb.line(li);
    for (let si = bnd.siMin; si <= bnd.siMax; si++) {
      const idx = li * spec.samples + si;
      const g = (li - bnd.liMin) * nS + (si - bnd.siMin);
      const tissue = frame.tissue[idx]!;
      const r = (si + 0.5) * dr;
      const relTrans = relativeTransmission(frame.transmission[idx] ?? 0, r, acq);
      const colB = Number.isFinite(beforeVel[idx]!);
      const colA = Number.isFinite(afterVel[idx]!);
      if (relTrans < DOPPLER_SHADOW_TRANSMISSION) {
        if (colB) shadowBefore++;
        if (colA) shadowAfter++;
        continue;
      }
      if (tissue !== Tissue.Blood) {
        if (colB) tissueBefore++;
        if (colA) tissueAfter++;
        continue;
      }
      const vAx = raw[g * 4 + 2]! >= 0.5 ? raw[g * 4]! : 0;
      if (Math.abs(vAx) >= 0.6) {
        fastTotal++;
        if (!colB) fastDropBefore++;
        if (!colA) fastDropAfter++;
      } else if (Math.abs(vAx) < 0.2) {
        slowTotal++;
        if (colB) slowBefore++;
        if (colA) slowAfter++;
      }
      if (colB || colA) {
        const hx = hb.ox + hb.dx * r - hp.swingX;
        const hy = hb.oy + hb.dy * r;
        const hz = hb.oz + hb.dz * r;
        if (arFrame) {
          const dx = hx - arFrame.centre.x;
          const dy = hy - arFrame.centre.y;
          const dz = hz - arFrame.centre.z;
          const along = -(dx * arFrame.axis.x + dy * arFrame.axis.y + dz * arFrame.axis.z);
          if (along >= 0.05 && along <= 0.4) {
            if (colB) vcBefore.add(si);
            if (colA) vcAfter.add(si);
          }
        }
        if (mrOrig && frame.structure[idx] === Structure.LvCavity) {
          const dist = Math.hypot(hx - mrOrig.x, hy - mrOrig.y, hz - mrOrig.z);
          if (dist < 2.2) {
            if (colB && dist > pisaBeforeCm) pisaBeforeCm = dist;
            if (colA && dist > pisaAfterCm) pisaAfterCm = dist;
          }
        }
      }
    }
  }

  return {
    fastTotal,
    fastDropBefore,
    fastDropAfter,
    slowBeforePct: (100 * slowBefore) / Math.max(1, slowTotal),
    slowAfterPct: (100 * slowAfter) / Math.max(1, slowTotal),
    tissueBefore,
    tissueAfter,
    shadowBefore,
    shadowAfter,
    vcBeforePx: vcBefore.size,
    vcAfterPx: vcAfter.size,
    pisaBeforePx: pisaBeforeCm / dr,
    pisaAfterPx: pisaAfterCm / dr,
  };
}

test('R31.3: severe AR PLAX reduces peak fast-jet dropouts by >=15% across phases 0.49/0.53/0.60 with zero tissue/shadow increase and <=1 px VC change', () => {
  for (const phase of [0.49, 0.53, 0.6]) {
    const m = compareBeforeAfter('aortic-regurgitation-severe', 'plax', phase);
    const relReduction = (m.fastDropBefore - m.fastDropAfter) / Math.max(1, m.fastDropBefore);
    assert.ok(
      relReduction >= 0.15,
      `AR PLAX phase=${phase}: expected >=15% dropout reduction, got ${(relReduction * 100).toFixed(1)}% (${m.fastDropBefore} -> ${m.fastDropAfter}/${m.fastTotal})`,
    );
    assert.ok(
      m.slowAfterPct - m.slowBeforePct < 1.0,
      `AR PLAX phase=${phase}: slow blood delta ${(m.slowAfterPct - m.slowBeforePct).toFixed(3)} pp exceeded 1.0 pp`,
    );
    assert.equal(m.tissueAfter, m.tissueBefore, `AR PLAX phase=${phase}: tissue color must not increase`);
    assert.equal(m.shadowAfter, m.shadowBefore, `AR PLAX phase=${phase}: shadow color must not increase`);
    assert.ok(
      Math.abs(m.vcAfterPx - m.vcBeforePx) <= 1,
      `AR PLAX phase=${phase}: VC width drifted by ${Math.abs(m.vcAfterPx - m.vcBeforePx)} px`,
    );
  }

  // Inverted map, extreme gains (-12 dB, +12 dB), and multiple Nyquist scales (0.35, 1.00 m/s)
  for (const opts of [
    { invert: true },
    { gainDb: -12 },
    { gainDb: 12 },
    { scaleMps: 0.35 },
    { scaleMps: 1.0 },
  ]) {
    const m = compareBeforeAfter('aortic-regurgitation-severe', 'plax', 0.49, opts);
    assert.ok(m.fastDropAfter <= m.fastDropBefore, `AR PLAX ${JSON.stringify(opts)} increased dropouts`);
    assert.ok(m.slowAfterPct - m.slowBeforePct < 1.0, `AR PLAX ${JSON.stringify(opts)} slow blood delta >= 1 pp`);
    assert.equal(m.tissueAfter, m.tissueBefore, `AR PLAX ${JSON.stringify(opts)} tissue changed`);
    assert.equal(m.shadowAfter, m.shadowBefore, `AR PLAX ${JSON.stringify(opts)} shadow changed`);
    assert.ok(Math.abs(m.vcAfterPx - m.vcBeforePx) <= 1, `AR PLAX ${JSON.stringify(opts)} VC drifted > 1 px`);
  }
});

test('R31.3: MR A4C preserves PISA radius <= 1 px and Normal PLAX/A4C stays bit-identical in slow blood, tissue, and shadows', () => {
  for (const [caseId, depthCm] of [
    ['mvp-primary-mr', 16],
    ['hfref-severe-mr', 16],
    ['hfref-severe-mr', 18],
  ] as const) {
    const m = compareBeforeAfter(caseId, 'a4c', 0.22, { depthCm });
    assert.ok(m.fastDropAfter <= m.fastDropBefore, `${caseId} d=${depthCm} increased fast-jet dropouts`);
    assert.ok(m.slowAfterPct - m.slowBeforePct < 1.0, `${caseId} d=${depthCm} slow blood delta >= 1 pp`);
    assert.equal(m.tissueAfter, m.tissueBefore, `${caseId} d=${depthCm} tissue changed`);
    assert.equal(m.shadowAfter, m.shadowBefore, `${caseId} d=${depthCm} shadow changed`);
    assert.ok(
      Math.abs(m.pisaAfterPx - m.pisaBeforePx) <= 1,
      `${caseId} d=${depthCm} PISA radius drifted by ${Math.abs(m.pisaAfterPx - m.pisaBeforePx).toFixed(2)} px`,
    );
  }

  for (const viewId of ['plax', 'a4c'] as const) {
    for (const phase of [0.18, 0.49, 0.56]) {
      const m = compareBeforeAfter('normal-excellent-window', viewId, phase);
      assert.equal(m.slowAfterPct, m.slowBeforePct, `Normal ${viewId} ph=${phase} slow blood changed`);
      assert.equal(m.tissueAfter, m.tissueBefore, `Normal ${viewId} ph=${phase} tissue changed`);
      assert.equal(m.shadowAfter, m.shadowBefore, `Normal ${viewId} ph=${phase} shadow changed`);
    }
  }
});
