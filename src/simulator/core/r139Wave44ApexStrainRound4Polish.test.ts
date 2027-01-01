import assert from 'node:assert/strict';
import test from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { latticeNoise3 } from '@/core/noise';
import { add, scale } from '@/core/vec3';
import {
  FLOW_INPUT_SIZE, computeBeatStrainFromPixels, downsample128To96, extractLvWallKnotsFromMask, extractLvWallSeeds128,
  strainCubic, type KnotPt,
} from '@/simulator/ai/echoStrainFlow';
import { AI_CLASS_LA, AI_CLASS_MYO, AI_INPUT_SIZE, sectorCropBox, segmentGrayscale128 } from '@/simulator/ai/mobileEchoUnet';
import { REST_PATIENT, buildCaseModels } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose, heartAnchors, torsoToHeart } from '@/simulator/anatomy/heartModel';
import { ventricularShell } from '@/simulator/anatomy/heartPose';
import { lvCavitySdf, lvProfileDG, lvProfileG } from '@/simulator/anatomy/lvShape';
import { wallThicknessAt } from '@/simulator/anatomy/lvWall';
import { rvAzProfile, rvRadii } from '@/simulator/anatomy/rv';
import { Structure, Tissue, makeSample } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { ColorFieldDriver, sampleColorFlowBox } from '@/simulator/core/colorFieldDriver';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import {
  DEFAULT_COLOR, allocColorField, colorBoxForView, colorGateWidthMps, computeColorField, overlayColorField,
} from '@/simulator/doppler/color/colorDoppler';
import { colorLinePhaseOffset, wrapPhase } from '@/simulator/doppler/color/colorSweep';
import { buildFlowParams } from '@/simulator/doppler/flow-primitives/flowField';
import { capture } from '@/simulator/doppler/spectral/spectralStripFixture';
import { SPECTRAL_BINS } from '@/simulator/doppler/spectral/spectrum';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { beamFrameFromPose, framePlaxOutflow, plaxSurveyOffsetDeg, poseFromControl } from '@/simulator/probe/pose';
import { colorFrameTimeS, colorReceiveLines } from '@/simulator/renderer/frameRate';
import { computeDopplerBoxBounds } from '@/simulator/renderer/gpu/deferredDoppler';
import { GLSL_COMMON } from '@/simulator/renderer/gpu/glslCommon';
import { GLSL_HEART } from '@/simulator/renderer/gpu/glslHeart';
import { PARAM_OFFSET, PARAM_TEXELS, packScene } from '@/simulator/renderer/gpu/paramLayout';
import { glslMirrors } from '@/simulator/renderer/gpu/shaderMirrors';
import { colorMap, colorMapDefinesGlsl, colorMapGlsl } from '@/simulator/renderer/postprocess/colorMap';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import {
  buildScanLut, computeSectorMapping, pixelToPolar, scanConvertLut,
} from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { DEFAULT_ACQUISITION, allocPolarFrame, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

// Model calipers in cm on 0ab2de9, recorded independently of the new shell.
// The two MR cases were remeasured after Wave 50 changed LV emptying timing.
// Wave 51 updates only ED to the new reference at MVC (30 ms after QRS).
// At QRS the closing leaflet can still cross this line. ES is unchanged.
const basalDiameters: Record<string, [number, number]> = {
  'normal-excellent-window': [4.57, 3.166875],
  'hfref-severe-mr': [6.184375, 5.369375],
  'inferior-rwma': [4.918125, 4.0775],
  'aortic-stenosis-severe': [4.6871875, 3.1665625],
  'hocm-sam': [4.320625, 2.68625],
  'mvp-primary-mr': [5.475, 3.6196875],
  // Waves 7–8 (PRs #177–#178) widened the straight-chord PH D-sign septal flattening (`septalShiftAt`/`septalShoulder`),
  // shifting the PH basal diameter by 0.03–0.05 mm.
  'pulmonary-hypertension-rv': [4.1421875, 2.9796875],
  'pericardial-effusion-tamponade': [4.0853125, 2.9390625],
  'aortic-regurgitation-severe': [6.02875, 4.370625],
  'mitral-stenosis-severe': [4.2725, 2.8971875],
  'hfpef-concentric-lvh': [4.3290625, 2.901875],
};

// Trace the zero crossing in fixed heart coordinates. A width at a
// moving fraction of LV length would hide a mushrooming polar cap.
function boundary(distance: (r: number) => number) {
  let lo = 0, hi = 5;
  assert.ok(distance(lo) < 0 && distance(hi) > 0);
  for (let i = 0; i < 24; i++) {
    const mid = (lo + hi) / 2;
    if (distance(mid) > 0) hi = mid;
    else lo = mid;
  }
  return (lo + hi) / 2;
}

test('44 · fixed epicardial cap, shrinking apical widths, conserved cavity volume and packed GLSL surface', t => {
  const mirror = glslMirrors([GLSL_COMMON, GLSL_HEART]).find(m => m.glslName === 'lvCavitySdf');
  assert.ok(mirror?.bind);
  const pack = new Float32Array(PARAM_TEXELS * 4);
  const sdf = mirror.bind({ P: i => pack[i as number]! });
  const n = new Float64Array(3);
  let tested = 0, mismatches = 0;
  for (const { id } of CASE_INPUTS) {
    const c = loadCaseById(id);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const { lengthCm: L, shape } = heart.lv;
    const { lv } = computeGroundTruth(c, tables, { heart });
    const [edd, esd] = basalDiameters[id]!;
    assert.ok(Math.abs(lv.eddCm - edd) < 1e-9 && Math.abs(lv.esdCm - esd) < 1e-9,
      JSON.stringify({ id, edd, esd, measured: [lv.eddCm, lv.esdCm] }));
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('a4c'), heart, thorax)));
    const acq = DEFAULT_ACQUISITION, physics = scenePhysicsFor(c, acq);
    const primary = ['normal-excellent-window', 'hocm-sam', 'hfpef-concentric-lvh'].includes(id);
    const es = tables.endSystoleS / tables.rrS;
    const measure = (phase: number) => {
      const state = cycleStateAt(tables, phase);
      const hp = computeHeartPose(heart, state);
      const endo = hp.zAnn + hp.lengthNow;
      const surface = (x: number, y: number, z: number) => {
        const level = Math.min(1, (z - hp.zAnn) / hp.lengthNow);
        return lvCavitySdf(hp.prof, shape.ratio, x, y, z) -
          wallThicknessAt(heart, hp.thickK, Math.atan2(y, x), level, 1);
      };
      const epi = endo + boundary(r => surface(0, 0, endo + r));
      const widths = [L - 0.3, L + 0.2].flatMap(z => [0, Math.PI / 2].map(a =>
        [-1, 1].reduce((sum, sign) => sum + boundary(r => surface(sign * r * Math.cos(a), sign * r * Math.sin(a), z)), 0)));
      // Exercise the real texture upload format. Round the independent CPU
      // profile to the same input precision, without reading it back from
      // the shader parameters. cpuGpuParity also tests the full precision path.
      packScene({ heart, thorax, heartPose: hp, physics }, beam, polarSpecFor(acq, 'low'), { data: pack });
      const f = Math.fround;
      assert.equal(pack[PARAM_OFFSET.LV_APEX_Z!], f(endo));
      const p = hp.prof;
      const profile = {
        ...p, R: p.R.map(f), S: p.S.map(f), zc: f(p.zc), zAnn: f(p.zAnn), length: f(p.length),
        neckK: f(p.neckK), neckX: f(p.neckX), capInwardCm: f(L) - f(endo),
      };
      for (let i = 0; i < 12; i++) for (let j = 0; j < 24; j++) {
        const x = f(j * 0.12 * Math.cos(i)), y = f(j * 0.12 * Math.sin(i)), z = f(endo - 1.2 + i * 0.2);
        const cpu = lvCavitySdf(profile, f(shape.ratio), x, y, z, n);
        const gpu = (sdf(x, y, z) as number[]).flat();
        if ([cpu, ...n].some((v, k) => Math.fround(v) !== Math.fround(gpu[k]!))) mismatches++;
        tested++;
      }
      const ml = Math.PI * shape.ratio * shape.I * hp.lengthNow * hp.rMax ** 2;
      if (primary) assert.ok(Math.abs(ml - state.lvVolumeMl) < 1e-9, id);
      return { endo, epi, widths, ml, volume: state.lvVolumeMl };
    };
    const ed = measure(0);
    for (const phase of [0.35, 0.40, 0.42, es]) {
      const now = measure(phase);
      const dz = now.epi - ed.epi, inward = ed.endo - now.endo;
      const widthChange = now.widths.map((w, i) => w - ed.widths[i]!);
      const report = JSON.stringify({ id, phase, dz, inward, widthChange });
      assert.ok(dz >= -0.12 && dz <= 0.06 && Math.max(...widthChange) <= 0.06, report);
      assert.ok(inward > 0 && (!primary || inward >= 0.15), report);
      if (phase === es) {
        t.diagnostic(report);
        if (primary) assert.ok(Math.abs(now.ml / ed.ml - now.volume / ed.volume) < 1e-12);
      }
    }
    if (primary) {
      let previous = ed.endo;
      for (let i = 1; i <= 32; i++) {
        const shell = ventricularShell(heart, cycleStateAt(tables, i * es / 32));
        const z = shell.zAnn + shell.lengthNow;
        assert.ok(z <= previous + 0.01 && previous - z < 0.05, id);
        previous = z;
      }
    }
  }
  t.diagnostic(JSON.stringify({ tested, mismatches }));
  assert.equal(mismatches, 0);
});

test('44 · apical dyskinesia keeps the packed cap and RV widening identical at end systole', t => {
  const c = loadCaseById('inferior-rwma');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  heart.segAmp[17] = -0.3;
  const state = cycleStateAt(tables, tables.endSystoleS / tables.rrS);
  const hp = computeHeartPose(heart, state);
  assert.ok(hp.thickK > 1);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('a4c'), heart, thorax)));
  const physics = scenePhysicsFor(c, DEFAULT_ACQUISITION);
  // As in cpuGpuParity, compare formulas before texture rounding. Share the profile
  // tables, noise and azimuthal taper to isolate the length-dependent correction.
  const data = new Float64Array(PARAM_TEXELS * 4);
  packScene({ heart, thorax, heartPose: hp, physics }, beam, polarSpecFor(DEFAULT_ACQUISITION, 'low'),
    { data: data as unknown as Float32Array });
  const cap = data[PARAM_OFFSET.LV_LEN!]! - data[PARAM_OFFSET.LV_APEX_Z!]!;
  const mirror = glslMirrors([GLSL_COMMON, GLSL_HEART]).find(m => m.glslName === 'rvRadii');
  assert.ok(mirror?.bind);
  const radii = mirror.bind({
    P: i => data[i as number]!,
    lat: p => latticeNoise3(...(p as [number, number, number]), heart.wallNoise),
    lvProfileG: z => lvProfileG(heart.lv.shape, z as number),
    lvProfileDG: z => lvProfileDG(heart.lv.shape, z as number),
    rvAzProfile: (a, b, u) => rvAzProfile(a as number, b as number, u as number),
  });
  const A = heartAnchors(heart), az = (A.rvAzA + A.rvAzP) / 2;
  const cpu = new Float64Array(4);
  let maxDiff = 0;
  for (const level of [0.25, 0.5, 0.75]) {
    const z = level * heart.lv.lengthCm;
    rvRadii(heart, A, hp.prof, hp.thickK, hp.zAnn, hp.lengthNow, hp.tvZ, state.contraction,
      hp.septalShiftCm, hp.rvCollapse, az, z, cpu);
    const gpu = radii(az, z, state.contraction, hp.tvZ, hp.rvCollapse) as number[];
    cpu.forEach((v, i) => { maxDiff = Math.max(maxDiff, Math.abs(v - gpu[i]!)); });
  }
  t.diagnostic(JSON.stringify({ cap, cpuCap: hp.prof.capInwardCm, maxDiff }));
  assert.equal(hp.prof.capInwardCm, 0);
  assert.equal(cap, hp.prof.capInwardCm);
  assert.equal(maxDiff, 0);
});

test('44 · the PLAX papillary head is connected to the wall at ED and throughout opening', () => {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)), 1);
  const q = makeSample(), width = 130, height = 165;
  for (const phase of [0, 0.58, 0.62, 0.67, 0.95]) {
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    // 0.4 mm Cartesian section through the mid LV, including the mural foot.
    const grid = new Uint8Array(width * height);
    const wall: number[] = [];
    let muscle = 0;
    for (let j = 0; j < height; j++) for (let i = 0; i < width; i++) {
      const p = torsoToHeart(heart.frame, add(beam.origin,
        add(scale(beam.lateral, i * 0.04 - 3.6), scale(beam.forward, 5.2 + j * 0.04))));
      if (!classifyHeart(heart, hp, p.x, p.y, p.z, q) || q.tissue !== Tissue.Myocardium) continue;
      const k = j * width + i;
      if (q.structure === Structure.PapillaryMuscle) { grid[k] = 1; muscle++; }
      else if (q.structure >= Structure.LvWallSeptal && q.structure <= Structure.LvApex) wall.push(k);
    }
    // A closed valve can take the entire tip out of this slice.
    if (phase === 0.62) assert.ok(muscle > 300);
    for (const k of wall) {
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
        if (k % width + dx < 0 || k % width + dx >= width) continue;
        const next = k + dx + dy * width;
        if (!grid[next]) continue;
        grid[next] = 0;
        wall.push(next);
      }
    }
    assert.equal(grid.indexOf(1), -1, 'detached PLAX muscle at phase ' + phase);
  }
});

// The ribbon changes colour at every sixth knot. The derivative must
// agree even at those joins and through the pinned apex.
function continuousSpline(points: readonly KnotPt[]) {
  for (let i = 1; i + 1 < points.length; i++) {
    const { c2, b } = strainCubic(points, i - 1);
    const { a, c1 } = strainCubic(points, i);
    assert.equal(b, points[i]);
    assert.equal(a, points[i]);
    assert.ok(Math.hypot(b.x - c2.x - (c1.x - a.x), b.y - c2.y - (c1.y - a.y)) < 1e-10);
  }
}

// Project the second difference on the normal to the neighbouring chord, in flow pixels.
// Pass `wallOnly = true` to inspect the free myocardial walls without the pinned circular apex U-turn (k=18).
function radialJitter(points: KnotPt[], aspect: number, wallOnly = false) {
  return Math.max(...points.slice(1, -1).map((p, i) => {
    if (wallOnly && Math.abs(i + 1 - 18) <= 2) return 0;
    const a = points[i]!, b = points[i + 2]!;
    const dx = (b.x - a.x) * aspect, dy = b.y - a.y;
    return Math.abs((a.x + b.x - 2 * p.x) * aspect * dy - (a.y + b.y - 2 * p.y) * dx) / Math.hypot(dx, dy);
  }));
}

function renderStrainPolarBeat(id: string, view: 'a4c' | 'a2c' | 'a3c') {
  const renderer = new ProceduralSliceRenderer();
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0, neuralRefiner: 1, neuralStyle: 'vivid' as const };
  const spec = polarSpecFor(acq, 'high');
  const frame = allocPolarFrame(spec);
  const phases = Array.from({ length: 13 }, (_, i) => i / 12);
  const c = loadCaseById(id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget(view), heart, thorax)));
  const state = createConsoleState(c.seed);
  // Trigger the nearest acquisition slot at real AVC even in this 13-frame sequence.
  const ejectionEnd = tables.timings.ejectionEndS / tables.rrS;
  phases[0] = tables.timings.mvcS / tables.rrS;
  phases[12] = 1 + phases[0]!;
  phases[Math.round(12 * ejectionEnd)] = ejectionEnd;
  const displays = phases.map(ph => {
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, ph % 1));
    renderer.render({ heart, thorax, heartPose, physics: scenePhysicsFor(c, acq) }, beam, spec, ph % 1, frame);
    const display = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(frame, acq, state, display);
    return display;
  });
  return { spec, frame, displays, phases, ejectionEnd };
}

function cropStrainBeat(
  polar: ReturnType<typeof renderStrainPolarBeat>,
  W: number,
  H: number,
  maxAspect = Infinity,
) {
  const { spec, frame, displays, phases, ejectionEnd } = polar;
  const M = AI_INPUT_SIZE;
  const rgba = new Uint8ClampedArray(W * H * 4);
  const layout = computeSectorMapping(spec, W, H, false, 1);
  const lut = buildScanLut(spec, layout);
  const box = sectorCropBox(layout);
  const sw = Math.min(box.sw, Math.round(maxAspect * box.sh));
  const crop = { ...box, sw, sx: box.sx + (box.sw - sw) / 2 };
  const frames = displays.map(display => {
    scanConvertLut(display, lut, rgba);
    return Float32Array.from({ length: M * M }, (_, i) => {
      const x = Math.floor(crop.sx + (i % M + 0.5) * crop.sw / M);
      const y = Math.floor(crop.sy + (Math.floor(i / M) + 0.5) * crop.sh / M);
      return rgba[4 * (y * W + x)]! / 255;
    });
  });
  const { mask } = segmentGrayscale128(frames[0]!, crop, layout.pxPerCm, false, 1, layout);
  return { spec, frame, layout, crop, aspect: crop.sw / crop.sh, frames, phases, mask, ejectionEnd };
}

function renderStrainBeat(id: string, view: 'a4c' | 'a2c' | 'a3c', W: number, H: number, maxAspect = Infinity) {
  return cropStrainBeat(renderStrainPolarBeat(id, view), W, H, maxAspect);
}

test('44 · HFrEF A2C at 16 cm starts tracking across the ED dropout in both crops', t => {
  const toMask = (v: number) => Math.floor((v + 0.5) * AI_INPUT_SIZE / FLOW_INPUT_SIZE);
  const polar = renderStrainPolarBeat('hfref-severe-mr', 'a2c');
  for (const [w, h, limit] of [[868, 810, 6 / 5], [512, 400, Infinity]] as const) {
    const { spec, frames, phases, mask, aspect, ejectionEnd } = cropStrainBeat(polar, w, h, limit);
    assert.equal(spec.depthCm, 16);
    const knots = extractLvWallKnotsFromMask(mask, aspect);
    assert.ok(knots && knots.length === 37, 'a rejected ED arch leaves the overlay in waiting-ed');
    const labels = knots.map(({ x, y }) => mask[toMask(y) * AI_INPUT_SIZE + toMask(x)]);
    assert.ok(!labels.includes(AI_CLASS_LA) && labels.filter(cls => cls !== AI_CLASS_MYO).length <= 3);
    const beat = computeBeatStrainFromPixels(frames.map(f => downsample128To96(f)), phases, mask, 'a2c', true, aspect, ejectionEnd);
    assert.ok(beat);
    t.diagnostic(JSON.stringify({ w, h, gls: beat.glsPct, confidence: beat.confidence }));
    assert.ok(beat.glsPct > -14 && beat.glsPct < 0 && beat.confidence >= 0.7);
    beat.knotsByFrame.forEach(continuousSpline);
  }
});

test('44 · mirrored ED arch stays in myocardium and tracks normal, diffuse and regional shortening from pixels', t => {
  const M = AI_INPUT_SIZE, S = FLOW_INPUT_SIZE;
  const normal = 'normal-excellent-window';
  let myo = 0, total = 0;
  for (const [id, view] of [[normal, 'a4c'], [normal, 'a2c'], [normal, 'a3c'],
    ['hfref-severe-mr', 'a4c'], ['inferior-rwma', 'a2c']] as const) {
    const { spec, frame, layout, crop, aspect, frames, phases, mask, ejectionEnd } = renderStrainBeat(id, view, 512, 400);
    const raw = extractLvWallSeeds128(mask, aspect);
    const knots = extractLvWallKnotsFromMask(mask, aspect);
    const mirror = extractLvWallKnotsFromMask(mask.map((_, i) => mask[i ^ (M - 1)]!), aspect);
    assert.ok(raw && knots && mirror && knots.length === 37);
    const before = radialJitter(raw, aspect) * S / M;
    const after = radialJitter(knots, aspect);
    const beforeWall = radialJitter(raw, aspect, true) * S / M;
    const afterWall = radialJitter(knots, aspect, true);
    // Free walls must drop >=25% in radial jitter AND the full arch (including pinned circular apex k=18)
    // must remain strictly <= 1.25 px (even when clean raw seeds already sit at the circular apex curvature floor).
    assert.ok(afterWall < 0.75 * beforeWall, JSON.stringify({ id, view, beforeWall, afterWall }));
    assert.ok(after <= 1.25, JSON.stringify({ id, view, before, after }));
    knots.forEach(({ x, y }, i) => {
      const p = mirror[36 - i]!;
      assert.ok(Math.hypot(x + p.x - (S - 1), y - p.y) < 1e-9);
      const u = (x + 0.5) / S, v = (y + 0.5) / S;
      assert.equal(mask[Math.floor(v * M) * M + Math.floor(u * M)], AI_CLASS_MYO);
      if (i % 18 === 0) assert.ok(Math.hypot(u * M - 0.5 - raw[i]!.x, v * M - 0.5 - raw[i]!.y) < 1e-9);
      // Independent anatomical check on the repeated ED frame, never sent to the tracker.
      const polar = pixelToPolar(layout, crop.sx + u * crop.sw, crop.sy + v * crop.sh);
      const line = Math.round((polar.thetaRad / spec.sectorRad + 0.5) * (spec.lines - 1));
      const sample = Math.floor(polar.rCm * spec.samples / spec.depthCm);
      const s = frame.structure[line * spec.samples + sample]!;
      assert.ok(![Structure.MitralAnterior, Structure.MitralPosterior, Structure.MitralAnnulus,
        Structure.AorticValve, Structure.AorticRoot, Structure.AortomitralCurtain, Structure.Lvot,
        Structure.TricuspidValve, Structure.TricuspidAnnulus, Structure.Chordae].includes(s));
      if (s >= Structure.LvWallSeptal && s <= Structure.LvApex) myo++;
      total++;
    });
    const beat = computeBeatStrainFromPixels(frames.map(f => downsample128To96(f)), phases, mask, view, true, aspect, ejectionEnd);
    assert.ok(beat);
    beat.knotsByFrame.forEach(continuousSpline);
    for (const curve of [...beat.segmentCurvesPct, beat.glsCurvePct]) {
      continuousSpline(beat.phases.map((x, i) => ({ x, y: curve[i]! })));
    }
    const gls = beat.glsPct;
    t.diagnostic(JSON.stringify({ id, view, before, after, gls, segments: beat.segmentPeakPct }));
    assert.ok(beat.knotsByFrame.every(arch => radialJitter(arch, aspect, true) * S < beforeWall));
    assert.ok(beat.knotsByFrame.every(arch => radialJitter(arch, aspect) * S <= Math.max(before, 1.35)));
    if (id === normal) assert.ok(gls >= -22.5 && gls <= -18.5);
    else if (id === 'hfref-severe-mr') assert.ok(gls >= -11 && gls <= -6);
    else {
      const [a, b, d, e, f, g] = beat.segmentPeakPct;
      const anterior = (e + f + g) / 3;
      assert.ok((a + b + d) / 3 - anterior >= 2 && b - anterior >= 4.5);
    }
  }
  assert.ok(myo / total >= 0.96, `${myo}/${total} myocardial`);
});

test('44 · C8 crosses the surveyed AR neck and AML tip, C11 resolves early SAM shear and later MR', t => {
  const width = 868, height = 810;
  const acq = { ...DEFAULT_ACQUISITION, depthCm: 16, sectorDeg: 80 };
  const spec = polarSpecFor(acq, 'high');
  const lut = buildScanLut(spec, computeSectorMapping(spec, width, height, false));
  const source = colorMapGlsl().replace('vec3 colorMap(',
    '// src/simulator/renderer/postprocess/colorMap.ts: colorMap\nvec3 colorMap(');
  const map = glslMirrors([colorMapDefinesGlsl() + '\n' + source]).find(m => m.glslName === 'colorMap')?.glsl;
  assert.ok(map);
  const rgb: [number, number, number] = [0, 0, 0];
  const renderer = new ProceduralSliceRenderer();
  const frame = allocPolarFrame(spec);
  const gray = new Uint8ClampedArray(spec.lines * spec.samples);
  const rgba = new Uint8ClampedArray(width * height * 4);
  let gates = 0, mismatches = 0, inversions = 0;
  for (const view of ['plax', 'a3c'] as const) {
    const ar = view === 'plax';
    const c = loadCaseById(ar ? 'aortic-regurgitation-severe' : 'hocm-sam');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, heart, tables, thorax);
    const base = canonicalControl(getViewTarget(view), heart, thorax);
    const probe = ar ? framePlaxOutflow(base, acq.sectorDeg) : base;
    const beam = beamFrameFromPose(poseFromControl(thorax, probe));
    const color = { ...DEFAULT_COLOR, scaleMps: 0.66, persistence: 0,
      ...colorBoxForView(view, spec.depthCm, spec.sectorRad, plaxSurveyOffsetDeg(probe), c.anatomy.rv.basalDiameterCm) };
    const sweepS = colorFrameTimeS(acq, color);
    const box = computeDopplerBoxBounds(spec, color);
    for (const phase of ar ? [0.58, 0.61, 0.64, 0.67, 0.69] : [0.20, 0.29]) {
      const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
      const scene = { heart, thorax, heartPose, physics: scenePhysicsFor(c, acq) };
      renderer.render(scene, beam, spec, phase, frame);
      const ctx = { frame, scene, heart, flow, tables, beam, spec, phase, probe, color, sweepS,
        frequencyMHz: acq.frequencyMHz, harmonics: acq.harmonics, modelVersion: 1, timeS: 0,
        frameIntervalS: 1 / 30, seed: c.seed };
      const driver = new ColorFieldDriver();
      driver.resize(frame.tissue.length);
      const { vel, variance, power } = driver.step(ctx);
      assert.ok(vel && variance && power);

      // Replay the actual deferred upload through the CPU estimator. Compare
      // the production GLSL palette on every detected gate, including aliases.
      const phases = Float64Array.from({ length: box.boxH }, (_, j) => wrapPhase(phase +
        colorLinePhaseOffset(j + box.liMin, box.liMin, box.liMax, sweepS, tables.rrS, colorReceiveLines(color))));
      const n = box.boxW * box.boxH, raw = new Float32Array(n * 4);
      const disp = new Float32Array(n), vPerp = new Float32Array(n), mixingWidth = new Float32Array(n);
      sampleColorFlowBox(ctx, box, 0, phases, raw, undefined, { disp, vPerp, mixingWidth });
      const replay = allocColorField(vel.length);
      computeColorField(frame, color, null, (_idx, li, si, o) => {
        const g = (li - box.liMin) * box.boxW + si - box.siMin;
        o.v = raw[g * 4]!;
        o.present = raw[g * 4 + 2]!;
        o.vWall = raw[g * 4 + 3]!;
        o.disp = disp[g]!;
        o.vPerp = vPerp[g]!;
        o.mixingWidthMps = mixingWidth[g]!;
        const depth = (si + 0.5) * spec.depthCm / spec.samples;
        if (o.present) assert.equal(raw[g * 4 + 1], Math.fround(colorGateWidthMps(o.v, o.disp, o.vPerp, depth, o.mixingWidthMps)));
      }, replay, acq, { seed: c.seed, realization: 0 });
      for (let i = 0; i < vel.length; i++) {
        const v = vel[i]!;
        if (!Object.is(v, replay.vel[i]) || variance[i] !== replay.variance[i] || power[i] !== replay.power[i]) mismatches++;
        if (!Number.isFinite(v)) continue;
        colorMap(v, color.scaleMps, variance[i]!, true, rgb);
        const gl = map(v, color.scaleMps, variance[i]!, true, 0, 0) as number[];
        if (gl.some((value, k) => value !== rgb[k])) mismatches++;
        if (Math.sign(v) !== Math.sign(rgb[0] - rgb[2])) inversions++;
        gates++;
      }

      applyConsole(frame, acq, createConsoleState(c.seed), gray);
      scanConvertLut(gray, lut, rgba, acq.tintMap);
      overlayColorField(rgba, lut, vel, variance, color, power, acq.tintMap, gray, frame.tissue);
      const mask = new Uint8Array(width * height), green = new Uint32Array(256);
      let lv = 0;
      for (const p of lut.inPix) {
        const i = lut.li[p]! * spec.samples + lut.si[p]!, label = frame.structure[i]!;
        const r = rgba[4 * p]!, g = rgba[4 * p + 1]!, b = rgba[4 * p + 2]!;
        if (Math.max(r, g, b) - Math.min(r, g, b) < 60) continue;
        assert.equal(frame.tissue[i], Tissue.Blood);
        if (g > 1.15 * Math.max(r, b)) green[label]!++;
        if (label === Structure.LvCavity) lv++;
        if (label === Structure.LvCavity || label === Structure.Lvot || label === Structure.AorticRoot) mask[p] = label;
      }
      if (ar) {
        // Four-connected blood only. Neither a valve pixel nor a separate
        // E-wave island can join the proximal and distal streams.
        let connected = 0;
        for (const p of lut.inPix) {
          if (mask[p] !== Structure.AorticRoot) continue;
          const count = new Uint32Array(256), q = [p];
          mask[p] = 0;
          for (const k of q) for (const j of [k - 1, k + 1, k - width, k + width]) {
            if (!mask[j]) continue;
            count[mask[j]!]!++;
            mask[j] = 0;
            q.push(j);
          }
          if (count[Structure.AorticRoot]! > 1900 && count[Structure.Lvot]! > 750) connected = Math.max(connected, count[Structure.LvCavity]!);
        }
        assert.ok(lv > 8000 && connected > 0.95 * lv && green[Structure.LvCavity]! > 1800, JSON.stringify({ phase, connected, lv }));
      } else {
        const report = { phase, lvot: green[Structure.Lvot], root: green[Structure.AorticRoot], mr: green[Structure.LaCavity] };
        t.diagnostic(JSON.stringify(report));
        assert.ok(report.lvot! > 150 && report.root! > 850);
        if (phase === 0.29) assert.ok(report.mr! > 2700 && report.lvot! > 480);
        else assert.equal(report.mr, 0);
      }
    }
  }
  t.diagnostic(JSON.stringify({ gates, mismatches, inversions }));
  assert.ok(gates > 10000);
  assert.equal(mismatches + inversions, 0);
});

function mmodeSweep(id: string, cursorThetaRad: number) {
  const c = loadCaseById(id), { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const probe = canonicalControl(getViewTarget('plax'), heart, thorax);
  const input = baseInput({ probe, modality: 'm-mode', cursorThetaRad, display: { width: 800, height: 460 } });
  input.spectral.sweepSpeedMmPerS = 50;
  const core = new SimulatorCore(c, input);
  try {
    for (let i = 0; i < Math.ceil(10 * tables.rrS); i++) core.step(0.1, false, { render2d: false });
    const { cols, samples, head, grey, phase } = core.mmodeStrip!;
    const dr = input.settings.depthCm / samples;
    const { ejectionStartS, ejectionEndS } = tables.timings;
    const columns = Array.from({ length: head }, (_, i) => ({
      phase: phase[i]!, u: (phase[i]! * tables.rrS - ejectionStartS) / (ejectionEndS - ejectionStartS),
      gray: (j: number) => grey[cols * j + i]!,
    }));
    return { columns, dr, dt: 2 / cols };
  } finally { core.dispose(); }
}

test('44 · M8 resolves the dark systolic slit and M3 resolves AML flutter at 50 mm/s', t => {
  const as = mmodeSweep('aortic-stenosis-severe', 0.49);
  const slits = as.columns.filter(c => c.u >= 0.25 && c.u <= 0.67).map(({ gray }) => {
    // Longest bounded dark interval in the moving cusp band. Exclude the LA shadow.
    let run = 0, width = 0, end = 0;
    for (let j = Math.round(6.9 / as.dr); j <= Math.round(8.5 / as.dr); j++) {
      if (gray(j) < 55) { run++; continue; }
      if (run > width) { width = run; end = j; }
      run = 0;
    }
    const lip = (start: number) => Math.max(...Array.from({ length: 14 }, (_, j) => gray(start + j)));
    assert.ok(lip(end) >= 100 && lip(end - width - 14) >= 100, 'the slit is flanked by two visible cusps');
    return width * as.dr * 10;
  });
  t.diagnostic(JSON.stringify({ count: slits.length, minMm: Math.min(...slits), maxMm: Math.max(...slits) }));
  assert.ok(slits.length >= 45 && slits.every(mm => mm >= 4 && mm <= 6));

  const ar = mmodeSweep('aortic-regurgitation-severe', 0.20);
  const peaks: number[] = [];
  const edge = ar.columns.filter(c => c.phase >= 0.59 && c.phase <= 0.81).map(({ gray }) => {
    const lo = Math.ceil(7.6 / ar.dr), hi = Math.floor(10.1 / ar.dr);
    let peak = 0;
    for (let j = lo; j < hi; j++) peak = Math.max(peak, gray(j));
    peaks.push(peak);
    let j = lo;
    while (j < hi && gray(j) < 0.75 * peak) j++;
    return ar.dr * j;
  });
  // Difference out the E–F slope and undo the first-difference gain at the winning frequency.
  let hz = 0, peak = 0;
  for (let f = 10; f <= 60; f++) {
    let re = 0, im = 0;
    for (let k = 1; k < edge.length; k++) {
      const d = edge[k]! - edge[k - 1]!, angle = 2 * Math.PI * f * k * ar.dt;
      re += d * Math.cos(angle);
      im += d * Math.sin(angle);
    }
    const strength = Math.hypot(re, im) / edge.length;
    if (strength > peak) { peak = strength; hz = f; }
  }
  const amplitudeMm = peak * 10 / Math.sin(Math.PI * hz * ar.dt);
  const median = peaks.sort((a, b) => a - b)[peaks.length >> 1]!;
  t.diagnostic(JSON.stringify({ hz, amplitudeMm, median }));
  assert.ok(edge.length >= 65 && hz >= 35 && hz <= 42 && amplitudeMm >= 0.70 && median >= 180);
});

test('44 · S15 and S16 have distinct visible TR envelopes, S13 fits below primary MR', t => {
  // Use the actual displayed energy. The quantitative detector in r138
  // also sees the faint high-speed tail. Average over ~20 ms and 0.19 m/s
  // to keep isolated speckles from setting the visible crest.
  const contour = (r: ReturnType<typeof capture>) => {
    const span = Math.round(0.095 / r.dv - 0.5);
    const edges = r.columns.slice(4, -4).map(i => {
      for (let b = SPECTRAL_BINS - 1 - span; r.velocity(b) < 0; b--) {
        let sum = 0;
        for (let x = i - 4; x <= i + 4; x++) {
          for (let y = b - span; y <= b + span; y++) sum += r.gray(x, y);
        }
        if (sum >= 0.35 * 9 * (2 * span + 1)) return -r.velocity(b);
      }
      return 0;
    });
    const mean = edges.reduce((a, b) => a + b, 0) / edges.length;
    const center = edges.map(x => x - mean);
    return { peak: Math.max(...edges), center, norm: Math.hypot(...center) };
  };
  const tr = (view: string) => capture('pulmonary-hypertension-rv', 'tr-cw', view);
  const a = contour(tr('a4c')), b = contour(tr('rv-focused'));
  const correlation = a.center.reduce((s, x, i) => s + x * b.center[i]!, 0) / (a.norm * b.norm);
  t.diagnostic(JSON.stringify({ a4c: a.peak, focused: b.peak, correlation }));
  assert.ok(a.peak >= 3.3 && a.peak <= 3.55 && b.peak > 3.7 && b.peak < 3.9);
  assert.ok(b.peak - a.peak >= 0.20 && correlation < 0.99);

  const mr = capture('hfref-severe-mr', 'mitral-cw');
  const functional = contour(mr).peak, primary = contour(capture('mvp-primary-mr', 'mitral-cw')).peak;
  const measured = mr.peak(mr.during(0, mr.rrS), -1);
  t.diagnostic(JSON.stringify({ functional, primary, measured }));
  assert.ok(measured > 4 && measured < 4.5 && functional > 4 && functional <= 4.5);
  assert.ok(primary > functional + 0.3 && -mr.vMin - functional >= 1);
  for (let b = SPECTRAL_BINS - 1; mr.velocity(b) < -4.5; b--) {
    assert.ok(mr.columns.every(i => mr.gray(i, b) < 0.2), 'functional MR feathers out before −4.5 m/s');
  }
});
