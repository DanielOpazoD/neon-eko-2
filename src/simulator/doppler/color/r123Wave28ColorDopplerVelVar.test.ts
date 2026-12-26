import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, ROOT_EXCURSION } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import {
  ColorFieldDriver,
  HeartFrameBeam,
} from '@/simulator/core/colorFieldDriver';
import {
  buildFlowParams,
  sampleFlow,
  trRegurgitantOrigin,
} from '@/simulator/doppler/flow-primitives/flowField';
import { beamFrameFromPose, poseFromControl, steerSectorInPlane, type ProbeControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import {
  allocPolarFrame,
  CALIBRATED_SPEC,
  DEFAULT_ACQUISITION,
  polarSpecFor,
  type Scene,
} from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  colorBoxForView,
  DEFAULT_COLOR,
  type ColorSettings,
} from '@/simulator/doppler/color/colorDoppler';

import { add, dot, orthonormalBasis, scale, sub } from '@/core/vec3';
import { vascularTubeDistance } from '@/simulator/anatomy/vascularTube';
import { AORTIC_DESCENDING_EDGE, buildAorticNetwork } from '@/simulator/doppler/flow-primitives/aorticNetwork';
import { colorMap } from '@/simulator/renderer/postprocess/colorMap';
import { GLSL_DOPPLER_AUTOCORR_FRAG, GLSL_DOPPLER_SHADE_FRAG } from '@/simulator/renderer/gpu/glslDoppler';
import { glslMirrors } from '@/simulator/renderer/gpu/shaderMirrors';
import { verifyFundamentalTransmission } from './fundamentalTransmission.testSupport';
import { COLOR_THRESHOLD } from './colorDoppler';
import {
  COLOR_PACKET, KASAI_LIN_BASIS, KASAI_QUAD_BASIS,
  colorNormalizedSpread, colorPacketStrength2d, colorScatterWeights, kasaiEstimate, wallLagBias,
} from './kasaiEstimator';

test('28A · T11, color I/Q, CMM and the GPU fundamental path are independent of B-mode THI', verifyFundamentalTransmission);

const renderer = new ProceduralSliceRenderer();

function renderCanonicalColor(
  caseId: string,
  viewId: string,
  phase: number,
  overrideCtrl?: (base: ProbeControl) => ProbeControl,
  colorOverrides?: Partial<ColorSettings>,
  spec = CALIBRATED_SPEC,
) {
  const c = loadCaseById(caseId);
  const models = buildCaseModels(c, REST_PATIENT);
  const { heart, thorax, tables } = models;
  const flow = buildFlowParams(c, heart, tables, thorax);
  const base = canonicalControl(getViewTarget(viewId), heart, thorax);
  const ctrl = overrideCtrl ? overrideCtrl(base) : base;
  const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
  const acq = { ...DEFAULT_ACQUISITION, depthCm: spec.depthCm, sectorDeg: spec.sectorRad * 180 / Math.PI };
  const scene: Scene = {
    heart, thorax,
    heartPose: computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks)),
    physics: scenePhysicsFor(c, acq),
  };
  const frame = allocPolarFrame(spec);
  renderer.render(scene, beam, spec, phase, frame);
  const box = colorBoxForView(viewId, spec.depthCm, spec.sectorRad);
  const color = { ...DEFAULT_COLOR, ...box, persistence: 0, ...colorOverrides };
  const driver = new ColorFieldDriver();
  driver.resize(spec.lines * spec.samples);
  const out = driver.step({
    frame, scene, heart, flow, tables, beam, spec, phase, probe: ctrl, color,
    frequencyMHz: acq.frequencyMHz, harmonics: acq.harmonics, modelVersion: 1,
    timeS: 0, frameIntervalS: 1 / 30, seed: c.seed, sweepS: 0,
  });
  return { frame, scene, models, flow, beam, color, vel: out.vel!, variance: out.variance!, power: out.power!, c, acq };
}

test('28B · PLAX systolic colour crosses LV, LVOT and root as one connected plume', () => {
  for (const [id, phase] of [['normal-excellent-window', 0.23], ['mvp-primary-mr', 0.19]] as const) {
    const { frame, flow, scene, beam, vel } = renderCanonicalColor(id, 'plax', phase);
    const { samples, depthCm } = frame.spec;
    const hp = scene.heartPose;
    const hb = new HeartFrameBeam(scene.heart, beam, frame.spec);
    const mask = new Uint8Array(vel.length);
    const labels: number[] = [Structure.LvCavity, Structure.Lvot, Structure.AorticRoot];
    let atrial = 0;
    for (let i = 0; i < vel.length; i++) {
      if (!Number.isFinite(vel[i])) continue;
      if (frame.structure[i] === Structure.LaCavity) atrial++;
      if (!labels.includes(frame.structure[i]!)) continue;
      // Include the entire outflow diameter. MVP's genuine mitral convergence
      // is another flow and should remain separate from the LVOT.
      hb.line(Math.floor(i / samples));
      const r = ((i % samples) + 0.5) * depthCm / samples;
      const d = sub({
        x: hb.ox + r * hb.dx - hp.swingX,
        y: hb.oy + r * hb.dy,
        z: hb.oz + r * hb.dz - hp.zAnn * ROOT_EXCURSION,
      }, flow.avCenter);
      if (dot(d, d) - dot(d, flow.avAxis) ** 2 <= flow.lvotAreaCm2 / Math.PI) mask[i] = 1;
    }
    const groups: number[][] = [];
    for (let i = 0; i < mask.length; i++) {
      if (!mask[i]) continue;
      const component = [i];
      mask[i] = 0;
      for (const cell of component) {
        for (const dl of [-samples, 0, samples]) for (const ds of [-1, 0, 1]) {
          const j = cell + dl + ds;
          if ((cell % samples) + ds < 0 || (cell % samples) + ds >= samples) continue;
          if (!mask[j]) continue;
          mask[j] = 0;
          component.push(j);
        }
      }
      groups.push(component);
    }
    if (id === 'normal-excellent-window') assert.equal(atrial, 0, 'detached LA venous return');
    assert.equal(groups.length, 1, id);
    for (const label of labels)
      assert.ok(groups[0]!.filter(i => frame.structure[i] === label).length >= 50, id + ' missing ' + label);
  }
});

test('28B · severe AR return has centre-to-wall shear and a visible suprasternal luminance gradient', () => {
  const phase = 0.65;
  const { scene, models, flow, frame, beam, vel, variance, color } =
    renderCanonicalColor('aortic-regurgitation-severe', 'suprasternal-arch', phase);
  const { heart, thorax, tables } = models;
  const hp = scene.heartPose;
  const net = buildAorticNetwork(heart, thorax, tables, hp, phase);
  const [a, b] = net.edges[AORTIC_DESCENDING_EDGE]!;
  const axis = sub(b.p, a.p);
  const direction = scale(axis, 1 / Math.sqrt(dot(axis, axis)));
  const normal = orthonormalBasis(direction).u;
  const speed = (radius: number) => {
    const p = add(scale(add(a.p, b.p), 0.5), scale(normal, radius * (a.radiusCm + b.radiusCm) / 2));
    const f = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    sampleFlow(flow, tables, hp, phase, p.x, p.y, p.z, f, Structure.DescendingAorta);
    return -(f.vx * direction.x + f.vy * direction.y + f.vz * direction.z);
  };
  const center = speed(0), wall = speed(0.8);
  const { samples, depthCm } = frame.spec;
  const hb = new HeartFrameBeam(heart, beam, frame.spec);
  const hit = { segment: -1, distance: 0, nx: 0, ny: 0, nz: 0 };
  const bright: number[] = [], dark: number[] = [];
  const rgb: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < vel.length; i++) {
    if (frame.structure[i] !== Structure.AorticArch || !(vel[i]! > 0)) continue;
    hb.line(Math.floor(i / samples));
    const r = ((i % samples) + 0.5) * depthCm / samples;
    if (!vascularTubeDistance(hp.aorta.tube, hb.ox + r * hb.dx, hb.oy + r * hb.dy, hb.oz + r * hb.dz, hit)) continue;
    const relativeRadius = 1 + hit.distance / hp.aorta.geometry.arch[hit.segment]!.radiusCm;
    colorMap(vel[i]!, color.scaleMps, variance[i]!, true, rgb);
    const lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    if (relativeRadius < 0.25) bright.push(lum);
    if (relativeRadius > 0.6) dark.push(lum);
  }
  const mean = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / arr.length;
  assert.ok(Math.abs(speed(0.5) / center - 0.75) < 0.02);
  assert.ok(wall > 0 && Math.abs(center / wall - 1 / (1 - 0.8 ** 2)) < 0.05);
  assert.ok(bright.length > 100 && dark.length > 100 && mean(bright) > 1.2 * mean(dark));
});

test('28B · PH retains a broad RA jet and a radial, attached RV PISA in both apical planes', () => {
  const phase = 0.2;
  for (const view of ['a4c', 'rv-focused'] as const) {
    const apical = view === 'a4c';
    const spec = polarSpecFor({
      ...DEFAULT_ACQUISITION, depthCm: apical ? 18 : 16, sectorDeg: apical ? 100 : 80,
    }, 'high');
    const { frame, vel, models, scene, beam, flow, color } = renderCanonicalColor(
      'pulmonary-hypertension-rv', view, phase,
      apical ? ctrl => steerSectorInPlane(ctrl, -6) : undefined,
      { scaleMps: 0.66 }, spec,
    );
    const hp = scene.heartPose;
    const origin = trRegurgitantOrigin(flow, hp);
    const hb = new HeartFrameBeam(models.heart, beam, spec, color);
    const dr = spec.depthCm / spec.samples;
    const dTheta = spec.sectorRad / spec.lines;
    let jetArea = 0, pisaArea = 0;
    for (let li = 0; li < spec.lines; li++) {
      hb.line(li);
      for (let si = 0; si < spec.samples; si++) {
        const i = li * spec.samples + si;
        if (!Number.isFinite(vel[i]) || frame.tissue[i] !== Tissue.Blood) continue;
        const r = (si + 0.5) * dr;
        const area = r * dr * dTheta;
        if (frame.structure[i] === Structure.RaCavity) jetArea += area;
        if (frame.structure[i] !== Structure.RvCavity) continue;
        const x = hb.ox + hb.dx * r - hp.swingX - origin.x;
        const y = hb.oy + hb.dy * r - origin.y;
        const z = hb.oz + hb.dz * r - origin.z;
        if (z > 0 && Math.hypot(x, y, z) <= 1.2) pisaArea += area;
      }
    }
    assert.ok(jetArea >= 8, `${view} TR area ${jetArea.toFixed(2)} cm²`);
    assert.ok(pisaArea >= 0.5, `${view} proximal RV area ${pisaArea.toFixed(2)} cm²`);

    // The 3D shell is set by Q, independently of the beam's projected alias boundary.
    const vmax = sampleTable(models.tables.trVelocityMps, phase);
    const radius = Math.sqrt(vmax * flow.trEroCm2! / (2 * Math.PI * color.scaleMps));
    const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    for (const angle of [-Math.PI / 3, 0, Math.PI / 3]) {
      const sx = Math.sin(angle), sz = Math.cos(angle);
      sampleFlow(flow, models.tables, hp, phase, origin.x + hp.swingX + sx * radius,
        origin.y, origin.z + sz * radius, fs, Structure.RvCavity);
      assert.ok(Math.abs(fs.vx * sx + fs.vz * sz + color.scaleMps) < 1e-5);
      assert.ok(fs.dispersion <= 0.1);
    }
    sampleFlow(flow, models.tables, hp, phase, origin.x + hp.swingX,
      origin.y, origin.z + 0.02, fs, Structure.RvCavity);
    assert.ok(-fs.vz >= 0.95 * vmax, 'proximal disk must meet the vena contracta');
  }
});

const nyquist = 0.66;
const side = 64;
function packet(v: number, sigma: number, power = 1) {
  const field = (value: number) => new Float32Array(side * side).fill(value);
  return kasaiEstimate(
    field(v * nyquist), field(sigma * nyquist), field(power),
    40, 250, side, side, nyquist, 0.2, { realization: 7, seed: 413 },
    undefined, { samples: 512, lines: 192, depthCm: 16, sectorRad: 1.396 },
  );
}

test('28C · lag bias matches explicit FFᵀ for full and fractional Legendre projections', () => {
  const n = COLOR_PACKET;
  for (const [mean, trend, quad] of [[0, 0, 0], [0.6, 0, 0], [1, 0.35, 0], [1, 1, 0.72], [1, 1, 1]] as const) {
    const projection = (i: number, j: number) => Number(i === j) - mean / n
      - trend * KASAI_LIN_BASIS[i]! * KASAI_LIN_BASIS[j]!
      - quad * KASAI_QUAD_BASIS[i]! * KASAI_QUAD_BASIS[j]!;
    let trace = 0, lag = 0;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      trace += projection(i, j) ** 2;
      if (i) lag += projection(i, j) * projection(i - 1, j);
    }
    const bias = wallLagBias({ mean, trend, quad });
    assert.ok(Math.abs(lag - bias * trace) < 1e-12);
    if (quad === 1) assert.ok(bias < -0.3);
  }
});

test('28B/C · laminar +1.02 vN aliases without false variance, broadband lag has no Nyquist lock', () => {
  // Use circular means so that noise moving a sample across the wrap does not bias the estimate.
  const narrow = packet(1.02, 0);
  const mean = (a: Float32Array) => a.reduce((x, y) => x + y, 0) / a.length;
  const phi = (v: number) => v * Math.PI / nyquist;
  const cos = (v: number) => Math.cos(phi(v));
  const sin = (v: number) => Math.sin(phi(v));
  const alias = Math.atan2(mean(narrow.velocity.map(sin)), mean(narrow.velocity.map(cos))) / Math.PI;
  assert.ok(Math.abs(alias + 0.98) < 0.05 && mean(narrow.coherence) > 0.8);
  assert.ok(narrow.variance.every(v => v < 0.25));
  const shear = mean(packet(0.6, 0.45).variance);
  const broad = packet(0.6, 1.4);
  assert.ok(shear > 0.25 && shear < mean(broad.variance) - 0.1);
  assert.ok(Math.abs(mean(broad.velocity.map(cos))) < 0.12);
  assert.ok(mean(broad.coherence) < 0.25);
  const correlation = (dl: number, ds: number) => {
    let total = 0, count = 0;
    for (let l = dl; l < side; l++) for (let s = ds; s < side; s++) {
      const i = l * side + s;
      total += cos(broad.velocity[i]! - broad.velocity[i - dl * side - ds]!);
      count++;
    }
    return total / count;
  };
  assert.ok(correlation(0, 1) > correlation(0, 9) + 0.3, 'radial correlation');
  assert.ok(correlation(1, 0) > correlation(9, 0) + 0.3, 'lateral correlation');
  const noise = packet(0, 0, 1e-8);
  for (let i = 0; i < noise.power.length; i++) {
    assert.ok(colorPacketStrength2d(noise.power[i]!, noise.coherence[i]!, 1, noise.passband[i]!, COLOR_THRESHOLD) < COLOR_THRESHOLD);
  }
});

test('28C/D · turbulent Coanda MR spans seven hue bands, with no myocardial or valve writes', () => {
  const spec = polarSpecFor({ ...DEFAULT_ACQUISITION, depthCm: 16, sectorDeg: 80 }, 'high');
  const { vel, variance, frame } = renderCanonicalColor('mvp-primary-mr', 'plax', 0.19, undefined, { scaleMps: nyquist }, spec);
  const rgb: [number, number, number] = [0, 0, 0];
  // Classify by relative channel intensity, independent of gray blending or display gain.
  const hist = new Uint32Array(7); // red, amber, yellow, emerald, cyan, azure, blue
  let n = 0;
  for (let i = 0; i < vel.length; i++) {
    if (!Number.isFinite(vel[i])) continue;
    assert.equal(frame.tissue[i], Tissue.Blood);
    if (frame.structure[i] !== Structure.LaCavity || variance[i]! < 0.25) continue;
    colorMap(vel[i]!, nyquist, variance[i]!, true, rgb);
    const [r, g, b] = rgb;
    const ratio = g / Math.max(r, b);
    const band = ratio > 1.15 ? 3 : ratio < 0.36 ? 0 : ratio < 0.75 ? 1 : 2;
    hist[r > b ? band : 6 - band]!++;
    n++;
  }
  assert.ok(n > 500 && hist.every(count => count > 0.02 * n), String(hist));
  assert.ok(hist[3]! > 0.2 * n && hist[2]! + hist[4]! < 0.6 * n, String(hist));
  const apical = renderCanonicalColor('normal-excellent-window', 'a4c', 0.58,
    ctrl => steerSectorInPlane(ctrl, -6), { scaleMps: nyquist },
    polarSpecFor({ ...DEFAULT_ACQUISITION, depthCm: 18, sectorDeg: 100 }, 'high'));
  assert.ok(apical.vel.filter(Number.isFinite).length > 500);
  assert.ok(apical.vel.every((v, i) => !Number.isFinite(v) || apical.frame.tissue[i] === Tissue.Blood));
});

test('28D · evaluate D1 phase and component powers and D2 variance and rejection at fp32 precision', () => {
  // These two vector-returning helpers use different calling conventions from the
  // scalar TS hot loop. Annotate only for the test translator, using the actual shader.
  const d1 = GLSL_DOPPLER_AUTOCORR_FRAG.replace(/vec2 (packetPhase|colorScatterWeights)\(/g,
    '// src/simulator/doppler/color/kasaiEstimator.ts: $1\nvec2 $1(');
  const mirrors = glslMirrors([d1, GLSL_DOPPLER_SHADE_FRAG]);
  const shader = (name: string) => {
    const fn = mirrors.find(m => m.glslName === name)?.glsl;
    assert.ok(fn, name);
    return fn;
  };
  const phase = shader('packetPhase'), weights = shader('colorScatterWeights');
  const spread = shader('colorNormalizedSpread'), strength = shader('colorPacketStrength2d');
  const cpu = new Float64Array(2);
  for (let j = -512; j <= 512; j++) {
    const angle = Math.fround(j * 0.43);
    const [c, s] = phase(angle) as number[];
    assert.ok(Math.hypot(c! - Math.cos(angle), s! - Math.sin(angle)) < 1e-7);
    const width = Math.abs(j / 64);
    colorScatterWeights(width, cpu);
    const powers = weights(width) as number[];
    assert.ok(cpu[0]! + cpu[1]! <= 1 && cpu.every((v, k) => v >= 0 && Math.fround(v) === Math.fround(powers[k]!)));
    const rho = Math.abs(j / 512);
    for (const power of [0.01, 0.13, 0.2, 1]) {
      assert.equal(Math.fround(Number(spread(rho, power))), Math.fround(colorNormalizedSpread(rho, power)));
      const band = (j + 512) / 1024;
      const args = [power, rho, 1, band, COLOR_THRESHOLD] as const;
      assert.equal(Math.fround(Number(strength(...args))), Math.fround(colorPacketStrength2d(...args)));
    }
  }
});
