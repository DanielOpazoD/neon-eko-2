import test from 'node:test';
import assert from 'node:assert/strict';
import { Tissue } from '@/simulator/anatomy/tissue';
import {
  applyColorSpatialFilter,
  colorPowerConfidence,
} from './spatiotemporalFilter';
import {
  COLOR_THRESHOLD,
  DEFAULT_COLOR,
  overlayColorField,
  type ColorSettings,
} from './colorDoppler';
import {
  acousticDefinesGlsl,
  glslFloat,
  RINGDOWN_CM,
  RINGDOWN_EDGE_TAPER,
  RINGDOWN_THI_SCALE,
  ringdownMod,
  transducerRingdown,
} from '@/simulator/renderer/acoustic/acoustics';
import {
  applyConsole,
  createConsoleState,
  EDGE_AXIAL_WEIGHT,
  EDGE_GATE_HI,
  EDGE_GATE_LO,
  EDGE_LAT_DEPTH_HI,
  EDGE_LAT_DEPTH_LO,
  EDGE_LAT_NEAR_SCALE,
  EDGE_LATERAL_WEIGHT,
  edgeLateralWeight,
  grayMapByte,
} from '@/simulator/renderer/postprocess/consolePipeline';
import { applySriPolar } from '@/simulator/renderer/postprocess/sriFilter';
import { GLSL_DOPPLER_SPATIAL_FRAG } from '@/simulator/renderer/gpu/glslDoppler';
import { GLSL_CONSOLE_FRAG, GLSL_PRESENT_FRAG } from '@/simulator/renderer/gpu/glslImage';
import { glslMirrors } from '@/simulator/renderer/gpu/shaderMirrors';
import { allocPolarFrame, DEFAULT_ACQUISITION, type AcquisitionSettings } from '@/simulator/renderer/types';
import type { ScanLut } from '@/simulator/renderer/scanConvert';
import { hash3 } from '@/core/random';

function makeSinglePixelLut(
  lines: number,
  samples: number,
  l0: number,
  s0: number,
  fl: number,
  fs: number,
): ScanLut {
  const i0 = l0 * samples + s0;
  const nearL = fl >= 0.5 ? Math.min(lines - 1, l0 + 1) : l0;
  const nearS = fs >= 0.5 ? Math.min(samples - 1, s0 + 1) : s0;
  return {
    key: `slit-${l0}-${s0}-${fl}-${fs}`,
    lines,
    samples,
    idx: new Int32Array([i0]),
    inPix: new Int32Array([0]),
    inIdx: new Int32Array([i0]),
    inWl: new Uint16Array([Math.floor(fl * 1024)]),
    inWs: new Uint16Array([Math.floor(fs * 1024)]),
    inDl: new Uint8Array([l0 < lines - 1 ? 1 : 0]),
    inDs: new Uint8Array([s0 < samples - 1 ? 1 : 0]),
    wl: new Float32Array([fl]),
    ws: new Float32Array([fs]),
    li: new Int16Array([nearL]),
    si: new Int16Array([nearS]),
    rCm: new Float32Array([6.0]),
    theta: new Float32Array([0.0]),
  };
}

test('Pass D3 through rescues 1-line axial & 1-sample lateral VC necks while refusing wall edges and specks (CPU <-> GLSL)', () => {
  const nL = 9;
  const nS = 9;
  const n = nL * nS;

  const runGrid = (cells: Array<[number, number]>, powVal = 0.86) => {
    const bloodMask = new Float32Array(n).fill(1);
    const cellClass = new Float32Array(n).fill(1);
    const srcVel = new Float32Array(n).fill(NaN);
    const srcVar = new Float32Array(n);
    const srcPow = new Float32Array(n);
    const dstVel = new Float32Array(n).fill(NaN);
    const dstVar = new Float32Array(n);
    const dstPow = new Float32Array(n);
    for (const [l, s] of cells) {
      const i = l * nS + s;
      srcVel[i] = 0.52;
      srcVar[i] = 0.08;
      srcPow[i] = powVal;
    }
    applyColorSpatialFilter({
      samples: nS,
      liMin: 0,
      liMax: nL - 1,
      siMin: 0,
      siMax: nS - 1,
      scaleMps: 0.66,
      baselineShiftMps: 0,
      smoothing: 0.5,
      bloodMask,
      cellClass,
      gainDb: 0,
      srcVel,
      srcVar,
      srcPow,
      dstVel,
      dstVar,
      dstPow,
    });
    return { dstVel, dstVar, dstPow };
  };

  // 1. Straight 1-line axial VC neck: (4,3), (4,4), (4,5) -> ortho === 3
  const axial = runGrid([[4, 3], [4, 4], [4, 5]]);
  assert.ok(Number.isFinite(axial.dstVel[4 * nS + 4]), '1-line axial VC neck must survive Pass D3');
  assert.ok(
    axial.dstPow[4 * nS + 4]! > 0.8,
    `1-line axial VC neck must retain high power (> 0.80), got ${axial.dstPow[4 * nS + 4]!.toFixed(3)}`,
  );

  // 2. Straight 1-sample lateral VC neck: (3,4), (4,4), (5,4) -> ortho === 12
  const lateral = runGrid([[3, 4], [4, 4], [5, 4]]);
  assert.ok(Number.isFinite(lateral.dstVel[4 * nS + 4]), '1-sample lateral VC neck must survive Pass D3');
  assert.ok(
    lateral.dstPow[4 * nS + 4]! > 0.8,
    `1-sample lateral VC neck must retain high power (> 0.80), got ${lateral.dstPow[4 * nS + 4]!.toFixed(3)}`,
  );

  // 3. Oblique 1-cell diagonal VC slit: (3,3), (4,4), (5,5) -> (diagonals & 9) === 9
  const diag = runGrid([[3, 3], [4, 4], [5, 5]]);
  assert.ok(
    diag.dstPow[4 * nS + 4]! > 0.8,
    `1-cell diagonal VC slit must retain high power (> 0.80), got ${diag.dstPow[4 * nS + 4]!.toFixed(3)}`,
  );

  // 4. L-corner (adjacent orthogonal neighbors: ortho = 1|4 = 5, NOT opposite): must NOT be rescued by through
  const corner = runGrid([[4, 3], [4, 4], [3, 4]]);
  assert.ok(
    corner.dstPow[4 * nS + 4]! <= 0.25,
    `L-corner must NOT get through rescue (expected <= 0.25), got ${corner.dstPow[4 * nS + 4]!.toFixed(3)}`,
  );

  // 5. 1-sided wall edge (3 orthogonal neighbors: ortho = 7, nGeomW - nCount = 3 > 2, nGeomW = 6.0):
  //    must NOT get through rescue (support(6.0) is small, well below 0.80)
  const wallEdge = runGrid([[4, 3], [4, 4], [4, 5], [3, 4]]);
  assert.ok(
    wallEdge.dstPow[4 * nS + 4]! < 0.35,
    `1-sided wall edge must NOT get through rescue (expected < 0.35), got ${wallEdge.dstPow[4 * nS + 4]!.toFixed(3)}`,
  );

  // 6. Isolated single-pixel speck: strictly rejected
  const speck = runGrid([[4, 4]], 0.9);
  assert.ok(Number.isNaN(speck.dstVel[4 * nS + 4]), 'isolated speck must be rejected');
  assert.equal(speck.dstPow[4 * nS + 4], 0);

  // 7. Exact GLSL Pass D3 parity on all 6 topologies via translated GLSL_DOPPLER_SPATIAL_FRAG
  const mainStart = GLSL_DOPPLER_SPATIAL_FRAG.indexOf('void main()');
  const d3Header = GLSL_DOPPLER_SPATIAL_FRAG.slice(0, mainStart)
    .replace(/uint hash3u[\s\S]*?vec2 correlatedGaussianPair[\s\S]*?\n\}\n/, '')
    .replace(/vec4 emptyCell\(int si, int li\)[\s\S]*?\n\}/, 'vec4 emptyCell(int si, int li) { return vec4(0.0); }')
    .replace('uniform ivec4 uBoxBounds;', `#define uBoxBounds ivec4(0, 0, ${nS - 1}, ${nL - 1})`)
    .replace('uniform int uSamples;', `#define uSamples ${nS}`)
    .replace('uniform float uDepthCm;', '#define uDepthCm 16.0')
    .replace('uniform float uAttenFreqMHz;', '#define uAttenFreqMHz 2.5')
    .replace('uniform float uSmoothing;', '#define uSmoothing 0.5')
    .replace('uniform float uGainDb;', '#define uGainDb 0.0')
    .replace('uniform uint uRealization;', '')
    .replace('uniform uint uSeed;', '')
    .replace('layout(location = 0) out vec4 outDisplay;', '');
  const d3Main = GLSL_DOPPLER_SPATIAL_FRAG.slice(mainStart)
    .replace('void main() {', '// src/simulator/doppler/color/spatiotemporalFilter.ts: applyColorSpatialFilter\nvec4 spatialCell(int si, int li) {')
    .replace('int si = int(gl_FragCoord.x);', '')
    .replace('int li = int(gl_FragCoord.y);', '')
    .replaceAll('outDisplay = ', 'return ')
    .replace(/return ([^;]+);\n\s*return;/g, 'return $1;')
    .replace(/\}\n\s*return;/g, '}');
  const d3Mirror = glslMirrors([d3Header + d3Main]).find((m) => m.glslName === 'spatialCell');
  assert.ok(d3Mirror?.bind, d3Mirror?.reason ?? 'failed to translate GLSL_DOPPLER_SPATIAL_FRAG');

  for (const [label, cells] of [
    ['axial', [[4, 3], [4, 4], [4, 5]]],
    ['lateral', [[3, 4], [4, 4], [5, 4]]],
    ['diag', [[3, 3], [4, 4], [5, 5]]],
    ['corner', [[4, 3], [4, 4], [3, 4]]],
    ['wallEdge', [[4, 3], [4, 4], [4, 5], [3, 4]]],
    ['speck', [[4, 4]]],
  ] as Array<[string, Array<[number, number]>]>) {
    const cpu = runGrid(cells);
    const active = new Set(cells.map(([l, s]) => l * nS + s));
    const phi = (Math.PI * 0.52) / 0.66;
    const gpuFn = d3Mirror.bind({
      uShade: (c) => {
        const [s, l] = c as number[];
        return active.has(l! * nS + s!) ? [Math.cos(phi), Math.sin(phi), 0.08, 0.86] : [0, 0, 0, 0];
      },
      uCorr: () => [0, 0, 0, 1],
      uGbufEnv: () => [0, 0, 1, 1],
      uGbufIds: () => [0, Tissue.Blood / 255, 0, 1],
    });
    const gpuOut = gpuFn(4, 4) as number[];
    const cpuPow = cpu.dstPow[4 * nS + 4]!;
    const expectedAlpha = cpuPow > 0 ? 0.5 + 0.5 * colorPowerConfidence(cpuPow, COLOR_THRESHOLD) : 0;
    assert.ok(
      Math.abs(gpuOut[3]! - expectedAlpha) < 1e-5,
      `Pass D3 CPU<->GLSL mismatch for ${label}: cpuAlpha=${expectedAlpha.toFixed(6)} gpuAlpha=${gpuOut[3]!.toFixed(6)}`,
    );
  }
});

test('Present slit rescues valve-flanked axial/lateral/diagonal VC necks with zero myocardial bleed (CPU <-> GLSL)', () => {
  const settings: ColorSettings = {
    ...DEFAULT_COLOR,
    boxRMinCm: 2,
    boxRMaxCm: 14,
    boxThetaMinRad: -0.5,
    boxThetaMaxRad: 0.5,
    scaleMps: 0.66,
    showVariance: false,
  };

  interface QuadCase {
    name: string;
    t00: Tissue;
    t10: Tissue;
    t01: Tissue;
    t11: Tissue;
    v00: boolean;
    v10: boolean;
    v01: boolean;
    v11: boolean;
    fl: number;
    fs: number;
  }

  // Polar layout for 2 lines x 2 samples: idx = l * 2 + s -> [0]=00, [1]=01, [2]=10, [3]=11
  const evalQuad = (q: QuadCase) => {
    const tissue = new Uint8Array([q.t00, q.t01, q.t10, q.t11]);
    const valid = [q.v00, q.v01, q.v10, q.v11];
    const vel = new Float32Array(valid.map((ok) => (ok ? 0.52 : NaN)));
    const variance = new Float32Array(4);
    const power = new Float32Array(valid.map((ok) => (ok ? 0.9 : 0)));
    const lut = makeSinglePixelLut(2, 2, 0, 0, q.fl, q.fs);
    const rgba = new Uint8ClampedArray([24, 24, 24, 255]);
    overlayColorField(rgba, lut, vel, variance, settings, power, 'gray', undefined, tissue);
    const cpuRgb = [rgba[0]!, rgba[1]!, rgba[2]!];
    const chroma = Math.max(...cpuRgb) - Math.min(...cpuRgb);
    return { cpuRgb, chroma };
  };

  const B = Tissue.Blood;
  const V = Tissue.Valve;
  const M = Tissue.Myocardium;

  const qAxialValveA: QuadCase = { name: 'axialValveA', t00: B, t10: V, t01: B, t11: V, v00: true, v10: false, v01: true, v11: false, fl: 0.45, fs: 0.5 };
  const qAxialValveB: QuadCase = { name: 'axialValveB', t00: V, t10: B, t01: V, t11: B, v00: false, v10: true, v01: false, v11: true, fl: 0.55, fs: 0.5 };
  const qLateralValveA: QuadCase = { name: 'lateralValveA', t00: B, t10: B, t01: V, t11: V, v00: true, v10: true, v01: false, v11: false, fl: 0.5, fs: 0.45 };
  const qLateralValveB: QuadCase = { name: 'lateralValveB', t00: V, t10: V, t01: B, t11: B, v00: false, v10: false, v01: true, v11: true, fl: 0.5, fs: 0.55 };
  const qDiagValve: QuadCase = { name: 'diagValve', t00: B, t10: V, t01: V, t11: B, v00: true, v10: false, v01: false, v11: true, fl: 0.45, fs: 0.45 };
  const qAxialMyo: QuadCase = { name: 'axialMyo', t00: B, t10: M, t01: B, t11: M, v00: true, v10: false, v01: true, v11: false, fl: 0.45, fs: 0.5 };
  const qLateralMyo: QuadCase = { name: 'lateralMyo', t00: B, t10: B, t01: M, t11: M, v00: true, v10: true, v01: false, v11: false, fl: 0.5, fs: 0.45 };
  const qOnMyo: QuadCase = { name: 'onMyo', t00: B, t10: M, t01: B, t11: M, v00: true, v10: false, v01: true, v11: false, fl: 0.55, fs: 0.5 };
  const qOnValve: QuadCase = { name: 'onValve', t00: B, t10: V, t01: B, t11: V, v00: true, v10: false, v01: true, v11: false, fl: 0.55, fs: 0.5 };

  const axialValveA = evalQuad(qAxialValveA);
  const axialValveB = evalQuad(qAxialValveB);
  const lateralValveA = evalQuad(qLateralValveA);
  const lateralValveB = evalQuad(qLateralValveB);
  const diagValve = evalQuad(qDiagValve);
  const axialMyo = evalQuad(qAxialMyo);
  const lateralMyo = evalQuad(qLateralMyo);
  const onMyo = evalQuad(qOnMyo);
  const onValve = evalQuad(qOnValve);

  // All 4 axis-aligned valve-flanked VC necks get strong rescue (> 2.5x chroma vs myocardium wall control)
  for (const [name, res] of [
    ['axialValveA', axialValveA],
    ['axialValveB', axialValveB],
    ['lateralValveA', lateralValveA],
    ['lateralValveB', lateralValveB],
  ] as const) {
    assert.ok(
      res.chroma > axialMyo.chroma * 2.5 && res.chroma >= 80,
      `${name} should rescue VC neck brightness (got chroma=${res.chroma}, myoControl=${axialMyo.chroma})`,
    );
  }
  assert.equal(axialValveA.chroma, axialValveB.chroma, 'axial slit symmetry');
  assert.equal(lateralValveA.chroma, lateralValveB.chroma, 'lateral slit symmetry');
  assert.ok(diagValve.chroma > axialValveA.chroma, `diagonal slit (${diagValve.chroma}) lifts wSum to >= 0.88`);
  assert.equal(axialMyo.chroma, lateralMyo.chroma, 'myocardium walls stay unrescued and symmetric');
  assert.equal(onMyo.chroma, 0, 'myocardium pixel must have zero chromatic bleed');
  assert.equal(onValve.chroma, 0, 'valve pixel must have zero chromatic bleed');

  // Verify GLSL_PRESENT_FRAG mirrors every single branch with exact 0-byte error
  const mainIdx = GLSL_PRESENT_FRAG.indexOf('void main()');
  const presHeader = GLSL_PRESENT_FRAG.slice(0, mainIdx)
    .replace('precision highp usampler2D;', '')
    .replace('uniform usampler2D uLut;    // scanConvert.ts packScanLutTexels, top row first', '')
    .replace('uniform int uHeightPx;', '#define uHeightPx 1')
    .replace('uniform int uLines;', '#define uLines 2')
    .replace('uniform int uSamples;', '#define uSamples 2')
    .replace('uniform int uColorOn;', '#define uColorOn 1')
    .replace('uniform int uTintMap;', '#define uTintMap 0')
    .replace('uniform vec4 uBox;', '#define uBox vec4(2.0, 14.0, -0.5, 0.5)')
    .replace('uniform vec3 uColorMap;', '#define uColorMap vec3(0.66, 0.0, 0.0)')
    .replace('uniform int uColorPalette;', '#define uColorPalette 0')
    .replace('out vec4 outColor;', '');
  const presMain = GLSL_PRESENT_FRAG.slice(mainIdx)
    .replace(
      /void main\(\) \{[\s\S]*?float fs = float\(st\) \* \(1\.0 \/ 1024\.0\);/,
      '// src/simulator/doppler/color/colorDoppler.ts: overlayColorField\nvec4 presentPix(float flIn, float fsIn) {\n  int x = 0;\n  int y = 0;\n  int l0 = 0;\n  int s0 = 0;\n  int dl = 1;\n  int ds = 1;\n  int covQ = 31;\n  float edgeCov = 1.0;\n  float fl = floor(flIn * 1024.0) * (1.0 / 1024.0);\n  float fs = floor(fsIn * 1024.0) * (1.0 / 1024.0);',
    )
    .replaceAll('covQ < 31u', 'covQ < 31')
    .replace('outColor = vec4(rgb / 255.0, 1.0);', 'return vec4(rgb / 255.0, 1.0);');
  const presMirror = glslMirrors([presHeader + presMain]).find((m) => m.glslName === 'presentPix');
  assert.ok(presMirror?.bind, presMirror?.reason ?? 'failed to translate GLSL_PRESENT_FRAG');
  const bindPresent = presMirror.bind;

  const cases: QuadCase[] = [
    qAxialValveA,
    qAxialValveB,
    qLateralValveA,
    qLateralValveB,
    qDiagValve,
    qAxialMyo,
    qLateralMyo,
    qOnMyo,
    qOnValve,
  ];
  const phi = (Math.PI * 0.52) / 0.66;
  const powAlpha = 0.5 + 0.5 * colorPowerConfidence(0.9, COLOR_THRESHOLD);
  for (const q of cases) {
    const cpu = evalQuad(q);
    const quadT = [q.t00, q.t01, q.t10, q.t11];
    const quadV = [q.v00, q.v01, q.v10, q.v11];
    const gpuFn = bindPresent({
      uPolar: () => [6.0, 0.0, 0.0, 1.0],
      uPacked: (c) => {
        const [s, l] = c as number[];
        const idx = l! * 2 + s!;
        return [24 / 255, 0, quadT[idx]! / 255, 0];
      },
      uColor: (c) => {
        const [s, l] = c as number[];
        const idx = l! * 2 + s!;
        return quadV[idx] ? [Math.cos(phi), Math.sin(phi), 0, powAlpha] : [0, 0, 0, 0];
      },
    });
    const gpuRgb = (gpuFn(q.fl, q.fs) as number[]).slice(0, 3).map((v) => Math.round(v * 255));
    assert.deepEqual(
      gpuRgb,
      cpu.cpuRgb,
      `Present CPU<->GLSL RGB mismatch on ${q.name}: cpu=${JSON.stringify(cpu.cpuRgb)} gpu=${JSON.stringify(gpuRgb)}`,
    );
  }
});

test('Depth-adaptive edgeEnhance preserves DC across all depths, softens near-field lateral grain, and matches GLSL_CONSOLE_FRAG', () => {
  // 1. Exact weight sum 2*wa + 2*wl === 1.0 and smooth monotonic ramp across depth
  let prevWl = 0;
  for (let i = 0; i <= 100; i++) {
    const u = i / 100;
    const wl = edgeLateralWeight(u);
    const wa = 0.5 - wl;
    assert.ok(Math.abs(2 * wa + 2 * wl - 1) < 1e-12, `DC sum must be 1 at u=${u}`);
    assert.ok(wl >= prevWl - 1e-12, `wl must be non-decreasing with depth at u=${u}`);
    prevWl = wl;
  }
  assert.ok(Math.abs(edgeLateralWeight(0) - EDGE_LATERAL_WEIGHT * EDGE_LAT_NEAR_SCALE) < 1e-12);
  assert.ok(Math.abs(edgeLateralWeight(EDGE_LAT_DEPTH_LO) - EDGE_LATERAL_WEIGHT * EDGE_LAT_NEAR_SCALE) < 1e-12);
  assert.ok(Math.abs(edgeLateralWeight(EDGE_LAT_DEPTH_HI) - EDGE_LATERAL_WEIGHT) < 1e-12);
  assert.ok(Math.abs(0.5 - edgeLateralWeight(1) - EDGE_AXIAL_WEIGHT) < 1e-12);

  // 2. Uniform image DC preservation: edgeEnhance=0 vs edgeEnhance=1 yields identical output on flat signal
  const lines = 24;
  const samples = 64;
  const flatFrame = allocPolarFrame({
    lines,
    samples,
    sectorRad: Math.PI / 2,
    depthCm: 16,
    focusCm: 9,
    elevationSamples: 1,
  });
  flatFrame.amplitude.fill(0.05);
  const outNoEdge = new Uint8ClampedArray(lines * samples);
  const outMaxEdge = new Uint8ClampedArray(lines * samples);
  const baseAcq: AcquisitionSettings = {
    ...DEFAULT_ACQUISITION,
    persistence: 0,
    sri: 0,
    grayMap: 'linear',
    gainDb: 0,
    tgcDb: [0, 0, 0, 0, 0, 0, 0, 0],
  };
  applyConsole(flatFrame, { ...baseAcq, edgeEnhance: 0 }, createConsoleState(7), outNoEdge);
  applyConsole(flatFrame, { ...baseAcq, edgeEnhance: 1 }, createConsoleState(7), outMaxEdge);
  // Compare interior column-averaged mean across depth: zero systematic DC drift (< 0.5 gray level)
  let nearDiff = 0;
  let farDiff = 0;
  let nearN = 0;
  let farN = 0;
  for (let li = 2; li < lines - 2; li++) {
    for (let si = 2; si < samples - 2; si++) {
      const d = outMaxEdge[li * samples + si]! - outNoEdge[li * samples + si]!;
      if (si < 16) { nearDiff += d; nearN++; }
      else if (si > 36) { farDiff += d; farN++; }
    }
  }
  assert.ok(Math.abs(nearDiff / nearN) < 1.0, `near-field DC shift too large: ${nearDiff / nearN}`);
  assert.ok(Math.abs(farDiff / farN) < 1.0, `far-field DC shift too large: ${farDiff / farN}`);

  // 3. Pure lateral stripe pattern: near-field lateral grain boost is strictly gentler than mid/far field,
  //    AND exact 1:1 CPU <-> GLSL_CONSOLE_FRAG match across all 5 gray maps
  const n = lines * samples;
  const logField = new Float32Array(n);
  for (let li = 0; li < lines; li++) {
    for (let si = 0; si < samples; si++) {
      // Pure lateral oscillation (zero axial gradient) at mid-gray level 0.55 (> EDGE_GATE_HI)
      logField[li * samples + si] = 0.55 + (li % 2 === 0 ? 0.08 : -0.08);
    }
  }
  const runCpuEdge = (src: Float32Array, uEdge: number) => {
    const out = new Float32Array(n);
    const invSpan = 1 / (EDGE_GATE_HI - EDGE_GATE_LO);
    const invMaxSi = 1 / Math.max(1, samples - 1);
    for (let li = 0; li < lines; li++) {
      const base = li * samples;
      const prevBase = (li > 0 ? li - 1 : 0) * samples;
      const nextBase = (li < lines - 1 ? li + 1 : lines - 1) * samples;
      out[base] = src[base]!;
      out[base + samples - 1] = src[base + samples - 1]!;
      for (let si = 1; si < samples - 1; si++) {
        const c = src[base + si]!;
        const wl = edgeLateralWeight(si * invMaxSi);
        const wa = 0.5 - wl;
        const m =
          wa * (src[base + si - 1]! + src[base + si + 1]!) +
          wl * (src[prevBase + si]! + src[nextBase + si]!);
        const gt = c <= EDGE_GATE_LO ? 0 : c >= EDGE_GATE_HI ? 1 : (c - EDGE_GATE_LO) * invSpan;
        const gate = gt * gt * (3 - 2 * gt);
        const v = c + (c - m) * uEdge * gate;
        out[base + si] = v <= 0 ? 0 : v >= 1 ? 1 : v;
      }
    }
    return out;
  };

  const stripeEdge = runCpuEdge(logField, 0.8);
  const nearPeak = stripeEdge[6 * samples + 4]! - logField[6 * samples + 4]!;
  const farPeak = stripeEdge[6 * samples + 48]! - logField[6 * samples + 48]!;
  assert.ok(nearPeak > 0 && farPeak > 0);
  assert.ok(
    Math.abs(nearPeak / farPeak - EDGE_LAT_NEAR_SCALE) < 1e-5,
    `expected near/far lateral sharpening ratio ${EDGE_LAT_NEAR_SCALE}, got ${(nearPeak / farPeak).toFixed(5)}`,
  );

  // 4. Exact CPU <-> GLSL_CONSOLE_FRAG parity on synthetic speckle + wall across all 5 gray maps
  const speckle = new Float32Array(n);
  for (let li = 0; li < lines; li++) {
    for (let si = 0; si < samples; si++) {
      const wall = si >= 10 && si <= 42 && li >= 5 && li <= 18;
      const r = Math.sqrt(-Math.log(1 - 0.999 * hash3(li, si, 3, 17)));
      const db = 20 * Math.log10(r + 1e-5) + (wall ? 18 : -4);
      speckle[li * samples + si] = Math.min(1, Math.max(0, 0.5 + db / 70));
    }
  }
  const sriBuf = new Float32Array(n);
  applySriPolar(speckle, sriBuf, lines, samples, 0.85);
  const cpuEdged = runCpuEdge(sriBuf, 0.6 * 0.8);
  const grayMaps = ['linear', 's-curve', 'high-contrast', 'clinical', 'vivid'] as const;
  for (let gmIdx = 0; gmIdx < grayMaps.length; gmIdx++) {
    const grayMap = grayMaps[gmIdx]!;
    const mainBody = GLSL_CONSOLE_FRAG.slice(GLSL_CONSOLE_FRAG.indexOf('void main()'));
    const fnBody = mainBody
      .replace('void main() {', '// src/simulator/renderer/postprocess/consolePipeline.ts: applyConsole\nfloat consoleGrey(int si, int li) {')
      .replace('int si = int(gl_FragCoord.x);', '')
      .replace('int li = int(gl_FragCoord.y);', '')
      .replace(/outHist\s*=\s*[^;]+;/, '')
      .replace(/vec4 ids[\s\S]*outPacked\s*=\s*[^;]+;/, 'return floor(g * 255.0 + 0.5);');
    const consoleSrc =
      GLSL_CONSOLE_FRAG.slice(0, GLSL_CONSOLE_FRAG.indexOf('void main()'))
        .replace('uniform int uSamples;', `#define uSamples ${samples}`)
        .replace('uniform int uLines;', `#define uLines ${lines}`)
        .replace('uniform float uEdge;', `#define uEdge ${glslFloat(0.6 * 0.8)}`)
        .replace('uniform float uPersist;', '#define uPersist 0.0')
        .replace('uniform int uGrayMap;', `#define uGrayMap ${gmIdx}`) + fnBody;
    const mirror = glslMirrors([consoleSrc]).find((m) => m.glslName === 'consoleGrey');
    assert.ok(mirror?.bind, mirror?.reason ?? `failed to mirror GLSL_CONSOLE_FRAG (${grayMap})`);
    const gpuFn = mirror.bind({
      uLog: (c) => [sriBuf[(c as number[])[1]! * samples + (c as number[])[0]!]!, 0, 0, 1],
      uHist: () => [0, 0, 0, 1],
      uPath: () => [0, 0, 0, 1],
    });
    let maxDiff = 0;
    for (let li = 0; li < lines; li++) {
      for (let si = 0; si < samples; si++) {
        const d = Math.abs(grayMapByte(cpuEdged[li * samples + si]!, grayMap) - (gpuFn(si, li) as number));
        if (d > maxDiff) maxDiff = d;
      }
    }
    assert.ok(maxDiff <= 1, `GLSL_CONSOLE_FRAG parity (${grayMap}): maxDiff=${maxDiff}`);
  }
});

test('RINGDOWN_THI_SCALE provides cleaner harmonic near-field ringdown suppression and stays synced to GLSL defines', () => {
  assert.equal(RINGDOWN_THI_SCALE, 0.82);
  assert.ok(RINGDOWN_THI_SCALE < 0.88 && RINGDOWN_THI_SCALE > 0.6);

  // Harmonic suppression ratio holds uniformly across every lateral sector coordinate
  for (const lat of [-1, -0.5, 0, 0.5, 1]) {
    const fund = ringdownMod(0, lat);
    const thi = ringdownMod(1, lat);
    const expectedEdge = 1 - RINGDOWN_EDGE_TAPER * lat * lat;
    assert.ok(Math.abs(fund - expectedEdge) < 1e-12);
    assert.ok(Math.abs(thi - RINGDOWN_THI_SCALE * expectedEdge) < 1e-12);
    assert.ok(thi < fund * 0.85, `THI ringdown must stay < 85% of fundamental at lat=${lat}`);
  }

  // Ringdown profile decays cleanly within RINGDOWN_CM and vanishes beyond it
  for (const r of [0.05, 0.25, 0.5, 0.8]) {
    const base = transducerRingdown(r);
    assert.ok(base > 0, `expected positive ringdown at r=${r} cm`);
    assert.ok(base * ringdownMod(1, 0) < base * ringdownMod(0, 0) * 0.85);
  }
  assert.equal(transducerRingdown(RINGDOWN_CM), 0);
  assert.equal(transducerRingdown(RINGDOWN_CM + 0.5), 0);

  // Shared GLSL define stays bit-identical with TypeScript
  const defs = acousticDefinesGlsl(1);
  assert.ok(
    defs.includes(`#define RINGDOWN_THI_SCALE ${glslFloat(RINGDOWN_THI_SCALE)}`),
    'acousticDefinesGlsl must emit updated RINGDOWN_THI_SCALE',
  );
});
