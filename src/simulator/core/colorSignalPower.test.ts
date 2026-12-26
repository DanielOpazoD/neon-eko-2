import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels } from '@/simulator/anatomy/caseModels';
import { Tissue } from '@/simulator/anatomy/tissue';
import { colorPowerHeadroom, DEFAULT_COLOR, type ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import { colorSpectralWidthMps } from '@/simulator/doppler/color/kasaiEstimator';
import type { FlowFieldParams } from '@/simulator/doppler/flow-primitives/flowField';
import type { DeferredDopplerRequest } from '@/simulator/renderer/gpu/deferredDoppler';
import type { Webgl2Renderer } from '@/simulator/renderer/gpu/webgl2Renderer';
import { encodeTransmission } from '@/simulator/renderer/transmissionCode';
import type { PolarFrameSpec } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { colorSignalPowerGain } from './acousticOutputModes';
import { colorAcquisitionKey, colorCpuAcquisitionKey, stripAcquisitionKey } from './acquisitionKeys';
import { baseInput } from './baseInput';
import type { CineBuffer, CineFrame } from './cineBuffer';
import { ColorFieldDriver, type ColorUpdateContext } from './colorFieldDriver';
import { buildColorStepCtx } from './colorStepRunner';
import type { SimInput } from './protocol';
import { SimulatorCore } from './simulatorCore';
import { writeCmmColumn, type CmmLine } from './strip/cmmColumn';
import type { StripEngine } from './stripEngine';

/**
 * The console's transmit power on the colour box (decision 361), from the console to the field: the live context, the
 * CPU and GPU-deferred fields and their keys, a frozen frame, which is re-formed at the power it was acquired at, and the
 * colour M-mode strip. The power scales the echoes, not the receiver noise, through each sample's headroom over the
 * calibrated full-power colour (colorDoppler.ts colorPowerHeadroom), so the colour thins from the far end.
 */

// named by its id: loadCaseById falls back to this case for an id it does not know, so a wrong id would pass unseen
const caseDef = loadCaseById('normal-excellent-window');

/** The apical four-chamber view in `modality` at `powerDb` (absent: the console without a power setting). */
function apical(
  modality: 'color' | 'cmm',
  powerDb: number | undefined,
  probeSettings: { frequencyMHz?: number; harmonics?: boolean } = {},
): SimInput {
  const models = buildCaseModels(caseDef, baseInput().patient);
  const probe = canonicalControl(getViewTarget('a4c'), models.heart, models.thorax);
  const inp = baseInput({ modality, probe, ...(modality === 'cmm' ? { display: { width: 128, height: 256 } } : {}) });
  const settings = { ...inp.settings, ...probeSettings };
  if (powerDb === undefined) delete settings.powerDb;
  else settings.powerDb = powerDb;
  return { ...inp, settings };
}

/** Colour in the apical four-chamber view, where the default box holds the mitral inflow, at `powerDb`. */
const apicalColour = (
  powerDb: number | undefined,
  probeSettings: { frequencyMHz?: number; harmonics?: boolean } = {},
): SimInput => apical('color', powerDb, probeSettings);

const cineOf = (core: SimulatorCore): CineBuffer => (core as unknown as { cine: CineBuffer }).cine;

/** Step live until the cine holds a new frame, and return it. */
function nextFrame(core: SimulatorCore): CineFrame {
  const cine = cineOf(core);
  const before = cine.newest?.frameId;
  for (let k = 0; k < 20; k++) {
    core.step(1 / 30);
    if (cine.newest && cine.newest.frameId !== before) return cine.newest;
  }
  throw new Error('no frame formed');
}

/** What renderFrame keeps of a frame on the GPU deferred path: no colour field, its tissue and transmission codes. */
function asGpuDeferred(cf: CineFrame, core: SimulatorCore): void {
  const frame = core.lastFrame!;
  cf.colorVel = cf.colorVar = cf.colorPower = null;
  cf.colorTissue = frame.tissue.slice();
  cf.colorTransCode = Uint8Array.from(frame.transmission, (t) => encodeTransmission(t));
}

const coloured = (vel: Float32Array): number => vel.reduce((n, v) => (Number.isFinite(v) ? n + 1 : n), 0);
const differing = (a: Float32Array, b: Float32Array): number => {
  let d = 0;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) d++;
  return d;
};

test('the colour keys name the power only below full power, so the default keys do not change', () => {
  assert.equal(caseDef.id, 'normal-excellent-window');
  const inp = apicalColour(undefined);
  const spec: PolarFrameSpec = { lines: 96, samples: 256, sectorRad: 1.3, depthCm: 16, focusCm: 8, elevationSamples: 1 };
  const physics = [inp.probe, inp.color, 2.5, true, 1, spec] as const;
  assert.equal(colorAcquisitionKey(inp.color, 1), colorAcquisitionKey(inp.color));
  assert.doesNotMatch(colorAcquisitionKey(inp.color), /signal/);
  assert.notEqual(colorAcquisitionKey(inp.color, 0.1), colorAcquisitionKey(inp.color));
  assert.notEqual(colorAcquisitionKey(inp.color, 0.1), colorAcquisitionKey(inp.color, 0.25));
  assert.equal(colorCpuAcquisitionKey(...physics, 1), colorCpuAcquisitionKey(...physics));
  assert.notEqual(colorCpuAcquisitionKey(...physics, 0.1), colorCpuAcquisitionKey(...physics));
  // the colour M-mode strip restarts when the power changes, and keeps its key at full power
  const cmm = { ...inp, modality: 'cmm' as const };
  const at = (powerDb: number | undefined) => stripAcquisitionKey({ ...cmm, settings: { ...cmm.settings, powerDb } });
  assert.equal(at(0), at(undefined));
  assert.notEqual(at(-10), at(undefined));
  assert.notEqual(at(-10), at(-6));
});

test('the live colour context carries the power of the console: exactly 1 at full power', () => {
  const core = new SimulatorCore(caseDef, apicalColour(undefined));
  try {
    const cf = nextFrame(core);
    const ctxAt = (powerDb: number | undefined) =>
      buildColorStepCtx({
        frame: core.lastFrame!,
        scene: cf.scene,
        heart: cf.scene.heart,
        flow: (core as unknown as { flow: FlowFieldParams }).flow,
        tables: core.models.tables,
        beam: cf.beam,
        spec: cf.spec,
        phase: cf.phase,
        input: apicalColour(powerDb),
        modelVersion: cf.acquisition.modelVersion,
        timeS: cf.timeS,
        frameIntervalS: 1 / 30,
        seed: caseDef.seed,
      }).signalPower;
    assert.equal(ctxAt(undefined), 1);
    assert.equal(ctxAt(0), 1);
    const low = ctxAt(-10);
    assert.equal(low, colorSignalPowerGain(apicalColour(-10)));
    assert.ok(low! < 0.2 && low! > 0, `−10 dB: ${low}`);
  } finally {
    core.dispose();
  }
});

/** Depth bands of the apical four-chamber colour box: the mitral inflow in the ventricle, and the annulus and atrium. */
const NEAR_CM = [4, 8] as const;
const FAR_CM = [8, 12] as const;

interface LiveColour {
  /** Coloured samples per frame, in all and in the near and far band. */
  perFrame: number;
  near: number;
  far: number;
  fields: Float32Array[];
}

/** Coloured samples of the CPU colour field over the first `frames` colour frames, by depth, and the fields. */
function liveColour(
  powerDb: number | undefined,
  frames = 8,
  probeSettings: { frequencyMHz?: number; harmonics?: boolean } = {},
): LiveColour {
  const core = new SimulatorCore(caseDef, apicalColour(powerDb, probeSettings));
  try {
    const fields: Float32Array[] = [];
    let near = 0;
    let far = 0;
    for (let k = 0; k < 60 && fields.length < frames; k++) {
      const version = core.lastColorField.version;
      core.step(1 / 30);
      const f = core.lastColorField;
      if (f.version === version || !f.field) continue;
      const vel = f.field.vel;
      const spec = core.lastFrame!.spec;
      assert.equal(vel.length, spec.lines * spec.samples);
      for (let i = 0; i < vel.length; i++) {
        if (!Number.isFinite(vel[i])) continue;
        const r = (((i % spec.samples) + 0.5) / spec.samples) * spec.depthCm;
        if (r >= NEAR_CM[0] && r < NEAR_CM[1]) near++;
        else if (r >= FAR_CM[0] && r < FAR_CM[1]) far++;
      }
      fields.push(vel.slice());
    }
    assert.equal(fields.length, frames);
    const perFrame = fields.reduce((n, v) => n + coloured(v), 0) / frames;
    return { perFrame, near: near / frames, far: far / frames, fields };
  } finally {
    core.dispose();
  }
}

test('the CPU colour field of the mitral inflow: unchanged at full power, thinned from the far end at a lower power', () => {
  const without = liveColour(undefined);
  const full = liveColour(0);
  for (let i = 0; i < full.fields.length; i++) {
    assert.equal(differing(full.fields[i]!, without.fields[i]!), 0, `frame ${i}`);
  }
  const at = (run: LiveColour) => `${run.perFrame} per frame, ${run.near} at 4–8 cm, ${run.far} at 8–12 cm`;
  assert.ok(full.perFrame > 300 && full.near > 150 && full.far > 120, `full power: ${at(full)}`);
  const [minus10, minus14, minus20] = [-10, -14, -20].map((db) => liveColour(db)) as [LiveColour, LiveColour, LiveColour];
  // the same anatomy and packets at a lower power: never more colour, at any depth
  let prev = full;
  for (const run of [minus10, minus14, minus20]) {
    assert.ok(run.perFrame <= prev.perFrame && run.near <= prev.near && run.far <= prev.far, `${at(prev)} → ${at(run)}`);
    prev = run;
  }
  // the far end first: the annulus and the atrium keep a smaller share of their colour than the ventricular inflow,
  // which lies nearer the probe, with more headroom over the calibration. Once spurious lateral wall clutter is
  // removed at 0 dB, pure far-band inflow blood keeps ~98.5% at −10 dB (vs 100% near) and drops steeply at −14 dB.
  const kept = (run: LiveColour) => ({ near: run.near / full.near, far: run.far / full.far });
  assert.ok(kept(minus10).far < kept(minus10).near - 0.01, `−10 dB: ${JSON.stringify(kept(minus10))}`);
  assert.ok(kept(minus14).far < kept(minus14).near - 0.15, `−14 dB: ${JSON.stringify(kept(minus14))}`);
  // −10 dB: the inflow is nearly whole (the first model, on every depth at once, lost more than half of it at −6 dB)
  assert.ok(minus10.perFrame > 0.9 * full.perFrame, `−10 dB: ${at(minus10)}`);
  // −14 dB: the ventricular inflow keeps most of its colour, the atrial side has visibly thinned
  assert.ok(kept(minus14).near > 0.8 && kept(minus14).far < 0.8, `−14 dB: ${at(minus14)}`);
  // −20 dB: the annulus and the atrium have lost their colour; the inflow nearest the probe, where the headroom is
  // largest, keeps part of it (this test asked for none at all when the power cut every depth at once, which left none
  // from −10 dB on, and for none beyond 8 cm while the headroom took the amplitude's dB for power's)
  assert.ok(kept(minus20).far < 0.05, `−20 dB: ${at(minus20)}`);
  assert.ok(kept(minus20).near > 0.3 && kept(minus20).near < 0.85, `−20 dB: ${at(minus20)}`);
});

test('at a lower power the mitral inflow keeps more colour at a lower frequency, as at full power', () => {
  // the anchor of the headroom moves with the frequency: fixed, it gave 3.5 MHz more colour than 1.75 MHz at −14 dB
  const at = (frequencyMHz: number, harmonics: boolean) =>
    liveColour(-14, 6, { frequencyMHz, harmonics }).perFrame;
  const low = at(1.75, false);
  const high = at(3.5, false);
  assert.ok(low > 1.3 * high, `−14 dB: ${low} coloured per frame at 1.75 MHz, ${high} at 3.5 MHz`);
  const fundamental = at(2.5, false);
  const harmonics = at(2.5, true);
  assert.ok(harmonics <= fundamental, `−14 dB at 2.5 MHz: ${fundamental} fundamental, ${harmonics} with harmonics`);
});

test('a frozen frame is re-formed at the power it was acquired at, not at the live console power', () => {
  // −14 dB, where the inflow has thinned from the far end; at −6 dB, which this test took when the power thinned every
  // depth at once, the cut lies within the inflow's headroom over the calibration and its colour is the full-power one
  const live14 = apicalColour(-14);
  const core = new SimulatorCore(caseDef, live14);
  try {
    const cine = cineOf(core);
    const reform = (cf: CineFrame, acquisition: CineFrame['acquisition']): Float32Array => {
      const copy: CineFrame = { ...cf, acquisition, colorVel: null, colorVar: null, colorPower: null };
      new ColorFieldDriver().reconstructCineColor(copy, caseDef.seed);
      return copy.colorVel!;
    };
    const atFullPower = (cf: CineFrame): CineFrame['acquisition'] => ({
      ...cf.acquisition,
      settings: { ...cf.acquisition.settings, powerDb: 0 },
    });
    // a frame of diastole, whose mitral inflow shows when the frame is formed at full power
    let older: CineFrame | null = null;
    for (let k = 0; k < 40 && !older; k++) {
      const cf = nextFrame(core);
      asGpuDeferred(cf, core);
      if (coloured(reform(cf, atFullPower(cf))) > 100) older = cf;
    }
    assert.ok(older, 'a frame with mitral inflow within 40 frames');
    const keep = { ...older };
    // back at full power: the cine keeps the frame of −14 dB (it is cleared only by a new session)
    const live0 = apicalColour(0);
    core.setInput(live0);
    nextFrame(core);
    nextFrame(core);
    let offset = 0;
    while (cine.select(offset) !== older) offset--;
    core.setInput({ ...live0, frozen: true, cineOffset: offset });
    core.step(1 / 30);
    assert.ok(older.colorVel, 'frozen colour formed');

    const own = reform(keep, keep.acquisition);
    assert.equal(differing(older.colorVel, own), 0, 'the frozen field is the frame re-formed at its own power');
    // not vacuous: re-formed at full power the same frame shows more of the inflow
    const atFull = reform(keep, atFullPower(keep));
    assert.ok(coloured(atFull) > coloured(own), `${coloured(own)} coloured at −14 dB, ${coloured(atFull)} at full power`);
  } finally {
    core.dispose();
  }
});

test('the GPU-deferred colour is shaded at the live power, re-shaded when it changes, and read back only for its frame', () => {
  const core = new SimulatorCore(caseDef, apicalColour(undefined));
  try {
    const cf = nextFrame(core);
    asGpuDeferred(cf, core);
    const requests: DeferredDopplerRequest[] = [];
    const n = cf.spec.lines * cf.spec.samples;
    const gpu = {
      hasDeferredDoppler: true,
      canReshadeDoppler: true,
      shadeDoppler: (req: DeferredDopplerRequest) => {
        requests.push(req);
        return true;
      },
      readbackDopplerBox: (s: PolarFrameSpec, _scale: number, _baseline: number, vel: Float32Array) => {
        assert.equal(s.lines * s.samples, n);
        vel.fill(0.25);
        return true;
      },
    } as unknown as Webgl2Renderer;
    const ctx: ColorUpdateContext = {
      frame: core.lastFrame!,
      scene: cf.scene,
      heart: cf.scene.heart,
      flow: (core as unknown as { flow: FlowFieldParams }).flow,
      tables: core.models.tables,
      beam: cf.beam,
      spec: cf.spec,
      phase: cf.phase,
      probe: cf.acquisition.probe,
      color: cf.acquisition.color,
      frequencyMHz: cf.acquisition.settings.frequencyMHz,
      harmonics: cf.acquisition.settings.harmonics,
      modelVersion: cf.acquisition.modelVersion,
      timeS: cf.timeS,
      frameIntervalS: 1 / 30,
      seed: 7,
    };
    const driver = new ColorFieldDriver();
    // a context without a power shades at full power, as before
    assert.equal(driver.stepDeferredGpu(ctx, gpu), true);
    assert.equal(requests.at(-1)!.signalPower, 1);
    assert.equal(driver.reshadeDeferredGpu(ctx, gpu), false, 'nothing changed');
    // the console's power turned down between frames: Pass D1 re-shades at it
    const quieter = { ...ctx, signalPower: 0.25 };
    assert.equal(driver.reshadeDeferredGpu(quieter, gpu), true);
    assert.equal(requests.at(-1)!.signalPower, 0.25);
    assert.equal(driver.reshadeDeferredGpu(quieter, gpu), false);
    // the resident field is then not this full-power frame's
    assert.equal(driver.readbackDeferredGpu(cf, gpu), false);
    assert.equal(cf.colorVel, null, 'frame untouched');
    assert.equal(driver.stepDeferredGpu(quieter, gpu), true);
    assert.equal(requests.at(-1)!.signalPower, 0.25);
    assert.equal(driver.readbackDeferredGpu(cf, gpu), false);
    // shaded at the frame's own power: taken
    assert.equal(driver.stepDeferredGpu({ ...ctx, signalPower: colorSignalPowerGain(cf.acquisition) }, gpu), true);
    assert.equal(driver.readbackDeferredGpu(cf, gpu), true);
    assert.ok(cf.colorVel);
  } finally {
    core.dispose();
  }
});

// ---------------------------------------------------------------------------------------------------------------------
// Colour M-mode: each column takes the power through the headroom its traced line carries (cmmVelocitySampler.ts)

const CMM_SAMPLES = 96;
const CMM_COLS = 24;
const CMM_DEPTH_CM = 16;

/**
 * Line `k` of a fixed sweep: myocardium, a valve, blood with fat islands, a far wall and blood behind it, a shadow behind
 * 10 cm on every seventh line; flow across Nyquist, broadband and transverse samples, gaps without flow, moving walls.
 */
function cmmLine(k: number): CmmLine {
  const S = CMM_SAMPLES;
  const velocity = new Float32Array(S).fill(NaN);
  const sigmaV = new Float32Array(S);
  const relTrans = new Float32Array(S);
  const wallVelocity = new Float32Array(S);
  const tissue = new Uint8Array(S);
  for (let si = 0; si < S; si++) {
    const r = ((si + 0.5) / S) * CMM_DEPTH_CM;
    tissue[si] =
      r < 2
        ? Tissue.Myocardium
        : r < 2.6
          ? Tissue.Valve
          : r < 12
            ? si % 23 === 7
              ? Tissue.Fat
              : Tissue.Blood
            : r < 13
              ? Tissue.Myocardium
              : Tissue.Blood;
    relTrans[si] = k % 7 === 3 && r > 10 ? 0.01 : 0.35 + 0.65 * (((si * 5 + k * 3) % 13) / 12);
    if (tissue[si] === Tissue.Blood && (si + k) % 17 !== 0) {
      const v = 0.85 * Math.sin(0.12 * si + 0.4 * k);
      velocity[si] = v;
      sigmaV[si] = colorSpectralWidthMps(v, 0.05 + 0.1 * (si % 4), 0.2, r, si % 11 === 0 ? 0.25 : 0);
    }
    if (tissue[si] === Tissue.Myocardium || tissue[si] === Tissue.Valve) wallVelocity[si] = 0.07 * Math.cos(0.3 * si + k);
  }
  return { amp: new Float32Array(0), velocity, sigmaV, relTrans, wallVelocity, tissue };
}

interface CmmSweep {
  cmm: Float32Array;
  cmmVar: Float32Array;
  cmmPow: Float32Array;
}

/** Two sweeps of the strip (the persistence carries into the second) at `signalPower`, each line with `headroom`. */
function cmmSweep(
  gainDb: number,
  signalPower: number | undefined,
  headroom: ((line: CmmLine) => Float32Array) | null,
): CmmSweep {
  const color: ColorSettings = { ...DEFAULT_COLOR, gainDb, persistence: 0.35 };
  const n = CMM_SAMPLES * CMM_COLS;
  const out: CmmSweep = { cmm: new Float32Array(n).fill(NaN), cmmVar: new Float32Array(n), cmmPow: new Float32Array(n) };
  for (let k = 0; k < 2 * CMM_COLS; k++) {
    const line = cmmLine(k);
    if (headroom) line.powerHeadroom = headroom(line);
    const col = k % CMM_COLS;
    const estimate = { realization: 5, seed: 77 };
    if (signalPower === undefined) {
      writeCmmColumn(line, CMM_SAMPLES, color, k + 3, estimate, col, CMM_COLS, out.cmm, out.cmmVar, out.cmmPow);
    } else {
      writeCmmColumn(line, CMM_SAMPLES, color, k + 3, estimate, col, CMM_COLS, out.cmm, out.cmmVar, out.cmmPow, signalPower);
    }
  }
  return out;
}

/**
 * The same sweep on the HEAD snapshot, before the console had a power: coloured cells, Σ velocity, Σ |velocity| (coloured),
 * Σ variance, Σ power (all cells), and three coloured cells (first, middle, last) as [index, velocity, variance, power].
 * Gain 8 was re-pinned when the incoherent-blood gate stopped scaling with gain and when inter-column blood smoothing
 * was restored at gainDb > 4 dB, and re-pinned in Wave 15 for broadband turbulent samples (`turbulent > TURB_DECOUPLE_FLOOR_RAD`)
 * while laminar cells 384/1217 and clutter cell 75 remained bit-identical.
 */
const HEAD_CMM: Record<number, { sums: number[]; cells: number[][] }> = {
  0: {
    sums: [1262, -35.08561807870865, 673.8668140769005, 72.55823263791555, 891.0350974500179],
    cells: [
      [384, 0.6368324756622314, 8.983357474789955e-6, 0.8952596187591553],
      [1217, -0.31581026315689087, 0, 0.8281395435333252],
      [2303, 0.5500825643539429, 0.0667407363653183, 0.44921398162841797],
    ],
  },
  8: {
    sums: [1351, -31.639177724719048, 709.3326152414083, 87.92156205915717, 1654.581252336502],
    cells: [
      [75, -0.27228686213493347, 0.27748119831085205, 1.0703415870666504],
      [1213, -0.5601925253868103, 0.21357858180999756, 1.225000023841858],
      [2303, 0.5511086583137512, 0.0667407363653183, 1.225000023841858],
    ],
  },
};

const closeTo = (a: number, b: number): boolean => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b));

function assertHeadCmm(run: CmmSweep, gainDb: number, label: string): void {
  const ref = HEAD_CMM[gainDb]!;
  const colouredCells: number[] = [];
  const sums: [number, number, number, number, number] = [0, 0, 0, 0, 0];
  for (let i = 0; i < run.cmm.length; i++) {
    sums[3] += run.cmmVar[i]!;
    sums[4] += run.cmmPow[i]!;
    const v = run.cmm[i]!;
    if (!Number.isFinite(v)) continue;
    colouredCells.push(i);
    sums[0]++;
    sums[1] += v;
    sums[2] += Math.abs(v);
  }
  assert.equal(sums[0], ref.sums[0], `${label}: coloured cells`);
  for (let k = 1; k < sums.length; k++) {
    assert.ok(closeTo(sums[k]!, ref.sums[k]!), `${label}: sum ${k} ${sums[k]} against HEAD ${ref.sums[k]}`);
  }
  const picked = [0, colouredCells.length >> 1, colouredCells.length - 1].map((j) => colouredCells[j]!);
  picked.forEach((i, j) => {
    const [idx, vel, variance, power] = ref.cells[j]!;
    assert.equal(i, idx, `${label}: coloured cell ${j}`);
    assert.ok(
      closeTo(run.cmm[i]!, vel!) && closeTo(run.cmmVar[i]!, variance!) && closeTo(run.cmmPow[i]!, power!),
      `${label}: cell ${i} ${run.cmm[i]} ${run.cmmVar[i]} ${run.cmmPow[i]} against HEAD ${vel} ${variance} ${power}`,
    );
  });
}

test('the colour M-mode column at full power is the one HEAD wrote, and a power cut within the headroom leaves it so', () => {
  // the headroom a traced line carries: of its received power over the calibration at each depth (fundamental 2.5 MHz)
  const ownHeadroom = (line: CmmLine) =>
    Float32Array.from(line.relTrans!, (rel, si) =>
      colorPowerHeadroom(rel, ((si + 0.5) / CMM_SAMPLES) * CMM_DEPTH_CM, 2.5),
    );
  for (const gainDb of [0, 8]) {
    // as HEAD wrote it: no power, no headroom
    assertHeadCmm(cmmSweep(gainDb, undefined, null), gainDb, `gain ${gainDb}, no power`);
    assertHeadCmm(cmmSweep(gainDb, 1, null), gainDb, `gain ${gainDb}, full power without a headroom`);
    assertHeadCmm(cmmSweep(gainDb, 1, ownHeadroom), gainDb, `gain ${gainDb}, full power with the line's headroom`);
    // −5.2 dB on lines whose echo has 6 dB of headroom everywhere: the cut is taken by the headroom, the column is HEAD's
    const roomy = (line: CmmLine) => new Float32Array(line.relTrans!.length).fill(4);
    assertHeadCmm(cmmSweep(gainDb, 0.3, roomy), gainDb, `gain ${gainDb}, −5.2 dB within the headroom`);
    // not vacuous: the same cut on lines without a headroom thins the column
    const cut = cmmSweep(gainDb, 0.3, null);
    const colouredCut = cut.cmm.reduce((n, v) => (Number.isFinite(v) ? n + 1 : n), 0);
    assert.ok(colouredCut < HEAD_CMM[gainDb]!.sums[0]!, `gain ${gainDb}: ${colouredCut} coloured cells at −5.2 dB`);
  }
});

type CmmInternals = {
  strips: { advance: StripEngine['advance']; stripCmm: Float32Array | null; stripCols: number };
};

interface CmmStrip {
  strip: Float32Array;
  /** Coloured cells, in all and in the near and far band. */
  cells: number;
  near: number;
  far: number;
}

/** The colour M-mode strip of the apical four-chamber view after 2 s at `powerDb`, with every line traced. */
function cmmStrip(powerDb: number | undefined): CmmStrip {
  const core = new SimulatorCore(caseDef, apical('cmm', powerDb));
  try {
    const { strips } = core as unknown as CmmInternals;
    // trace every line the strip asks for, whatever the machine's speed (as stripEngine.test.ts does)
    const advance = strips.advance.bind(strips);
    strips.advance = (dt, beam, spec, _budget, ctx) => advance(dt, beam, spec, Infinity, ctx);
    for (let i = 0; i < 60; i++) core.step(1 / 30);
    const strip = strips.stripCmm!.slice();
    const cols = strips.stripCols;
    const samples = strip.length / cols;
    const depthCm = core.lastFrame!.spec.depthCm;
    const run: CmmStrip = { strip, cells: 0, near: 0, far: 0 };
    for (let si = 0; si < samples; si++) {
      const r = ((si + 0.5) / samples) * depthCm;
      for (let col = 0; col < cols; col++) {
        if (!Number.isFinite(strip[si * cols + col])) continue;
        run.cells++;
        if (r >= NEAR_CM[0] && r < NEAR_CM[1]) run.near++;
        else if (r >= FAR_CM[0] && r < FAR_CM[1]) run.far++;
      }
    }
    return run;
  } finally {
    core.dispose();
  }
}

test('the colour M-mode strip of the mitral inflow: unchanged at full power, thinned from the far end at a lower power', () => {
  const without = cmmStrip(undefined);
  const full = cmmStrip(0);
  assert.equal(differing(full.strip, without.strip), 0, 'full power is the strip without a power');
  const at = (run: CmmStrip) => `${run.cells} cells, ${run.near} at 4–8 cm, ${run.far} at 8–12 cm`;
  assert.ok(full.near > 800 && full.far > 800, `full power: ${at(full)}`);
  const minus14 = cmmStrip(-14);
  const minus20 = cmmStrip(-20);
  let prev = full;
  for (const run of [minus14, minus20]) {
    assert.ok(run.cells <= prev.cells && run.near <= prev.near && run.far <= prev.far, `${at(prev)} → ${at(run)}`);
    prev = run;
  }
  // the traced line keeps its headroom, so the far end goes first; without it the power would cut every depth at once
  // and nothing would be left at −14 dB, 25 times less echo
  const kept = (run: CmmStrip) => ({ near: run.near / full.near, far: run.far / full.far });
  assert.ok(kept(minus14).near > 0.8, `−14 dB: ${at(minus14)}`);
  assert.ok(kept(minus14).far < kept(minus14).near - 0.08, `−14 dB: ${JSON.stringify(kept(minus14))}`);
  assert.ok(kept(minus20).far < kept(minus20).near, `−20 dB: ${JSON.stringify(kept(minus20))}`);
  // −20 dB: the atrial side nearly gone, as in the 2D colour box; the inflow nearer the probe keeps part of its colour
  assert.ok(kept(minus20).far < 0.25 && minus20.cells < 0.5 * full.cells, `−20 dB: ${at(minus20)}`);
});
