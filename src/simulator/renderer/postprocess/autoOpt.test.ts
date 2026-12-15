import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl, type ProbeControl } from '@/simulator/probe/pose';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { canonicalControl, controlThroughCrux, getViewTarget } from '@/simulator/windows/viewTargets';
import { BMODE_IMAGE_PRESETS } from '@/ui/console/imagePresets';
import { ProceduralSliceRenderer } from '../procedural/sliceRenderer';
import { scenePhysicsFor } from '../scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type AcquisitionSettings } from '../types';
import {
  AUTO_OPT_BLOOD_CAP_GREY,
  AUTO_OPT_MIN_SYSTOLIC_MARGIN_DB,
  AUTO_OPT_MYOCARDIUM_GREY,
  AUTO_OPT_MYOCARDIUM_HINT_GREY,
  AUTO_OPT_MYOCARDIUM_MAX_GREY,
  AUTO_OPT_TGC_LIMIT_DB,
  computeAutoOpt,
  computeAutoOptOverBeat,
  inverseGrayMap,
  type AutoOptCineFrame,
  type AutoOptResult,
} from './autoOpt';
import { applyConsole, dynamicRangeOffsetDb, grayMapByte, softKneeCompress, tgcAtDepth } from './consolePipeline';

const LINES = 60;
const SAMPLES = 128;
const SPEC = { lines: LINES, samples: SAMPLES, depthCm: 16 };

/** Deterministic speckle: dB offsets spread like a log-Rayleigh envelope (about ±6 dB). */
function speckle(n: number, seed: number): Float64Array {
  let s = seed >>> 0;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    const u = (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
    out[i] = 10 * Math.log10(-Math.log(u));
  }
  return out;
}

interface Phantom {
  /** Echo level of each sample (dB below the level 0 dB of gain and TGC brings to white). */
  level: Float64Array;
  tissue: Uint8Array;
  structure: Uint8Array;
}

/**
 * A heart-like phantom: walls on every fifth line pair, blood between, both on every depth. The myocardium sits
 * `myoDb` below white at the skin and fades `attenuationDbPerCm` with depth; the blood sits `contrastDb` below it.
 */
function phantom(myoDb: number, contrastDb: number, attenuationDbPerCm: number, emptyBands: number[] = []): Phantom {
  const n = LINES * SAMPLES;
  const level = new Float64Array(n);
  const tissue = new Uint8Array(n);
  const structure = new Uint8Array(n);
  const grain = speckle(n, 7);
  for (let li = 0; li < LINES; li++) {
    for (let si = 0; si < SAMPLES; si++) {
      const i = li * SAMPLES + si;
      const r = ((si + 0.5) / SAMPLES) * SPEC.depthCm;
      const band = Math.round(((si + 0.5) / SAMPLES) * 7);
      const wall = li % 5 >= 3 && !emptyBands.includes(band);
      tissue[i] = wall ? Tissue.Myocardium : Tissue.Blood;
      structure[i] = wall ? Structure.LvWallSeptal : Structure.LvCavity;
      level[i] = myoDb - attenuationDbPerCm * r - (wall ? 0 : contrastDb) + grain[i]!;
    }
  }
  return { level, tissue, structure };
}

/** The console as Auto-Opt sees it: gain and interpolated TGC shift the log level, the grey map shows it. */
function render(p: Phantom, settings: AcquisitionSettings): Uint8ClampedArray {
  const out = new Uint8ClampedArray(LINES * SAMPLES);
  for (let si = 0; si < SAMPLES; si++) {
    const r = ((si + 0.5) / SAMPLES) * settings.depthCm;
    const amp = settings.gainDb + tgcAtDepth(settings, r);
    for (let li = 0; li < LINES; li++) {
      const i = li * SAMPLES + si;
      const y = (p.level[i]! + amp + dynamicRangeOffsetDb(settings.dynamicRangeDb)) / settings.dynamicRangeDb;
      out[i] = grayMapByte(softKneeCompress(y), settings.grayMap);
    }
  }
  return out;
}

const settingsWith = (gainDb: number, tgcDb = [0, 0, 0, 0, 0, 0, 0, 0]): AcquisitionSettings => ({
  ...DEFAULT_ACQUISITION,
  depthCm: SPEC.depthCm,
  gainDb,
  tgcDb: [...tgcDb],
});
const apply = (s: AcquisitionSettings, o: AutoOptResult): AcquisitionSettings => ({
  ...s,
  gainDb: o.gainDb,
  tgcDb: [...o.tgcDb],
});
const press = (p: Phantom, s: AcquisitionSettings): AutoOptResult =>
  computeAutoOpt(render(p, s), p.tissue, SPEC, s);
const totals = (o: AutoOptResult): number[] => o.tgcDb.map((t) => t + o.gainDb);
function maxBandDiff(a: AutoOptResult, b: AutoOptResult): number {
  const ta = totals(a);
  const tb = totals(b);
  return Math.max(...ta.map((t, i) => Math.abs(t - tb[i]!)));
}
/** Median grey of one class of the phantom in the knot band `band` (samples nearest knot `band`). */
function bandMedian(display: Uint8ClampedArray, p: Phantom, cls: Tissue, band: number): number {
  const v: number[] = [];
  for (let li = 0; li < LINES; li++) {
    for (let si = 0; si < SAMPLES; si++) {
      const i = li * SAMPLES + si;
      if (p.tissue[i] === cls && Math.round(((si + 0.5) / SAMPLES) * 7) === band) v.push(display[i]!);
    }
  }
  v.sort((a, b) => a - b);
  return v[v.length >> 1]!;
}

describe('Auto-Opt (iScan)', () => {
  it('inverts every grey map: each grey byte maps back to a level that displays as that byte', () => {
    for (const gm of ['linear', 's-curve', 'high-contrast', 'clinical', 'vivid'] as const) {
      const inv = inverseGrayMap(gm);
      for (let g = 1; g < 255; g++) {
        assert.ok(inv[g]! >= inv[g - 1]!, `${gm}: inverse not monotonic at ${g}`);
        const shown = grayMapByte(softKneeCompress(inv[g]!), gm);
        assert.ok(Math.abs(shown - g) <= 1, `${gm}: grey ${g} inverts to a level shown as ${shown}`);
      }
    }
  });

  it('lands on the same image from any gain, brings the myocardium to the CAMUS median, and a second press changes nothing', () => {
    const p = phantom(-24, 20, 0.6);
    const first = [-12, -3, 8].map((g) => press(p, settingsWith(g)));
    for (const o of first.slice(1)) {
      assert.ok(maxBandDiff(o, first[0]!) <= 1, `start gain changes the result: ${totals(o)} vs ${totals(first[0]!)}`);
    }
    const after = apply(settingsWith(-3), first[1]!);
    const shown = render(p, after);
    for (let b = 0; b < 8; b++) {
      const myo = bandMedian(shown, p, Tissue.Myocardium, b);
      assert.ok(Math.abs(myo - AUTO_OPT_MYOCARDIUM_GREY) <= 5, `band ${b}: myocardium ${myo}`);
      assert.ok(bandMedian(shown, p, Tissue.Blood, b) <= AUTO_OPT_BLOOD_CAP_GREY, `band ${b}: blood greyed`);
    }
    const second = computeAutoOpt(shown, p.tissue, SPEC, after);
    assert.ok(maxBandDiff(second, first[1]!) <= 1, `second press moved: ${totals(second)} vs ${totals(first[1]!)}`);
    assert.ok(Math.abs(second.gainDb - first[1]!.gainDb) <= 1);
  });

  it('caps the blood: a weak wall over a bright cavity is not brightened past a dark cavity', () => {
    const p = phantom(-24, 7, 0.8); // the myocardium only 7 dB above the blood
    const s = settingsWith(-3);
    const shown = render(p, apply(s, press(p, s)));
    for (let b = 0; b < 8; b++) {
      const blood = bandMedian(shown, p, Tissue.Blood, b);
      assert.ok(blood <= AUTO_OPT_BLOOD_CAP_GREY + 1, `band ${b}: blood ${blood}`);
      assert.ok(bandMedian(shown, p, Tissue.Myocardium, b) < AUTO_OPT_MYOCARDIUM_GREY, `band ${b}: wall reached target`);
    }
  });

  it('keeps the TGC of a band without myocardium and limits the others to ±6 dB of the gain', () => {
    const p = phantom(-20, 20, 3.5, [7]); // steep fall-off, no wall in the deepest band
    const s = settingsWith(0, [0, 0, 0, 0, 0, 0, 0, 4]);
    const o = press(p, s);
    assert.equal(o.tgcDb[7], 4, 'the empty band keeps its TGC');
    for (const t of o.tgcDb.slice(0, 7)) assert.ok(Math.abs(t) <= AUTO_OPT_TGC_LIMIT_DB, `TGC ${t} beyond the limit`);
    assert.equal(o.tgcDb[0], -AUTO_OPT_TGC_LIMIT_DB, 'the near field is pulled down to the limit');
    assert.equal(o.tgcDb[6], AUTO_OPT_TGC_LIMIT_DB, 'the far field is lifted to the limit');
  });

  it('asks nothing of a frame with almost no heart in it: a dark sliver of wall does not lift the gain', () => {
    const p = phantom(-50, 20, 0.6); // a far wall 26 dB below the CAMUS myocardium
    // one line pair of wall in knot band 4 and no blood read, as the suprasternal arch shows a sliver of the far heart
    const sliver = p.tissue.map((t, i) => {
      const li = Math.floor(i / SAMPLES);
      const band = Math.round((((i % SAMPLES) + 0.5) / SAMPLES) * 7);
      return t === Tissue.Myocardium && li >= 5 && li < 10 && band === 4 ? Tissue.Myocardium : Tissue.None;
    });
    const s = settingsWith(-3);
    const shown = render(p, s);
    assert.deepEqual(computeAutoOpt(shown, sliver, SPEC, s), { gainDb: s.gainDb, tgcDb: s.tgcDb });
    // the same wall over a wider arc is heart enough: it asks for a much higher gain
    const arc = p.tissue.map((t) => (t === Tissue.Myocardium ? t : Tissue.None));
    assert.ok(computeAutoOpt(shown, arc, SPEC, s).gainDb > s.gainDb + 12);
  });

  it('leaves the samples in shadow unread: a rib shadow does not lift the gain, and a sector all in shadow asks nothing', () => {
    const lit = phantom(-24, 20, 0.6);
    const s = settingsWith(-3);
    const target = apply(s, press(lit, s));
    // half the lines behind a rib: 40 dB of echo lost on every depth
    const shadowed = { ...lit, level: lit.level.map((l, i) => (Math.floor(i / SAMPLES) < LINES / 2 ? l - 40 : l)) };
    const mask = Uint8Array.from(lit.level, (_, i) => (Math.floor(i / SAMPLES) < LINES / 2 ? 1 : 0));
    const shown = render(shadowed, target);
    const read = computeAutoOpt(shown, lit.tissue, SPEC, target, mask);
    assert.ok(maxBandDiff(read, press(lit, target)) <= 1, `${totals(read)} vs ${totals(press(lit, target))}`);
    assert.ok(computeAutoOpt(shown, lit.tissue, SPEC, target).gainDb >= target.gainDb + 4, 'read whole, the shadow lifts the gain');
    const all = new Uint8Array(LINES * SAMPLES).fill(1);
    assert.deepEqual(computeAutoOpt(shown, lit.tissue, SPEC, target, all), { gainDb: target.gainDb, tgcDb: target.tgcDb });
  });

  it('converges identically under stepped TGC when myocardium and blood sit off the TGC knots (both myocardium-target and blood-cap regimes)', () => {
    const buildOffKnotPhantom = (contrastDb: number): Phantom => {
      const n = LINES * SAMPLES;
      const level = new Float64Array(n);
      const tissue = new Uint8Array(n);
      const structure = new Uint8Array(n);
      const grain = speckle(n, 19);
      for (let li = 0; li < LINES; li++) {
        for (let si = 0; si < SAMPLES; si++) {
          const i = li * SAMPLES + si;
          const pos = ((si + 0.5) / SAMPLES) * 7;
          const band = Math.round(pos);
          const frac = pos - band; // [-0.5, +0.5] relative to nearest knot
          // Place myocardium on the deeper half of each interior band and blood on the shallower half,
          // so interpolated tgcAtDepth differs sharply from the raw knot tgcDb[band] under stepped TGC.
          const wall = li % 5 >= 3 && (band === 0 || band === 7 ? true : frac >= 0.15);
          const cav = li % 5 < 3 && (band === 0 || band === 7 ? true : frac <= -0.15);
          tissue[i] = wall ? Tissue.Myocardium : cav ? Tissue.Blood : Tissue.None;
          structure[i] = wall ? Structure.LvWallSeptal : cav ? Structure.LvCavity : Structure.None;
          level[i] = -24 - 0.5 * ((si + 0.5) / SAMPLES) * SPEC.depthCm - (wall ? 0 : contrastDb) + grain[i]!;
        }
      }
      return { level, tissue, structure };
    };

    const stepped = [-6, 6, -6, 6, -6, 6, -6, 6];
    for (const [label, contrastDb] of [
      ['myocardium target', 22],
      ['blood cap active', 7],
    ] as const) {
      const p = buildOffKnotPhantom(contrastDb);
      const fromFlat = press(p, settingsWith(0));
      const fromStepped = press(p, settingsWith(0, stepped));
      assert.ok(
        maxBandDiff(fromStepped, fromFlat) <= 1,
        `${label}: stepped ${totals(fromStepped)} diverged from flat ${totals(fromFlat)}`,
      );
      const after = apply(settingsWith(0, stepped), fromStepped);
      const second = press(p, after);
      assert.ok(
        maxBandDiff(second, fromStepped) <= 1 && Math.abs(second.gainDb - fromStepped.gainDb) <= 1,
        `${label}: 2nd press drifted: ${totals(second)} vs ${totals(fromStepped)}`,
      );
    }
  });

  describe('over the last beat', () => {
    const diastole = phantom(-22, 20, 1.2);
    const systole = phantom(-28, 20, 1.2); // the same heart 6 dB darker in systole
    const PROBE: ProbeControl = { u: 0, v: 0, rotationDeg: 0, tiltDeg: 0, rockDeg: 0, pressure: 0.5 };
    const frame = (
      p: Phantom,
      s: AcquisitionSettings,
      timeS: number,
      spec = SPEC,
      probe = PROBE,
    ): AutoOptCineFrame => ({
      display: render(p, s),
      structure: p.structure,
      spec,
      timeS,
      rrS: 1,
      acquisition: { settings: s, probe },
    });
    /** A cine whose last element is the newest frame. */
    const cine = (frames: AutoOptCineFrame[]) => ({
      length: frames.length,
      select: (offset: number) => frames[frames.length - 1 + offset],
    });

    it('answers the same whichever phase the press falls on, between the diastolic and systolic answers', () => {
      const s = settingsWith(-3);
      const atDiastole = computeAutoOptOverBeat(cine([frame(systole, s, 0.4), frame(diastole, s, 0.9)]), s)!;
      const atSystole = computeAutoOptOverBeat(cine([frame(diastole, s, 0.4), frame(systole, s, 0.9)]), s)!;
      assert.deepEqual(atSystole, atDiastole);
      const onlyD = press(diastole, s).gainDb;
      const onlyS = press(systole, s).gainDb;
      assert.ok(onlyS - onlyD >= 5, 'one frame answers by its phase');
      assert.ok(atDiastole.gainDb > onlyD && atDiastole.gainDb < onlyS, `pooled gain ${atDiastole.gainDb}`);
    });

    it('reads each frame against its own gain, so a press right after another repeats it', () => {
      const s0 = settingsWith(-12);
      const first = computeAutoOptOverBeat(cine([frame(systole, s0, 0.4), frame(diastole, s0, 0.9)]), s0)!;
      const s1 = apply(s0, first);
      // half a beat later: the newest frame has the new gain, the older one still the old
      const again = computeAutoOptOverBeat(cine([frame(diastole, s0, 0.9), frame(systole, s1, 1.4)]), s1)!;
      assert.ok(maxBandDiff(again, first) <= 1, `${totals(again)} vs ${totals(first)}`);
    });

    it('ignores frames older than one beat or of another geometry, and answers null on an empty cine', () => {
      const s = settingsWith(-3);
      const alone = computeAutoOptOverBeat(cine([frame(diastole, s, 0.9)]), s);
      assert.deepEqual(computeAutoOptOverBeat(cine([frame(systole, s, -0.2), frame(diastole, s, 0.9)]), s), alone);
      const deeper = { ...SPEC, depthCm: 18 };
      assert.deepEqual(computeAutoOptOverBeat(cine([frame(systole, s, 0.5, deeper), frame(diastole, s, 0.9)]), s), alone);
      assert.equal(computeAutoOptOverBeat(cine([]), s), null);
    });

    it('stops at a frame of another probe position or other echo settings: a view or a preset just chosen', () => {
      const s = settingsWith(-3);
      const alone = computeAutoOptOverBeat(cine([frame(diastole, s, 0.9)]), s);
      const moved = { ...PROBE, u: 2 };
      assert.deepEqual(
        computeAutoOptOverBeat(cine([frame(systole, s, 0.5, SPEC, moved), frame(diastole, s, 0.9)]), s),
        alone,
      );
      const pen = { ...s, frequencyMHz: 1.75 };
      assert.deepEqual(computeAutoOptOverBeat(cine([frame(systole, pen, 0.5), frame(diastole, s, 0.9)]), s), alone);
      // what each frame is read against (gain, TGC, dynamic range, grey map) does not break the beat
      const read = { ...s, gainDb: 3, tgcDb: [0, 0, 0, 0, 0, 0, 0, 2], dynamicRangeDb: 60, grayMap: 'linear' as const };
      assert.notDeepEqual(
        computeAutoOptOverBeat(cine([frame(systole, read, 0.5), frame(diastole, s, 0.9)]), s),
        alone,
      );
    });

    it('converts acquired DR and grey map to the active DR and grey map about DR_PIVOT_DB, keeping steady state invariant', () => {
      const base = settingsWith(-3); // DR 70, clinical
      const transitions: Array<{ label: string; from: Partial<AcquisitionSettings>; to: Partial<AcquisitionSettings> }> = [
        { label: 'clinical -> linear', from: {}, to: { grayMap: 'linear' } },
        { label: 'clinical -> vivid', from: {}, to: { grayMap: 'vivid' } },
        { label: 'clinical -> high-contrast', from: {}, to: { grayMap: 'high-contrast' } },
        { label: 'DR 70 -> DR 30', from: {}, to: { dynamicRangeDb: 30 } },
        { label: 'DR 70 -> DR 40', from: {}, to: { dynamicRangeDb: 40 } },
        { label: 'DR 70 -> DR 90', from: {}, to: { dynamicRangeDb: 90 } },
        {
          label: 'Estándar -> Endocardio (DR 54 high-contrast)',
          from: { dynamicRangeDb: 70, grayMap: 'clinical' },
          to: { dynamicRangeDb: 54, grayMap: 'high-contrast' },
        },
        {
          label: 'Endocardio -> DR 90 linear',
          from: { dynamicRangeDb: 54, grayMap: 'high-contrast' },
          to: { dynamicRangeDb: 90, grayMap: 'linear' },
        },
      ];
      for (const { label, from, to } of transitions) {
        const sFrom = { ...base, ...from };
        const sTo = { ...base, ...to };
        const fromOldCine = computeAutoOptOverBeat(
          cine([frame(systole, sFrom, 0.4), frame(diastole, sFrom, 0.9)]),
          sTo,
        )!;
        const firstAtNew = computeAutoOptOverBeat(
          cine([frame(systole, sTo, 0.4), frame(diastole, sTo, 0.9)]),
          sTo,
        )!;
        // Under very narrow DR (e.g. DR 30) starting at −3 dB, deep bands clip to black and converge on the second
        // press; compare against the converged target on sTo and confirm fromOldCine itself is already a fixed point.
        const sToSettled = apply(sTo, firstAtNew);
        const truthAtNew = computeAutoOptOverBeat(
          cine([frame(systole, sToSettled, 0.4), frame(diastole, sToSettled, 0.9)]),
          sToSettled,
        )!;
        const sApplied = apply(sTo, fromOldCine);
        const confirmFromOld = computeAutoOptOverBeat(
          cine([frame(systole, sApplied, 0.4), frame(diastole, sApplied, 0.9)]),
          sApplied,
        )!;
        assert.ok(
          maxBandDiff(fromOldCine, truthAtNew) <= 1,
          `${label}: switched ${totals(fromOldCine)} vs truth ${totals(truthAtNew)}`,
        );
        assert.ok(
          Math.abs(fromOldCine.gainDb - truthAtNew.gainDb) <= 1,
          `${label}: gain ${fromOldCine.gainDb} vs truth ${truthAtNew.gainDb}`,
        );
        assert.ok(
          maxBandDiff(fromOldCine, confirmFromOld) <= 1,
          `${label}: fixed point ${totals(fromOldCine)} vs confirm ${totals(confirmFromOld)}`,
        );
        // Steady-state invariance: single-frame over-beat matches computeAutoOpt identically
        const single = computeAutoOptOverBeat(cine([frame(diastole, sTo, 0.9)]), sTo)!;
        assert.deepEqual(single, press(diastole, sTo), `${label}: steady-state invariance`);
      }

      // Floor-clip guard: blood clipped at 0 under narrow DR + dark gain must not falsely pull gain down on wide DR + linear
      const darkNarrow = { ...base, dynamicRangeDb: 30, gainDb: -12, grayMap: 'clinical' as const };
      const wideLinear = { ...base, dynamicRangeDb: 90, gainDb: -12, grayMap: 'linear' as const };
      const clippedFrame = frame(diastole, darkNarrow, 0.9);
      assert.equal(bandMedian(clippedFrame.display, diastole, Tissue.Blood, 4), 0, 'fixture blood should be floor-clipped');
      const fromClipped = computeAutoOptOverBeat(cine([clippedFrame]), wideLinear)!;
      const truthWide = press(diastole, wideLinear);
      assert.ok(
        Math.abs(fromClipped.gainDb - truthWide.gainDb) <= 2,
        `floor-clipped DR30 -> DR90 linear: got ${fromClipped.gainDb} vs truth ${truthWide.gainDb}`,
      );
    });

    it('preserves a 6 dB systolic acoustic margin under narrow DR and steep grey maps while leaving DR 70 clinical unchanged', () => {
      assert.equal(AUTO_OPT_MYOCARDIUM_HINT_GREY, 73);
      assert.equal(AUTO_OPT_MYOCARDIUM_MAX_GREY, 127);
      assert.equal(AUTO_OPT_MIN_SYSTOLIC_MARGIN_DB, 6.0);

      // DR 70 clinical already has > 6 dB between grey 73 and grey 97: target is bit-for-bit identical (+0.0 dB)
      const invClinical = inverseGrayMap('clinical');
      const base70 = (invClinical[AUTO_OPT_MYOCARDIUM_GREY]! - 0.5) * 70;
      const floor70 = (invClinical[AUTO_OPT_MYOCARDIUM_HINT_GREY]! - 0.5) * 70 + AUTO_OPT_MIN_SYSTOLIC_MARGIN_DB;
      assert.ok(base70 > floor70, `DR 70 clinical margin must keep base target (${base70} > ${floor70})`);

      // Under narrow DR or steep maps, the margin lifts the target above the naive median so systole (−6 dB) stays
      // above the CAMUS Good p10 dark-myocardium hint grey without greying the cavity
      const mildDia = phantom(-22, 22, 0.4);
      const mildSys = phantom(-28, 22, 0.4);
      const profiles: Array<[string, Partial<AcquisitionSettings>]> = [
        ['DR 30 clinical', { dynamicRangeDb: 30, grayMap: 'clinical' }],
        ['DR 40 clinical', { dynamicRangeDb: 40, grayMap: 'clinical' }],
        ['Endocardio', { dynamicRangeDb: 54, grayMap: 'high-contrast' }],
        ['Vivid', { dynamicRangeDb: 70, grayMap: 'vivid' }],
        ['S-curve', { dynamicRangeDb: 70, grayMap: 's-curve' }],
      ];
      for (const [label, patch] of profiles) {
        const s0 = { ...settingsWith(-3), ...patch };
        const inv = inverseGrayMap(s0.grayMap);
        const dr = s0.dynamicRangeDb;
        const baseDb = (inv[AUTO_OPT_MYOCARDIUM_GREY]! - 0.5) * dr;
        const floorDb = (inv[AUTO_OPT_MYOCARDIUM_HINT_GREY]! - 0.5) * dr + AUTO_OPT_MIN_SYSTOLIC_MARGIN_DB;
        assert.ok(floorDb > baseDb, `${label}: expected systolic margin floor > base`);

        const opt = computeAutoOptOverBeat(cine([frame(mildSys, s0, 0.4), frame(mildDia, s0, 0.9)]), s0)!;
        const sOpt = apply(s0, opt);
        const shownSys = render(mildSys, sOpt);
        const shownDia = render(mildDia, sOpt);
        for (let b = 0; b < 8; b++) {
          const sysMyo = bandMedian(shownSys, mildSys, Tissue.Myocardium, b);
          const diaBlood = bandMedian(shownDia, mildDia, Tissue.Blood, b);
          assert.ok(
            sysMyo >= AUTO_OPT_MYOCARDIUM_HINT_GREY - 3,
            `${label} band ${b}: systolic myocardium ${sysMyo} dropped below hint threshold`,
          );
          assert.ok(
            diaBlood <= AUTO_OPT_BLOOD_CAP_GREY + 2,
            `${label} band ${b}: diastolic blood ${diaBlood} exceeded cap`,
          );
        }
      }
    });
  });
});

describe('Auto-Opt on the rendered normal heart (low tier)', () => {
  const caseDef = loadCaseById('normal-excellent-window');
  const models = buildCaseModels(caseDef, baseInput().patient);
  const median = (v: number[]): number => v.sort((a, b) => a - b)[v.length >> 1]!;

  for (const view of ['a4c', 'plax'] as const) {
    it(`${view}: one press from −12 or +8 dB gives dark cavities and CAMUS-range walls, and a second press keeps it`, () => {
      const probe = controlThroughCrux(getViewTarget(view), models.heart, models.thorax, null);
      const results: AutoOptResult[] = [];
      for (const g0 of [-12, 8]) {
        const inp = baseInput({ probe });
        inp.settings = { ...inp.settings, gainDb: g0 };
        const core = new SimulatorCore(caseDef, inp);
        const rr = core.models.tables.rrS;
        const beat = (): void => {
          for (let k = 0; k < 12; k++) core.step(rr / 12);
        };
        beat();
        const first = core.request({ kind: 'autoOpt' });
        assert.ok(first?.kind === 'autoOpt');
        core.setInput({ ...inp, settings: { ...inp.settings, gainDb: first.gainDb, tgcDb: first.tgcDb } });
        // the second press comes 5 frames later, at another phase of the cycle
        for (let k = 0; k < 5; k++) core.step(rr / 12);
        const second = core.request({ kind: 'autoOpt' });
        assert.ok(second?.kind === 'autoOpt');
        assert.ok(maxBandDiff(second, first) <= 1, `${view} from ${g0}: ${totals(second)} vs ${totals(first)}`);
        results.push(first);

        const display = (core as unknown as { display: Uint8ClampedArray }).display;
        const f = core.lastFrame!;
        const blood: number[] = [];
        const myo: number[] = [];
        for (let li = Math.floor(f.spec.lines * 0.1); li < Math.floor(f.spec.lines * 0.9); li++) {
          for (let si = 0; si < f.spec.samples; si++) {
            const i = li * f.spec.samples + si;
            if (f.tissue[i] === Tissue.Blood) blood.push(display[i]!);
            else if (f.tissue[i] === Tissue.Myocardium) myo.push(display[i]!);
          }
        }
        assert.ok(median(blood) <= 60, `${view} from ${g0}: cavity ${median(blood)}`);
        const m = median(myo);
        assert.ok(m >= 73 && m <= 127, `${view} from ${g0}: myocardium ${m} outside CAMUS Good p10-p90`);
      }
      assert.ok(maxBandDiff(results[0]!, results[1]!) <= 2, `${totals(results[0]!)} vs ${totals(results[1]!)}`);
    });
  }

  it('behind a rib: reads the lit heart only, and keeps the console when almost nothing is lit', () => {
    // the A4C preset slid 1.5 cm up: read with the rib shadow, one press asked +7 dB (1 cm toward the sternum too, 74 %
    // in shadow) and +8 dB (88 %), and the lit cavity greyed to 0.31; the lit heart alone asks +1 dB
    const press = (du: number): AutoOptResult => {
      const inp = baseInput();
      const core = new SimulatorCore(caseDef, inp);
      try {
        core.step(0.02);
        const res = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
        assert.ok(res?.kind === 'canonicalControl');
        core.setInput({ ...inp, probe: { ...res.control, v: res.control.v + 1.5, u: res.control.u + du } });
        const rr = core.models.tables.rrS;
        for (let k = 0; k < 24; k++) core.step(rr / 12);
        const o = core.request({ kind: 'autoOpt' });
        assert.ok(o?.kind === 'autoOpt');
        return { gainDb: o.gainDb, tgcDb: o.tgcDb };
      } finally {
        core.dispose();
      }
    };
    const partial = press(-1);
    assert.ok(partial.gainDb <= 3, `gain ${partial.gainDb}`);
    const dflt = baseInput().settings;
    assert.deepEqual(press(0), { gainDb: dflt.gainDb, tgcDb: dflt.tgcDb });
  });

  it('suprasternal arch: almost no heart in the sector, one press keeps the gain and TGC', () => {
    const probe = controlThroughCrux(getViewTarget('suprasternal-arch'), models.heart, models.thorax, null);
    const inp = baseInput({ probe });
    const core = new SimulatorCore(caseDef, inp);
    const rr = core.models.tables.rrS;
    for (let k = 0; k < 12; k++) core.step(rr / 12);
    const o = core.request({ kind: 'autoOpt' });
    assert.ok(o?.kind === 'autoOpt');
    assert.deepEqual({ gainDb: o.gainDb, tgcDb: o.tgcDb }, { gainDb: inp.settings.gainDb, tgcDb: inp.settings.tgcDb });
  });

  it('a4c: Auto-Opt pressed right after switching grayMap or DR (while frozen) lands on the active map target', () => {
    const probe = controlThroughCrux(getViewTarget('a4c'), models.heart, models.thorax, null);
    for (const [label, patch] of [
      ['clinical -> linear', { grayMap: 'linear' as const }],
      ['clinical -> vivid', { grayMap: 'vivid' as const }],
      ['DR 70 -> DR 40', { dynamicRangeDb: 40 }],
      ['Endocardio', { dynamicRangeDb: 54, grayMap: 'high-contrast' as const }],
    ] as const) {
      const inp = baseInput({ probe });
      const core = new SimulatorCore(caseDef, inp);
      try {
        const rr = core.models.tables.rrS;
        for (let k = 0; k < 12; k++) core.step(rr / 12);
        // Freeze and switch grayMap / DR without acquiring new frames, then press Auto-Opt
        const switched = { ...inp.settings, ...patch };
        core.setInput({ ...inp, frozen: true, settings: switched });
        const fromOldCine = core.request({ kind: 'autoOpt' });
        assert.ok(fromOldCine?.kind === 'autoOpt');
        // Unfreeze with the Auto-Opt gain/TGC and acquire a full beat on the new map; a second press must agree
        const applied = { ...switched, gainDb: fromOldCine.gainDb, tgcDb: fromOldCine.tgcDb };
        core.setInput({ ...inp, frozen: false, settings: applied });
        for (let k = 0; k < 12; k++) core.step(rr / 12);
        const second = core.request({ kind: 'autoOpt' });
        assert.ok(second?.kind === 'autoOpt');
        assert.ok(
          Math.abs(second.gainDb - fromOldCine.gainDb) <= 1 && maxBandDiff(second, fromOldCine) <= 2,
          `${label}: first ${totals(fromOldCine)} vs second ${totals(second)}`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('a4c: Auto-Opt under narrow DR and steep grey maps avoids systolic under-gain and over-gain across the beat', () => {
    const probe = controlThroughCrux(getViewTarget('a4c'), models.heart, models.thorax, null);
    const endo = BMODE_IMAGE_PRESETS.find((p) => p.id === 'endocardium')!.patch;
    for (const [label, patch] of [
      ['DR 30 clinical', { dynamicRangeDb: 30 }],
      ['DR 40 clinical', { dynamicRangeDb: 40 }],
      ['Endocardio', endo],
      ['Vivid', { grayMap: 'vivid' as const }],
      ['S-curve', { grayMap: 's-curve' as const }],
    ] as const) {
      const inp = baseInput({ probe });
      const s0 = { ...inp.settings, ...patch };
      const core = new SimulatorCore(caseDef, { ...inp, settings: s0 });
      try {
        const rr = core.models.tables.rrS;
        for (let k = 0; k < 12; k++) core.step(rr / 12);
        const opt = core.request({ kind: 'autoOpt' });
        assert.ok(opt?.kind === 'autoOpt');
        core.setInput({ ...inp, settings: { ...s0, gainDb: opt.gainDb, tgcDb: opt.tgcDb } });
        for (let k = 0; k < 12; k++) {
          core.step(rr / 12);
          const v = core.lastView;
          if (!v) continue;
          assert.ok(
            !(v.darkMyocardium && v.components.gain < 0.7),
            `${label} step ${k}: unexpected systolic Ganancia insuficiente (gain=${v.components.gain})`,
          );
          assert.ok(
            !(v.overgain && v.components.gain < 0.7),
            `${label} step ${k}: unexpected overgain (gain=${v.components.gain})`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });
});

describe('Auto-Opt convergence with interpolated TGC in HIGH tier', () => {
  const caseDef = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(caseDef, REST_PATIENT);
  const renderer = new ProceduralSliceRenderer();

  it('is idempotent on a 2nd press and invariant to stepped TGC across HIGH-tier views', () => {
    const steppedTgc = [-6, 6, -6, 6, -6, 6, -6, 6];
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.0));
    for (const viewId of ['a4c', 'a5c', 'psax-av', 'psax-mv'] as const) {
      const probe = canonicalControl(getViewTarget(viewId), heart, thorax);
      const bm = beamFrameFromPose(poseFromControl(thorax, probe), 1);
      const sFlat: AcquisitionSettings = { ...DEFAULT_ACQUISITION, gainDb: 0, tgcDb: [0, 0, 0, 0, 0, 0, 0, 0] };
      const sStepped: AcquisitionSettings = { ...sFlat, tgcDb: [...steppedTgc] };
      const spec = polarSpecFor(sFlat, 'high');
      const polar = allocPolarFrame(spec);
      renderer.render(
        { heart, heartPose: hp, thorax, physics: scenePhysicsFor(caseDef, sFlat, { bloodFrame: 0 }) },
        bm,
        spec,
        0.0,
        polar,
      );
      const evalPress = (s: AcquisitionSettings): AutoOptResult => {
        const disp = new Uint8ClampedArray(spec.lines * spec.samples);
        applyConsole(polar, s, { prev: null, gpuHistory: false, frameIndex: 0, seed: caseDef.seed }, disp);
        return computeAutoOpt(disp, polar.tissue, spec, s);
      };

      const first = evalPress(sFlat);
      const second = evalPress(apply(sFlat, first));
      assert.ok(
        Math.abs(second.gainDb - first.gainDb) <= 1 && maxBandDiff(second, first) <= 1,
        `${viewId} HIGH 2nd press drifted: first=${first.gainDb}/${first.tgcDb} second=${second.gainDb}/${second.tgcDb}`,
      );

      const fromStepped = evalPress(sStepped);
      const secondFromStepped = evalPress(apply(sStepped, fromStepped));
      assert.ok(
        Math.abs(secondFromStepped.gainDb - fromStepped.gainDb) <= 1 &&
          maxBandDiff(secondFromStepped, fromStepped) <= 1,
        `${viewId} HIGH stepped 2nd press drifted: ${totals(secondFromStepped)} vs ${totals(fromStepped)}`,
      );
      // Compare voted bands (where myocardium is present, so TGC is actively solved rather than preserved from input)
      const myoPerBand = new Uint32Array(8);
      const lStart = Math.floor(spec.lines * 0.08);
      const lEnd = Math.max(lStart + 1, Math.ceil(spec.lines * 0.92));
      for (let li = lStart; li < lEnd; li++) {
        for (let si = 0; si < spec.samples; si++) {
          if (polar.tissue[li * spec.samples + si] === Tissue.Myocardium) {
            const b = Math.round(((si + 0.5) / spec.samples) * 7);
            myoPerBand[b]!++;
          }
        }
      }
      for (let b = 0; b < 8; b++) {
        if (myoPerBand[b]! < 24) continue;
        const tFlat = first.gainDb + first.tgcDb[b]!;
        const tStep = fromStepped.gainDb + fromStepped.tgcDb[b]!;
        assert.ok(
          Math.abs(tStep - tFlat) <= 1,
          `${viewId} HIGH band ${b}: stepped start (${tStep} dB) diverged from flat start (${tFlat} dB)`,
        );
      }
    }
  });

  it('a4c HIGH beat: 2nd Auto-Opt press after stepped TGC converges within 1 dB over a full beat', () => {
    const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const s0: AcquisitionSettings = {
      ...DEFAULT_ACQUISITION,
      gainDb: -4,
      tgcDb: [-6, 6, -6, 6, -6, 6, -6, 6],
    };
    const spec = polarSpecFor(s0, 'high');
    const rrS = tables.rrS;
    const framesPerBeat = 6;
    const polarBeat = Array.from({ length: framesPerBeat }, (_, k) => {
      const phase = k / framesPerBeat;
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const bm = beamFrameFromPose(poseFromControl(thorax, probe), 1);
      const polar = allocPolarFrame(spec);
      renderer.render(
        { heart, heartPose: hp, thorax, physics: scenePhysicsFor(caseDef, s0, { bloodFrame: k }) },
        bm,
        spec,
        phase,
        polar,
      );
      return { polar, phase };
    });

    const buildCine = (settings: AcquisitionSettings) => {
      const frames: AutoOptCineFrame[] = polarBeat.map(({ polar }, k) => {
        const display = new Uint8ClampedArray(spec.lines * spec.samples);
        applyConsole(polar, settings, { prev: null, gpuHistory: false, frameIndex: k, seed: caseDef.seed }, display);
        return {
          display,
          structure: polar.structure,
          spec,
          timeS: (k * rrS) / framesPerBeat,
          rrS,
          acquisition: { settings, probe },
        };
      });
      return {
        length: frames.length,
        select: (offset: number) => frames[frames.length - 1 + offset],
      };
    };

    const first = computeAutoOptOverBeat(buildCine(s0), s0)!;
    assert.ok(first);
    const s1 = apply(s0, first);
    const second = computeAutoOptOverBeat(buildCine(s1), s1)!;
    assert.ok(second);
    assert.ok(
      Math.abs(second.gainDb - first.gainDb) <= 1 && maxBandDiff(second, first) <= 1,
      `a4c HIGH over-beat 2nd press drifted: first=${first.gainDb}/${first.tgcDb} second=${second.gainDb}/${second.tgcDb}`,
    );
  });
});

describe('Auto-Opt clipping recovery (0/255) and unvoted TGC clamping', () => {
  it('clamps extreme unvoted TGC bands to ±AUTO_OPT_TGC_LIMIT_DB while preserving bands already inside ±6 dB', () => {
    const p = phantom(-20, 20, 0.8, [0, 7]); // bands 0 and 7 have zero myocardium samples
    const s = settingsWith(0, [-15, 0, 0, 0, 0, 0, 0, 15]);
    const o = press(p, s);
    assert.equal(o.tgcDb[0], -AUTO_OPT_TGC_LIMIT_DB, 'unvoted -15 dB clamped to -6 dB');
    assert.equal(o.tgcDb[7], AUTO_OPT_TGC_LIMIT_DB, 'unvoted +15 dB clamped to +6 dB');

    const sMild = settingsWith(0, [-4, 0, 0, 0, 0, 0, 0, 4]);
    const oMild = press(p, sMild);
    assert.equal(oMild.tgcDb[0], -4, 'unvoted -4 dB within ±6 dB is preserved');
    assert.equal(oMild.tgcDb[7], 4, 'unvoted +4 dB within ±6 dB is preserved');
  });

  it('recovers in one press from extreme low and high gain under narrow DR 30 without false floor-clip capping', () => {
    const caseDef = loadCaseById('normal-excellent-window');
    const models = buildCaseModels(caseDef, REST_PATIENT);
    const probe = controlThroughCrux(getViewTarget('a4c'), models.heart, models.thorax, null);
    for (const g0 of [-30, -20, 20] as const) {
      const inp = baseInput({ probe });
      inp.settings = { ...inp.settings, dynamicRangeDb: 30, gainDb: g0 };
      const core = new SimulatorCore(caseDef, inp);
      try {
        const rr = core.models.tables.rrS;
        for (let k = 0; k < 12; k++) core.step(rr / 12);
        const opt = core.request({ kind: 'autoOpt' });
        assert.ok(opt?.kind === 'autoOpt');
        core.setInput({ ...inp, settings: { ...inp.settings, gainDb: opt.gainDb, tgcDb: opt.tgcDb } });
        let badHints = 0;
        for (let k = 0; k < 20; k++) {
          core.step(rr / 20);
          const v = core.lastView;
          if (v && (v.darkMyocardium || v.overgain) && v.components.gain < 0.7) badHints++;
        }
        assert.equal(badHints, 0, `DR30 gain=${g0} -> opt gain=${opt.gainDb} left ${badHints}/20 bad gain hints`);
      } finally {
        core.dispose();
      }
    }
  });

  it('uses p05 tail estimation when both myocardium and blood clip at 255', () => {
    // Non-saturated p05 while both medians saturate at 255: first press pulls blood below overgain (<= 74) and unclips myocardium
    const pPartial = phantom(-16, 12, 0.3);
    const sWhite = { ...settingsWith(24), dynamicRangeDb: 30 };
    const shownPartial = render(pPartial, sWhite);
    assert.equal(bandMedian(shownPartial, pPartial, Tissue.Myocardium, 2), 255, 'myocardium clipped at 255');
    assert.equal(bandMedian(shownPartial, pPartial, Tissue.Blood, 2), 255, 'blood clipped at 255');
    const optPartial = computeAutoOpt(shownPartial, pPartial.tissue, SPEC, sWhite);
    const sAfter1 = apply(sWhite, optPartial);
    const afterPartial = render(pPartial, sAfter1);
    assert.ok(bandMedian(afterPartial, pPartial, Tissue.Myocardium, 2) < 255, 'first press unclips myocardium');
    assert.ok(
      bandMedian(afterPartial, pPartial, Tissue.Blood, 2) <= 74,
      `first press pulls blood below overgain fence (got ${bandMedian(afterPartial, pPartial, Tissue.Blood, 2)})`,
    );
    const afterPartial2 = render(pPartial, apply(sAfter1, computeAutoOpt(afterPartial, pPartial.tissue, SPEC, sAfter1)));
    assert.ok(
      bandMedian(afterPartial2, pPartial, Tissue.Blood, 2) <= AUTO_OPT_BLOOD_CAP_GREY + 2,
      'second press settles blood at cap',
    );

    // Total whiteout (even p05 clipped at 255): still drops gain aggressively by an extra tail step
    const pFull = phantom(-10, 12, 0.3);
    const shownFull = render(pFull, sWhite);
    const optFull = computeAutoOpt(shownFull, pFull.tissue, SPEC, sWhite);
    const afterFull = render(pFull, apply(sWhite, optFull));
    assert.ok(optFull.gainDb <= -9, `expected aggressive pull-down from +24 dB, got ${optFull.gainDb}`);
    assert.ok(bandMedian(afterFull, pFull, Tissue.Blood, 2) < 90, 'total whiteout unclips blood on first press');
  });
});
