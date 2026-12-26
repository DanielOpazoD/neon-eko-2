import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  lvMyoFineDb,
  MYO_DISARRAY_IB_FULL,
  MYO_DISARRAY_IB_MIN,
  MYO_FINE_DB,
  MYO_FINE_FREQ,
  MYO_FINE_OFFSET,
  RINGDOWN_EDGE_TAPER,
  RINGDOWN_THI_SCALE,
  ringdownMod,
  transducerRingdown,
} from './acoustic/acoustics';
import { COLE_HARMONIC_AXIAL_STRETCH } from './acoustic/colePsf';
import {
  axialFwhmMm,
  HARMONIC_AXIAL_STRETCH,
  lateralFwhmMm,
  PSF_AXIAL_SCALE,
} from './acoustic/psf';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN, GLSL_PASS_B_MAIN } from './gpu/glslPasses';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

describe('R53 · Next-Gen B-Mode Acoustics (THI Diffraction Balance, LV Fine Laminar Octave, Apodized Ring-Down)', () => {
  it('balances THI axial/lateral PSF diffraction, syncs COLE_HARMONIC_AXIAL_STRETCH, and preserves fundamental PSF bit-for-bit', () => {
    // Fundamental PSF stays bit-identical across all depths and frequencies (calibrate:psf invariant)
    const axFund = axialFwhmMm(2.5, false);
    assert.ok(Math.abs(axFund - 0.77 * PSF_AXIAL_SCALE) < 1e-12, `Fundamental axial FWHM shifted: ${axFund}`);
    const axThi = axialFwhmMm(2.5, true);
    assert.ok(Math.abs(axThi / axFund - HARMONIC_AXIAL_STRETCH) < 1e-12);
    assert.equal(COLE_HARMONIC_AXIAL_STRETCH, HARMONIC_AXIAL_STRETCH);

    // THI lateral beam remains cleanly narrower than fundamental (0.8x) at every depth [2..18 cm]
    // while tighter wideband THI axial pulse (HARMONIC_AXIAL_STRETCH = 1.04) lifts lateral/axial speckle anisotropy toward CAMUS
    for (const rCm of [2, 4, 6, 8, 10, 12, 14, 18]) {
      const latFund = lateralFwhmMm(rCm, 9, 2.5, false);
      const latThi = lateralFwhmMm(rCm, 9, 2.5, true);
      assert.ok(
        Math.abs(latThi / latFund - 0.8) < 1e-12,
        `THI lateral FWHM (${latThi.toFixed(3)} mm) must preserve 0.8x harmonic narrowing at r=${rCm} cm`,
      );
    }
    assert.ok(HARMONIC_AXIAL_STRETCH > 1.0 && HARMONIC_AXIAL_STRETCH <= 1.06);
  });

  it('tapers lvMyoFineDb to zero under hypertrophic disarray and mirrors lvMyoFineDb + ringdownMod 1:1 in GLSL', () => {
    // 1) Normal & concentric LVH receive full zero-mean fine myocardial octave; HOCM disarray tapers to 0
    assert.equal(lvMyoFineDb(1.0), MYO_FINE_DB);
    assert.equal(lvMyoFineDb(MYO_DISARRAY_IB_MIN), MYO_FINE_DB);
    const mid = lvMyoFineDb(0.5 * (MYO_DISARRAY_IB_MIN + MYO_DISARRAY_IB_FULL));
    assert.ok(mid > 0 && mid < MYO_FINE_DB, `Expected smooth taper at midpoint, got ${mid}`);
    assert.equal(lvMyoFineDb(MYO_DISARRAY_IB_FULL), 0);
    assert.equal(lvMyoFineDb(2.5), 0);

    // 2) THI suppression, lateral edge apodization, and out-of-range lateralFrac clamping
    assert.equal(ringdownMod(0, 0), 1);
    assert.equal(ringdownMod(1, 0), RINGDOWN_THI_SCALE);
    assert.ok(Math.abs(ringdownMod(0, 1) - (1 - RINGDOWN_EDGE_TAPER)) < 1e-12);
    assert.ok(Math.abs(ringdownMod(1, -1) - RINGDOWN_THI_SCALE * (1 - RINGDOWN_EDGE_TAPER)) < 1e-12);
    assert.equal(ringdownMod(1, 2.5), ringdownMod(1, 1.0), 'lateralFrac > 1 must clamp cleanly');
    assert.equal(ringdownMod(0, -3.0), ringdownMod(0, 1.0), 'lateralFrac < -1 must clamp cleanly');
    assert.ok(
      transducerRingdown(0.24) * ringdownMod(1, 0.9) < transducerRingdown(0.24) * ringdownMod(0, 0),
      'THI edge ring-down must be cleanly suppressed relative to fundamental apex center',
    );

    // 3) Exact GLSL constants & mirrored function wiring (and RvWall/TricuspidAnnulus strictly excluded from isLvMyo)
    for (const sym of [
      'MYO_FINE_FREQ',
      'MYO_FINE_DB',
      'MYO_FINE_OFFSET',
      'RINGDOWN_THI_SCALE',
      'RINGDOWN_EDGE_TAPER',
    ]) {
      assert.ok(sym in ACOUSTIC_GLSL_CONSTANTS, `ACOUSTIC_GLSL_CONSTANTS missing ${sym}`);
    }
    assert.equal(MYO_FINE_OFFSET.length, 3);
    assert.ok(MYO_FINE_FREQ > 3.0);
    assert.ok(Structure.RvWall > Structure.LvApex && Structure.TricuspidAnnulus > Structure.LvApex);
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: lvMyoFineDb/);
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: ringdownMod/);
    assert.match(GLSL_PASS_A_MAIN, /lvMyoFineDb\(MYO_IB\)/);
    assert.match(GLSL_PASS_A_SIDE_MAIN, /lvMyoFineDb\(MYO_IB\)/);
    assert.match(GLSL_PASS_B_MAIN, /transducerRingdown\(r\)\s*\*\s*ringdownMod\(HARM,\s*latFrac\)/);
  });

  it('preserves CAMUS-calibrated contrast, clean blood cavities, and non-stacking HOCM texture in HIGH tier', () => {
    const render = (caseId: string) => {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.0));
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('a4c')!, heart, thorax)),
        1,
      );
      const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
      const spec = polarSpecFor(acq, 'high');
      const frame = allocPolarFrame(spec);
      new ProceduralSliceRenderer().render(
        { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) },
        bm,
        spec,
        0.0,
        frame,
      );
      const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, acq, createConsoleState(c.seed), u8);
      return { frame, u8 };
    };
    const pct = (a: number[], q: number) => {
      const s = [...a].sort((x, y) => x - y);
      return s[Math.floor(q * (s.length - 1))] ?? 0;
    };

    const norm = render('normal-excellent-window');
    const lv: number[] = [];
    const myo: number[] = [];
    const sec: number[] = [];
    for (let i = 0; i < norm.u8.length; i++) {
      if (norm.u8[i]! > 4) sec.push(norm.u8[i]!);
      if (norm.frame.structure[i] === Structure.LvCavity) lv.push(norm.u8[i]!);
      if (norm.frame.structure[i]! >= Structure.LvWallSeptal && norm.frame.structure[i]! <= Structure.LvApex) {
        myo.push(norm.u8[i]!);
      }
    }
    const lvP50 = pct(lv, 0.5);
    const myoP50 = pct(myo, 0.5);
    const p99 = pct(sec, 0.99);
    const myoMean = myo.reduce((a, b) => a + b, 0) / myo.length;
    const myoStd = Math.sqrt(myo.reduce((a, v) => a + (v - myoMean) ** 2, 0) / myo.length);

    assert.ok(lvP50 <= 56, `Normal A4C ED LV cavity median=${lvP50} expected <= 56`);
    assert.ok(myoP50 >= 85 && myoP50 <= 125, `Normal A4C ED myo median=${myoP50} expected in [85, 125]`);
    assert.ok(myoP50 - lvP50 >= 42, `Normal A4C ED myo-LV contrast=${myoP50 - lvP50} expected >= 42`);
    assert.ok(p99 >= 175 && p99 <= 245, `Normal A4C ED p99=${p99} expected in [175, 245]`);
    assert.ok(myoStd >= 23, `Normal A4C ED laminar myoStd=${myoStd.toFixed(1)} expected >= 23`);

    // HOCM disarray stays bounded (lvMyoFineDb tapers to 0 so septum never saturates or carves dark holes)
    const hocm = render('hocm-sam');
    const hocmMyo: number[] = [];
    const hocmLv: number[] = [];
    for (let i = 0; i < hocm.u8.length; i++) {
      const s = hocm.frame.structure[i]!;
      if (s >= Structure.LvWallSeptal && s <= Structure.LvApex) {
        hocmMyo.push(hocm.u8[i]!);
      } else if (s === Structure.LvCavity) {
        hocmLv.push(hocm.u8[i]!);
      }
    }
    const hocmP50 = pct(hocmMyo, 0.5);
    const hocmLvP50 = pct(hocmLv, 0.5);
    // Wave 20 lowered the anechoic LV blood floor (~45 → 14), and Wave 26 removed the periodic cos(6·az)
    // −2 mm apical septal trough (restoring true HOCM septal thickness and +0.7 dB upstream attenuation,
    // shifting median 95 → 92 while keeping strong myo-LV contrast ~+78 gray).
    assert.ok(hocmP50 >= 88 && hocmP50 <= 165, `HOCM A4C ED myo median=${hocmP50} expected in [88, 165]`);
    assert.ok(hocmLvP50 <= 30, `HOCM A4C ED LV cavity median=${hocmLvP50} expected <= 30`);
    assert.ok(hocmP50 - hocmLvP50 >= 65, `HOCM A4C ED myo-LV contrast=${hocmP50 - hocmLvP50} expected >= 65`);
  });
});
