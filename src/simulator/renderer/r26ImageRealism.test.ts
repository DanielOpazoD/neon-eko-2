import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { CHORD_SEGMENTS } from '@/simulator/anatomy/chordae';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue, TISSUE_PROPS } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  CLUTTER_ARC_THI_GAIN,
  CLUTTER_HAZE_THI_CAP,
  CLUTTER_THI_NEAR_SCALE,
  HETERO_DB_LIVER,
  LIVER_FINE_DB,
  LIVER_FINE_FREQ,
  LUNG_CLUTTER_DECAY_CM,
  lungClutterDecay,
  MYO_DISARRAY_IB_FULL,
  MYO_DISARRAY_IB_MIN,
  MYO_SHEET_NORM_SCALE,
  MYO_SHEET_TANG_SCALE,
  myoDisarrayGain,
  pleuralReverberation,
  REVERB_DIFFUSE,
  REVERB_DIFFUSE_DECAY_CM,
  REVERB_GAIN,
  RINGDOWN_CM,
  RINGDOWN_GAIN,
  RINGDOWN_PERIOD_CM,
  transducerRingdown,
} from './acoustic/acoustics';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_CONSOLE_FRAG } from './gpu/glslImage';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN, GLSL_PASS_B_MAIN } from './gpu/glslPasses';
import {
  applyConsole,
  CLINICAL_GREY_CURVE,
  createConsoleState,
  MIRROR_BASE_LEVEL,
  vividGrayCurve,
} from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  return sorted[Math.min(sorted.length - 1, Math.floor(p * (sorted.length - 1)))]!;
}

function renderView(
  caseId: string,
  viewId: Parameters<typeof getViewTarget>[0],
  phase: number,
  grayMap: 'clinical' | 'vivid',
  withoutChordae = false,
) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const heartPose = withoutChordae
    ? { ...hp, valves: { ...hp.valves, chordae: new Float64Array(0) } }
    : hp;
  const bm = beamFrameFromPose(
    poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)),
    1,
  );
  const acq = { ...DEFAULT_ACQUISITION, grayMap, persistence: 0 };
  const spec = polarSpecFor(acq, 'high');
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render(
    { heart, heartPose, thorax, physics: scenePhysicsFor(c, acq) },
    bm,
    spec,
    phase,
    frame,
  );
  const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, acq, createConsoleState(c.seed), u8);
  return { frame, u8, spec };
}

describe('R26 Group 1: 2D Image Realism & Liver Texture (#1, #2, #3a)', () => {
  it('#1 reduces far-field lung diffuse haze & mirror baseline while refining vivid highlight shoulder', () => {
    assert.equal(REVERB_DIFFUSE, 0.19);
    assert.equal(REVERB_DIFFUSE_DECAY_CM, 1.15);
    assert.equal(REVERB_GAIN, 0.9);
    assert.equal(LUNG_CLUTTER_DECAY_CM, 2.5);
    assert.equal(MIRROR_BASE_LEVEL, 0.08);
    assert.equal(CLINICAL_GREY_CURVE, 3.5);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.REVERB_DIFFUSE, REVERB_DIFFUSE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.LUNG_CLUTTER_DECAY_CM, LUNG_CLUTTER_DECAY_CM);

    // Diffuse lung haze (coherence = 0) drops > 10 dB at 3 cm past pleura vs pre-R26 (0.35 / 1.5 cm),
    // while specular A-line bands (coherence = 1 at 1st repeat d = entry) remain strong.
    const diffuse3 = pleuralReverberation(9, 6, 0.5, 0.7, 0, 3.0);
    const oldDiffuse3 = 0.35 * Math.exp(-3 / 1.5) * 0.7 * 0.5 * Math.exp(-0.23 * 0.5 * 3.0 * 3);
    const dropDb = 20 * Math.log10(diffuse3 / oldDiffuse3);
    assert.ok(dropDb < -10, `expected > 10 dB diffuse lung haze reduction at 3 cm, got ${dropDb.toFixed(1)} dB`);
    const aLine1 = pleuralReverberation(12, 6, 0.5, 0.7, 1, 3.0);
    const aLineDiffuse = pleuralReverberation(12, 6, 0.5, 0.7, 0, 3.0);
    assert.ok(aLine1 > aLineDiffuse * 8, 'A-line band must remain strongly distinct above diffuse lung haze');

    // Depth-past-lung-entry clutter decay is mirrored to GLSL and decays monotonically with depth & steering
    assert.ok(Math.abs(lungClutterDecay(6, 6, 0.8) - 0.8) < 1e-12);
    assert.ok(lungClutterDecay(8.5, 6, 0.8) < lungClutterDecay(6, 6, 0.8) * 0.4);
    assert.ok(lungClutterDecay(11, 6, 0.8) < lungClutterDecay(8.5, 6, 0.8) * 0.4);
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: lungClutterDecay/);
    assert.match(GLSL_PASS_B_MAIN, /lungClutterDecay\(r,\s*lungEntryR,\s*steerG\)/);

    // Vivid curve: dark charcoal toe, softened highlight shoulder above y = 0.62, synced with GLSL_CONSOLE_FRAG
    assert.equal(vividGrayCurve(0), 0);
    assert.equal(vividGrayCurve(1), 1);
    assert.ok(Math.abs(vividGrayCurve(0.25) - 0.0625) < 1e-12, 'vivid charcoal toe must stay y^2 for y <= 0.26');
    assert.ok(vividGrayCurve(0.75) < 0.80, `vivid(0.75)=${vividGrayCurve(0.75)} must soften old 0.844 shoulder`);
    assert.ok(vividGrayCurve(0.85) < 0.87, `vivid(0.85)=${vividGrayCurve(0.85)} must preserve highlight headroom`);
    assert.match(GLSL_CONSOLE_FRAG, /g\s*=\s*vtoe\s*\+\s*\(g\s*-\s*vtoe\)\s*\*\s*vw;/);

    // Normal PLAX septum vivid drops from flat-white 190/224 into structured ~155–175
    const plax = renderView('normal-excellent-window', 'plax', 0.0, 'vivid');
    const septVals: number[] = [];
    for (let i = 0; i < plax.u8.length; i++) {
      if (plax.frame.structure[i] === Structure.LvWallSeptal) septVals.push(plax.u8[i]!);
    }
    septVals.sort((a, b) => a - b);
    const septP50 = percentile(septVals, 0.5);
    const septP90 = percentile(septVals, 0.9);
    assert.ok(septP50 >= 150 && septP50 <= 175, `PLAX vivid septum p50=${septP50} outside [150, 175]`);
    assert.ok(septP90 <= 205, `PLAX vivid septum p90=${septP90} should stay below flat-white 205`);

    // HOCM PLAX septum vivid drops from clipped 221/242 into textured ~185–210 without white-clipping
    const hocm = renderView('hocm-sam', 'plax', 0.0, 'vivid');
    const hocmSept: number[] = [];
    for (let i = 0; i < hocm.u8.length; i++) {
      if (hocm.frame.structure[i] === Structure.LvWallSeptal) hocmSept.push(hocm.u8[i]!);
    }
    hocmSept.sort((a, b) => a - b);
    const hP50 = percentile(hocmSept, 0.5);
    const hP90 = percentile(hocmSept, 0.9);
    const hP99 = percentile(hocmSept, 0.99);
    assert.ok(hP50 >= 185 && hP50 <= 210, `HOCM PLAX vivid septum p50=${hP50} outside [185, 210]`);
    assert.ok(hP90 <= 228 && hP99 <= 238, `HOCM PLAX vivid septum highlights clipped: p90=${hP90}, p99=${hP99}`);
  });

  it('#2 delivers myocardial laminar anisotropy, HOCM patchy disarray, central A2/P2 chordae, and concentric ringdown arcs', () => {
    // Laminar fiber-sheet anisotropy constants & shader parity
    assert.equal(MYO_SHEET_TANG_SCALE, 0.55);
    assert.equal(MYO_SHEET_NORM_SCALE, 1.55);
    assert.match(GLSL_PASS_A_MAIN, /MYO_SHEET_TANG_SCALE/);
    assert.match(GLSL_PASS_A_MAIN, /MYO_SHEET_NORM_SCALE/);
    assert.match(GLSL_PASS_A_SIDE_MAIN, /MYO_SHEET_TANG_SCALE/);

    // PLAX septum shows laminar fiber-sheet anisotropy: transmural (axial) gradient > tangential (lateral) gradient
    const plax = renderView('normal-excellent-window', 'plax', 0.0, 'vivid');
    const { lines, samples } = plax.spec;
    let axGrad = 0;
    let latGrad = 0;
    let gradN = 0;
    for (let li = 1; li < lines - 1; li++) {
      for (let si = 1; si < samples - 1; si++) {
        const i = li * samples + si;
        if (plax.frame.structure[i] !== Structure.LvWallSeptal) continue;
        if (
          plax.frame.structure[i - 1] !== Structure.LvWallSeptal ||
          plax.frame.structure[i + 1] !== Structure.LvWallSeptal ||
          plax.frame.structure[(li - 1) * samples + si] !== Structure.LvWallSeptal ||
          plax.frame.structure[(li + 1) * samples + si] !== Structure.LvWallSeptal
        ) {
          continue;
        }
        axGrad += Math.abs(plax.u8[i + 1]! - plax.u8[i - 1]!);
        latGrad += Math.abs(plax.u8[(li + 1) * samples + si]! - plax.u8[(li - 1) * samples + si]!);
        gradN++;
      }
    }
    assert.ok(gradN > 500, `expected >500 interior PLAX septum samples, got ${gradN}`);
    const anisoRatio = axGrad / Math.max(1e-6, latGrad);
    assert.ok(
      anisoRatio > 1.25,
      `expected laminar transmural/tangential gradient ratio > 1.25 in PLAX septum, got ${anisoRatio.toFixed(2)}`,
    );

    // HOCM patchy disarray helper: exact identity <= 1.5 dB, C1 smooth ramp over 1.5 -> 3.0 dB, full patchy + mid-wall emphasis >= 3.0 dB
    assert.equal(myoDisarrayGain(1.0, 0.2, 0.5), 1.0);
    assert.equal(myoDisarrayGain(1.0, 0.9, 0.5), 1.0);
    assert.equal(myoDisarrayGain(MYO_DISARRAY_IB_MIN, 0.8, 0.5), MYO_DISARRAY_IB_MIN);
    const justAbove = myoDisarrayGain(MYO_DISARRAY_IB_MIN + 1e-4, 0.85, 0.5);
    assert.ok(
      Math.abs(justAbove - (MYO_DISARRAY_IB_MIN + 1e-4)) < 1e-5,
      `myoDisarrayGain must ramp smoothly at 1.5 dB without a jump: got ${justAbove}`,
    );
    const midRamp = 0.5 * (MYO_DISARRAY_IB_MIN + MYO_DISARRAY_IB_FULL);
    const midRampLow = myoDisarrayGain(midRamp, 0.2, 0.5);
    const midRampHigh = myoDisarrayGain(midRamp, 0.85, 0.5);
    assert.ok(midRampHigh > midRamp && midRampLow < midRamp, 'smooth ramp at 2.25 dB should modulate smoothly around myoIb');
    const hocmIb = Math.pow(10, 6 / 20);
    const lowPatch = myoDisarrayGain(hocmIb, 0.2, 0.5);
    const highPatch = myoDisarrayGain(hocmIb, 0.85, 0.5);
    const epiPatch = myoDisarrayGain(hocmIb, 0.6, 0.0);
    const midPatch = myoDisarrayGain(hocmIb, 0.6, 0.5);
    assert.ok(highPatch > lowPatch * 1.45, `HOCM disarray patch contrast too weak: ${highPatch} vs ${lowPatch}`);
    assert.ok(midPatch > epiPatch * 1.15, `HOCM mid-wall emphasis missing: mid=${midPatch} vs epi=${epiPatch}`);
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: myoDisarrayGain/);

    // Normal CAMUS A4C clinical myocardium median stays cleanly inside [73, 127]
    const a4cClin = renderView('normal-excellent-window', 'a4c', 0.0, 'clinical');
    const a4cMyo: number[] = [];
    for (let i = 0; i < a4cClin.u8.length; i++) {
      if (a4cClin.frame.tissue[i] === Tissue.Myocardium) a4cMyo.push(a4cClin.u8[i]!);
    }
    a4cMyo.sort((a, b) => a - b);
    const a4cP50 = percentile(a4cMyo, 0.5);
    assert.ok(a4cP50 >= 73 && a4cP50 <= 127, `normal A4C clinical myo p50=${a4cP50} outside CAMUS [73, 127]`);

    // The same collagen scatters strongly broadside and weakly along the fibre.
    assert.equal(CHORD_SEGMENTS, 19);
    assert.equal(TISSUE_PROPS[Tissue.Chordae]!.reflect, 0.48);
    assert.equal(TISSUE_PROPS[Tissue.Chordae]!.specular, 0.72);
    for (const pass of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.match(pass, /cordOccupancy\(s\.sdf, h, ne, lens\)/);
      assert.match(pass, /cordAngularGain\(nb, h, RX_K_CM\)/);
    }

    const plaxChord: number[] = [];
    let plaxPap = 0;
    for (let i = 0; i < plax.u8.length; i++) {
      if (plax.frame.structure[i] === Structure.Chordae) plaxChord.push(plax.u8[i]!);
      if (plax.frame.structure[i] === Structure.PapillaryMuscle) plaxPap++;
    }
    plaxChord.sort((a, b) => a - b);
    assert.ok(plaxChord.length >= 10, `expected >= 10 central chordae hits in PLAX ED, got ${plaxChord.length}`);
    assert.ok(percentile(plaxChord, 0.5) >= 150, `PLAX vivid chordae p50=${percentile(plaxChord, 0.5)} too dim`);
    assert.equal(plaxPap, 0, 'PLAX ED must keep 0 papillary muscle hits');

    const a4cVivid = renderView('normal-excellent-window', 'a4c', 0.0, 'vivid');
    const background = renderView('normal-excellent-window', 'a4c', 0.0, 'vivid', true);
    const a4cChord: number[] = [];
    let a4cPap = 0;
    for (let i = 0; i < a4cVivid.u8.length; i++) {
      if (a4cVivid.frame.structure[i] === Structure.Chordae) a4cChord.push(a4cVivid.u8[i]! - background.u8[i]!);
      if (a4cVivid.frame.structure[i] === Structure.PapillaryMuscle) a4cPap++;
    }
    a4cChord.sort((a, b) => a - b);
    assert.ok(a4cChord.length >= 12, `expected >= 12 chordae hits in A4C ED, got ${a4cChord.length}`);
    // The old bright median came from isolated through-plane crossings.
    // Subtract the matched frame to exclude echoes of the nearby leaflet.
    // PLAX remains the positive control. R119 checks connectivity after the PSF.
    assert.ok(a4cChord.at(-1)! < 25, `A4C vivid chord contrast=${a4cChord.at(-1)}`);
    assert.equal(a4cPap, 0, 'A4C ED must keep 0 papillary muscle hits');

    // Concentric near-field transducer ringdown arcs & THI near-field clutter balance
    assert.equal(RINGDOWN_CM, 0.95);
    assert.ok(RINGDOWN_GAIN >= 0.14 && RINGDOWN_GAIN <= 0.16);
    assert.equal(CLUTTER_THI_NEAR_SCALE, 0.38);
    assert.equal(CLUTTER_ARC_THI_GAIN, 0.11);
    assert.equal(CLUTTER_HAZE_THI_CAP, 0.55);
    assert.equal(transducerRingdown(-0.1), 0);
    assert.equal(transducerRingdown(RINGDOWN_CM), 0);
    assert.equal(transducerRingdown(1.2), 0);
    const arc1 = transducerRingdown(RINGDOWN_PERIOD_CM);
    const trough1 = transducerRingdown(0.5 * RINGDOWN_PERIOD_CM);
    const arc2 = transducerRingdown(2 * RINGDOWN_PERIOD_CM);
    const trough2 = transducerRingdown(1.5 * RINGDOWN_PERIOD_CM);
    assert.ok(arc1 > trough1 * 1.4, `1st ringdown arc (${arc1}) must stand above trough (${trough1})`);
    assert.ok(arc2 > trough2 * 1.3, `2nd ringdown arc (${arc2}) must stand above trough (${trough2})`);
    assert.ok(arc1 > arc2 && transducerRingdown(0) > arc1, 'ringdown arcs must damp exponentially with depth');
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: transducerRingdown/);
    assert.match(GLSL_PASS_B_MAIN, /transducerRingdown\(r\)/);
  });

  it('#3a removes liver coherent polka-dot spikes and yields fine double-scale parenchymal texture', () => {
    assert.equal(HETERO_DB_LIVER, 6.5);
    assert.equal(LIVER_FINE_FREQ, 4.5);
    assert.equal(LIVER_FINE_DB, 6);
    assert.doesNotMatch(
      GLSL_PASS_A_MAIN,
      /s\.tissue\s*==\s*T_MYO\s*\|\|\s*s\.tissue\s*==\s*T_MUSCLE\s*\|\|\s*s\.tissue\s*==\s*T_LIVER/,
    );
    assert.match(GLSL_PASS_A_MAIN, /tissue\s*==\s*T_LIVER[\s\S]*?LIVER_FINE_FREQ/);
    assert.match(GLSL_PASS_A_SIDE_MAIN, /tissue\s*==\s*T_LIVER[\s\S]*?LIVER_FINE_FREQ/);

    for (const [viewId, maxSpread] of [
      ['subcostal-ivc', 68],
      ['subcostal-4c', 55],
    ] as const) {
      const { frame, u8, spec } = renderView('normal-excellent-window', viewId, 0.0, 'vivid');
      const liverVals: number[] = [];
      for (let i = 0; i < u8.length; i++) {
        if (frame.tissue[i] === Tissue.Liver) liverVals.push(u8[i]!);
      }
      assert.ok(liverVals.length > 5000, `${viewId}: expected > 5000 liver samples, got ${liverVals.length}`);
      liverVals.sort((a, b) => a - b);
      const p50 = percentile(liverVals, 0.5);
      const p99 = percentile(liverVals, 0.99);
      assert.ok(
        p99 - p50 <= maxSpread,
        `${viewId}: liver vivid p99 - p50 = ${p99 - p50} (p50=${p50}, p99=${p99}) exceeds ${maxSpread}`,
      );

      // Local polka-dot check: zero isolated bright spikes > local 5x5 liver mean + 55, and < 0.5% > +45
      let interiorN = 0;
      let spikes45 = 0;
      let spikes55 = 0;
      for (let li = 2; li < spec.lines - 2; li++) {
        for (let si = 2; si < spec.samples - 2; si++) {
          const i = li * spec.samples + si;
          if (frame.tissue[i] !== Tissue.Liver) continue;
          let sum = 0;
          let cnt = 0;
          for (let dl = -2; dl <= 2; dl++) {
            for (let ds = -2; ds <= 2; ds++) {
              const j = (li + dl) * spec.samples + (si + ds);
              if (frame.tissue[j] === Tissue.Liver) {
                sum += u8[j]!;
                cnt++;
              }
            }
          }
          if (cnt < 20) continue;
          interiorN++;
          const diff = u8[i]! - sum / cnt;
          if (diff > 45) spikes45++;
          if (diff > 55) spikes55++;
        }
      }
      assert.ok(interiorN > 4000, `${viewId}: expected > 4000 interior liver samples, got ${interiorN}`);
      assert.equal(spikes55, 0, `${viewId}: found ${spikes55} isolated >+55 polka-dot spikes in liver`);
      assert.ok(
        spikes45 / interiorN < 0.005,
        `${viewId}: excessive local >+45 spikes in liver (${spikes45}/${interiorN})`,
      );
    }
  });
});
