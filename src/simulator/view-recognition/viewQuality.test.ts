import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { makeDifficultWindowTestCase } from '@/cases/testFixtures';
import { baseInput } from '@/simulator/core/baseInput';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { bmodeEchoGain } from '@/simulator/renderer/acoustic/acousticOutput';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { dot, normalize, radToDeg, sub, v3 } from '@/core/vec3';
import { heartDirToTorso } from '@/simulator/anatomy/heartModel';
import {
  beamFrameFromPose,
  manipulateProbe,
  nudgedControl,
  poseFromControl,
  steerSectorInPlane,
  stepProbe,
  type BeamFrame,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { getViewTarget, VIEW_TARGETS } from '@/simulator/windows/viewDefinitions';
import { canonicalBeam, canonicalControl } from '@/simulator/windows/viewTargets';
import { explainAnalysis } from '@/education/causes';
import {
  amplificationShortfallDb,
  analyzeView,
  echoWeakeningPowerDb,
  expectedTransmission,
  gainHint,
  litAtDefaultSector,
  poseHints,
  powerDbText,
  windowFromSkin,
} from './viewQuality';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { Structure, Tissue, type TissueSample } from '@/simulator/anatomy/tissue';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, polarSpecFor } from '@/simulator/renderer/types';

describe('View recognition & canonical window classification', () => {
  it('classifies canonical acoustic skin coordinates into parasternal, apical, subcostal and suprasternal windows', () => {
    assert.equal(windowFromSkin(2.5, 0.5), 'parasternal');
    assert.equal(windowFromSkin(3.7, -4.8), 'parasternal');
    assert.equal(windowFromSkin(6.5, -5.8), 'apical');
    assert.equal(windowFromSkin(8.0, -3.0), 'apical');
    assert.equal(windowFromSkin(0.0, -9.0), 'subcostal');
    assert.equal(windowFromSkin(0.0, 11.0), 'suprasternal');
    assert.equal(windowFromSkin(-6.0, 5.0), 'none');
  });

  it('recognizes canonical TTE views with high clinical quality scores', () => {
    const caseDef = loadCaseById('normal-excellent-window');
    const inp = baseInput();
    inp.rendererBackend = 'procedural';
    inp.quality = 'low';
    const core = new SimulatorCore(caseDef, inp);

    // Core canonical transthoracic views spanning all 3 main acoustic windows
    const viewsToVerify = ['plax', 'psax-mv', 'psax-pm', 'a4c', 'a2c', 'a3c', 'subcostal-4c'];
    for (const viewId of viewsToVerify) {
      const target = getViewTarget(viewId);
      const ctrl = canonicalControl(target, core.models.heart, core.models.thorax);
      const midDepth = Math.round(
        (target.recommendedDepthRangeCm[0] + target.recommendedDepthRangeCm[1]) / 2,
      );
      core.setInput({
        ...inp,
        probe: ctrl,
        settings: { ...inp.settings, depthCm: midDepth },
      });
      // Advance >= 0.5s simulated time so throttled view analysis runs fresh on the new pose
      for (let i = 0; i < 6; i++) core.step(0.1);
      const analysis = core.lastView;
      assert.ok(analysis, `Expected ViewAnalysis for ${viewId}`);
      assert.equal(
        analysis.bestViewId,
        viewId,
        `Canonical pose for ${viewId} was misclassified as ${analysis.bestViewId} (score ${analysis.score})`,
      );
      assert.ok(
        analysis.score >= 70,
        `Expected high quality score (>=70) for canonical ${viewId}, got ${analysis.score}`,
      );
    }

    core.dispose();
  });

  it('distinguishes the focused Rodero RV in pulmonary hypertension from the apical outflow views', async () => {
    const input = baseInput({ anatomy: 'rodero', rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    input.settings = { ...input.settings, depthCm: 20, sectorDeg: 80 };
    const core = new SimulatorCore(loadCaseById('pulmonary-hypertension-rv'), input, {
      fetchAsset: async path => Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer,
    });
    try {
      await core.roderoReady();
      for (const viewId of ['rv-focused', 'a5c', 'a3c']) {
        const preset = core.request({ kind: 'canonicalControl', viewId });
        assert.ok(preset?.kind === 'canonicalControl');
        core.setInput({ ...input, probe: preset.control });
        for (let i = 0; i < 18; i++) {
          core.step(1 / 15);
          if (i >= 5) assert.equal(core.lastView?.bestViewId, viewId);
        }
      }
    } finally {
      core.dispose();
    }
  });

  it('distinguishes the RV-centred plane in systolic septal hypertrophy from a standard A4C', () => {
    const input = baseInput({ anatomy: 'analytic', rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    input.settings = { ...input.settings, depthCm: 20, sectorDeg: 80 };
    const core = new SimulatorCore(loadCaseById('hocm-sam'), input);
    try {
      for (const viewId of ['rv-focused', 'a4c', 'a5c']) {
        const preset = core.request({ kind: 'canonicalControl', viewId });
        assert.ok(preset?.kind === 'canonicalControl');
        core.setInput({ ...input, probe: preset.control });
        for (let i = 0; i < 24; i++) {
          core.step(1 / 15);
          if (i >= 5) assert.equal(core.lastView?.bestViewId, viewId);
        }
      }
    } finally {
      core.dispose();
    }
  });

  it('separates diffuse chest-wall habitus attenuation from focal rib/lung/calcium shadowing across difficult and subcostal views', () => {
    // Pure unit check on expectedTransmission
    const base = expectedTransmission(8, 2.5, true);
    const habitus = expectedTransmission(8, 2.5, true, 0.7, 3.4);
    assert.ok(habitus < base * 0.5, 'habitus chest-wall attenuation should lower the diffuse shadow baseline');
    assert.equal(expectedTransmission(8, 2.5, true, 0, 3.4), base);

    // 1. HFrEF subcostal-ivc (clear liver acoustic window, zero rib/lung) must not misclassify ivc/hepatic-vein as shadowed
    const hfref = loadCaseById('hfref-severe-mr');
    const inp = baseInput();
    inp.rendererBackend = 'procedural';
    inp.quality = 'low';
    const hfCore = new SimulatorCore(hfref, inp);
    try {
      const vt = getViewTarget('subcostal-ivc');
      const ctrl = canonicalControl(vt, hfCore.models.heart, hfCore.models.thorax);
      const midDepth = Math.round(
        (vt.recommendedDepthRangeCm[0] + vt.recommendedDepthRangeCm[1]) / 2,
      );
      hfCore.setInput({ ...inp, probe: ctrl, settings: { ...inp.settings, depthCm: midDepth } });
      for (let i = 0; i < 6; i++) hfCore.step(0.1);
      const a = hfCore.lastView!;
      assert.equal(a.bestViewId, 'subcostal-ivc');
      assert.ok(a.score >= 75, `Expected HFrEF subcostal-ivc score >= 75, got ${a.score}`);
      assert.ok(
        a.visibleLandmarks.includes('ivc') && a.visibleLandmarks.includes('hepatic-vein'),
        `Expected ivc and hepatic-vein visible on clear liver window, missing=${a.missingLandmarks.join(',')}`,
      );
    } finally {
      hfCore.dispose();
    }

    // 2. Difficult-window quality targets (PLAX & A4C >= 55) are achievable in expiration + left-lateral,
    //    while genuine focal lung/rib shadowing (PSAX-PM) is still flagged with high shadowFraction
    const diff = makeDifficultWindowTestCase();
    const diffCore = new SimulatorCore(diff, inp);
    try {
      for (const viewId of ['plax', 'a4c'] as const) {
        const vt = getViewTarget(viewId);
        const ctrl = canonicalControl(vt, diffCore.models.heart, diffCore.models.thorax);
        const midDepth = Math.round(
          (vt.recommendedDepthRangeCm[0] + vt.recommendedDepthRangeCm[1]) / 2,
        );
        diffCore.setInput({
          ...inp,
          probe: ctrl,
          settings: { ...inp.settings, depthCm: midDepth, frequencyMHz: 2.0 },
        });
        for (let i = 0; i < 6; i++) diffCore.step(0.1);
        const a = diffCore.lastView!;
        assert.equal(a.bestViewId, viewId);
        assert.ok(
          a.score >= 55,
          `Difficult-window ${viewId} should reach quality target >= 55, got ${a.score}`,
        );
      }
      const pmVt = getViewTarget('psax-pm');
      const pmCtrl = canonicalControl(pmVt, diffCore.models.heart, diffCore.models.thorax);
      diffCore.setInput({
        ...inp,
        probe: pmCtrl,
        settings: { ...inp.settings, depthCm: 15 },
      });
      for (let i = 0; i < 6; i++) diffCore.step(0.1);
      assert.ok(
        diffCore.lastView!.shadowFraction > 0.5,
        `Focal rib/lung-shadowed difficult-window psax-pm must still report high shadowFraction, got ${diffCore.lastView!.shadowFraction}`,
      );
    } finally {
      diffCore.dispose();
    }
  });

  it('names the transmit power in the gain hint only when it weakened the echo, and keeps the gain hints at full power', () => {
    const over = 'Exceso de ganancia: la sangre se aclara hacia el gris del miocardio. Baja la ganancia o ajusta TGC.';
    const under = 'Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.';
    // full power, or no power at all (older presets and sessions): nothing recorded, the hints read as before
    const { powerDb: _absent, ...older } = DEFAULT_ACQUISITION;
    for (const s of [{ ...DEFAULT_ACQUISITION, powerDb: 0 }, older]) {
      const power = echoWeakeningPowerDb(s);
      assert.equal(power, null);
      assert.equal(gainHint(true, false, power), over);
      assert.equal(gainHint(true, true, power), over);
      assert.equal(gainHint(false, true, power), under);
    }
    // a saved report's analysis records no power either
    assert.equal(gainHint(false, true, undefined), under);
    // a lowered power that weakened the echo: a dark myocardium names it, a bright cavity alone stays too much gain
    const low = { ...DEFAULT_ACQUISITION, powerDb: -10 };
    assert.ok(bmodeEchoGain(low) < 1);
    const power = echoWeakeningPowerDb(low);
    assert.equal(power, -10);
    assert.match(
      gainHint(false, true, power),
      /^Potencia reducida \(−10 dB\): .*Sube primero la ganancia o la TGC \(ALARA\); si sigue cerca del ruido, sube la potencia\.$/,
    );
    assert.match(gainHint(true, true, power), /^Potencia reducida \(−10 dB\): .*Sube la potencia y luego baja la ganancia\.$/);
    assert.equal(gainHint(true, false, power), over);
    // the console's power as the slider prints it, with the prose's decimal comma; clamped like the transmitter takes it
    assert.equal(powerDbText(-6), '−6 dB');
    assert.equal(powerDbText(-6.5), '−6,5 dB');
    assert.equal(powerDbText(0), '0 dB');
    assert.equal(echoWeakeningPowerDb({ ...DEFAULT_ACQUISITION, powerDb: -40 }), -20);
    assert.equal(echoWeakeningPowerDb({ ...DEFAULT_ACQUISITION, powerDb: 3 }), null);
  });

  it('names the power only when its echo loss is a meaningful part of a dark image, beside the gain and the TGC', () => {
    // the default console: harmonics, so a cut of N dB takes 2N dB off the echo; gain −3 dB, TGC flat
    const s = (over: Partial<typeof DEFAULT_ACQUISITION>) => ({
      ...DEFAULT_ACQUISITION,
      tgcDb: [...DEFAULT_ACQUISITION.tgcDb],
      ...over,
    });
    const lossDb = (x: typeof DEFAULT_ACQUISITION) => -20 * Math.log10(bmodeEchoGain(x));
    // how far gain and TGC sit below 0 dB, over the depth
    assert.equal(amplificationShortfallDb(s({})), 3);
    assert.equal(amplificationShortfallDb(s({ gainDb: 6, tgcDb: Array(8).fill(-12) })), 6);
    assert.equal(amplificationShortfallDb(s({ gainDb: 10, tgcDb: Array(8).fill(-12) })), 2);
    assert.equal(amplificationShortfallDb(s({ gainDb: 0 })), 0);
    // far bands down 8 dB: none over the near 3/7 of the depth, 4 dB over the ramp's 1/7, 8 over the last 3/7
    assert.ok(Math.abs(amplificationShortfallDb(s({ gainDb: 0, tgcDb: [0, 0, 0, 0, -8, -8, -8, -8] })) - 4) < 0.05);
    // The finding: a 1 dB cut (2 dB of echo) beside a −20 or −12 dB gain, or a TGC at −12 under a +6 gain, was named
    // as the cause of the dark image although the gain explains it; the echo was weaker, but trivially
    for (const over of [{ gainDb: -20 }, { gainDb: -12 }, { gainDb: 6, tgcDb: Array(8).fill(-12) }]) {
      const trivial = s({ ...over, powerDb: -1 });
      assert.ok(bmodeEchoGain(trivial) < 1, 'the cut does weaken the echo');
      assert.equal(echoWeakeningPowerDb(trivial), null, JSON.stringify(over));
    }
    // 3 dB of echo at least: a fundamental image names −3 dB and not −2 dB, at a gain that falls short of nothing
    const fundamental = (powerDb: number) => s({ harmonics: false, gainDb: 6, powerDb });
    assert.equal(echoWeakeningPowerDb(fundamental(-2)), null);
    assert.equal(echoWeakeningPowerDb(fundamental(-3)), -3);
    // and comparable to the gain and TGC shortfall, at least half of it: beside a −20 dB gain, 12 dB of echo (−6 dB)
    // is named, 8 dB (−4 dB) is not
    assert.equal(lossDb(s({ gainDb: -20, powerDb: -6 })).toFixed(6), '12.000000');
    assert.equal(echoWeakeningPowerDb(s({ gainDb: -20, powerDb: -6 })), -6);
    assert.equal(echoWeakeningPowerDb(s({ gainDb: -20, powerDb: -4 })), null);
    assert.equal(echoWeakeningPowerDb(s({ gainDb: 6, tgcDb: Array(8).fill(-12), powerDb: -3 })), -3);
    // at the default gain a 2 dB cut is already 4 dB of echo, more than the gain's 3 dB shortfall
    assert.equal(echoWeakeningPowerDb(s({ powerDb: -2 })), -2);
    // the hint follows: a trivial cut leaves the gain's word for word
    assert.equal(
      gainHint(false, true, echoWeakeningPowerDb(s({ gainDb: -20, powerDb: -1 }))),
      'Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.',
    );
  });

  it('names the TGC when its bands over the LV were lowered at least as far as the gain sits below the default', () => {
    const under = 'Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.';
    const tgc = 'Miocardio oscuro: la TGC está bajada a esa profundidad. Sube esas bandas o pulsa Reset en TGC.';
    const s = (gainDb: number) => ({ ...DEFAULT_ACQUISITION, gainDb });
    assert.equal(gainHint(false, true, null, '2d', s(-3), -8), tgc);
    assert.equal(gainHint(false, true, null, '2d', s(-3), 0), under);
    assert.equal(gainHint(false, true, null, '2d', s(-3), -2), under);
    // the gain 12 dB down and the TGC 4: the gain is the larger cut
    assert.equal(gainHint(false, true, null, '2d', s(-15), -4), under);
    assert.equal(gainHint(false, true, null, '2d', s(-9), -6), tgc);
    // the power and the frequency keep their place; a saved analysis without the TGC reads as before
    assert.match(gainHint(false, true, -10, '2d', s(-3), -8), /^Potencia reducida/);
    assert.match(gainHint(false, true, null, '2d', { ...s(-3), frequencyMHz: 3.5 }, -8), /^Miocardio oscuro: a 3,5 MHz/);
    assert.equal(gainHint(false, true, null, '2d', s(-3)), under);
    // the TGC bands and their «Reset» are on the 2D console only
    for (const modality of ['color', 'pw', 'm-mode'] as const) assert.equal(gainHint(false, true, null, modality, s(-3), -8), under);
    assert.equal(gainHint(false, true, null, undefined, s(-3), -8), tgc);
  });

  it('names «Potencia 2D» in PW, TDI and CW, where the Doppler beam has a power of its own', () => {
    const over = 'Exceso de ganancia: la sangre se aclara hacia el gris del miocardio. Baja la ganancia o ajusta TGC.';
    const under = 'Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.';
    for (const modality of ['pw', 'tdi', 'cw'] as const) {
      // the slider and the HUD say «Potencia 2D» / «Pot 2D»: raising «Potencia Doppler» does nothing for the walls
      assert.equal(
        gainHint(false, true, -10, modality),
        'Potencia 2D reducida (−10 dB): el miocardio se ve oscuro. Sube primero la ganancia o la TGC (ALARA); si sigue cerca del ruido, sube la potencia 2D.',
      );
      assert.equal(
        gainHint(true, true, -10, modality),
        'Potencia 2D reducida (−10 dB): el eco del miocardio está cerca del ruido y la ganancia aclara la sangre hacia el gris del miocardio. Sube la potencia 2D y luego baja la ganancia.',
      );
    }
    // one «Potencia» drives 2D, M-mode and colour: the words are those of before
    for (const modality of ['2d', 'm-mode', 'cmm', 'color', undefined] as const) {
      assert.equal(
        gainHint(false, true, -10, modality),
        'Potencia reducida (−10 dB): el miocardio se ve oscuro. Sube primero la ganancia o la TGC (ALARA); si sigue cerca del ruido, sube la potencia.',
      );
      assert.equal(
        gainHint(true, true, -10, modality),
        'Potencia reducida (−10 dB): el eco del miocardio está cerca del ruido y la ganancia aclara la sangre hacia el gris del miocardio. Sube la potencia y luego baja la ganancia.',
      );
    }
    // at full power the hints are the gain's, word for word, in every modality
    for (const modality of ['2d', 'm-mode', 'cmm', 'color', 'pw', 'tdi', 'cw', undefined] as const) {
      assert.equal(gainHint(true, false, null, modality), over);
      assert.equal(gainHint(true, true, null, modality), over);
      assert.equal(gainHint(false, true, null, modality), under);
      assert.equal(gainHint(true, false, -10, modality), over);
      // explicit noiseLimitedPower routes to reduced-power-with-noise wording even when darkMyocardium is false
      const twoD = modality === 'pw' || modality === 'tdi' || modality === 'cw' ? ' 2D' : '';
      assert.equal(
        gainHint(false, false, -10, modality, undefined, undefined, true),
        `Potencia${twoD} reducida (−10 dB): el eco del miocardio está cerca del ruido y la ganancia aclara la sangre hacia el gris del miocardio. Sube la potencia${twoD} y luego baja la ganancia.`,
      );
      assert.equal(
        gainHint(true, false, -10, modality, undefined, undefined, true),
        `Potencia${twoD} reducida (−10 dB): el eco del miocardio está cerca del ruido y la ganancia aclara la sangre hacia el gris del miocardio. Sube la potencia${twoD} y luego baja la ganancia.`,
      );
    }
  });

  it('recognizes a papillary short axis across the beat in a dilated ventricle with aortic regurgitation', () => {
    const inp = baseInput({ rendererBackend: 'procedural', quality: 'low', needStructure: true });
    const core = new SimulatorCore(loadCaseById('aortic-regurgitation-severe'), inp);
    try {
      const probe = canonicalControl(getViewTarget('psax-pm'), core.models.heart, core.models.thorax);
      core.setInput({ ...inp, probe });
      for (let frame = 0; frame < 24; frame++) {
        core.step(0.05);
        const analysis = core.lastView!;
        assert.equal(analysis.bestViewId, 'psax-pm');
        assert.ok(analysis.visibleLandmarks.includes('pap-al') || analysis.visibleLandmarks.includes('pap-pm'));
      }
    } finally {
      core.dispose();
    }
  });
});

describe('Pose hints', () => {
  it('a slide up or down speaks of another intercostal space only between the ribs', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    let between = 0,
      elsewhere = 0;
    for (const viewId of ['plax', 'a4c', 'subcostal-4c', 'subcostal-ivc', 'suprasternal-arch']) {
      const view = getViewTarget(viewId);
      const preset = canonicalControl(view, heart, thorax);
      for (const dv of [2, -2]) {
        const slides = poseHints(view, heart, thorax, { ...preset, v: preset.v + dv }, 12, 12, 2).filter((h) =>
          /^Desliza .* hacia (la cabeza|los pies)/.test(h),
        );
        for (const h of slides) {
          const intercostal = view.window === 'parasternal' || view.window === 'apical';
          assert.equal(h.includes('(otro espacio intercostal)'), intercostal, `${viewId} ${dv}: ${h}`);
          if (intercostal) between++;
          else elsewhere++;
        }
      }
    }
    // both kinds were suggested: 4 slides between the ribs, 5 subcostal and suprasternal
    assert.ok(between >= 4 && elsewhere >= 4, `${between} / ${elsewhere}`);
  });

  it('a slide toward the patient’s right names the sternum only between the ribs', () => {
    // below the xiphoid the sternum is cranial and at the notch caudal: «hacia el esternón» sent the learner up or down
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    for (const viewId of ['plax', 'a4c', 'subcostal-4c', 'subcostal-ivc', 'suprasternal-arch']) {
      const view = getViewTarget(viewId);
      const preset = canonicalControl(view, heart, thorax);
      const hints = poseHints(view, heart, thorax, { ...preset, u: preset.u + 2 }, 12, 12, 2);
      const slide = hints.find((h) => /^Desliza [\d.]+ cm hacia (el esternón|la derecha del paciente)\.$/.test(h));
      const betweenRibs = view.window === 'parasternal' || view.window === 'apical';
      assert.ok(slide?.endsWith(betweenRibs ? 'hacia el esternón.' : 'hacia la derecha del paciente.'), `${viewId}: ${hints}`);
    }
  });

  it('a rotate or rock hint carries the key that makes that move', () => {
    // E turns +3° (clockwise), Q −3°; Alt+→ rocks +3° (toward the marker), Alt+← −3°
    let rocks = 0;
    for (const id of ['normal-excellent-window', 'hocm-sam', 'mitral-stenosis-severe']) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      for (const view of VIEW_TARGETS) {
        const preset = canonicalControl(view, heart, thorax);
        for (const off of [12, -12]) {
          const turned = poseHints(view, heart, thorax, nudgedControl(preset, 0, off), 12, 12, 0);
          const rot = turned.find((h) => h.startsWith('Rota '));
          assert.equal(rot, `Rota 10° en sentido ${off > 0 ? 'antihorario (Q)' : 'horario (E)'}.`, `${id} ${view.id} ${off}: ${turned}`);
          const rocked = manipulateProbe(preset, { ...preset, rockDeg: preset.rockDeg + off });
          for (const h of poseHints(view, heart, thorax, rocked, 12, 12, 2).filter((x) => x.startsWith('Rockea '))) {
            rocks++;
            assert.match(h, /^Rockea \d+° (hacia el lado del marcador \(Alt\+→\)|en contra del marcador \(Alt\+←\))\.$/, h);
          }
        }
      }
    }
    assert.ok(rocks > 0, 'no rock hint was suggested');
  });

  it('a tilt hint names where the beam sweeps, as each view is taught, with its key, and never the marker', () => {
    // Tilt turns the beam about the marker axis: «hacia el marcador/arriba» named a sweep that does not exist, and from
    // PLAX «arriba» swept toward the feet. Each view's word must be the sign of the measured sweep along its axis
    for (const id of ['normal-excellent-window', 'hocm-sam', 'mitral-stenosis-severe']) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      const H = (x: number, y: number, z: number) => heartDirToTorso(heart.frame, v3(x, y, z));
      for (const view of VIEW_TARGETS) {
        const preset = canonicalControl(view, heart, thorax);
        for (const off of [12, -12]) {
          const c = nudgedControl(preset, off, 0);
          const hint = poseHints(view, heart, thorax, c, 12, 0, 0).find((h) => h.startsWith('Abanica el haz'));
          assert.ok(hint, `${id} ${view.id} ${off}: no tilt hint`);
          assert.doesNotMatch(hint, /marcador/);
          const [, deg, word, key] = /^Abanica el haz (\d+)° hacia (.+) \(Alt\+(↑|↓)\)\.$/.exec(hint) ?? [];
          assert.ok(deg && word && key, hint);
          // the suggested tilt undoes the offset, and the key is the one that tilts that way (Alt+↑ is +tilt)
          const d = Number(deg) * (key === '↑' ? 1 : -1);
          assert.equal(Math.sign(d), -Math.sign(off), hint);
          const from = beamFrameFromPose(poseFromControl(thorax, c)).forward;
          const s = sub(beamFrameFromPose(poseFromControl(thorax, nudgedControl(c, d, 0))).forward, from);
          const [along, plus, minus]: [number, string, string] = view.id.startsWith('psax')
            ? [dot(s, H(0, 0, 1)), 'el ápex', 'la base']
            : ['a4c', 'a5c', 'rv-focused', 'subcostal-4c'].includes(view.id)
              ? [dot(s, H(0, 1, 0)), 'anterior', 'posterior']
              : ['a2c', 'a3c'].includes(view.id)
                ? [dot(s, H(1, 0, 0)), 'la pared lateral', 'el septo']
                : view.id === 'plax'
                  ? [dot(s, v3(-1, -1, 0)), 'la cadera derecha', 'el hombro izquierdo']
                  : [s.x, 'la izquierda del paciente', 'la derecha del paciente'];
          // the named axis carries most of the sweep, so the word is the beam's way and not a rounding of it
          assert.ok(Math.abs(along) / Math.hypot(s.x, s.y, s.z) > 0.6, `${id} ${view.id}: ${along}`);
          assert.equal(word, along > 0 ? plus : minus, `${id} ${view.id} ${off}: ${hint}`);
          // as taught: Alt+↑ sweeps PLAX to the RV inflow, the short axes to the base, A4C anterior to the outflow
          const taught: Record<string, string> = { plax: 'la cadera derecha', 'psax-mv': 'la base', a4c: 'anterior' };
          if (taught[view.id] && key === '↑') assert.equal(word, taught[view.id], `${id} ${view.id}`);
        }
      }
    }
  });

  it('guided from the PLAX to a short axis, a tilt names no base or apex that the sweep does not reach', () => {
    // at the PLAX pose 0.00-0.01 of the tilt sweep lies on the LV axis: the same key read «hacia el ápex» in 9 cases and
    // «hacia la base» in 1, under the static «abanica hacia la base»
    let tilts = 0;
    for (const { id } of CASE_INPUTS) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      const plax = canonicalControl(getViewTarget('plax'), heart, thorax);
      for (const viewId of ['psax-av', 'psax-mv', 'psax-pm']) {
        const hint = poseHints(getViewTarget(viewId), heart, thorax, plax, 30, 0, 0).find((h) =>
          h.startsWith('Abanica el haz'),
        );
        if (!hint) continue;
        tilts++;
        assert.doesNotMatch(hint, /el ápex|la base/, `${id} ${viewId}`);
        const [, deg, word, key] = /^Abanica el haz (\d+)° hacia (.+) \(Alt\+(↑|↓)\)\.$/.exec(hint) ?? [];
        assert.ok(deg && word && key, hint);
        const d = Number(deg) * (key === '↑' ? 1 : -1);
        const from = beamFrameFromPose(poseFromControl(thorax, plax)).forward;
        const s = sub(beamFrameFromPose(poseFromControl(thorax, nudgedControl(plax, d, 0))).forward, from);
        // the word is the sign of the sweep along an axis that carries more than half of it
        const words: [number, string, string][] = [
          [dot(s, v3(-Math.SQRT1_2, -Math.SQRT1_2, 0)), 'la cadera derecha', 'el hombro izquierdo'],
          [s.x, 'la izquierda del paciente', 'la derecha del paciente'],
          [s.y, 'la cabeza', 'los pies'],
          [s.z, 'anterior', 'posterior'],
        ];
        const match = words.find(([, plus, minus]) => word === plus || word === minus);
        assert.ok(match, hint);
        assert.ok(Math.abs(match[0]) / Math.hypot(s.x, s.y, s.z) > 0.5, `${id} ${viewId}: ${hint}`);
        assert.equal(word, match[0] > 0 ? match[1] : match[2], `${id} ${viewId}: ${hint}`);
      }
    }
    assert.ok(tilts >= 5, `only ${tilts} tilt hints`);
  });
});

describe('Pose hint gate', () => {
  const CASES = ['normal-excellent-window', 'hocm-sam', 'mitral-stenosis-severe'];
  const isMove = (h: string) => /^(Rota|Abanica|Rockea|Desliza)/.test(h);
  it('keeps hinting until the plane is within 5°, with a tilt that undoes the offset', () => {
    // at 8° the tutor went quiet on planes that still lost their landmarks (PSAX-PM tilted 7° lost both papillaries)
    for (const id of CASES) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      for (const view of VIEW_TARGETS) {
        const preset = canonicalControl(view, heart, thorax);
        for (const off of [6, -6]) {
          const c = nudgedControl(preset, off, 0);
          const tilt = poseHints(view, heart, thorax, c, 6, 0, 0).find((h) => h.startsWith('Abanica el haz'));
          const [, key] = /\(Alt\+(↑|↓)\)/.exec(tilt ?? '') ?? [];
          assert.equal(key, off > 0 ? '↓' : '↑', `${id} ${view.id} ${off}: ${tilt}`);
          assert.deepEqual(poseHints(view, heart, thorax, c, 4.9, 0, 0), [], `${id} ${view.id} ${off}`);
        }
      }
    }
  });

  it('stays silent at the app’s own poses: the steered A4C, the tilted A5C and the LA-focused planes', () => {
    for (const id of CASES) {
      const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
      const core = new SimulatorCore(loadCaseById(id), input);
      try {
        core.step(0.02);
        const aim = (viewId: string, focus?: 'la') => {
          const res = core.request({ kind: 'canonicalControl', viewId, ...(focus ? { focus } : {}) });
          assert.ok(res?.kind === 'canonicalControl');
          return res.control;
        };
        const hold = (probe: typeof input.probe, sessionEpoch = 0) => {
          core.setInput({ ...input, probe, sessionEpoch });
          for (let i = 0; i < 6; i++) core.step(0.033);
          return core.lastView!;
        };
        // the A4C overview turns the sector 6° in plane (1.1 cm off); the A5C preset stops 4.25° short of the outflow
        assert.deepEqual(hold(steerSectorInPlane(aim('a4c'), -6)).hints.filter(isMove), [], `${id} A4C`);
        assert.deepEqual(hold(nudgedControl(aim('a5c'), -4.25, 0)).hints.filter(isMove), [], `${id} A5C`);
        // the LA-focused planes lie off the view's reference on purpose (A2C 6-8°, A4C up to 5°)
        for (const viewId of ['a4c', 'a2c']) {
          const v = hold(aim(viewId, 'la'));
          assert.equal(v.bestViewId, viewId, id);
          assert.deepEqual(v.hints.filter(isMove), [], `${id} LA-focused ${viewId}: plane ${v.planeAngleDeg}`);
        }
        // only the aim the app set is held: in a new session the same A2C plane is hinted back to the view's reference
        const a2c = aim('a2c', 'la');
        assert.ok(hold(a2c, 1).hints.some(isMove), `${id}: the LA-focused A2C in a new session`);
      } finally {
        core.dispose();
      }
    }
  });

  it('stays silent at the RA-area aim the one-click flow takes after the RV-focused preset', () => {
    // PH and inferior RWMA: the RA plane sits 7.2° off the RV-focused preset, silent under the 8° gate and told to
    // «Desliza … / Rota 10°» away from it under the 5° one until the core held it as it holds the LA-focused planes
    for (const id of ['pulmonary-hypertension-rv', 'inferior-rwma']) {
      const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
      const core = new SimulatorCore(loadCaseById(id), input);
      try {
        core.step(0.02);
        assert.equal(core.request({ kind: 'canonicalControl', viewId: 'rv-focused' })?.kind, 'canonicalControl');
        const ra = core.request({ kind: 'canonicalControl', viewId: 'rv-focused', focus: 'ra' });
        assert.ok(ra?.kind === 'canonicalControl');
        core.setInput({ ...input, probe: ra.control });
        for (let i = 0; i < 6; i++) core.step(0.033);
        const v = core.lastView!;
        assert.deepEqual(v.hints.filter(isMove), [], `${id} RA aim: ${v.bestViewId} plane ${v.planeAngleDeg}`);
      } finally {
        core.dispose();
      }
    }
  });
});

describe('Pose hints: the way round', () => {
  const CASES = ['normal-excellent-window', 'hocm-sam', 'mitral-stenosis-severe'];
  /** analyzeView's plane and in-plane angles of `beam` against the reference `canon`, in degrees. */
  const angles = (canon: BeamFrame, beam: BeamFrame) => {
    const k = dot(canon.lateral, beam.normal);
    const rp = normalize(sub(canon.lateral, v3(beam.normal.x * k, beam.normal.y * k, beam.normal.z * k)));
    return {
      plane: radToDeg(Math.acos(Math.min(1, Math.abs(dot(canon.normal, beam.normal))))),
      inPlane: radToDeg(Math.acos(Math.min(1, Math.max(-1, dot(rp, beam.lateral))))),
    };
  };
  /** The move a hint names, as the learner makes it (the store's nudge). */
  const follow = (c: ProbeControl, h: string): ProbeControl => {
    let m: RegExpExecArray | null;
    if ((m = /^Rota (\d+)° en sentido (horario|antihorario)/.exec(h)))
      return stepProbe(c, { rotationDeg: (m[2] === 'horario' ? 1 : -1) * +m[1]! });
    if ((m = /^Abanica el haz (\d+)° .*\(Alt\+(↑|↓)\)/.exec(h))) return stepProbe(c, { tiltDeg: (m[2] === '↑' ? 1 : -1) * +m[1]! });
    if ((m = /^Rockea (\d+)° (hacia el lado|en contra)/.exec(h)))
      return stepProbe(c, { rockDeg: (m[2] === 'hacia el lado' ? 1 : -1) * +m[1]! });
    if ((m = /^Desliza ([\d.]+) cm hacia (la izquierda del paciente|el esternón|la derecha del paciente|la cabeza|los pies)/.exec(h))) {
      const d = +m[1]!;
      if (/izquierda/.test(m[2]!)) return { ...c, u: c.u + d };
      if (/cabeza/.test(m[2]!)) return { ...c, v: c.v + d };
      if (/pies/.test(m[2]!)) return { ...c, v: c.v - d };
      return { ...c, u: c.u - d };
    }
    throw new Error(`unparsed hint: ${h}`);
  };

  it('from the A4C, A5C and RV-focused presets the A3C is reached counter-clockwise (Q), as ASE teaches', () => {
    // |n·n'| counted the mirrored A3C (183°) as the A3C, and the tutor turned the A4C (127°) clockwise toward it
    for (const id of CASES) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      const to = getViewTarget('a3c');
      for (const from of ['a4c', 'a5c', 'rv-focused']) {
        const c = canonicalControl(getViewTarget(from), heart, thorax);
        const m = angles(canonicalBeam(to, heart, thorax), beamFrameFromPose(poseFromControl(thorax, c)));
        const [first] = poseHints(to, heart, thorax, c, m.plane, m.inPlane, 0);
        assert.match(first ?? '', /^Rota \d+° en sentido antihorario \(Q\)/, `${id} ${from}: ${first}`);
      }
    }
  });

  it('following them reaches the gate from a turned, tilted, slid preset, never going quiet off the view', () => {
    // a slide and a re-aim cancelled in the old error, and 10° steps overshot a 5-6° residual: silent 5-12° off
    for (const id of CASES) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      for (const view of VIEW_TARGETS) {
        const canon = canonicalBeam(view, heart, thorax);
        const preset = canonicalControl(view, heart, thorax);
        for (const [rot, tilt, du, dv] of [[25, 10, 1, -1], [-25, -10, -1, 1], [60, 0, 0, 0], [0, 12, 0, 2], [-40, 6, 1.5, 0]] as const) {
          let c = nudgedControl({ ...preset, u: preset.u + du, v: preset.v + dv }, tilt, rot);
          let m = angles(canon, beamFrameFromPose(poseFromControl(thorax, c)));
          for (let k = 0; k < 30; k++) {
            const [h] = poseHints(view, heart, thorax, c, m.plane, m.inPlane, 0, canon);
            if (!h) break;
            // a half step does not reach another intercostal space
            assert.ok(!/^Desliza 0\.5 cm .*intercostal/.test(h), `${id} ${view.id}: ${h}`);
            c = follow(c, h);
            m = angles(canon, beamFrameFromPose(poseFromControl(thorax, c)));
          }
          assert.ok(m.plane < 5 && m.inPlane < 10, `${id} ${view.id} ${rot}/${tilt}/${du}/${dv}: ${m.plane.toFixed(1)}° ${m.inPlane.toFixed(1)}°`);
        }
      }
    }
  });

  it('slid to another window with the hand still holding the last view, following them reaches the view', () => {
    // the tilt and rock dials sum the hand's gestures: from the PLAX hand at the A4C point the tilt dial reached its
    // 70° limit on a shaft 23-26° off the skin normal, the move the hint needed was cut off and the tutor went quiet
    // off the view (PLAX→A4C and PSAX-PM→A4C 10/10 cases, A4C→PLAX 8/10)
    for (const id of CASES) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      for (const [from, to] of [['plax', 'a4c'], ['psax-pm', 'a4c'], ['a4c', 'plax']] as const) {
        const view = getViewTarget(to);
        const canon = canonicalBeam(view, heart, thorax);
        const target = canonicalControl(view, heart, thorax);
        let c: ProbeControl = { ...canonicalControl(getViewTarget(from), heart, thorax), u: target.u, v: target.v };
        let m = angles(canon, beamFrameFromPose(poseFromControl(thorax, c)));
        for (let k = 0; k < 40; k++) {
          const [h] = poseHints(view, heart, thorax, c, m.plane, m.inPlane, 0, canon);
          if (!h) break;
          for (const part of h.split(' y ').map((x, i) => (i ? x.replace(/^./, (ch) => ch.toUpperCase()) : x))) c = follow(c, part);
          m = angles(canon, beamFrameFromPose(poseFromControl(thorax, c)));
        }
        assert.ok(m.plane < 5 && m.inPlane < 10, `${id} ${from}→${to}: ${m.plane.toFixed(1)}° ${m.inPlane.toFixed(1)}°`);
      }
    }
  });

  it('a probe turned round names the reversed marker, and only then', () => {
    for (const id of CASES) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      for (const view of VIEW_TARGETS) {
        const canon = canonicalBeam(view, heart, thorax);
        const preset = canonicalControl(view, heart, thorax);
        for (const turn of [180, 165, -165, 90, -90, 60, 30]) {
          const c = nudgedControl(preset, 0, turn);
          const m = angles(canon, beamFrameFromPose(poseFromControl(thorax, c)));
          const hs = poseHints(view, heart, thorax, c, m.plane, m.inPlane, 0, canon);
          const flip = hs.some((h) => h.startsWith('Marcador al revés'));
          assert.equal(flip, Math.abs(turn) >= 165, `${id} ${view.id} ${turn}: ${hs.join(' | ')}`);
          // in place of the move hints, not beside them
          if (flip) assert.equal(hs.length, 1, `${id} ${view.id} ${turn}`);
        }
      }
    }
  });

  it('reversed marker with ±25-35° tilt or rock still triggers 180° flip and converges cleanly, with zero false positives across canonical same-window pairs', () => {
    // zero false positives on canonical same-window pairs (including a4c/a5c/rv-focused -> a3c across all cases)
    for (const { id } of CASE_INPUTS) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      for (const fromView of VIEW_TARGETS) {
        const c = canonicalControl(fromView, heart, thorax);
        for (const toView of VIEW_TARGETS) {
          if (toView.window !== fromView.window || toView.id === fromView.id) continue;
          const canon = canonicalBeam(toView, heart, thorax);
          const m = angles(canon, beamFrameFromPose(poseFromControl(thorax, c)));
          const hs = poseHints(toView, heart, thorax, c, m.plane, m.inPlane, 0, canon);
          assert.ok(
            !hs.some((h) => h.startsWith('Marcador al revés')),
            `false reversed-marker on ${id} ${fromView.id}->${toView.id}: ${hs.join(' | ')}`,
          );
        }
      }
    }
    // reversed 180° ± 15° + ±25..35° tilt or rock triggers the 180° hint and converges to the gate
    for (const id of CASES) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      for (const view of VIEW_TARGETS) {
        const canon = canonicalBeam(view, heart, thorax);
        const preset = canonicalControl(view, heart, thorax);
        for (const [rot, tilt, rock] of [
          [180, 30, 0],
          [180, -30, 0],
          [165, 28, 0],
          [-165, -28, 0],
          [180, 0, 28],
          [180, 0, -28],
        ] as const) {
          let c = stepProbe(stepProbe(preset, { rotationDeg: rot }), { tiltDeg: tilt, rockDeg: rock });
          let m = angles(canon, beamFrameFromPose(poseFromControl(thorax, c)));
          const first = poseHints(view, heart, thorax, c, m.plane, m.inPlane, 0, canon);
          assert.deepEqual(first, ['Marcador al revés: rota la sonda 180° (Shift+Q/E).'], `${id} ${view.id} ${rot}/${tilt}/${rock}`);
          for (let k = 0; k < 35; k++) {
            const [h] = poseHints(view, heart, thorax, c, m.plane, m.inPlane, 0, canon);
            if (!h) break;
            c = h.startsWith('Marcador al revés') ? stepProbe(c, { rotationDeg: 180 }) : follow(c, h);
            m = angles(canon, beamFrameFromPose(poseFromControl(thorax, c)));
          }
          assert.ok(m.plane < 5 && m.inPlane < 10, `${id} ${view.id} ${rot}/${tilt}/${rock}: ${m.plane.toFixed(1)}° ${m.inPlane.toFixed(1)}°`);
        }
      }
    }
  });

  it('guided toward PLAX from a 90°-rotated pose, tiltDestination falls through to torso axes instead of naming hip/shoulder', () => {
    let checked = 0;
    for (const { id } of CASE_INPUTS) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      const plaxView = getViewTarget('plax');
      const canon = canonicalBeam(plaxView, heart, thorax);
      const plax = canonicalControl(plaxView, heart, thorax);
      // rotated ±90° and rocked ±20°: tilt sweeps perpendicular to the hip-shoulder line and must name a torso axis
      for (const rot of [90, -90]) {
        for (const rock of [20, -20]) {
          const c = stepProbe(stepProbe(plax, { rotationDeg: rot }), { rockDeg: rock });
          const hint = poseHints(plaxView, heart, thorax, c, 30, 90, 0, canon).find((h) => h.startsWith('Abanica el haz'));
          if (!hint) continue;
          checked++;
          assert.doesNotMatch(hint, /la cadera derecha|el hombro izquierdo/, `${id} rot=${rot} rock=${rock}: ${hint}`);
          const [, deg, word, key] = /^Abanica el haz (\d+)° hacia (.+) \(Alt\+(↑|↓)\)\.$/.exec(hint) ?? [];
          assert.ok(deg && word && key, hint);
          const d = Number(deg) * (key === '↑' ? 1 : -1);
          const from = beamFrameFromPose(poseFromControl(thorax, c)).forward;
          const s = sub(beamFrameFromPose(poseFromControl(thorax, stepProbe(c, { tiltDeg: d }))).forward, from);
          const axes: [number, string, string][] = [
            [s.x, 'la izquierda del paciente', 'la derecha del paciente'],
            [s.y, 'la cabeza', 'los pies'],
            [s.z, 'anterior', 'posterior'],
          ];
          const [best, plus, minus] = axes.reduce((a, b) => (Math.abs(b[0]) > Math.abs(a[0]) ? b : a));
          assert.equal(word, best > 0 ? plus : minus, `${id} rot=${rot} rock=${rock}: ${hint}`);
        }
      }
      // unrotated PLAX ±12° tilt still names the hip/shoulder line
      for (const tiltOff of [12, -12]) {
        const c = stepProbe(plax, { tiltDeg: tiltOff });
        const hint = poseHints(plaxView, heart, thorax, c, 12, 0, 0, canon).find((h) => h.startsWith('Abanica el haz'));
        assert.match(hint ?? '', /la cadera derecha|el hombro izquierdo/, `${id} tilt=${tiltOff}: ${hint}`);
      }
    }
    assert.ok(checked >= 30, `expected >= 30 rotated-PLAX tilt hints, got ${checked}`);
  });

  it('never suggests sliding beyond the skin bounds [-14, 14] × [-12, 11]', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const arch = getViewTarget('suprasternal-arch');
    const archCanon = canonicalBeam(arch, heart, thorax);
    const archPreset = canonicalControl(arch, heart, thorax);
    // upper skin boundary (v = 11) with target above it
    const atTop: ProbeControl = { ...archPreset, v: 11 };
    const topHints = poseHints(arch, heart, thorax, atTop, 10, 0, 2, {
      ...archCanon,
      origin: { ...archCanon.origin, y: archCanon.origin.y + 3 },
    });
    assert.ok(!topHints.some((h) => /Desliza .* hacia la cabeza/.test(h)), topHints.join(' | '));
    // left skin boundary (u = 14) with target further left
    const atLeft: ProbeControl = { ...archPreset, u: 14 };
    const leftHints = poseHints(arch, heart, thorax, atLeft, 10, 0, 2, {
      ...archCanon,
      origin: { ...archCanon.origin, x: archCanon.origin.x + 3 },
    });
    assert.ok(!leftHints.some((h) => /Desliza .* hacia la izquierda/.test(h)), leftHints.join(' | '));
    // lower skin boundary (v = -12) and right skin boundary (u = -14)
    const sc4c = getViewTarget('subcostal-4c');
    const sc4cCanon = canonicalBeam(sc4c, heart, thorax);
    const sc4cPreset = canonicalControl(sc4c, heart, thorax);
    const atBottom: ProbeControl = { ...sc4cPreset, v: -12 };
    const bottomHints = poseHints(sc4c, heart, thorax, atBottom, 10, 0, 2, {
      ...sc4cCanon,
      origin: { ...sc4cCanon.origin, y: sc4cCanon.origin.y - 3 },
    });
    assert.ok(!bottomHints.some((h) => /Desliza .* hacia los pies/.test(h)), bottomHints.join(' | '));
    const atRight: ProbeControl = { ...sc4cPreset, u: -14 };
    const rightHints = poseHints(sc4c, heart, thorax, atRight, 10, 0, 2, {
      ...sc4cCanon,
      origin: { ...sc4cCanon.origin, x: sc4cCanon.origin.x - 3 },
    });
    assert.ok(!rightHints.some((h) => /Desliza .* hacia (el esternón|la derecha)/.test(h)), rightHints.join(' | '));
  });
});

describe('Missing-landmarks hint', () => {
  it('stays off at the presets and names what is missing once the landmarks cost the view', () => {
    // at the presets it named optional landmarks off the plane (the tricuspid valve in PSAX-AV and SC4C, the RV and MV in
    // A5C) or required ones lost to the beat, under a ring of 85-97: it now needs the «Por qué» threshold, landmarks < 0.6
    const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), input);
    const missingHint = (h: string) => h.startsWith('Faltan referencias');
    try {
      const run = (viewId: string, tilt: number) => {
        const view = getViewTarget(viewId);
        const patient = viewId.startsWith('subcostal') ? { ...REST_PATIENT, position: 'subcostal-supine' as const } : REST_PATIENT;
        core.setInput({ ...input, patient });
        core.step(0.02);
        const res = core.request({ kind: 'canonicalControl', viewId });
        assert.ok(res?.kind === 'canonicalControl');
        const [lo, hi] = view.recommendedDepthRangeCm;
        const settings = { ...input.settings, depthCm: Math.round((lo + hi) / 2) };
        core.setInput({ ...input, patient, settings, probe: nudgedControl(res.control, tilt, 0), hintViewId: viewId });
        const seen: { hint: boolean; landmarks: number; best: string | null }[] = [];
        let last = core.lastView;
        for (let i = 0; i < 36; i++) {
          core.step(0.033);
          const a = core.lastView!;
          if (a === last || i < 8) {
            last = a;
            continue;
          }
          last = a;
          seen.push({ hint: a.hints.some(missingHint), landmarks: a.components.landmarks, best: a.bestViewId });
        }
        return seen;
      };
      // one beat at each preset
      for (const viewId of ['plax', 'psax-av', 'a5c', 'subcostal-4c']) {
        const seen = run(viewId, 0);
        assert.ok(seen.length >= 4, viewId);
        assert.ok(!seen.some((s) => s.hint), `${viewId}: ${JSON.stringify(seen)}`);
      }
      // PSAX-PM tilted 8° toward the apex loses the papillary muscles: the hint names them
      const off = run('psax-pm', -8);
      assert.ok(off.some((s) => s.hint), JSON.stringify(off));
      for (const s of off.filter((q) => q.hint && q.best === 'psax-pm')) assert.ok(s.landmarks < 0.6, JSON.stringify(s));
    } finally {
      core.dispose();
    }
  });
});

describe('Vessel landmarks', () => {
  it('sees the descending aorta and the cava by their lit lumen at their presets, and loses them 10° off the plane', () => {
    // one sample at the landmark centre fell in lung beside the arch's descending limb (the arch preset said «Faltan
    // referencias: Aorta descendente proximal» in 10/10 cases, 83-84) and near the shadow line behind the liver (the
    // plethoric cava of tamponade, the case's key sign, read as missing)
    const missing = (caseId: string, viewId: string, tilts: number[]) => {
      const input = baseInput({ quality: 'low', patient: REST_PATIENT });
      const patient = viewId.startsWith('subcostal') ? { ...REST_PATIENT, position: 'subcostal-supine' as const } : REST_PATIENT;
      const core = new SimulatorCore(loadCaseById(caseId), { ...input, patient });
      try {
        core.step(0.02);
        const res = core.request({ kind: 'canonicalControl', viewId });
        assert.ok(res?.kind === 'canonicalControl');
        return tilts.map((tilt) => {
          const probe = tilt ? nudgedControl(res.control, tilt, 0) : res.control;
          core.setInput({ ...input, patient, settings: { ...input.settings, depthCm: 16 }, probe, hintViewId: viewId });
          for (let i = 0; i < 12; i++) core.step(1 / 30);
          const a = core.lastView!;
          assert.equal(a.bestViewId, viewId, `${caseId} ${viewId} ${tilt}`);
          return [...a.missingLandmarks.filter((l) => l === 'ivc' || l === 'arch-descending-junction'),
            ...a.hints.filter((h) => h.startsWith('Faltan referencias'))];
        });
      } finally {
        core.dispose();
      }
    };
    for (const caseId of CASE_INPUTS.map((c) => c.id)) {
      const [atPreset] = missing(caseId, 'suprasternal-arch', [0]);
      assert.deepEqual(atPreset, [], caseId);
    }
    assert.deepEqual(missing('pericardial-effusion-tamponade', 'subcostal-ivc', [0]), [[]]);
    for (const [caseId, viewId, id] of [['normal-excellent-window', 'suprasternal-arch', 'arch-descending-junction'],
      ['pericardial-effusion-tamponade', 'subcostal-ivc', 'ivc']] as const)
      for (const off of missing(caseId, viewId, [-10, 10])) assert.ok(off.includes(id), `${caseId} ${viewId}: ${off.join(' | ')}`);
  });
});

describe('Narrowed-sector hint', () => {
  it('names the sector when a narrowed sector alone left the landmarks out, and keeps «Faltan referencias» otherwise', () => {
    // narrowed to 30° at the normal A4C preset the fan loses the TV (27° off the centre line), the RA and the RV: the hint
    // said «Faltan referencias» and the cause «Ajusta la profundidad y el ángulo», while the probe was right
    const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), input);
    try {
      core.step(0.02);
      const res = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(res?.kind === 'canonicalControl');
      const run = (rockDeg: number, sectorDeg: number) => {
        const probe = rockDeg ? manipulateProbe(res.control, { ...res.control, rockDeg: res.control.rockDeg + rockDeg }) : res.control;
        const settings = { ...input.settings, sectorDeg };
        core.setInput({ ...input, probe, settings });
        const seen: { sector?: string; missing: boolean; remedy?: string }[] = [];
        let last = core.lastView;
        for (let i = 0; i < 36; i++) {
          core.step(0.033);
          const a = core.lastView!;
          if (a === last || i < 8) {
            last = a;
            continue;
          }
          last = a;
          seen.push({
            sector: a.hints.find((h) => h.startsWith('Sector estrecho')),
            missing: a.hints.some((h) => h.startsWith('Faltan referencias')),
            remedy: explainAnalysis(a, settings).find((c) => c.code === 'missing-landmarks')?.remedy,
          });
        }
        return seen;
      };
      const narrow = run(0, 30);
      assert.ok(narrow.length >= 4);
      for (const s of narrow) {
        assert.match(s.sector ?? '', /^Sector estrecho: amplíalo para incluir Válvula tricúspide/, JSON.stringify(s));
        assert.ok(!s.missing && /^Amplía el sector/.test(s.remedy ?? ''), JSON.stringify(s));
      }
      // never at the default sector
      for (const rock of [0, 15, 20]) assert.ok(!run(rock, 80).some((s) => s.sector), `rock ${rock}`);
      // rocked 15° the TV lies beyond the default fan: rocking back is the remedy, not the sector
      const rocked = run(15, 30);
      assert.ok(rocked.some((s) => s.missing) && !rocked.some((s) => s.sector), JSON.stringify(rocked));
      assert.ok(rocked.every((s) => !/^Amplía el sector/.test(s.remedy ?? '')), JSON.stringify(rocked));
    } finally {
      core.dispose();
    }
  });

  it('litAtDefaultSector enforces center Tissue.Lung guard, blocks rib shadows, and has zero classifier calls at >= 80°', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const beam = beamFrameFromPose(poseFromControl(thorax, probe), 1);
    const narrowSettings = { ...DEFAULT_ACQUISITION, sectorDeg: 30 };
    const spec = polarSpecFor(narrowSettings, 'low');

    // Unobstructed cardiac blood/soft-tissue path -> illuminated at 80°
    const softClassify = (_x: number, _y: number, _z: number, q: TissueSample) => {
      q.tissue = Tissue.Blood;
      q.structure = Structure.LvCavity;
      q.extraReflect = 0;
      return 2;
    };
    assert.equal(litAtDefaultSector(-0.45, 10, beam, spec, narrowSettings, 0, thorax.chestWall, softClassify), true);

    // Center Tissue.Lung guard: even when adjacent aperture lines are clear soft tissue, a lung center returns false
    const centerLungOnly = (px: number, py: number, pz: number, q: TissueSample) => {
      const dx = px - beam.origin.x,
        dy = py - beam.origin.y,
        dz = pz - beam.origin.z;
      const depth = dx * beam.forward.x + dy * beam.forward.y + dz * beam.forward.z;
      const lat = dx * beam.lateral.x + dy * beam.lateral.y + dz * beam.lateral.z;
      const th = Math.atan2(lat, depth);
      const r = Math.hypot(depth, lat);
      if (Math.abs(th - -0.45) < 0.008 && r > 3) {
        q.tissue = Tissue.Lung;
        q.structure = Structure.Lung;
        q.extraReflect = 0;
        return 1;
      }
      return softClassify(px, py, pz, q);
    };
    assert.equal(litAtDefaultSector(-0.45, 10, beam, spec, narrowSettings, 0, thorax.chestWall, centerLungOnly), false);

    // Superficial rib bone obstacle along the local aperture -> shadowed at 80°
    const ribShadow = (px: number, py: number, pz: number, q: TissueSample) => {
      const dx = px - beam.origin.x,
        dy = py - beam.origin.y,
        dz = pz - beam.origin.z;
      const r = Math.hypot(
        dx * beam.forward.x + dy * beam.forward.y + dz * beam.forward.z,
        dx * beam.lateral.x + dy * beam.lateral.y + dz * beam.lateral.z,
      );
      if (r >= 2 && r <= 3.5) {
        q.tissue = Tissue.Bone;
        q.structure = Structure.Rib;
        q.extraReflect = 0;
        return 1;
      }
      return softClassify(px, py, pz, q);
    };
    assert.equal(litAtDefaultSector(-0.45, 10, beam, spec, narrowSettings, 0, thorax.chestWall, ribShadow), false);

    // analyzeView with narrowed 30° sector filters out shadowed landmarks and invokes classifyAt 0 times at 80°
    const pose = computeHeartPose(heart, cycleStateAt(tables, 0.35));
    const rdr = new ProceduralSliceRenderer();
    const frame30 = allocPolarFrame(spec);
    rdr.render({ heart, thorax, heartPose: pose, physics: scenePhysicsFor(c, narrowSettings) }, beam, spec, 0.35, frame30);

    // All sector-cut landmarks behind lung at 80° -> falls back to «Faltan referencias» (never «Sector estrecho»)
    const allLung = (_x: number, _y: number, _z: number, q: TissueSample) => {
      q.tissue = Tissue.Lung;
      q.structure = Structure.Lung;
      q.extraReflect = 0;
      return 1;
    };
    const shadowedAll = analyzeView({
      heart,
      thorax,
      control: probe,
      beam,
      frame: frame30,
      display: null,
      settings: narrowSettings,
      heartPose: pose,
      classifyAt: allLung,
    });
    assert.equal(shadowedAll.sectorLimitedLandmarks, undefined);
    assert.ok(!shadowedAll.hints.some((h) => h.startsWith('Sector estrecho')), shadowedAll.hints.join(' | '));
    assert.ok(shadowedAll.hints.some((h) => h.startsWith('Faltan referencias')), shadowedAll.hints.join(' | '));

    // Proper subset: only landmarks closer to center (|theta| < 22°, e.g. RA) lit; lateral ones (TV/RV) shadowed by lung
    const partialLung = (px: number, py: number, pz: number, q: TissueSample) => {
      const dx = px - beam.origin.x,
        dy = py - beam.origin.y,
        dz = pz - beam.origin.z;
      const depth = dx * beam.forward.x + dy * beam.forward.y + dz * beam.forward.z;
      const lat = dx * beam.lateral.x + dy * beam.lateral.y + dz * beam.lateral.z;
      const thDeg = Math.abs((Math.atan2(lat, depth) * 180) / Math.PI);
      if (thDeg > 22) return allLung(px, py, pz, q);
      return softClassify(px, py, pz, q);
    };
    const partial = analyzeView({
      heart,
      thorax,
      control: probe,
      beam,
      frame: frame30,
      display: null,
      settings: narrowSettings,
      heartPose: pose,
      classifyAt: partialLung,
    });
    assert.deepEqual(partial.sectorLimitedLandmarks, ['ra']);
    const secHint = partial.hints.find((h) => h.startsWith('Sector estrecho'));
    assert.equal(secHint, 'Sector estrecho: amplíalo para incluir Aurícula derecha.');
    const remedy = explainAnalysis(partial, narrowSettings).find((x) => x.code === 'missing-landmarks')?.remedy ?? '';
    assert.match(remedy, /^Amplía el sector para incluir Aurícula derecha;/);
    assert.match(remedy, /Válvula tricúspide/);
    assert.match(remedy, /bajo una sombra\.$/);

    // At sectorDeg >= 80, classifyAt must never be called (0 ms overhead)
    const wideSettings = { ...DEFAULT_ACQUISITION, sectorDeg: 80 };
    const spec80 = polarSpecFor(wideSettings, 'low');
    const frame80 = allocPolarFrame(spec80);
    rdr.render({ heart, thorax, heartPose: pose, physics: scenePhysicsFor(c, wideSettings) }, beam, spec80, 0.35, frame80);
    let classifyCalls = 0;
    analyzeView({
      heart,
      thorax,
      control: probe,
      beam,
      frame: frame80,
      display: null,
      settings: wideSettings,
      heartPose: pose,
      classifyAt: (x, y, z, q) => {
        classifyCalls++;
        return softClassify(x, y, z, q);
      },
    });
    assert.equal(classifyCalls, 0, 'litAtDefaultSector must not run at sectorDeg >= 80');
  });

  it('litAtDefaultSector sizes the apical tricuspid aperture strip for both shallow and far-field widening at shallow focus (focusCm = 5)', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const beam = beamFrameFromPose(poseFromControl(thorax, probe), 1);
    const shallowFocus30 = { ...DEFAULT_ACQUISITION, sectorDeg: 30, focusCm: 5 };
    const shallowFocus80 = { ...DEFAULT_ACQUISITION, sectorDeg: 80, focusCm: 5 };
    const spec30 = polarSpecFor(shallowFocus30, 'low');
    const spec80 = polarSpecFor(shallowFocus80, 'low');
    const pose = computeHeartPose(heart, cycleStateAt(tables, 0.9));
    const rdr = new ProceduralSliceRenderer();
    const frame30 = allocPolarFrame(spec30);
    const frame80 = allocPolarFrame(spec80);
    const scene = { heart, thorax, heartPose: pose, physics: scenePhysicsFor(c, shallowFocus30) };
    rdr.render(scene, beam, spec30, 0.9, frame30);
    rdr.render({ ...scene, physics: scenePhysicsFor(c, shallowFocus80) }, beam, spec80, 0.9, frame80);

    const a30 = analyzeView({
      heart,
      thorax,
      control: probe,
      beam,
      frame: frame30,
      display: null,
      settings: shallowFocus30,
      heartPose: pose,
      scene,
    });
    const a80 = analyzeView({
      heart,
      thorax,
      control: probe,
      beam,
      frame: frame80,
      display: null,
      settings: shallowFocus80,
      heartPose: pose,
    });
    assert.ok(a30.sectorLimitedLandmarks?.includes('tv'), `expected tv recoverable at focusCm=5: ${JSON.stringify(a30.sectorLimitedLandmarks)}`);
    assert.ok(a80.visibleLandmarks.includes('tv'), 'tv is genuinely visible at 80° with focusCm=5');
    for (const id of a30.sectorLimitedLandmarks ?? []) {
      assert.ok(a80.visibleLandmarks.includes(id), `${id} promised at 30° (focusCm=5) must be visible at 80°`);
    }

    // Direct far-field widening test at focusCm = 5: with lung at the center point (r = 11 cm) and lit TricuspidValve
    // leaflets deeper at r = 12.5 cm, far-field beam widening past focusCm = 5 includes lung lines in the outer aperture.
    const leafClassify = (px: number, py: number, pz: number, q: TissueSample) => {
      const dx = px - beam.origin.x,
        dy = py - beam.origin.y,
        dz = pz - beam.origin.z;
      const depth = dx * beam.forward.x + dy * beam.forward.y + dz * beam.forward.z;
      const lat = dx * beam.lateral.x + dy * beam.lateral.y + dz * beam.lateral.z;
      const th = Math.atan2(lat, depth);
      const r = Math.hypot(depth, lat);
      // Center ray shadowed by lung, while leaflets offset laterally by 0.08 rad at r=12..13 cm are unobstructed
      if (Math.abs(th - -0.45) < 0.025 && r > 3) {
        q.tissue = Tissue.Lung;
        q.structure = Structure.Lung;
        q.extraReflect = 0;
        return 1;
      }
      if (Math.abs(th - -0.37) < 0.04 && r >= 11.8 && r <= 12.8) {
        q.tissue = Tissue.Valve;
        q.structure = Structure.TricuspidValve;
        q.extraReflect = 0;
        return 2;
      }
      q.tissue = Tissue.Blood;
      q.structure = Structure.RvCavity;
      q.extraReflect = 0;
      return 2;
    };
    assert.equal(
      litAtDefaultSector(-0.45, 11, beam, spec30, shallowFocus30, 0, thorax.chestWall, leafClassify, false),
      false,
    );
    assert.equal(
      litAtDefaultSector(-0.45, 11, beam, spec30, shallowFocus30, 0, thorax.chestWall, leafClassify, true),
      true,
    );
  });
});

describe('Target-aware pose hints (guided mode)', () => {
  const isMove = (h: string) => /^(Rota|Abanica|Rockea|Desliza)/.test(h);
  it('leads toward the target view while the image still reads as the start view, and stays silent from another window', () => {
    // A2C lies ~60° counterclockwise of A4C (ASE 2019): 20° into that turn the image still reads A4C, and hinted against
    // A4C the tutor said «Rota 10° en sentido horario», back where the learner came from
    const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), input);
    try {
      core.step(0.02);
      const a4c = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(a4c?.kind === 'canonicalControl');
      const hold = (probe: typeof input.probe, hintViewId?: string) => {
        core.setInput({ ...input, probe, hintViewId });
        for (let i = 0; i < 6; i++) core.step(0.033);
        return core.lastView!;
      };
      const turned = nudgedControl(a4c.control, 0, -20);
      const free = hold(turned);
      assert.equal(free.bestViewId, 'a4c');
      assert.match(free.hints.find(isMove) ?? '', /^Rota \d+° en sentido horario/, free.hints.join(' / '));
      const guided = hold(turned, 'a2c');
      assert.equal(guided.bestViewId, 'a4c', 'the recognition does not change');
      assert.match(guided.hints.find(isMove) ?? '', /^Rota \d+° en sentido antihorario/, guided.hints.join(' / '));
      // at the parasternal start pose, an apical target gets no manipulation hint (they refined the PLAX); the PLAX does
      assert.deepEqual(hold(input.probe, 'a4c').hints.filter(isMove), []);
      assert.ok(hold(input.probe).hints.some(isMove));
    } finally {
      core.dispose();
    }
  });
});

describe('RV-focused preset reference', () => {
  it('scores and hints the RV-focused view against the plane its preset sets, for this session only', () => {
    // the preset turns 6° from the canonical plane toward the RV: scored against the canonical one,
    // both HOCM and MS drop in score and ask to rotate back until the session-held preset reference applies
    for (const id of ['hocm-sam', 'mitral-stenosis-severe']) {
      const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
      const core = new SimulatorCore(loadCaseById(id), input);
      try {
        core.step(0.02);
        const res = core.request({ kind: 'canonicalControl', viewId: 'rv-focused' });
        assert.ok(res?.kind === 'canonicalControl');
        const hold = (probe: typeof input.probe, sessionEpoch = 0, patient = input.patient) => {
          core.setInput({ ...input, probe, sessionEpoch, patient });
          for (let i = 0; i < 10; i++) core.step(0.033);
          const v = core.lastView!;
          return { v, own: v.perView.find((p) => p.id === 'rv-focused')!.score };
        };
        const preset = hold(res.control);
        assert.equal(preset.v.bestViewId, 'rv-focused', id);
        assert.ok(preset.v.planeAngleDeg < 1, `${id}: plane ${preset.v.planeAngleDeg}`);
        assert.deepEqual(preset.v.hints.filter((h) => /^(Rota|Desliza|Abanica|Rockea)/.test(h)), [], id);
        // a breath-hold round trip rebuilds identical models: the reference stays
        hold(res.control, 0, { ...input.patient, position: 'supine' });
        const back = hold(res.control);
        assert.ok(back.v.planeAngleDeg < 1, `${id}: plane ${back.v.planeAngleDeg} after a posture round trip`);
        // a new session (an exam) clears the held preset reference on the same core
        const afterSession = hold(res.control, 1);
        assert.ok(afterSession.v.planeAngleDeg > 5, `${id}: plane ${afterSession.v.planeAngleDeg} in a new session`);
        // compare the preset-reference score gain at the same cardiac phase so improved RV free-wall illumination in
        // diastole does not confound the plane-reference delta
        const freshCore = new SimulatorCore(loadCaseById(id), input);
        let fresh: ReturnType<typeof hold>;
        try {
          freshCore.step(0.02);
          freshCore.setInput({ ...input, probe: res.control, sessionEpoch: 1 });
          for (let i = 0; i < 10; i++) freshCore.step(0.033);
          const v = freshCore.lastView!;
          fresh = { v, own: v.perView.find((p) => p.id === 'rv-focused')!.score };
        } finally {
          freshCore.dispose();
        }
        assert.ok(preset.own > fresh.own + 5, `${id}: preset ${preset.own} against ${fresh.own} on the canonical plane`);
      } finally {
        core.dispose();
      }
    }
  });
});

describe('Parasternal/apical shadow hint: the remedy the patient lacks', () => {
  it('names DLI in supine, and expiration only while the patient breathes in', () => {
    // the A4C preset of the normal case, solved in DLI-expiration and held: supine it reads 75 % shadow, DLI-expiration
    // half a space down 43 %, DLI-inspiration three half-spaces up 100 % behind a rib (the hint fires above 35 %). Half a space up in
    // inspiration the shadow has no obstacle in front: the depth's, named with «Penetración» (`diffuseShadow`)
    const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    const [lo, hi] = getViewTarget('a4c').recommendedDepthRangeCm;
    const settings = { ...input.settings, depthCm: Math.round((lo + hi) / 2) };
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), { ...input, settings });
    try {
      core.step(0.02);
      const res = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(res?.kind === 'canonicalControl');
      const half = core.models.thorax.ribSpacing / 2;
      const shadowHintAt = (position: 'supine' | 'left-lateral', respiration: 'expiration' | 'inspiration', dv: number) => {
        const patient = { ...input.patient, position, respiration };
        core.setInput({ ...input, settings, patient, probe: { ...res.control, v: res.control.v + dv } });
        for (let i = 0; i < 10; i++) core.step(0.033);
        const v = core.lastView!;
        assert.equal(v.window, 'apical');
        const hint = v.hints.find((h) => h.startsWith('Gran parte del corazón está en sombra'));
        assert.ok(hint, `${position} ${respiration}: shadow ${v.shadowFraction}`);
        return hint;
      };
      const supine = shadowHintAt('supine', 'expiration', 0);
      assert.match(supine, /DLI/);
      // the sternum and the ribs shadow in supine too: the intercostal move stays
      assert.match(supine, /espacio intercostal/);
      assert.doesNotMatch(supine, /espiración/);
      const expiration = shadowHintAt('left-lateral', 'expiration', -half);
      assert.match(expiration, /espacio intercostal/);
      assert.doesNotMatch(expiration, /espiración|DLI/);
      assert.match(shadowHintAt('left-lateral', 'inspiration', 1.5 * half), /pide espiración/);
    } finally {
      core.dispose();
    }
  });
});

describe('Gain check under a named shadow, and the TGC it names', () => {
  const UNDER = 'Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.';
  const input = baseInput({ rendererBackend: 'procedural', quality: 'low' });
  const flat = [...DEFAULT_ACQUISITION.tgcDb];
  /** The live analysis of a view's preset, the probe slid `dv` cm, at a gain and TGC (the normal case by default). */
  function analyse(viewId: string, gainDb: number, dv = 0, tgcDb = flat, caseId = 'normal-excellent-window') {
    const core = new SimulatorCore(loadCaseById(caseId), input);
    try {
      core.step(0.02);
      const res = core.request({ kind: 'canonicalControl', viewId });
      assert.ok(res?.kind === 'canonicalControl');
      const settings = {
        ...input.settings,
        ...(res.minDepthCm ? { depthCm: Math.max(input.settings.depthCm, res.minDepthCm) } : {}),
        gainDb,
        tgcDb,
      };
      core.setInput({ ...input, settings, probe: { ...res.control, v: res.control.v + dv } });
      for (let i = 0; i < 10; i++) core.step(0.033);
      const v = core.lastView!;
      const causes = explainAnalysis(v, settings, '2d', input.patient);
      return { v, causes, codes: causes.map((c) => c.code) };
    } finally {
      core.dispose();
    }
  }

  it('judges the myocardium the beam reaches: a rib shadow is not «Sube la ganancia», a low gain still is', () => {
    // HOCM A3C one space down (rib shadow ≈ 60 %): read with the shadow, the gain check was 0.40 and the tutor said
    // «Sube la ganancia» beside «no subas la ganancia»; the lit myocardium reads 0.97-1.00 over the beat (low tier)
    const shadowed = analyse('a3c', -3, 1.5, flat, 'hocm-sam');
    assert.ok(shadowed.v.shadowFraction > 0.35, `shadow ${shadowed.v.shadowFraction}`);
    assert.ok(shadowed.v.components.gain >= 0.85, `gain ${shadowed.v.components.gain}`);
    assert.ok(!shadowed.v.hints.some((h) => /Sube la ganancia/.test(h)), shadowed.v.hints.join(' | '));
    assert.ok(shadowed.codes.includes('shadowing') && !shadowed.codes.includes('under-gain'), shadowed.codes.join());
    // a gain 9 dB lower darkens the lit myocardium too (0.30-0.56 over the beat)
    const low = analyse('a3c', -12, 1.5, flat, 'hocm-sam');
    assert.ok(low.v.hints.includes(UNDER), low.v.hints.join(' | '));
    // and «Por qué» says so without telling the learner not to raise it
    assert.deepEqual(low.causes.map((c) => c.code).filter((c) => /shadow|gain/.test(c)), ['shadowing', 'under-gain']);
    assert.ok(!low.causes.some((c) => /no subas la ganancia/.test(c.remedy)), low.causes.map((c) => c.remedy).join(' | '));
    // below the shadow the tutor names, the far walls' diffuse loss stays in the check: the A2C preset (shadow ≈ 9 %)
    // at −9 dB
    const preset = analyse('a2c', -9);
    assert.ok(preset.v.shadowFraction <= 0.2, `shadow ${preset.v.shadowFraction}`);
    assert.ok(preset.v.hints.includes(UNDER), preset.v.hints.join(' | '));
  });

  it('over a beat, «Por qué» never says «Sube la ganancia» beside «no subas la ganancia»', () => {
    // rib-shadowed poses whose lit heart reads dark at some phases (47-91 % in shadow at the low tier), and one at a low
    // gain; the normal A4C one space up (≈ 88 %) has too little lit myocardium for Auto-Opt to act, nor does the hint
    const poses: [string, string, number, number][] = [
      ['normal-excellent-window', 'a4c', 1.5, -3],
      ['aortic-stenosis-severe', 'a4c', 1.5, -3],
      ['normal-excellent-window', 'a3c', -1.5, -3],
      ['normal-excellent-window', 'a2c', -1.5, -3],
      ['hocm-sam', 'a3c', 1.5, -12],
    ];
    for (const [caseId, viewId, dv, gainDb] of poses) {
      const core = new SimulatorCore(loadCaseById(caseId), input);
      try {
        core.step(0.02);
        const res = core.request({ kind: 'canonicalControl', viewId });
        assert.ok(res?.kind === 'canonicalControl');
        const settings = { ...input.settings, gainDb };
        core.setInput({ ...input, settings, probe: { ...res.control, v: res.control.v + dv } });
        let last: unknown = null;
        let raised = 0;
        for (let i = 0; i < 40; i++) {
          core.step(0.033);
          const v = core.lastView!;
          if (v === last) continue;
          last = v;
          const remedies = explainAnalysis(v, settings, '2d', input.patient).map((c) => c.remedy);
          const label = `${caseId} ${viewId} ${dv} ${gainDb} dB, shadow ${v.shadowFraction.toFixed(2)}`;
          assert.ok(
            !(remedies.some((r) => /no subas la ganancia/.test(r)) && remedies.some((r) => /^Sube la ganancia/.test(r))),
            `${label}: ${remedies.join(' | ')}`,
          );
          if (v.hints.includes(UNDER)) raised++;
        }
        if (caseId === 'normal-excellent-window' && viewId === 'a4c') assert.equal(raised, 0);
      } finally {
        core.dispose();
      }
    }
  });

  it('names the TGC lowered over the LV in place of the gain, and the gain when the gain is the cut', () => {
    const tgc = analyse('a4c', -3, 0, [-12, -12, -12, -6, 0, 0, 0, 0]);
    assert.deepEqual(
      tgc.v.hints.filter((h) => /ganancia|TGC/i.test(h)),
      ['Miocardio oscuro: la TGC está bajada a esa profundidad. Sube esas bandas o pulsa Reset en TGC.'],
    );
    assert.ok(analyse('a4c', -12).v.hints.includes(UNDER));
  });
});

describe('Off-axis A5C canonical plane', () => {
  it('keeps lld-exp bit-for-bit at 8.5° tilt and reaches 10/10 A5C recognition in supine and inspiration', () => {
    const a4cView = getViewTarget('a4c');
    const a5cView = getViewTarget('a5c');
    const midDepth = Math.round(
      (a5cView.recommendedDepthRangeCm[0] + a5cView.recommendedDepthRangeCm[1]) / 2,
    );

    // 1. lld-exp stays bit-for-bit identical (8.5° tilt from A4C)
    for (const { id } of CASE_INPUTS) {
      const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      const a4c = canonicalControl(a4cView, heart, thorax);
      const a5c = canonicalControl(a5cView, heart, thorax);
      assert.deepEqual(a5c, nudgedControl(a4c, 8.5, 0), `${id} lld-exp a5c unchanged`);
    }

    // 2. supine and inspiration use the 10.25° off-axis tilt and reach 10/10 A5C recognition
    const offAxisStates = [
      ['supine', { ...REST_PATIENT, position: 'supine' as const, respiration: 'expiration' as const }],
      ['inspiration', { ...REST_PATIENT, position: 'left-lateral' as const, respiration: 'inspiration' as const }],
    ] as const;
    for (const [label, patient] of offAxisStates) {
      for (const { id } of CASE_INPUTS) {
        const inp = baseInput({ rendererBackend: 'procedural', quality: 'low', patient });
        const core = new SimulatorCore(loadCaseById(id), inp);
        try {
          const a4c = canonicalControl(a4cView, core.models.heart, core.models.thorax);
          const a5c = canonicalControl(a5cView, core.models.heart, core.models.thorax);
          assert.deepEqual(a5c, nudgedControl(a4c, 10.25, 0), `${id} ${label} off-axis tilt`);
          core.setInput({
            ...inp,
            probe: a5c,
            settings: { ...inp.settings, depthCm: midDepth },
          });
          for (let i = 0; i < 6; i++) core.step(0.1);
          const v = core.lastView;
          assert.ok(v, `${id} ${label}: expected ViewAnalysis`);
          assert.equal(
            v.bestViewId,
            'a5c',
            `${id} ${label}: expected a5c, got ${v.bestViewId} (score ${v.score})`,
          );
        } finally {
          core.dispose();
        }
      }
    }
  });
});

describe('Reversed marker priority and physical hints under uncertainApical', () => {
  it('prioritizes 180° reversed-marker candidates over low-score ties or wrong views across all 10 cases', () => {
    const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    const flipHint = 'Marcador al revés: rota la sonda 180° (Shift+Q/E).';
    for (const { id } of CASE_INPUTS) {
      const core = new SimulatorCore(loadCaseById(id), input);
      try {
        core.step(0.02);
        const aim = (viewId: string) => {
          const r = core.request({ kind: 'canonicalControl', viewId });
          assert.ok(r?.kind === 'canonicalControl');
          return r.control;
        };
        const a4c = aim('a4c');
        const a5cPreset = nudgedControl(aim('a5c'), -4.25, 0);
        const probes: [string, ProbeControl][] = [
          ['a5cPreset -170°', stepProbe(a5cPreset, { rotationDeg: -170 })],
        ];
        if (id === 'normal-excellent-window' || id === 'pericardial-effusion-tamponade') {
          probes.push(['a4c 180°', stepProbe(a4c, { rotationDeg: 180 })]);
          probes.push(['a4c overview 180°', stepProbe(steerSectorInPlane(a4c, -6), { rotationDeg: 180 })]);
        }
        if (id === 'hocm-sam') {
          probes.push(['rv-focused 180°', stepProbe(aim('rv-focused'), { rotationDeg: 180 })]);
        }
        for (const [label, probe] of probes) {
          core.setInput({ ...input, probe });
          for (let i = 0; i < 8; i++) core.step(0.05);
          const v = core.lastView!;
          assert.ok(
            v.hints.includes(flipHint),
            `${id} ${label}: expected reversed-marker hint, got best=${v.bestViewId} score=${v.score} hints=${JSON.stringify(v.hints)}`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('never hijacks an upright on-plane A3C or rv-focused view rotated ±10° under low gain or supine shadow', () => {
    const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    for (const id of ['normal-excellent-window', 'hocm-sam', 'hfref-severe-mr']) {
      const core = new SimulatorCore(loadCaseById(id), input);
      try {
        core.step(0.02);
        const aim = (viewId: string) => {
          const r = core.request({ kind: 'canonicalControl', viewId });
          assert.ok(r?.kind === 'canonicalControl');
          return r.control;
        };
        for (const viewId of ['a3c', 'rv-focused'] as const) {
          for (const rot of [10, -10]) {
            const probe = stepProbe(aim(viewId), { rotationDeg: rot });
            for (const [cond, over] of [
              ['low-gain', { settings: { ...input.settings, gainDb: -25 } }],
              ['supine', { patient: { ...REST_PATIENT, position: 'supine' as const } }],
            ] as const) {
              core.setInput({ ...input, probe, ...over });
              for (let i = 0; i < 8; i++) core.step(0.05);
              const v = core.lastView!;
              assert.ok(
                !v.hints.some((h) => h.startsWith('Marcador al revés')),
                `${id} ${viewId} rot=${rot} (${cond}): spurious reversed-marker hint (${v.bestViewId}, score=${v.score}, hints=${JSON.stringify(v.hints)})`,
              );
            }
          }
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('preserves DLI shadow, poor-contact and gain hints under uncertainApical and suppresses fanning when contact/shadow dominates', () => {
    const c = loadCaseById('normal-excellent-window');
    const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    const core = new SimulatorCore(c, input);
    try {
      core.step(0.02);
      const res = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(res?.kind === 'canonicalControl');
      const shadowedProbe = { ...res.control, v: res.control.v + 2 };

      // 1. Supine shadowed apical tie -> emits DLI shadow hint and omits «Abanica la sonda...»
      core.setInput({ ...input, patient: { ...REST_PATIENT, position: 'supine' }, probe: shadowedProbe });
      for (let i = 0; i < 8; i++) core.step(0.05);
      const supineV = core.lastView!;
      assert.equal(supineV.bestViewId, null);
      assert.equal(supineV.bestViewName, 'Apical indeterminada');
      assert.ok(supineV.hints.some((h) => /gira al paciente a DLI/i.test(h)), supineV.hints.join(' | '));
      assert.ok(!supineV.hints.some((h) => /Abanica la sonda/.test(h)), supineV.hints.join(' | '));

      // 2. Poor contact apical tie -> emits poor-contact hint and omits «Abanica la sonda...»
      core.setInput({
        ...input,
        patient: { ...REST_PATIENT, position: 'supine' },
        probe: { ...shadowedProbe, pressure: 0.1 },
      });
      for (let i = 0; i < 8; i++) core.step(0.05);
      const contactV = core.lastView!;
      assert.equal(contactV.bestViewId, null);
      assert.equal(contactV.bestViewName, 'Apical indeterminada');
      assert.ok(contactV.hints.some((h) => /Poco contacto/.test(h)), contactV.hints.join(' | '));
      assert.ok(!contactV.hints.some((h) => /Abanica la sonda/.test(h)), contactV.hints.join(' | '));
    } finally {
      core.dispose();
    }

    // 3. Clean-window apical tie with bright cavity display -> emits «Abanica la sonda...» AND overgain hint
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const a4c = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'low');
    const clearFrame = allocPolarFrame(spec);
    clearFrame.transmission.fill(1);
    clearFrame.tissue.fill(Tissue.Blood);
    clearFrame.structure.fill(Structure.LvCavity);
    const brightDisplay = new Uint8ClampedArray(spec.lines * spec.samples).fill(220);
    const farProbe: ProbeControl = { ...a4c, rotationDeg: a4c.rotationDeg + 20, tiltDeg: a4c.tiltDeg + 60 };
    const farBeam = beamFrameFromPose(poseFromControl(thorax, farProbe), 1);
    const cleanTie = analyzeView({
      heart,
      thorax,
      control: farProbe,
      beam: farBeam,
      frame: clearFrame,
      display: brightDisplay,
      settings: { ...DEFAULT_ACQUISITION, gainDb: 18 },
      patient: REST_PATIENT,
    });
    assert.equal(cleanTie.bestViewId, null);
    assert.equal(cleanTie.bestViewName, 'Apical indeterminada');
    assert.ok(cleanTie.hints.some((h) => /Abanica la sonda/.test(h)), cleanTie.hints.join(' | '));
    assert.ok(cleanTie.hints.some((h) => /Exceso de ganancia/.test(h)), cleanTie.hints.join(' | '));
  });
});

describe('Symmetric A5C vs A4C recognition on physical outflowCm2', () => {
  it('recognizes the A5C preset (-4.25°) across all 10 cases (including mvp-primary-mr) without affecting true A4C', () => {
    const input = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    for (const { id } of CASE_INPUTS) {
      const core = new SimulatorCore(loadCaseById(id), input);
      try {
        core.step(0.02);
        const aim = (viewId: string) => {
          const r = core.request({ kind: 'canonicalControl', viewId });
          assert.ok(r?.kind === 'canonicalControl');
          return r.control;
        };
        const a4c = aim('a4c');
        const a5cPreset = nudgedControl(aim('a5c'), -4.25, 0);

        // A5C preset (-4.25°) across ~10 cardiac phases -> 100% recognized as a5c
        core.setInput({ ...input, probe: a5cPreset, settings: { ...input.settings, depthCm: 16 } });
        let checkedA5c = 0;
        let last = core.lastView;
        for (let i = 0; i < 60; i++) {
          core.step(1 / 30);
          const v = core.lastView!;
          if (i < 10 || v === last) {
            last = v;
            continue;
          }
          last = v;
          checkedA5c++;
          assert.equal(
            v.bestViewId,
            'a5c',
            `${id} A5C preset phase ${checkedA5c}: got ${v.bestViewId} (${JSON.stringify(v.perView.slice(0, 3))})`,
          );
        }
        assert.ok(checkedA5c >= 8, `${id}: checked ${checkedA5c} A5C phases`);

        // True A4C and A4C overview stay recognized as a4c
        for (const [label, probe, depthCm, sectorDeg] of [
          ['a4c', a4c, 16, 80],
          ['a4c overview', steerSectorInPlane(a4c, -6), 18, 100],
        ] as const) {
          core.setInput({ ...input, probe, settings: { ...input.settings, depthCm, sectorDeg } });
          for (let i = 0; i < 12; i++) core.step(1 / 30);
          assert.equal(core.lastView?.bestViewId, 'a4c', `${id} ${label}`);
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('keeps physical outflowCm2 gating consistent across quality low and high without flickering slight A4C tilt', () => {
    const rdr = new ProceduralSliceRenderer();
    for (const id of ['mvp-primary-mr', 'mitral-stenosis-severe']) {
      const c = loadCaseById(id);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const a4c = canonicalControl(getViewTarget('a4c'), heart, thorax);
      const a4cTilt2 = nudgedControl(a4c, 2, 0);
      const a5cPreset = nudgedControl(canonicalControl(getViewTarget('a5c'), heart, thorax), -4.25, 0);
      for (const quality of ['low', 'high'] as const) {
        const spec = polarSpecFor(DEFAULT_ACQUISITION, quality);
        const frame = allocPolarFrame(spec);
        for (const [label, probe, expected] of [
          ['a5cPreset', a5cPreset, 'a5c'],
          ['a4c', a4c, 'a4c'],
          ['a4c+2°', a4cTilt2, 'a4c'],
        ] as const) {
          const beam = beamFrameFromPose(poseFromControl(thorax, probe), 1);
          for (const phase of [0.15, 0.45, 0.75]) {
            const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
            rdr.render(
              { heart, thorax, heartPose: pose, physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) },
              beam,
              spec,
              phase,
              frame,
            );
            const v = analyzeView({
              heart,
              thorax,
              control: probe,
              beam,
              frame,
              display: null,
              settings: DEFAULT_ACQUISITION,
              heartPose: pose,
            });
            assert.equal(
              v.bestViewId,
              expected,
              `${id} ${quality} ${label} phase=${phase}: got ${v.bestViewId} (${JSON.stringify(v.perView.slice(0, 3))})`,
            );
          }
        }
      }
    }
  });
});

describe('Canonical non-apical false warnings (PSAX-MV landmarks & suprasternal gain)', () => {
  it('recognizes illuminated basal RV and basal inferolateral wall in PSAX-MV across all 10 cases without false positives in other parasternal views or shadowed slices', () => {
    const rdr = new ProceduralSliceRenderer();
    const psaxMv = getViewTarget('psax-mv');
    const mvSettings = { ...DEFAULT_ACQUISITION, depthCm: 14 };
    const mvSpec = polarSpecFor(mvSettings, 'low');
    const mvFrame = allocPolarFrame(mvSpec);

    for (const ci of CASE_INPUTS) {
      const c = loadCaseById(ci.id);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const physics = scenePhysicsFor(c, mvSettings);
      const ctrl = canonicalControl(psaxMv, heart, thorax);
      const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));

      for (const phase of [0, 0.35]) {
        const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
        rdr.render({ heart, thorax, heartPose: pose, physics }, beam, mvSpec, phase, mvFrame);
        const va = analyzeView({
          heart,
          thorax,
          control: ctrl,
          beam,
          frame: mvFrame,
          display: null,
          settings: mvSettings,
          heartPose: pose,
          windowAttenuation: physics.windowAttenuation,
        });
        assert.equal(va.bestViewId, 'psax-mv', `${ci.id} phase=${phase}: best=${va.bestViewId}`);
        assert.ok(
          !va.hints.some((h) => h.startsWith('Faltan referencias')),
          `${ci.id} phase=${phase}: unexpected missing-landmarks hint ${JSON.stringify(va.hints)}`,
        );
        if (phase === 0) {
          assert.ok(va.visibleLandmarks.includes('rv-basal'), `${ci.id} ED: rv-basal should be visible`);
          assert.ok(
            va.visibleLandmarks.includes('wall-inferolateral-basal'),
            `${ci.id} ED: wall-inferolateral-basal should be visible`,
          );
        }
      }

      // Shadowing the whole frame must prevent tissue fallback from marking basal landmarks visible
      const shadowedFrame = { ...mvFrame, transmission: new Float32Array(mvFrame.transmission.length) };
      const poseEd = computeHeartPose(heart, cycleStateAt(tables, 0));
      const vaShadowed = analyzeView({
        heart,
        thorax,
        control: ctrl,
        beam,
        frame: shadowedFrame,
        display: null,
        settings: mvSettings,
        heartPose: poseEd,
        windowAttenuation: physics.windowAttenuation,
      });
      assert.ok(!vaShadowed.visibleLandmarks.includes('rv-basal'), `${ci.id}: shadowed rv-basal must stay missing`);
      assert.ok(
        !vaShadowed.visibleLandmarks.includes('wall-inferolateral-basal'),
        `${ci.id}: shadowed wall-inferolateral-basal must stay missing`,
      );
    }

    // Zero false positives / misclassifications across plax, psax-av, psax-pm, psax-apex (canonical + nudged)
    for (const vid of ['plax', 'psax-av', 'psax-pm', 'psax-apex'] as const) {
      const vt = getViewTarget(vid);
      const midDepth = Math.round((vt.recommendedDepthRangeCm[0] + vt.recommendedDepthRangeCm[1]) / 2);
      const settings = { ...DEFAULT_ACQUISITION, depthCm: midDepth };
      const spec = polarSpecFor(settings, 'low');
      const frame = allocPolarFrame(spec);
      for (const id of ['normal-excellent-window', 'hfref-severe-mr', 'aortic-regurgitation-severe'] as const) {
        const c = loadCaseById(id);
        const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
        const physics = scenePhysicsFor(c, settings);
        const base = canonicalControl(vt, heart, thorax);
        const pose = computeHeartPose(heart, cycleStateAt(tables, 0));
        for (const [dt, dr] of [[0, 0], [4, 0], [-4, 0]] as const) {
          const ctrl = nudgedControl(base, dt, dr);
          const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
          rdr.render({ heart, thorax, heartPose: pose, physics }, beam, spec, 0, frame);
          const va = analyzeView({
            heart,
            thorax,
            control: ctrl,
            beam,
            frame,
            display: null,
            settings,
            heartPose: pose,
            windowAttenuation: physics.windowAttenuation,
          });
          assert.equal(va.bestViewId, vid, `${id} ${vid} (${dt},${dr}): hijacked by ${va.bestViewId}`);
        }
      }
    }
  });

  it('never flags darkMyocardium or "Ganancia insuficiente" in suprasternal-arch while still catching low gain in LV views', () => {
    const archTarget = getViewTarget('suprasternal-arch');
    for (const id of ['hocm-sam', 'pericardial-effusion-tamponade'] as const) {
      const c = loadCaseById(id);
      const inp = baseInput({ quality: 'low', rendererBackend: 'procedural', patient: REST_PATIENT });
      const core = new SimulatorCore(c, inp);
      try {
        const ctrl = canonicalControl(archTarget, core.models.heart, core.models.thorax);
        for (const depthCm of [16, 17, 18, 20]) {
          core.setInput({ ...inp, probe: ctrl, settings: { ...inp.settings, depthCm } });
          for (let i = 0; i < 15; i++) {
            core.step(0.05);
            const va = core.lastView;
            if (!va) continue;
            assert.equal(va.darkMyocardium, false, `${id} depth=${depthCm}: false darkMyocardium in suprasternal-arch`);
            assert.ok(
              !va.hints.some((h) => h.includes('Ganancia insuficiente')),
              `${id} depth=${depthCm}: false gain hint ${JSON.stringify(va.hints)}`,
            );
          }
        }
      } finally {
        core.dispose();
      }
    }

    // Views WITH an LV cavity (A4C, PLAX) must still flag dark myocardium when gain is too low
    const norm = loadCaseById('normal-excellent-window');
    const inp = baseInput({ quality: 'low', rendererBackend: 'procedural', patient: REST_PATIENT });
    const core = new SimulatorCore(norm, inp);
    try {
      for (const vid of ['a4c', 'plax'] as const) {
        const ctrl = canonicalControl(getViewTarget(vid), core.models.heart, core.models.thorax);
        core.setInput({ ...inp, probe: ctrl, settings: { ...inp.settings, gainDb: -16 } });
        for (let i = 0; i < 6; i++) core.step(0.1);
        const va = core.lastView!;
        assert.equal(va.darkMyocardium, true, `${vid} at -16 dB must still flag darkMyocardium`);
        assert.ok(
          va.hints.some((h) => h.includes('Ganancia insuficiente')),
          `${vid} at -16 dB must still emit Ganancia insuficiente, got ${JSON.stringify(va.hints)}`,
        );
      }
    } finally {
      core.dispose();
    }
  });
});

describe('Guided view transitions under uncertainApical and tightened switching deadband', () => {
  const isMove = (h: string) => /^(Rota|Abanica|Rockea|Desliza)/.test(h);

  it('replaces generic uncertainApical text with guided poseHints toward hintViewId while preserving unguided fallback', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const a4c = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'low');
    const clearFrame = allocPolarFrame(spec);
    clearFrame.transmission.fill(1);
    clearFrame.tissue.fill(Tissue.Blood);
    clearFrame.structure.fill(Structure.LvCavity);
    const farProbe: ProbeControl = { ...a4c, rotationDeg: a4c.rotationDeg + 20, tiltDeg: a4c.tiltDeg + 60 };
    const farBeam = beamFrameFromPose(poseFromControl(thorax, farProbe), 1);

    // 1. Guided to another apical view ('a2c'): emits active poseHints and omits generic text
    const guided = analyzeView({
      heart,
      thorax,
      control: farProbe,
      beam: farBeam,
      frame: clearFrame,
      display: null,
      settings: DEFAULT_ACQUISITION,
      patient: REST_PATIENT,
      hintViewId: 'a2c',
    });
    assert.equal(guided.bestViewId, null);
    assert.equal(guided.bestViewName, 'Apical indeterminada');
    assert.ok(guided.hints.some(isMove), `expected guided pose hint, got ${JSON.stringify(guided.hints)}`);
    assert.ok(
      !guided.hints.some((h) => h.startsWith('Dos planos apicales')),
      `unexpected generic uncertainApical hint: ${JSON.stringify(guided.hints)}`,
    );

    // 2. Hint in a different window ('plax'): falls back to generic uncertainApical text
    const otherWindow = analyzeView({
      heart,
      thorax,
      control: farProbe,
      beam: farBeam,
      frame: clearFrame,
      display: null,
      settings: DEFAULT_ACQUISITION,
      patient: REST_PATIENT,
      hintViewId: 'plax',
    });
    assert.ok(otherWindow.hints.some((h) => h.startsWith('Dos planos apicales')));
    assert.ok(!otherWindow.hints.some(isMove));

    // 3. Full transitions a4c -> a2c and a4c -> a3c across cases emit 0 generic uncertainApical texts
    const inp = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    let genericCount = 0;
    let uncertainGuidedMoves = 0;
    for (const id of ['normal-excellent-window', 'hfref-severe-mr', 'hocm-sam'] as const) {
      const core = new SimulatorCore(loadCaseById(id), inp);
      try {
        const start = canonicalControl(getViewTarget('a4c'), core.models.heart, core.models.thorax);
        for (const targetId of ['a2c', 'a3c'] as const) {
          const to = canonicalControl(getViewTarget(targetId), core.models.heart, core.models.thorax);
          for (let step = 1; step <= 9; step++) {
            const t = step / 10;
            const probe: ProbeControl = {
              ...start,
              u: start.u + (to.u - start.u) * t,
              v: start.v + (to.v - start.v) * t,
              rotationDeg: start.rotationDeg + (to.rotationDeg - start.rotationDeg) * t,
              tiltDeg: start.tiltDeg + (to.tiltDeg - start.tiltDeg) * t,
              rockDeg: start.rockDeg + (to.rockDeg - start.rockDeg) * t,
            };
            core.setInput({ ...inp, probe, hintViewId: targetId });
            for (let i = 0; i < 6; i++) core.step(0.05);
            const v = core.lastView!;
            if (v.hints.some((h) => h.startsWith('Dos planos apicales'))) genericCount++;
            if (v.bestViewId === null && v.hints.some(isMove)) uncertainGuidedMoves++;
          }
        }
      } finally {
        core.dispose();
      }
    }
    assert.equal(genericCount, 0, 'guided apical transitions must emit zero generic uncertainApical hints');
    assert.ok(uncertainGuidedMoves > 0, 'expected at least one uncertainApical transition frame with guided pose hints');
  });

  it('tightens the poseHints deadband while switching views so psax-pm -> psax-apex does not go silent early', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const apexView = getViewTarget('psax-apex');
    const apexCtrl = canonicalControl(apexView, heart, thorax);
    const canon = canonicalBeam(apexView, heart, thorax);
    // 3.5° off psax-apex (inside the regular 5° deadband, outside the 2° switching deadband)
    const nearApex = nudgedControl(apexCtrl, -3.5, 0);
    assert.deepEqual(
      poseHints(apexView, heart, thorax, nearApex, 3.5, 2, 0.2, canon, false),
      [],
      'steady same-view deadband (<5°, <10°, <1.2 cm) stays silent',
    );
    const switching = poseHints(apexView, heart, thorax, nearApex, 3.5, 2, 0.2, canon, true);
    assert.ok(
      switching.some(isMove),
      `switchingView=true must keep guiding within 2–5°, got ${JSON.stringify(switching)}`,
    );
    assert.deepEqual(
      poseHints(apexView, heart, thorax, apexCtrl, 1.5, 3, 0.3, canon, true),
      [],
      'switchingView=true goes silent once inside <2°, <4°, <0.4 cm',
    );

    // End-to-end psax-pm -> psax-apex: any frame still classified as psax-pm while targeting psax-apex keeps guiding
    const inp = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    const core = new SimulatorCore(c, inp);
    try {
      const pm = canonicalControl(getViewTarget('psax-pm'), core.models.heart, core.models.thorax);
      const apex = canonicalControl(apexView, core.models.heart, core.models.thorax);
      const tiltDelta = apex.tiltDeg - pm.tiltDeg;
      for (const frac of [0, 0.25, 0.5, 0.75, 0.85]) {
        const probe = nudgedControl(pm, tiltDelta * frac, 0);
        core.setInput({ ...inp, probe, hintViewId: 'psax-apex' });
        for (let i = 0; i < 6; i++) core.step(0.05);
        const v = core.lastView!;
        if (v.bestViewId !== 'psax-apex') {
          assert.ok(
            v.hints.some(isMove),
            `psax-pm->psax-apex frac=${frac} (best=${v.bestViewId}) went silent: ${JSON.stringify(v.hints)}`,
          );
        }
      }
    } finally {
      core.dispose();
    }
  });
});
