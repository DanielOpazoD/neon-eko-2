import { describe, it, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { initialRailMini, parsePrefs, pickPrefs, PERSISTED_PREF_KEYS } from './prefs';
import {
  START_PROBE,
  flowAngleBadgeOn,
  imageSegmentsOn,
  intercostalTagOn,
  navigatorLayers,
  segmentLayerOn,
  useHudStore,
  useSimStore,
} from './store';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { DEFAULT_SPECTRAL, SPECTRAL_MODE_DEFAULTS } from '@/simulator/doppler/spectral/spectrum';
import { baseInput } from '@/simulator/core/baseInput';
import type { FrameAcquisition, PhaseMarks, SimOutput, SimRequest } from '@/simulator/core/protocol';
import { parseReviewReport, type ReviewMarker, type ReviewReport } from './review';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import { frameOfSession } from './store/helpers';
import { frameBus } from './frameBus';
import { buildInput } from './useSimulation';
import { nudgedControl, steerSectorInPlane } from '@/simulator/probe/pose';
import { probeAngleDifferences } from '@/simulator/probe/poseComparison';
import { AUTO_PRESET_GLIDE_MAX_MS, presetDurationMs } from '@/simulator/probe/interpolate';
import type { Measurement } from '@/simulator/measurements/types';

describe('UI preferences schema (prefs.ts)', () => {
  it('accepts valid keys, strips unknown keys, and drops wrong-typed entries without throwing', () => {
    assert.deepEqual(parsePrefs(null), {});
    assert.deepEqual(parsePrefs('corrupt'), {});
    assert.deepEqual(parsePrefs([1, 2, 3]), {});

    const parsed = parsePrefs({
      showTorso: false,
      consoleTab: 'doppler',
      segmentModel: 'LV_16',
      roomMode: true,
      // wrong types -> must be dropped individually
      showHud: 'yes',
      consoleTabInvalid: 'nope',
      navSkin: 123,
      // unknown / legacy keys -> must be dropped
      legacyFlag: true,
      guidanceOpen: true, // explicitly non-persisted
    });

    assert.equal(parsed.showTorso, false);
    assert.equal(parsed.consoleTab, 'doppler');
    assert.equal(parsed.segmentModel, 'LV_16');
    assert.equal(parsed.roomMode, true);
    assert.equal('showHud' in parsed, false);
    assert.equal('navSkin' in parsed, false);
    assert.equal('legacyFlag' in parsed, false);
    assert.equal('guidanceOpen' in parsed, false);
  });

  it('pickPrefs extracts only the persisted key set from UiPrefs', () => {
    const ui = useSimStore.getState().ui;
    const picked = pickPrefs(ui);
    assert.deepEqual(Object.keys(picked).sort(), [...PERSISTED_PREF_KEYS].sort());
    assert.equal(ui.devMode, false);
    assert.equal(ui.tutorialDone, true);
  });

  it('saves the rail only as the user\'s choice: a rail folded by the 1001–1040 px default opens again on a wide screen', () => {
    const ui = useSimStore.getState().ui;
    const roundTrip = (u: typeof ui) => parsePrefs(JSON.parse(JSON.stringify(pickPrefs(u))));
    // first visit at 1024 px: folded by default; any other preference write must not turn that into a choice
    const atTablet = roundTrip({ ...ui, railMini: initialRailMini({}, true), railChoice: undefined, showEcg: false });
    assert.equal('railChoice' in atTablet, false);
    assert.equal(initialRailMini(atTablet, false), false, 'reloaded at 1440 px the rail is open');
    assert.equal(initialRailMini(atTablet, true), true);
    // a choice the user made wins at every width
    const folded = roundTrip({ ...ui, railMini: true, railChoice: true });
    assert.equal(initialRailMini(folded, false), true);
    const opened = roundTrip({ ...ui, railMini: false, railChoice: false });
    assert.equal(initialRailMini(opened, true), false);
    // the old always-saved key: true was always the user folding it (its default was open), false stays automatic
    assert.equal(parsePrefs({ railMini: true }).railChoice, true);
    assert.equal(parsePrefs({ railMini: false }).railChoice, undefined);
    assert.equal('railMini' in parsePrefs({ railMini: true }), false);
  });

  it('disabling devMode automatically closes devPanel, showPhysics, reviewMode and dev console tabs', () => {
    const s = useSimStore.getState();
    s.setUi({
      devMode: true,
      devPanel: true,
      showPhysics: true,
      reviewMode: true,
      consoleTab: 'lab',
    });
    assert.equal(useSimStore.getState().ui.devMode, true);
    assert.equal(useSimStore.getState().ui.devPanel, true);
    assert.equal(useSimStore.getState().ui.consoleTab, 'lab');

    useSimStore.getState().setUi({ devMode: false });
    const after = useSimStore.getState().ui;
    assert.equal(after.devMode, false);
    assert.equal(after.devPanel, false);
    assert.equal(after.showPhysics, false);
    assert.equal(after.reviewMode, false);
    assert.equal(after.consoleTab, 'adquirir');
  });

  it('automatically switches patient posture to subcostal-supine on subcostal presets and restores left-lateral on transthoracic views', () => {
    const s = useSimStore.getState();
    s.setMode('sandbox');
    s.setPatient({ position: 'left-lateral', respiration: 'expiration' });

    s.startPresetView('subcostal-ivc');
    assert.equal(useSimStore.getState().patient.position, 'subcostal-supine');

    s.startPresetView('plax');
    assert.equal(useSimStore.getState().patient.position, 'left-lateral');

    // leaving the subcostal window ends the cava's sniff: the apical view is acquired in expiration
    s.setPatient({ position: 'subcostal-supine', respiration: 'inspiration' });
    s.startPresetView('a2c');
    assert.deepEqual(
      [useSimStore.getState().patient.position, useSimStore.getState().patient.respiration],
      ['left-lateral', 'expiration'],
    );
    // free breathing is the learner's choice, and it stays
    s.setPatient({ position: 'subcostal-supine', respiration: 'free-breathing' });
    s.startPresetView('a2c');
    assert.equal(useSimStore.getState().patient.respiration, 'free-breathing');
    // inspiration chosen in a transthoracic window stays too: only the subcostal exit resets it
    s.setPatient({ position: 'left-lateral', respiration: 'inspiration' });
    s.startPresetView('a4c');
    assert.equal(useSimStore.getState().patient.respiration, 'inspiration');
    s.setPatient({ respiration: 'expiration' });

    // Exam mode must never auto-switch posture via preset views
    s.setMode('exam');
    s.setPatient({ position: 'left-lateral' });
    s.startPresetView('subcostal-ivc');
    assert.equal(useSimStore.getState().patient.position, 'left-lateral');
    s.setMode('sandbox');
  });
});

describe('SimStore clamping, cine controls, modality memory and exam policy', () => {
  beforeEach(() => {
    // Reset to clean sandbox defaults before every test
    const s = useSimStore.getState();
    s.setMode('sandbox');
    s.loadCase('normal-excellent-window');
    s.setModality('2d');
    s.setSettings({ ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] });
    s.setUi({
      imageSegments: false,
      navSegments: false,
      devPanel: false,
      showPhysics: false,
      reviewMode: false,
    });
    useHudStore.getState().setHud(null);
  });

  it('clamps acquisition settings including SRI, spatialCompound, TGC and focus <= depth', () => {
    const s = useSimStore.getState();
    s.setSettings({
      depthCm: 100,
      sectorDeg: 10,
      gainDb: 99,
      dynamicRangeDb: 5,
      frequencyMHz: 9,
      focusCm: 50,
      persistence: 2,
      sri: 1.8,
      spatialCompound: -0.5,
      zoom: 10,
    });
    let st = useSimStore.getState().settings;
    assert.equal(st.depthCm, 30);
    assert.equal(st.sectorDeg, 30);
    assert.equal(st.gainDb, 30);
    assert.equal(st.dynamicRangeDb, 30);
    assert.equal(st.frequencyMHz, 5);
    assert.equal(st.focusCm, 30);
    assert.equal(st.persistence, 0.9);
    assert.equal(st.sri, 1);
    assert.equal(st.spatialCompound, 0);
    assert.equal(st.zoom, 2.5);

    // Reducing depth pulls focus inward
    useSimStore.getState().setSettings({ depthCm: 10 });
    st = useSimStore.getState().settings;
    assert.equal(st.depthCm, 10);
    assert.ok(st.focusCm <= 10);

    // TGC per-band clamp & reset
    useSimStore.getState().setTgc(2, 40);
    useSimStore.getState().setTgc(5, -40);
    assert.equal(useSimStore.getState().settings.tgcDb[2], 15);
    assert.equal(useSimStore.getState().settings.tgcDb[5], -15);
    useSimStore.getState().resetTgc();
    assert.deepEqual(useSimStore.getState().settings.tgcDb, [0, 0, 0, 0, 0, 0, 0, 0]);
  });

  it('clamps probe position/angles and wraps rotationDeg into [-180, 180)', () => {
    useSimStore.getState().setProbe({
      u: 50,
      v: -50,
      rotationDeg: 270,
      tiltDeg: 120,
      rockDeg: -120,
      pressure: 3,
    });
    const p = useSimStore.getState().probe;
    assert.equal(p.u, 14);
    assert.equal(p.v, -12);
    assert.equal(p.rotationDeg, -90);
    assert.equal(p.tiltDeg, 70);
    assert.equal(p.rockDeg, -60);
    assert.equal(p.pressure, 1);

    useSimStore.getState().resetProbe();
    assert.deepEqual(useSimStore.getState().probe, START_PROBE);
  });

  it('a tilt the drifted dial would stop turns the probe as held, and a slide then leaves the angles where they are', () => {
    // the hand summed to a 69° tilt dial on a probe rocked 65° and otherwise square to the skin
    const rocked = { x: 0, y: Math.sin((65 * Math.PI) / 360), z: 0, w: Math.cos((65 * Math.PI) / 360) };
    const start = { ...START_PROBE, rotationDeg: 0, tiltDeg: 69, rockDeg: 0,
      grip: { rotationDeg: 0, tiltDeg: 69, rockDeg: 0, orientation: rocked } };
    useSimStore.setState({ probe: start });
    const sim = useSimStore.getState();
    for (let i = 0; i < 5; i++) sim.nudgeProbe({ tiltDeg: 3 });
    const tilted = useSimStore.getState().probe;
    assert.ok(Math.abs(probeAngleDifferences(start, tilted).fan - 15) < 1e-6);
    // only the pressed tilt dial is re-read (15); the unpressed rock dial stays 0
    assert.ok(Math.abs(tilted.tiltDeg - 15) < 1e-6 && tilted.rockDeg === 0, JSON.stringify(tilted));
    // a genuinely pressed dial re-read past ±60° (rock -59 -> re-read 65 -> stepped -3° to 62) stays past its limit
    // on slide and steps 1° from the slider without snapping back into range
    const pastStart = { ...START_PROBE, rotationDeg: 0, tiltDeg: 0, rockDeg: -59,
      grip: { rotationDeg: 0, tiltDeg: 0, rockDeg: -59, orientation: rocked } };
    useSimStore.setState({ probe: pastStart });
    sim.nudgeProbe({ rockDeg: -3 });
    const past = useSimStore.getState().probe;
    assert.ok(Math.abs(past.rockDeg - 62) < 1e-6 && past.tiltDeg === 0, JSON.stringify(past));
    sim.setProbe({ u: past.u + 1 });
    sim.nudgeProbe({ v: 0.5 });
    const slid = useSimStore.getState().probe;
    const d = probeAngleDifferences(past, slid);
    assert.ok(d.twist + d.fan + d.rock < 1e-9, JSON.stringify(d));
    // the rock slider shows 60: a 1° step down turns the probe 1°, it does not snap the dial into range
    sim.setProbe({ rockDeg: 59 });
    const rocked1 = useSimStore.getState().probe;
    const r = probeAngleDifferences(slid, rocked1);
    assert.ok(Math.abs(Math.hypot(r.twist, r.fan, r.rock) - 1) < 1e-6, JSON.stringify(r));
    assert.ok(rocked1.rockDeg > 60, `${rocked1.rockDeg}`);
    sim.resetProbe();
  });

  it('opens subcostal four-chamber at 2 MHz and retains manual settings and other presets', async (t) => {
    t.mock.method(frameBus, 'request', async (request: SimRequest) => request.kind === 'canonicalControl'
      ? { kind: 'canonicalControl', control: START_PROBE }
      : null);
    const sim = useSimStore.getState();
    const acquire = async (view: string) => {
      await sim.startPresetView(view, { byLearner: true });
      sim.tickPresetAnimation(Infinity);
    };
    const current = () => buildInput({ width: 512, height: 424 }).settings;
    const baseline = current();
    await acquire('subcostal-4c');
    // the default 16 cm is below the subcostal 4C's range (18-24): the button brings it to 18; the views after it open at
    // their own depth again
    assert.deepEqual(current(), { ...baseline, frequencyMHz: 2, depthCm: 18 });
    for (const tiltDeg of [4, -8, 4]) {
      sim.nudgeProbe({ tiltDeg });
      assert.equal(current().frequencyMHz, 2);
    }
    await acquire('subcostal-ivc');
    assert.deepEqual(current(), baseline);
    await acquire('subcostal-4c');
    sim.setSettings({ frequencyMHz: 3 });
    await acquire('plax');
    assert.deepEqual(current(), { ...baseline, frequencyMHz: 3 });
    await acquire('subcostal-4c');
    assert.equal(current().frequencyMHz, 3);
    sim.setSettings({ frequencyMHz: baseline.frequencyMHz });
    await acquire('subcostal-4c');
    sim.setModality('color');
    assert.deepEqual(current(), { ...baseline, depthCm: 18 });
  });

  it('sets the IVC sweep during a preset even with manual respiration and releases it on reset', async (t) => {
    const get = useSimStore.getState;
    const ivc = { ...START_PROBE, u: 0, v: -9.5 };
    t.mock.method(frameBus, 'request', async () => ({ kind: 'canonicalControl', control: ivc }));
    useHudStore.getState().setHud({ view: { bestViewId: 'plax', probe: START_PROBE } } as SimOutput);
    get().setPatient({ respiration: 'breath-hold' });
    const moving = get().startPresetView('subcostal-ivc');
    get().setModality('m-mode');
    assert.equal(get().spectral.sweepSpeedMmPerS, 25);
    await moving;
    get().tickPresetAnimation(Infinity);
    assert.equal(get().patient.respiration, 'breath-hold');
    useHudStore.getState().setHud({ view: { bestViewId: 'subcostal-ivc', probe: get().probe } } as SimOutput);
    get().resetProbe();
    assert.equal(get().spectral.sweepSpeedMmPerS, DEFAULT_SPECTRAL.sweepSpeedMmPerS);
    get().setModality('2d');
    get().setModality('m-mode');
    assert.equal(get().spectral.sweepSpeedMmPerS, DEFAULT_SPECTRAL.sweepSpeedMmPerS);
    get().setSpectral({ sweepSpeedMmPerS: 25 });
    get().resetProbe();
    assert.equal(get().spectral.sweepSpeedMmPerS, 25);
  });

  it('uses the hand-placed subcostal view for M-mode even if the previous preset still owns the breath', async (t) => {
    const get = useSimStore.getState;
    const ivc = { ...START_PROBE, u: 0, v: -9.5 };
    t.mock.method(frameBus, 'request', async () => ({ kind: 'canonicalControl', control: ivc }));
    await get().startPresetView('subcostal-ivc');
    get().tickPresetAnimation(Infinity);
    get().nudgeProbe({ rotationDeg: 85 });
    useHudStore.getState().setHud({ view: { bestViewId: 'subcostal-4c', probe: get().probe } } as SimOutput);
    assert.equal(get().respirationSource, 'ivc');
    get().setModality('m-mode');
    assert.equal(get().spectral.sweepSpeedMmPerS, DEFAULT_SPECTRAL.sweepSpeedMmPerS);
    get().setModality('2d');
    get().setPatient({ respiration: 'inspiration' });
    get().nudgeProbe({ rotationDeg: -85 });
    useHudStore.getState().setHud({ view: { bestViewId: 'subcostal-ivc', probe: get().probe } } as SimOutput);
    get().setModality('m-mode');
    assert.equal(get().spectral.sweepSpeedMmPerS, 25);
    get().setProbe(START_PROBE);
    assert.equal(get().spectral.sweepSpeedMmPerS, DEFAULT_SPECTRAL.sweepSpeedMmPerS);
  });

  it('releases the automatic sweep and frequency together on a slide out of the subcostal window', () => {
    const get = useSimStore.getState;
    const pose = { ...START_PROBE, u: 0, v: -9.5 };
    useSimStore.setState({
      probe: pose, modality: 'm-mode', presetFrequency: { viewId: 'subcostal-4c', pose },
      settings: { ...get().settings, frequencyMHz: 2 },
      spectral: { ...get().spectral, sweepSpeedMmPerS: 25 },
    });
    get().setProbe(START_PROBE);
    assert.equal(get().presetFrequency, null);
    assert.equal(get().settings.frequencyMHz, DEFAULT_ACQUISITION.frequencyMHz);
    assert.equal(get().spectral.sweepSpeedMmPerS, DEFAULT_SPECTRAL.sweepSpeedMmPerS);
  });

  it('keeps the new PW velocity window when an instant jump also releases the IVC sweep', async (t) => {
    const get = useSimStore.getState;
    t.mock.method(frameBus, 'request', async () => ({ kind: 'canonicalControl', control: START_PROBE }));
    useSimStore.setState({
      modality: 'pw', targetViewId: 'subcostal-ivc',
      spectral: { ...get().spectral, sweepSpeedMmPerS: 25, baselineShiftMps: -0.1, gainDb: 3 },
    });
    await get().startPresetView('a4c', { instant: true });
    assert.equal(get().spectral.sweepSpeedMmPerS, DEFAULT_SPECTRAL.sweepSpeedMmPerS);
    assert.equal(get().spectral.baselineShiftMps, 0.3);
    assert.equal(get().spectral.gainDb, 3);
  });

  it('a pressed preset opens at its own depth in its view range; the learner\'s and auto-measure\'s depths stay', async (t) => {
    t.mock.method(frameBus, 'request', async (request: SimRequest) => request.kind === 'canonicalControl'
      ? { kind: 'canonicalControl', control: START_PROBE }
      : null);
    const sim = useSimStore.getState();
    const depthAfter = async (view: string, byLearner = true) => {
      await sim.startPresetView(view, byLearner ? { byLearner } : undefined);
      sim.tickPresetAnimation(Infinity);
      return useSimStore.getState().settings.depthCm;
    };
    // the A4C overview opens at 18 cm; the PSAX presets after it come back into 12-16, PSAX apex into 10-14
    assert.equal(await depthAfter('a4c'), 18);
    assert.equal(await depthAfter('psax-mv'), 16);
    assert.equal(await depthAfter('a4c'), 18);
    assert.equal(await depthAfter('psax-apex'), 14);
    // the next views start from their own depth, not from the PSAX apex's 14 cm, which cut off the atria
    assert.equal(await depthAfter('a2c'), 16);
    assert.equal(await depthAfter('psax-apex'), 14);
    assert.equal(await depthAfter('plax'), 16);
    assert.equal(await depthAfter('psax-apex'), 14);
    assert.equal(await depthAfter('rv-focused'), 16);
    // a depth the learner set stays, in range or not
    sim.setSettings({ depthCm: 18 });
    assert.equal(await depthAfter('psax-mv'), 18);
    sim.setSettings({ depthCm: 15 });
    assert.equal(await depthAfter('plax'), 15);
    assert.equal(await depthAfter('subcostal-4c'), 15);
    // the auto-measure jumps (no byLearner) leave even a preset's depth where it is
    sim.setSettings({ depthCm: DEFAULT_ACQUISITION.depthCm });
    assert.equal(await depthAfter('subcostal-4c', false), DEFAULT_ACQUISITION.depthCm);
    assert.equal(await depthAfter('a4c'), 18);
    assert.equal(await depthAfter('psax-av', false), 18);
    // the focus follows a shallower depth
    sim.setSettings({ depthCm: DEFAULT_ACQUISITION.depthCm, focusCm: 15 });
    assert.equal(await depthAfter('psax-apex'), 14);
    assert.equal(useSimStore.getState().settings.focusCm, 14);
  });

  it('a one-click jump glides in at most 1 s; a pressed preset keeps its full glide', async (t) => {
    const far = { ...START_PROBE, u: START_PROBE.u + 5, v: START_PROBE.v + 4, rotationDeg: 115, tiltDeg: 20 };
    t.mock.method(frameBus, 'request', async (request: SimRequest) => request.kind === 'canonicalControl'
      ? { kind: 'canonicalControl', control: far }
      : null);
    const sim = useSimStore.getState();
    const glide = async (from: typeof far, byLearner: boolean) => {
      sim.resetProbe();
      sim.setProbe(from);
      await sim.startPresetView('psax-mv', byLearner ? { byLearner } : undefined);
      const anim = useSimStore.getState().presetAnim!;
      sim.tickPresetAnimation(Infinity);
      return { ms: anim.durationMs, full: presetDurationMs(anim.from, anim.to) };
    };
    // a long jump: the learner's press keeps today's glide (here 2.8 s), the one-click jump takes 1 s
    const pressed = await glide(START_PROBE, true);
    assert.ok(pressed.full > 2500, String(pressed.full));
    assert.equal(pressed.ms, pressed.full);
    const auto = await glide(START_PROBE, false);
    assert.equal(auto.full, pressed.full);
    assert.equal(auto.ms, AUTO_PRESET_GLIDE_MAX_MS);
    // a short jump keeps its own glide either way, never a teleport
    const near = { ...far, tiltDeg: far.tiltDeg - 2 };
    for (const byLearner of [true, false]) {
      const short = await glide(near, byLearner);
      assert.ok(short.full < AUTO_PRESET_GLIDE_MAX_MS, String(short.full));
      assert.equal(short.ms, short.full);
    }
    assert.equal(useSimStore.getState().probe.u, far.u);
  });

  it('opens the papillary preset at the console frequency, aortic regurgitation included, and returns to the same PLAX', async (t) => {
    // the AR papillary preset turns from the PLAX space (3rd) while its PLAX climbs to the 2nd for the dilated root
    const plax = { ...START_PROBE, u: 2.2, v: 4.1442, rotationDeg: 7 };
    const psax = nudgedControl({ ...plax, v: 1.41 }, 0, 90);
    t.mock.method(frameBus, 'request', async (request: SimRequest) => request.kind === 'canonicalControl'
      ? { kind: 'canonicalControl', control: request.viewId === 'psax-pm' ? psax : plax }
      : null);
    const sim = useSimStore.getState();
    const state = useSimStore.getState;
    const acquire = async (view: string) => {
      await sim.startPresetView(view);
      sim.tickPresetAnimation(Infinity);
    };
    const settings = () => buildInput({ width: 512, height: 424 }).settings;
    sim.loadCase('aortic-regurgitation-severe');
    sim.setAnatomy('analytic');
    await acquire('plax');
    const baseline = state();
    await acquire('psax-pm');
    assert.deepEqual(state().probe, steerSectorInPlane(psax, -8.5));
    assert.deepEqual(settings(), baseline.settings);
    assert.equal(settings().harmonicScatterElevation, undefined);
    assert.equal(state().presetFrequency, null);
    await acquire('plax');
    assert.deepEqual(state().probe, baseline.probe);
    assert.deepEqual(state().settings, baseline.settings);
    sim.loadCase('normal-excellent-window');
  });

  it('handles freeze, cine offset bounds, stepCine wrap-around and playback speed', () => {
    useHudStore.getState().setHud({ cineLength: 10 } as SimOutput);
    useSimStore.getState().toggleFreeze();
    assert.equal(useSimStore.getState().frozen, true);
    assert.equal(useSimStore.getState().cineOffset, 0);

    useSimStore.getState().setCineOffset(-99);
    assert.equal(useSimStore.getState().cineOffset, -9);

    useSimStore.getState().setCineOffset(5);
    assert.equal(useSimStore.getState().cineOffset, 0);

    // Stepping at newest (0) wraps to oldest (-(length - 1) = -9), then increments toward 0
    useSimStore.getState().stepCine();
    assert.equal(useSimStore.getState().cineOffset, -9);
    useSimStore.getState().stepCine();
    assert.equal(useSimStore.getState().cineOffset, -8);

    useSimStore.getState().setCineSpeed(0.25);
    assert.equal(useSimStore.getState().cineSpeed, 0.25);

    // Unfreezing resets offset and playback
    useSimStore.getState().setCinePlaying(true);
    useSimStore.getState().toggleFreeze();
    assert.equal(useSimStore.getState().frozen, false);
    assert.equal(useSimStore.getState().cineOffset, 0);
    assert.equal(useSimStore.getState().cinePlaying, false);
  });

  it('plays a frozen cine over its whole beats, R wave to R wave', () => {
    useHudStore.getState().setHud({ cineLength: 10, cineLoop: { first: -7, last: -2 } } as SimOutput);
    useSimStore.getState().toggleFreeze();
    assert.equal(useSimStore.getState().cineOffset, 0);
    const visited: number[] = [];
    for (let i = 0; i < 13; i++) {
      useSimStore.getState().stepCine();
      visited.push(useSimStore.getState().cineOffset);
    }
    // from the newest frame to the first of the whole beats, then -7..-2 again and again: never the partial beats
    assert.deepEqual(visited, [-7, -6, -5, -4, -3, -2, -7, -6, -5, -4, -3, -2, -7]);
    // scrubbed outside the loop, playback resumes at its start
    useSimStore.getState().setCineOffset(-9);
    useSimStore.getState().stepCine();
    assert.equal(useSimStore.getState().cineOffset, -7);
    useSimStore.getState().toggleFreeze();
    assert.equal(useSimStore.getState().frozen, false);
  });

  it('keeps a frozen strip\'s cine on the frames the strip shows (cineFirst)', () => {
    useHudStore.getState().setHud({ cineLength: 96, cineLoop: null, cineFirst: -35 } as SimOutput);
    useSimStore.getState().toggleFreeze();
    useSimStore.getState().setCineOffset(-95);
    assert.equal(useSimStore.getState().cineOffset, -35);
    useSimStore.getState().setCineOffset(-20);
    assert.equal(useSimStore.getState().cineOffset, -20);
    // without a whole beat on the strip, Play wraps from the newest frame to the oldest one the strip shows
    useSimStore.getState().setCineOffset(0);
    useSimStore.getState().stepCine();
    assert.equal(useSimStore.getState().cineOffset, -35);
    // a whole-beat loop inside the strip wins
    useHudStore.getState().setHud({ cineLength: 96, cineLoop: { first: -30, last: -4 }, cineFirst: -35 } as SimOutput);
    useSimStore.getState().setCineOffset(0);
    useSimStore.getState().stepCine();
    assert.equal(useSimStore.getState().cineOffset, -30);
    useSimStore.getState().toggleFreeze();
  });

  it('holds the probe on a frozen image and lets it move again on resume', () => {
    const sim = () => useSimStore.getState();
    sim().resetProbe();
    sim().toggleFreeze();
    assert.equal(sim().frozen, true);
    const held = sim().probe;
    sim().nudgeProbe({ u: 1, rotationDeg: 9 });
    sim().setProbe({ tiltDeg: 12, pressure: 0.2 });
    assert.equal(sim().probe, held, 'the keys, dial and sliders of a frozen image leave the probe where it was frozen');

    sim().toggleFreeze();
    sim().nudgeProbe({ u: 1 });
    sim().setProbe({ tiltDeg: 12 });
    assert.equal(sim().probe.u, held.u + 1);
    assert.equal(sim().probe.tiltDeg, 12);
    sim().resetProbe();
  });

  it('preserves independent spectral velocity scales across PW, CW and TDI switches and enforces PW Nyquist limit', () => {
    useSimStore.getState().setModality('pw');
    // Requesting above physical PW Nyquist at gateDepthCm=9 / 2.5 MHz is physically constrained
    useSimStore.getState().setSpectral({ scaleMps: 2.5 });
    const nyqCapped = useSimStore.getState().spectral.scaleMps;
    assert.ok(nyqCapped > 0.8 && nyqCapped < 1.3, `Expected Nyquist-capped PW scale, got ${nyqCapped}`);

    // A valid sub-Nyquist PW scale + baseline shift is remembered independently of CW
    useSimStore.getState().setSpectral({ scaleMps: 0.9, baselineShiftMps: -0.2 });
    useSimStore.getState().setModality('cw');
    assert.equal(useSimStore.getState().spectral.scaleMps, SPECTRAL_MODE_DEFAULTS.cw.scaleMps);

    useSimStore.getState().setSpectral({ scaleMps: 5.5 });
    useSimStore.getState().setModality('pw');
    assert.equal(useSimStore.getState().spectral.scaleMps, 0.9);
    assert.equal(useSimStore.getState().spectral.baselineShiftMps, -0.2);

    useSimStore.getState().setModality('cw');
    assert.equal(useSimStore.getState().spectral.scaleMps, 5.5);
  });

  it('enforces exam mode policy: resets session and hides hints, segments, dev tools and heart anatomy', () => {
    useSimStore.getState().setUi({
      imageSegments: true,
      navSegments: true,
      devPanel: true,
      showPhysics: true,
      reviewMode: true,
    });
    useSimStore.getState().setProbe({ u: 8, v: -4 });
    useSimStore.getState().setArtifactLab({ sideLobe: 0.5, mirror: 0.2, beamWidth: 0.1, clutter: 0.1 });

    // In sandbox, overlays are enabled
    assert.equal(imageSegmentsOn(useSimStore.getState()), true);
    assert.equal(segmentLayerOn(useSimStore.getState()), true);
    assert.equal(flowAngleBadgeOn(useSimStore.getState()), true);
    assert.equal(navigatorLayers(useSimStore.getState()).heart, true);

    // Enter exam mode with fixed case
    useSimStore.getState().setMode('exam', 'aortic-stenosis-severe');
    const exam = useSimStore.getState();
    assert.equal(exam.mode, 'exam');
    assert.equal(exam.caseId, 'aortic-stenosis-severe');
    assert.deepEqual(exam.probe, START_PROBE);
    assert.equal(exam.artifactLab, null);
    assert.equal(exam.ui.devPanel, false);
    assert.equal(exam.ui.showPhysics, false);
    assert.equal(exam.ui.reviewMode, false);
    assert.equal(exam.ui.showHints, false);
    assert.equal(imageSegmentsOn(exam), false);
    assert.equal(segmentLayerOn(exam), false);
    // the θ beam–flow badge reads the model's flow direction: off in exam, and with «Ayudas de vista» off
    assert.equal(flowAngleBadgeOn(exam), false);
    // exam mode alone keeps it off, even with the hints flag back on
    assert.equal(flowAngleBadgeOn({ ...exam, ui: { ...exam.ui, showHints: true } }), false);
    assert.equal(flowAngleBadgeOn({ ...exam, mode: 'sandbox', ui: { ...exam.ui, showHints: false } }), false);
    assert.equal(flowAngleBadgeOn({ ...exam, mode: 'guided', ui: { ...exam.ui, showHints: true } }), true);
    // the «3.º EIC» tag beside the 3D probe is a teaching cue too: off in exam, and with «Ayudas de vista» off
    assert.equal(intercostalTagOn(exam), false);
    assert.equal(intercostalTagOn({ ...exam, ui: { ...exam.ui, showHints: true } }), false);
    assert.equal(intercostalTagOn({ ...exam, mode: 'sandbox', ui: { ...exam.ui, showHints: false } }), false);
    assert.equal(intercostalTagOn({ ...exam, mode: 'guided', ui: { ...exam.ui, showHints: true } }), true);
    const nav = navigatorLayers(exam);
    assert.equal(nav.skin, true);
    assert.equal(nav.skeleton, true);
    assert.equal(nav.heart, false);
    assert.equal(nav.cut, false);
  });
});

describe('SimStore case identity, view progress and impression editing', () => {
  const get = () => useSimStore.getState();
  beforeEach(() => {
    get().setMode('sandbox');
    get().loadCase('normal-excellent-window');
  });

  it('recalls only a saved PW of the active study and leaves a new patient or exam at its own probe', () => {
    const s = get();
    const a = { modality: 'pw', probe: s.probe, settings: s.settings, spectral: s.spectral, color: s.color,
      patient: s.patient, gateDepthCm: 9, cursorThetaRad: 0.13, caseId: s.caseId, sessionEpoch: s.sessionEpoch } as FrameAcquisition;
    const m: Measurement = { id: 'saved-pw', measurementId: 'lvot-vti', label: 'VTI', kind: 'vti',
      value: 18, units: 'cm', modality: 'pw', acquisition: a, geometry: [], sourceViewId: 'a5c',
      viewScore: null, frameId: 8, phase: 0.5, timeS: 2, imageQualityScore: null, userAssisted: true,
      referenceGuidelineIds: [], createdAt: '2026-11-30' };
    s.addMeasurement(m);
    s.nudgeProbe({ tiltDeg: 7 });
    assert.equal(get().resumePwSample(m), true);
    assert.deepEqual(get().probe, a.probe);
    assert.equal(get().cursorThetaRad, a.cursorThetaRad);
    get().removeMeasurement(m.id);
    assert.equal(get().resumePwSample(m), false);
    get().loadCase('hfref-severe-mr');
    assert.equal(get().resumePwSample(m), false);
    get().setMode('exam', s.caseId);
    const exam = { ...m, acquisition: { ...a, sessionEpoch: get().sessionEpoch } };
    get().addMeasurement(exam);
    assert.equal(get().resumePwSample(exam), false);
  });

  it('keeps the case the learner chose: a ready sets the truth only, an unknown id resolves to the case loaded', () => {
    get().loadCase('hocm-sam');
    assert.equal(get().truth, null, 'the previous case truth does not stand for the new case');
    const truth = {} as unknown as StructuredEchoTruth;
    get().setTruth(truth);
    assert.equal(get().caseId, 'hocm-sam');
    assert.equal(get().truth, truth);
    get().loadCase('no-such-case');
    assert.equal(get().caseId, 'normal-excellent-window', 'as loadCaseById falls back');
    get().setMode('exam', 'hocm-sam');
    assert.equal(get().truth, null);
  });

  it('starts every session with its own number, and an exam started from a learning screen leaves it', () => {
    const practice = get().sessionEpoch;
    get().setUi({ screen: 'references' });
    get().setMode('exam', 'normal-excellent-window');
    const exam = get();
    assert.notEqual(exam.sessionEpoch, practice, 'an exam on the same case is a new session');
    assert.equal(exam.ui.screen, 'simulator', 'references screen is closed during the exam');
    get().loadCase('hocm-sam');
    assert.notEqual(get().sessionEpoch, exam.sessionEpoch);
    get().setMode('sandbox');
    get().setUi({ screen: 'report' });
    get().setMode('exam', 'hocm-sam');
    assert.equal(get().ui.screen, 'report', 'the report is where the exam is finished');
  });

  it('a new case or exam starts a fresh patient in 2D: the IVC posture and the last Doppler mode stay behind', () => {
    const leave = () => {
      get().setModality('cw');
      get().setModality('pw'); // CW's setup goes into the per-mode memory
      get().setModality('cw');
      get().setPatient({ position: 'subcostal-supine', respiration: 'inspiration', headElevationDeg: 30 });
      get().setCinePlaying(true);
    };
    const fresh = () => {
      assert.deepEqual(get().patient, { position: 'left-lateral', respiration: 'expiration', headElevationDeg: 0 });
      assert.equal(get().modality, '2d');
      assert.deepEqual(get().spectralByMode, {}, 'each Doppler mode opens at its default');
      assert.equal(get().cinePlaying, false);
    };
    leave();
    get().loadCase('aortic-stenosis-severe');
    fresh();
    leave();
    get().loadCase('aortic-stenosis-severe');
    fresh();
    leave();
    get().setMode('exam', 'hocm-sam');
    fresh();
    get().setMode('sandbox');
  });

  it('tracks the best view score per view in viewProgress without decreasing', () => {
    get().recordViewScore('plax', 72);
    assert.equal(get().viewProgress.plax, 72);
    get().recordViewScore('plax', 55);
    assert.equal(get().viewProgress.plax, 72);
    get().recordViewScore('plax', 94);
    assert.equal(get().viewProgress.plax, 94);
  });

  it('keeps practice impression checkboxes editable after «Corregir» and clears impressionChecked on toggle, while locking finished exams', () => {
    for (const mode of ['sandbox', 'guided'] as const) {
      get().setMode(mode);
      get().loadCase('hocm-sam');
      get().toggleFinding('ef-normal');
      get().toggleFinding('lvh');
      assert.deepEqual(get().impressionSelection, ['ef-normal', 'lvh']);
      assert.equal(get().impressionChecked, false);

      get().checkImpression();
      assert.equal(get().impressionChecked, true, `${mode}: «Corregir» checks impression`);

      // Toggling a finding after «Corregir» in practice keeps the rest of the selection and unlocks for a fresh check
      get().toggleFinding('lvot-obstruction');
      assert.deepEqual(get().impressionSelection, ['ef-normal', 'lvh', 'lvot-obstruction']);
      assert.equal(get().impressionChecked, false, `${mode}: toggling after check clears impressionChecked`);

      // Re-checking and removing a finding also stays editable
      get().checkImpression();
      assert.equal(get().impressionChecked, true);
      get().toggleFinding('lvh');
      assert.deepEqual(get().impressionSelection, ['ef-normal', 'lvot-obstruction']);
      assert.equal(get().impressionChecked, false);

      // Exclusive groups still replace cleanly after checking
      get().checkImpression();
      get().toggleFinding('ef-mild');
      assert.deepEqual(get().impressionSelection, ['lvot-obstruction', 'ef-mild']);
      assert.equal(get().impressionChecked, false);

      // «Rehacer» still wipes selection cleanly
      get().checkImpression();
      get().redoImpression();
      assert.deepEqual(get().impressionSelection, []);
      assert.equal(get().impressionChecked, false);
    }

    // Exam mode: editable while running, strictly locked once finished
    get().setMode('exam', 'hocm-sam');
    get().toggleFinding('ef-normal');
    assert.deepEqual(get().impressionSelection, ['ef-normal']);
    get().finishExam();
    assert.equal(get().examFinished, true);
    get().toggleFinding('lvh');
    get().toggleFinding('ef-normal');
    get().redoImpression();
    assert.deepEqual(get().impressionSelection, ['ef-normal'], 'finished exam locks impression definitively');
  });

  it('pauses the simulator wherever the scanner is not on screen', () => {
    get().setUi({ screen: 'report' });
    assert.equal(buildInput({ width: 320, height: 240 }).paused, true);
    get().setUi({ screen: 'references' });
    assert.equal(buildInput({ width: 320, height: 240 }).paused, true);
    get().setUi({ screen: 'simulator' });
    assert.equal(buildInput({ width: 320, height: 240 }).paused, false);
  });

  it('leads the hints to the target view in guided mode only', () => {
    // free practice records the last preset pressed as its target too: it must not pin the hints there
    get().setTargetView('a2c');
    assert.equal(buildInput({ width: 320, height: 240 }).hintViewId, null);
    get().setMode('guided');
    get().setTargetView('a2c');
    assert.equal(buildInput({ width: 320, height: 240 }).hintViewId, 'a2c');
    get().setMode('exam');
    assert.equal(buildInput({ width: 320, height: 240 }).hintViewId, null);
  });

  it('keeps a ready only for the store’s case, and scores only the frames of this case and session', () => {
    get().setMode('guided'); // no opening jump to wait for
    get().loadCase('hocm-sam');
    const marks = {} as unknown as PhaseMarks;
    const stale = {} as unknown as StructuredEchoTruth;
    const truth = {} as unknown as StructuredEchoTruth;
    const ready = { phaseMarks: marks, lvLengthCm: 8, workerMode: 'worker' as const };
    get().caseReady({ ...ready, truth: stale, caseId: 'aortic-stenosis-severe' });
    assert.equal(get().caseId, 'hocm-sam', 'the store stays on the case chosen');
    assert.equal(get().truth, null);
    get().caseReady({ ...ready, truth, caseId: 'hocm-sam' });
    assert.equal(get().truth, truth);
    assert.equal(get().workerMode, 'worker');

    const s = get();
    const acq = (caseId: string, sessionEpoch: number) =>
      ({ caseId, sessionEpoch }) as unknown as FrameAcquisition;
    assert.equal(frameOfSession(acq('hocm-sam', s.sessionEpoch), s), true);
    assert.equal(frameOfSession(acq('hocm-sam', s.sessionEpoch - 1), s), false, 'the last session');
    assert.equal(frameOfSession(acq('normal-excellent-window', s.sessionEpoch), s), false);
    assert.equal(frameOfSession(undefined, s), false);
  });

  it('puts down an armed tool when a case loads or an exam starts', () => {
    get().setActiveMeasurement('lvot-vti');
    assert.equal(get().activeMeasurementId, 'lvot-vti');
    get().loadCase('pericardial-effusion-tamponade');
    assert.equal(get().activeTool, 'none');
    assert.equal(get().activeMeasurementId, null);
    get().setActiveMeasurement('lvot-vti');
    get().setMode('exam', 'hocm-sam');
    assert.equal(get().activeTool, 'none');
    assert.equal(get().activeMeasurementId, null);
  });

  it('keeps a user-clicked preset view when caseReady arrives immediately after switching cases', () => {
    get().setMode('sandbox');
    get().loadCase('aortic-stenosis-severe');
    // Learner immediately clicks A5C before the worker's caseReady fires
    get().startPresetView('a5c');
    assert.equal(get().targetViewId, 'a5c');

    const marks = {} as unknown as PhaseMarks;
    const truth = {} as unknown as StructuredEchoTruth;
    get().caseReady({
      truth,
      caseId: 'aortic-stenosis-severe',
      phaseMarks: marks,
      lvLengthCm: 8.2,
      workerMode: 'worker',
    });

    // openOnStartView must stand down instead of overriding A5C with the opening PLAX jump
    assert.equal(get().targetViewId, 'a5c');
    get().resetProbe();
  });

  it('resets per-case acquisition, Doppler, cine, error and review state on loadCase and exam start while keeping visual/audio preferences', () => {
    const mkMarker = (id: string, note: string): ReviewMarker => ({
      id,
      n: 1,
      space: 'image',
      x: 100,
      y: 120,
      captureSector: null,
      torso: null,
      group: null,
      rCm: 6,
      thetaRad: 0,
      strip: null,
      frameId: 1,
      phase: 0,
      modality: '2d',
      structure: 0,
      point: null,
      note,
      category: 'anatomia',
      parentId: null,
    });
    const dirtySession = () => {
      get().setMode('sandbox');
      get().setSettings({
        zoom: 2,
        depthCm: 24,
        sectorDeg: 55,
        invertLR: true,
        powerDb: -12,
        frequencyMHz: 3.5,
        gainDb: 14,
        grayMap: 'vivid',
        tintMap: 'sepia',
      });
      useSimStore.setState({ presetDepthCm: 18 });
      get().setModality('color');
      get().setColor({
        scaleMps: 0.45,
        wallFilterMps: 0.12,
        baselineShiftMps: 0.25,
        invert: true,
        gainDb: 11,
        palette: 'ice-fire',
        boxRMinCm: 3.5,
        boxRMaxCm: 9.5,
        boxThetaMinRad: -0.15,
        boxThetaMaxRad: 0.18,
      });
      get().setModality('pw');
      get().setSpectral({
        invert: true,
        hprf: true,
        powerDb: -8,
        gateLengthCm: 0.9,
        sweepSpeedMmPerS: 100,
        audioOn: true,
        volume: 0.85,
        stripTintMap: 'amber',
      });
      get().setCursor(0.32, 12.5);
      get().setCineSpeed(0.25);
      get().setError('Error de la sesión anterior');
      get().setUi({ devMode: true, reviewMode: true, consoleTab: 'revisar' });
      get().addReviewMarker(mkMarker('mk-1', 'marca previa'));
      get().setReviewNote('nota de revisión previa');
      get().removeReviewMarker('mk-1');
      get().addReviewMarker(mkMarker('mk-2', 'otra marca'));
      assert.equal(get().colorBoxCustom, true);
      assert.equal(get().reviewUndo.length, 1);
      assert.equal(get().ui.reviewMode, true);
    };

    const assertClean = () => {
      const s = get();
      // Acquisition reset, keeping visual display preferences
      assert.equal(s.settings.zoom, DEFAULT_ACQUISITION.zoom);
      assert.equal(s.settings.depthCm, DEFAULT_ACQUISITION.depthCm);
      assert.equal(s.settings.sectorDeg, DEFAULT_ACQUISITION.sectorDeg);
      assert.equal(s.settings.invertLR, DEFAULT_ACQUISITION.invertLR);
      assert.equal(s.settings.powerDb, DEFAULT_ACQUISITION.powerDb);
      assert.equal(s.settings.frequencyMHz, DEFAULT_ACQUISITION.frequencyMHz);
      assert.equal(s.settings.gainDb, DEFAULT_ACQUISITION.gainDb);
      assert.equal(s.presetDepthCm, null);
      assert.equal(s.presetFrequency, null);
      assert.equal(s.settings.grayMap, 'vivid');
      assert.equal(s.settings.tintMap, 'sepia');

      // Color case/ROI params cleared; machine preferences (palette, wallFilterMps, scaleMps) preserved
      assert.equal(s.color.baselineShiftMps, DEFAULT_COLOR.baselineShiftMps);
      assert.equal(s.color.invert, DEFAULT_COLOR.invert);
      assert.equal(s.color.gainDb, DEFAULT_COLOR.gainDb);
      assert.equal(s.color.boxRMinCm, DEFAULT_COLOR.boxRMinCm);
      assert.equal(s.color.boxRMaxCm, DEFAULT_COLOR.boxRMaxCm);
      assert.equal(s.color.boxThetaMinRad, DEFAULT_COLOR.boxThetaMinRad);
      assert.equal(s.color.boxThetaMaxRad, DEFAULT_COLOR.boxThetaMaxRad);
      assert.equal(s.colorBoxCustom, false);
      assert.equal(s.color.palette, 'ice-fire');
      assert.equal(s.color.wallFilterMps, 0.12);
      assert.equal(s.color.scaleMps, 0.45);

      // Spectral case params cleared; audio/strip tint preferences preserved
      assert.equal(s.spectral.invert, DEFAULT_SPECTRAL.invert);
      assert.equal(s.spectral.hprf, DEFAULT_SPECTRAL.hprf);
      assert.equal(s.spectral.powerDb, DEFAULT_SPECTRAL.powerDb);
      assert.equal(s.spectral.gateLengthCm, DEFAULT_SPECTRAL.gateLengthCm);
      assert.equal(s.spectral.sweepSpeedMmPerS, DEFAULT_SPECTRAL.sweepSpeedMmPerS);
      assert.equal(s.spectral.audioOn, true);
      assert.equal(s.spectral.volume, 0.85);
      assert.equal(s.spectral.stripTintMap, 'amber');

      // Cursor, cine speed, error and review state cleared
      assert.equal(s.cursorThetaRad, 0.05);
      assert.equal(s.gateDepthCm, 9);
      assert.equal(s.cineSpeed, 1);
      assert.equal(s.error, null);
      assert.deepEqual(s.reviewMarkers, []);
      assert.equal(s.reviewNote, '');
      assert.deepEqual(s.reviewUndo, []);
      assert.equal(s.reviewSelectedId, null);
      assert.equal(s.reviewLinkParentId, null);
      assert.equal(s.reviewSource, null);
      assert.equal(s.ui.reviewMode, false);
      assert.equal(s.ui.consoleTab, 'adquirir');
    };

    dirtySession();
    get().loadCase('hfref-severe-mr');
    assertClean();

    dirtySession();
    get().setMode('exam', 'aortic-stenosis-severe');
    assertClean();

    // Restore clean defaults for subsequent tests
    get().setMode('sandbox');
    get().setSettings({ ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] });
    get().setColor({ ...DEFAULT_COLOR });
    get().setSpectral({ ...DEFAULT_SPECTRAL });
    get().setUi({ devMode: false });
  });

  it('cancels pending presets and clears transient tool, teaching, spectral memory and reviewUndo in loadReviewReport even on the same case', async (t) => {
    let resolvePreset!: (v: { kind: 'canonicalControl'; control: typeof START_PROBE }) => void;
    t.mock.method(frameBus, 'request', (req: SimRequest) => {
      if (req.kind === 'canonicalControl') {
        return new Promise((resolve) => {
          resolvePreset = resolve as typeof resolvePreset;
        });
      }
      return Promise.resolve(null);
    });

    get().setMode('sandbox');
    get().loadCase('normal-excellent-window');
    get().setUi({ devMode: true });
    get().setModality('pw');
    get().setSpectral({ scaleMps: 0.8 });
    get().setModality('cw'); // populates spectralByMode.pw
    assert.ok(get().spectralByMode.pw);

    get().toggleFreeze();
    get().setTeachingPointer(true);
    get().addTeachingArrow({ x0: 10, y0: 20, x1: 80, y1: 90, onStrip: false });
    get().setActiveMeasurement('lv-edd');
    get().setError('stale error');
    get().addReviewMarker({
      id: 'old-mk',
      n: 1,
      space: 'image',
      x: 100,
      y: 120,
      captureSector: null,
      torso: null,
      group: null,
      rCm: 5,
      thetaRad: 0,
      strip: null,
      frameId: 1,
      phase: 0,
      modality: '2d',
      structure: 0,
      point: null,
      note: 'old',
      category: 'anatomia',
      parentId: null,
    });
    get().removeReviewMarker('old-mk');
    assert.equal(get().reviewUndo.length, 1);

    // Start an in-flight preset on the SAME caseId as the incoming report and flush to frameBus.request
    const pendingPreset = get().startPresetView('a4c');
    await Promise.resolve();
    assert.equal(get().targetViewId, 'a4c');
    assert.equal(typeof resolvePreset, 'function', 'canonicalControl request is in flight');

    const reportProbe = { ...START_PROBE, u: 5.5, v: -2.5, rotationDeg: -40 };
    const report: ReviewReport = {
      format: 'echotwin-review',
      version: 2,
      createdAt: '2026-12-14T10:00:00.000Z',
      author: 'usuario',
      app: { url: '' },
      caseId: 'normal-excellent-window', // same caseId!
      caseTitle: 'Normal',
      mode: 'sandbox',
      workerMode: 'worker',
      input: baseInput({ modality: '2d', probe: reportProbe }),
      frame: null,
      note: 'hallazgo en informe',
      markers: [],
    };
    get().loadReviewReport(report);

    // Resolving the stale preset must NOT overwrite the loaded report's probe or targetViewId
    resolvePreset({ kind: 'canonicalControl', control: { ...START_PROBE, u: -9, v: 9 } });
    await pendingPreset;

    const after = get();
    assert.deepEqual(after.probe, reportProbe);
    assert.equal(after.presetAnim, null);
    assert.equal(after.activeTool, 'none');
    assert.equal(after.activeMeasurementId, null);
    assert.equal(after.targetViewId, null);
    assert.equal(after.error, null);
    assert.deepEqual(after.spectralByMode, {});
    assert.equal(after.teachingPointerOn, false);
    assert.deepEqual(after.teachingArrows, []);
    assert.deepEqual(after.reviewUndo, []);
    assert.equal(after.ui.reviewMode, true);

    get().setUi({ devMode: false });
  });

  it('disarms active measurement tools when enabling reviewMode via setUi', () => {
    get().setMode('sandbox');
    get().loadCase('normal-excellent-window');
    get().setUi({ devMode: true });
    get().setActiveMeasurement('lv-edd');
    assert.equal(get().activeTool, 'caliper');
    assert.equal(get().activeMeasurementId, 'lv-edd');

    get().setUi({ reviewMode: true });
    assert.equal(get().ui.reviewMode, true);
    assert.equal(get().activeTool, 'none');
    assert.equal(get().activeMeasurementId, null);

    // Also works for free tools
    get().setUi({ reviewMode: false });
    get().setActiveTool('simpson');
    assert.equal(get().activeTool, 'simpson');
    get().setUi({ reviewMode: true });
    assert.equal(get().activeTool, 'none');
    assert.equal(get().activeMeasurementId, null);

    get().setUi({ devMode: false });
  });

  it('normalizes legacy rodero/ct4d review reports and prefs safely to analytic', () => {
    for (const legacyAnatomy of ['rodero', 'ct4d'] as const) {
      const rawJson = JSON.stringify({
        format: 'echotwin-review',
        version: 2,
        createdAt: '2026-12-20T00:00:00.000Z',
        author: 'qa',
        caseId: 'normal-excellent-window',
        markers: [],
        note: '',
        input: { ...baseInput(), anatomy: legacyAnatomy },
      });
      const parsed = parseReviewReport(rawJson);
      assert.ok(parsed, `legacy ${legacyAnatomy} report should parse`);
      assert.equal(parsed.input.anatomy, 'analytic');
      get().setMode('sandbox');
      get().setUi({ devMode: true });
      get().loadReviewReport(parsed);
      assert.equal(get().anatomy, 'analytic');
      const prefs = parsePrefs({ showHud: true, anatomy: legacyAnatomy });
      assert.equal(prefs.showHud, true);
      assert.equal('anatomy' in prefs, false);
    }
    get().setUi({ devMode: false, reviewMode: false });
  });

  it('guards async TAPSE M-mode auto-alignment against stale view switches, manual probe moves, case changes, and active preset animations', async (t) => {
    const resolvers: Array<(v: unknown) => void> = [];
    t.mock.method(frameBus, 'request', (req: SimRequest) => {
      if (req.kind === 'autoDopplerTarget' && req.target === 'tapse') {
        return new Promise((resolve) => {
          resolvers.push(resolve);
        });
      }
      return Promise.resolve(null);
    });

    const a4cProbe = { ...START_PROBE, u: 7.5, v: -4.2, rotationDeg: 140, tiltDeg: 10, rockDeg: -30 };
    const plaxProbe = { ...START_PROBE, u: 2.2, v: -1.1, rotationDeg: -45, tiltDeg: 5, rockDeg: 0 };

    // 1. Happy path on untouched stationary A4C applies TAPSE alignment
    get().setMode('sandbox');
    get().loadCase('normal-excellent-window');
    useSimStore.setState({ probe: a4cProbe, targetViewId: 'a4c', presetAnim: null, cursorCustom: false, cursorByMode: {} });
    get().setModality('m-mode');
    assert.equal(resolvers.length, 1);
    resolvers.shift()!({
      kind: 'autoDopplerTarget',
      result: { ok: true, target: 'tapse', modality: 'm-mode', thetaRad: -0.46, rCm: 12.6, summary: 'ok' },
    });
    await Promise.resolve();
    assert.ok(Math.abs(get().cursorThetaRad - -0.46) < 1e-6);
    assert.ok(Math.abs(get().gateDepthCm - 12.6) < 1e-6);

    // 2. Stale view switch (A4C -> PLAX before resolve) must NOT overwrite PLAX cursor
    get().setModality('2d');
    useSimStore.setState({ probe: a4cProbe, targetViewId: 'a4c', presetAnim: null, cursorCustom: false, cursorByMode: {} });
    get().setModality('m-mode');
    assert.equal(resolvers.length, 1);
    useSimStore.setState({ probe: plaxProbe, targetViewId: 'plax', cursorThetaRad: -0.04, gateDepthCm: 8.0, cursorCustom: false });
    resolvers.shift()!({
      kind: 'autoDopplerTarget',
      result: { ok: true, target: 'tapse', modality: 'm-mode', thetaRad: -0.48, rCm: 12.8, summary: 'stale' },
    });
    await Promise.resolve();
    assert.ok(Math.abs(get().cursorThetaRad - -0.04) < 1e-6, 'stale TAPSE must not overwrite PLAX cursor');
    assert.ok(Math.abs(get().gateDepthCm - 8.0) < 1e-6);

    // 3. Manual probe move before resolve must NOT overwrite cursor
    get().setModality('2d');
    useSimStore.setState({ probe: a4cProbe, targetViewId: 'a4c', presetAnim: null, cursorCustom: false, cursorByMode: {} });
    get().setModality('m-mode');
    assert.equal(resolvers.length, 1);
    const beforeTheta = get().cursorThetaRad;
    get().setProbe({ ...a4cProbe, tiltDeg: a4cProbe.tiltDeg + 8 });
    resolvers.shift()!({
      kind: 'autoDopplerTarget',
      result: { ok: true, target: 'tapse', modality: 'm-mode', thetaRad: -0.49, rCm: 12.9, summary: 'stale-probe' },
    });
    await Promise.resolve();
    assert.ok(Math.abs(get().cursorThetaRad - beforeTheta) < 1e-6, 'stale TAPSE must not apply after probe move');

    // 4. Case change before resolve must NOT overwrite new case's cursor
    get().setModality('2d');
    useSimStore.setState({ probe: a4cProbe, targetViewId: 'a4c', presetAnim: null, cursorCustom: false, cursorByMode: {} });
    get().setModality('m-mode');
    assert.equal(resolvers.length, 1);
    get().loadCase('hfref-severe-mr');
    get().setModality('m-mode');
    const hfrefTheta = get().cursorThetaRad;
    resolvers.shift()!({
      kind: 'autoDopplerTarget',
      result: { ok: true, target: 'tapse', modality: 'm-mode', thetaRad: -0.5, rCm: 13.0, summary: 'stale-case' },
    });
    await Promise.resolve();
    assert.ok(Math.abs(get().cursorThetaRad - hfrefTheta) < 1e-6, 'stale TAPSE must not apply across cases');

    // 5. Active presetAnim skips firing autoDopplerTarget on mid-glide frame
    resolvers.length = 0;
    get().setModality('2d');
    useSimStore.setState({
      probe: plaxProbe,
      targetViewId: 'a4c',
      cursorCustom: false,
      cursorByMode: {},
      presetAnim: { viewId: 'a4c', from: plaxProbe, to: a4cProbe, startMs: 0, durationMs: 600 },
    });
    get().setModality('m-mode');
    assert.equal(resolvers.length, 0, 'mid-glide presetAnim must not query stale worker plane');
    useSimStore.setState({ presetAnim: null });
    get().setModality('2d');
  });
});
