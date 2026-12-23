import test from 'node:test';
import { readFile } from 'node:fs/promises';
import { v3 } from '@/core/vec3';
import { loadRoderoVolume } from '@/simulator/anatomy/roderoAsset';
import { volumeHeart } from '@/simulator/anatomy/volumeHeart';
import assert from 'node:assert/strict';
import { classifyThorax, DIAPHRAGM_MAP_N, leftLungBorderX, leftPosteriorPleuralRecess, rightLungBorderX } from '@/simulator/anatomy/thoraxModel';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { lungBoundaryEchoWeight } from './pleuralBoundary';
import {
  chestWallDiffuseHaze,
  lvWallClutterMix,
  chestWallNearEnvelope,
  CLUTTER_HAZE,
  ELEVATION_FOCUS_CM,
  elevSideWeight,
  FOCUS_WAIST_ELEVATION_MM,
  focusingGain,
  interfaceEcho,
  interfaceTailSource,
  MYO_ANISO_FLOOR,
  MYO_CVIB_DB,
  myoCvibGain,
  myoHelixGain,
  papillaryFibreGain,
  rvSeptalDiffuseGain,
  RIGHT_WALL_DIFFUSE,
  pleuralCoherence,
  pleuralIncidenceCos,
  refractionEdgeLossNp,
  sliceHalfWidthCm,
  softMitralAnnulusShare,
  softTissueTransmission,
  SPECULAR_TENT_NORM,
  tissueSpeedRel,
  valveSnapTrail,
} from './acoustics';
import {
  axialFwhmMm,
  buildNoiseKernels,
  buildPsfKernels,
  effectiveBeamWidthBoost,
  effectiveSideLobeDb,
  lateralFwhmMm,
  LATERAL_TAPS,
  MAX_LATERAL_RADIUS,
  psfKey,
  SIDE_LOBE_DB,
  sideLobeLevelDb,
} from './psf';
import {
  allocPolarFrame,
  DEFAULT_ACQUISITION,
  polarSpecFor,
  type PolarFrameSpec,
} from '../types';
import { loadCaseById } from '@/cases';
import { makeDifficultWindowTestCase } from '@/cases/testFixtures';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, nudgedControl, poseFromControl } from '@/simulator/probe/pose';
import { beamMarch, ProceduralSliceRenderer } from '../procedural/sliceRenderer';
import { scenePhysicsFor } from '../scenePhysics';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { baseInput } from '@/simulator/core/baseInput';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { canonicalControl, controlThroughCrux, getViewTarget } from '@/simulator/windows/viewTargets';
import { applyConsole, createConsoleState, NO_ARTIFACTS } from '../postprocess/consolePipeline';

const SPEC: PolarFrameSpec = {
  lines: 96,
  samples: 128,
  sectorRad: Math.PI / 2,
  depthCm: 16,
  focusCm: 8,
  elevationSamples: 1,
};

test('the soft annular response preserves the mineralized mitral apparatus', () => {
  const share = (caseId: string) => softMitralAnnulusShare(loadCaseById(caseId).anatomy.mitral.calcification);
  assert.equal(share('hfref-severe-mr'), 1);
  assert.equal(share('mitral-stenosis-severe'), 0);
  const basal = share('aortic-stenosis-severe');
  assert.ok(basal > 0 && basal < 1);
});

test('a grazing root wall does not create a second rim in the registered A2C outflow lumen', () => {
  const c = loadCaseById('normal-excellent-window');
  const settings = { ...DEFAULT_ACQUISITION, depthCm: 20, sectorDeg: 80 };
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const core = new SimulatorCore(c, baseInput({ settings, patient: REST_PATIENT }));
  const preset = core.request({ kind: 'canonicalControl', viewId: 'a2c' });
  assert.ok(preset?.kind === 'canonicalControl');
  const beam = beamFrameFromPose(poseFromControl(thorax, nudgedControl(preset.control, 4, 0)), 1);
  core.dispose();
  const phase = 0.022401566530025906; // Frame 56. The off-axis section crosses the posterior sinus wall here.
  const spec = polarSpecFor(settings, 'high');
  const frame = allocPolarFrame(spec);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
  new ProceduralSliceRenderer().render({ heart, thorax, heartPose, physics: scenePhysicsFor(c, settings) }, beam, spec, phase, frame);

  function meanEnvelope(first: number, last: number, tissue: Tissue, structure: Structure): number {
    let total = 0, count = 0;
    for (let line = 91; line <= 94; line++) {
      for (let sample = first; sample <= last; sample++) {
        const i = line * spec.samples + sample;
        if (frame.tissue[i] !== tissue || frame.structure[i] !== structure) continue;
        total += frame.amplitude[i]!;
        count++;
      }
    }
    assert.ok(count >= 5);
    return total / count;
  }
  const lumen = meanEnvelope(235, 240, Tissue.Blood, Structure.AorticRoot);
  const wall = meanEnvelope(246, 253, Tissue.VesselWall, Structure.AorticRoot);
  const cusp = meanEnvelope(214, 230, Tissue.Valve, Structure.AorticValve);
  assert.ok(lumen < 0.16 * wall, `intracavitary arc / central wall = ${lumen / wall}`);
  assert.ok(wall > 0.004 && cusp > 0.005, 'the true wall and leaflet remain echogenic');
});

test('A2C opening keeps the soft mitral insertion visible without a nodular annular echo', () => {
  const c = loadCaseById('hfref-severe-mr');
  const settings = { ...DEFAULT_ACQUISITION, depthCm: 20, sectorDeg: 80 };
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const core = new SimulatorCore(c, baseInput({ settings, patient: REST_PATIENT }));
  const preset = core.request({ kind: 'canonicalControl', viewId: 'a2c' });
  assert.ok(preset?.kind === 'canonicalControl');
  const beam = beamFrameFromPose(poseFromControl(thorax, preset.control), 1);
  core.dispose();
  const spec = polarSpecFor(settings, 'high');
  const renderer = new ProceduralSliceRenderer();
  // First two open frames of the recorded physical cine. Bounds are in linear envelope
  // units before gain and compression, for the right-hand insertion and adjacent LA. Since the
  // cycle model solves the atrial increment at the A crest, this restrictive filling keeps an A of
  // 0.4 m/s over the E tail and less of the filling enters with E: at the second frame (35 ms before
  // atrial onset) the ventricle holds 7.7 mL less and the hinge section is longer (13 samples, 11
  // before). Its p90 rose from 0.0071 (bound 0.012) to 0.0148, 17 times the atrium. The bound 0.017
  // still fails the sheet-like ring the soft annulus replaced: 0.023 here, 0.028 at the first frame.
  for (const [phase, upper] of [[0.6738862745144785, 0.024], [0.7734408199446353, 0.017]] as const) {
    const out = allocPolarFrame(spec);
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
    renderer.render({ heart, thorax, heartPose, physics: scenePhysicsFor(c, settings) }, beam, spec, phase, out);
    const ring: number[] = [], blood: number[] = [];
    for (let line = Math.ceil(spec.lines / 2); line < spec.lines; line++) {
      for (let s = 0; s < spec.samples; s++) {
        const depth = (s + 0.5) * spec.depthCm / spec.samples;
        if (depth < 9.5 || depth > 14) continue;
        const i = line * spec.samples + s;
        if (out.structure[i] === Structure.MitralAnnulus) ring.push(out.amplitude[i]!);
        if (out.structure[i] === Structure.LaCavity) blood.push(out.amplitude[i]!);
      }
    }
    const p90 = (v: number[]) => v.sort((a, b) => a - b)[Math.floor(0.9 * (v.length - 1))]!;
    assert.ok(ring.length >= 6 && blood.length >= 50, 'missing the recorded annular section');
    const echo = p90(ring);
    assert.ok(echo > 3 * p90(blood) && echo < upper, `right mitral hinge at phase ${phase}: ${echo}`);
  }
});

test('A2C at −4° keeps the short posterior leaflet above the local blood echo', () => {
  const c = loadCaseById('hfref-severe-mr');
  const settings = { ...DEFAULT_ACQUISITION, depthCm: 20, sectorDeg: 80 };
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const core = new SimulatorCore(c, baseInput({ settings, patient: REST_PATIENT }));
  const preset = core.request({ kind: 'canonicalControl', viewId: 'a2c' });
  assert.ok(preset?.kind === 'canonicalControl');
  const beam = beamFrameFromPose(poseFromControl(thorax, nudgedControl(preset.control, -4, 0)), 1);
  core.dispose();
  const phase = 0.9056126539652235; // Frame 91 in the registered cine.
  const spec = polarSpecFor(settings, 'high');
  const out = allocPolarFrame(spec);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
  new ProceduralSliceRenderer().render({ heart, thorax, heartPose, physics: scenePhysicsFor(c, settings) }, beam, spec, phase, out);

  const blood: number[] = [];
  for (let line = 85; line <= 89; line++) {
    for (let sample = 205; sample <= 215; sample++) {
      const i = line * spec.samples + sample;
      if (out.structure[i] === Structure.LvCavity) blood.push(out.amplitude[i]!);
    }
  }
  assert.ok(blood.length >= 45);
  blood.sort((a, b) => a - b);
  const medianBlood = blood[Math.floor(blood.length / 2)]!;

  // The co-registered 3D section crosses the basal posterior leaflet on beams 91 and 92. The anterior
  // leaflet leaves this section near the commissure. This frame sits at the A crest, which the cycle
  // model now keeps in this restrictive filling: the leaflet opens further (0.61, 0.50 before) and its
  // section moved one range sample towards the probe on both beams, thinning on beam 92 from three
  // samples (212–214, all above 6 times blood) to two (211–212). So each beam must hold one run of at
  // least two leaflet samples near there, every sample above 2.8 times blood and its core above the 5.5
  // the three samples cleared (10.3 and 8.2). With CPU↔WebGL2 side-plane valve occupancy parity (applying
  // membraneWeight to side-plane leaflets on neighboring blood beams, matching GLSL_PASS_A_ECHO), the
  // flanks read 2.98 and 4.04 (previously 3.7 and 3.9 on CPU due to unattenuated side-plane valve bleed;
  // upstream's beam-91 flank was 3.03): the 2.8 floor still cleanly fails a flank sunk to 2.6 times blood.
  // On beam 92 one sample of ventricular blood (213, 1.1 times) now lies between the run and its annulus
  // (214): the blood wedge under the more open leaflet. The ring must stay within two samples of the run's
  // end on both beams.
  for (const line of [91, 92]) {
    const section: number[] = [];
    for (let sample = 209; sample <= 218; sample++)
      if (out.structure[line * spec.samples + sample] === Structure.MitralPosterior) section.push(sample);
    assert.ok(section.length >= 2 && section.at(-1)! - section[0]! + 1 === section.length,
      `posterior leaflet section on beam ${line}: samples ${section.join(', ')}`);
    const echoes = section.map(sample => out.amplitude[line * spec.samples + sample]! / medianBlood);
    assert.ok(Math.min(...echoes) > 2.8,
      `posterior insertion fades into ventricular blood on beam ${line}: ${echoes.join(', ')} times blood`);
    assert.ok(Math.max(...echoes) > 5.5, `posterior leaflet core on beam ${line}: ${Math.max(...echoes)} times blood`);
    const end = section.at(-1)!;
    const ring = [end + 1, end + 2].find(
      sample => out.structure[line * spec.samples + sample] === Structure.MitralAnnulus);
    assert.ok(ring !== undefined, `posterior leaflet on beam ${line} no longer meets its annulus within two samples of ${end}`);
  }
});

test('the calcified anterior mitral insertion stays visible in the registered oblique Rodero A2C beam', async () => {
  const patientCase = loadCaseById('mitral-stenosis-severe');
  const { heart, thorax, tables } = buildCaseModels(patientCase, REST_PATIENT);
  const settings = { ...DEFAULT_ACQUISITION, depthCm: 20, sectorDeg: 80 };
  const spec = polarSpecFor(settings, 'high');
  const endDiastole = computeHeartPose(heart, cycleStateAt(tables, 0));
  const native = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../../public/' + path, import.meta.url))).buffer);
  const volume = volumeHeart(native, heart, endDiastole);
  const control = controlThroughCrux(getViewTarget('a2c'), heart, thorax, v3(...volume.crux()), volume);
  const beam = beamFrameFromPose(poseFromControl(thorax, nudgedControl(control, 4, 0)), 1);
  const phase = 0.6685571528453611; // Frame 46 of the registered A2C sweep.
  const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const classifier = volume.classifier({ apparatus: pose, motion: { pose, endDiastole } });
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render({
    heart, thorax, heartPose: pose, heartClassifier: classifier, physics: scenePhysicsFor(patientCase, settings),
  }, beam, spec, phase, frame);

  const atrialBlood: number[] = [];
  for (let line = 77; line <= 83; line++) {
    for (let range = 184; range <= 202; range++) {
      const index = line * spec.samples + range;
      if (frame.structure[index] === Structure.LaCavity) atrialBlood.push(frame.amplitude[index]!);
    }
  }
  assert.ok(atrialBlood.length > 80);
  atrialBlood.sort((a, b) => a - b);
  const reference = atrialBlood[Math.floor(atrialBlood.length / 2)]!;
  // Adjacent range gates hit the basal anterior leaflet and then its native ring. The cycle model's A
  // crest and the early annular recoil now held at atrial onset leave the end-diastolic annulus this
  // volume is fitted to 1 % of its excursion more apical, which moves the fit (its crux by 1 mm). Beam
  // 80's pair, leaflet then ring before, now reads the leaflet twice (31 and 40 times blood), so the
  // junction is checked on beams 79 and 81, where it also lay before, and beam 80 must stay as bright.
  for (const [line, range] of [[79, 184], [81, 183]] as const) {
    const index = line * spec.samples + range;
    assert.equal(frame.structure[index], Structure.MitralAnterior);
    assert.equal(frame.structure[index + 1], Structure.MitralAnnulus);
    for (const echo of [frame.amplitude[index]!, frame.amplitude[index + 1]!]) {
      assert.ok(echo > 22 * reference, `weak mitral insertion on beam ${line}: ${echo / reference} times blood`);
    }
  }
  const between = 80 * spec.samples + 184;
  assert.equal(frame.structure[between], Structure.MitralAnterior);
  const next = frame.structure[between + 1];
  assert.ok(next === Structure.MitralAnterior || next === Structure.MitralAnnulus, `beam 80 leaves the apparatus: ${next}`);
  for (const echo of [frame.amplitude[between]!, frame.amplitude[between + 1]!])
    assert.ok(echo > 22 * reference, `weak mitral insertion on beam 80: ${echo / reference} times blood`);
});

test('chest-wall haze falls with delay and harmonic reception while retaining a deep echo', () => {
  for (const wall of [1.2, 2.6, 4.3]) {
    assert.equal(chestWallDiffuseHaze(wall, wall, 0), CLUTTER_HAZE);
    const shallowHarmonic = chestWallDiffuseHaze(wall, wall, 1);
    assert.ok(shallowHarmonic < 0.6 * CLUTTER_HAZE && shallowHarmonic > 0.3 * CLUTTER_HAZE);
    assert.equal(chestWallDiffuseHaze(0.5 * wall, wall, 1), shallowHarmonic);
    const fundamental = chestWallDiffuseHaze(11, wall, 0);
    const harmonic = chestWallDiffuseHaze(11, wall, 1);
    assert.ok(harmonic < fundamental && fundamental < CLUTTER_HAZE);
    assert.ok(chestWallDiffuseHaze(8, wall, 1) > harmonic);
    assert.ok(harmonic < shallowHarmonic);
    assert.ok(chestWallDiffuseHaze(20, wall, 1) > 0);
    const deepReference = CLUTTER_HAZE * (1 - 0.72 * 0.75);
    assert.ok(Math.abs(chestWallDiffuseHaze(4 * wall, wall, 1) - deepReference) < 1e-12);
  }
});

test('the delayed LV return follows myocardial travel and conserves diffuse power', () => {
  const mix = { fixed: 0, re: 0, im: 0 };
  for (const fraction of [0, 0.2, 0.5, 0.8, 1]) {
    lvWallClutterMix(0, fraction, mix);
    assert.deepEqual(mix, { fixed: 1, re: 1, im: 0 });
    for (const phase of [-Math.PI, -0.7, 0.7, Math.PI]) {
      lvWallClutterMix(phase, fraction, mix);
      assert.ok(Math.abs(mix.fixed ** 2 + mix.re ** 2 + mix.im ** 2 - 2) < 1e-12);
      if (fraction === 0) assert.equal(mix.re, 1);
    }
  }
  lvWallClutterMix(Math.PI / 2, 1, mix);
  assert.ok(Math.abs(mix.re) < 1e-12);
  assert.equal(mix.im, 1);
  assert.equal(mix.fixed, 1);
});

test('only LV blood behind a contiguous moving wall receives its delayed echo', () => {
  const c = loadCaseById('hfref-severe-mr');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const core = new SimulatorCore(c, baseInput({ patient: REST_PATIENT }));
  const preset = core.request({ kind: 'canonicalControl', viewId: 'a2c' });
  assert.ok(preset?.kind === 'canonicalControl');
  const beam = beamFrameFromPose(poseFromControl(thorax, preset.control), 1);
  core.dispose();
  const origin = torsoToHeart(heart.frame, beam.origin);
  const forward = [heart.frame.ex, heart.frame.ey, heart.frame.ez].map(axis =>
    axis.x * beam.forward.x + axis.y * beam.forward.y + axis.z * beam.forward.z);
  const spec = { ...SPEC, lines: 25, samples: 160, depthCm: 10, sectorRad: 0.26 };
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0));
  const physics = { ...scenePhysicsFor(c, DEFAULT_ACQUISITION), clutterLevel: 0.8 };
  const renderer = new ProceduralSliceRenderer();
  // A planar myocardial slab in reference coordinates. An optional intervening
  // layer breaks the path. Compare only far enough into blood to exclude the axial PSF.
  function acquisition(travelCm: number, interrupted: boolean) {
    const out = allocPolarFrame(spec);
    const heartClassifier = (x: number, y: number, z: number, q: ReturnType<typeof makeSample>) => {
      const r = (x - origin.x) * forward[0]! + (y - origin.y) * forward[1]! + (z - origin.z) * forward[2]!;
      const wall = r >= 3 && r <= 4;
      q.tissue = wall ? Tissue.Myocardium : Tissue.Blood;
      const atrialLayer = interrupted && r > 4 && r < 4.3;
      q.structure = wall ? Structure.LvWallAnterior : (atrialLayer ? Structure.LaCavity : Structure.LvCavity);
      q.mx = x - (wall ? travelCm * forward[0]! : 0);
      q.my = y - (wall ? travelCm * forward[1]! : 0);
      q.mz = z - (wall ? travelCm * forward[2]! : 0);
      q.sdf = -1;
      q.nx = 0;
      q.ny = 0;
      q.nz = 1;
      q.extraReflect = 0;
      q.segment = 0;
      q.transmural = -1;
      q.ctSeptalWeight = 0;
      q.membraneCm = 0;
      return true;
    };
    renderer.render({ heart, thorax, heartPose, physics, heartClassifier }, beam, spec, 0, out);
    return out;
  }
  const change = (interrupted: boolean) => {
    const fixed = acquisition(0, interrupted);
    const moved = acquisition(0.01, interrupted);
    let sum = 0, count = 0;
    for (let line = 6; line < 19; line++) {
      for (let sample = 83; sample <= 93; sample++) { // 5.2–5.8 cm
        const i = line * spec.samples + sample;
        if (fixed.structure[i] !== Structure.LvCavity) continue;
        sum += Math.abs(fixed.amplitude[i]! - moved.amplitude[i]!);
        count++;
      }
    }
    assert.ok(count >= 100);
    return sum / count;
  };
  assert.ok(change(false) > 0.0001);
  assert.ok(change(true) < 0.000001);
});

test('myoHelixGain reflects transmural fibre helix orientation (+60° endo, 0° mid, -60° epi)', () => {
  // Mid-wall (u = 0.5) has 0° circumferential fibres:
  // beam along circumferential (dphi = 1, dz = 0) hits the anisotropy floor;
  // beam along long axis (dphi = 0, dz = 1) is perpendicular to fibres → gain = 1.
  assert.ok(Math.abs(myoHelixGain(1, 0, 0.5) - MYO_ANISO_FLOOR) < 1e-6);
  assert.ok(Math.abs(myoHelixGain(0, 1, 0.5) - 1) < 1e-6);

  // From apex (dphi = 0, dz = 1), mid-wall is brighter than subendocardium & subepicardium (Streeter helix)
  const gMid = myoHelixGain(0, 1, 0.5);
  const gEndo = myoHelixGain(0, 1, 0);
  const gEpi = myoHelixGain(0, 1, 1);
  assert.ok(gMid > gEndo && gMid > gEpi);
  assert.ok(Math.abs(gEndo - gEpi) < 1e-6);
});

test('papillaryFibreGain peaks perpendicular to long axis and hits floor parallel to it', () => {
  assert.equal(papillaryFibreGain(0), 1);
  assert.ok(Math.abs(papillaryFibreGain(1) - MYO_ANISO_FLOOR) < 1e-6);
  assert.ok(Math.abs(papillaryFibreGain(-1) - MYO_ANISO_FLOOR) < 1e-6);
  assert.ok(papillaryFibreGain(0.5) > MYO_ANISO_FLOOR && papillaryFibreGain(0.5) < 1);
});

test('pleural incidence & specular coherence follow |n·d|^4 law', () => {
  // Flat pleura perpendicular to beam (dEntry = 0) → cos = 1, coherence = 1
  assert.equal(pleuralIncidenceCos(0, 0.5), 1);
  assert.equal(pleuralCoherence(1), 1);
  // 45° slope (dEntry = arc) → cos = 1/√2, coherence = 0.25
  const c45 = pleuralIncidenceCos(0.5, 0.5);
  assert.ok(Math.abs(c45 - Math.SQRT1_2) < 1e-9);
  assert.ok(Math.abs(pleuralCoherence(c45) - 0.25) < 1e-9);
  // Grazing incidence reduces coherence steeply
  assert.ok(pleuralCoherence(pleuralIncidenceCos(2.0, 0.5)) < 0.01);
});

test('lung reaches the posterolateral sac and the precordial fat keeps its subcostal support', () => {
  const { heart, thorax } = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
  const sample = makeSample();
  function recessAt(x: number, y: number, z: number): number {
    const h = torsoToHeart(heart.frame, { x, y, z });
    return leftPosteriorPleuralRecess(h.x, h.y, h.z, heart.lv.lengthCm);
  }

  // Both sides of the former PLAX rim now lie in lung, up to the edge of the sac.
  const inside = recessAt(5.011, -3.604, -11.048);
  assert.equal(inside, 1);
  classifyThorax(thorax, 5.011, -3.604, -11.048, sample, 0.95, 1, inside);
  assert.equal(sample.structure, Structure.Lung);
  classifyThorax(thorax, 5.011, -3.604, -11.048, sample, 0.03, 1, inside);
  assert.equal(sample.structure, Structure.Lung);
  const [x, y, z] = [5.054, -3.727, -11.297];
  const outside = recessAt(x, y, z);
  classifyThorax(thorax, x, y, z, sample, 1.18, 1, outside);
  assert.equal(sample.structure, Structure.Lung);
  assert.equal(lungBoundaryEchoWeight(thorax, x, y, z, outside), 1);
  assert.equal(lungBoundaryEchoWeight(thorax, x, y + 0.25, z), 1);
  assert.equal(lungBoundaryEchoWeight(thorax, leftLungBorderX(thorax, y) + 0.1, y, z), 1);
  assert.ok(lungBoundaryEchoWeight(thorax, 2.4, -2.93, -9.7) < 0.35);

  // The anterior acoustic corridor can share the same lateral coordinates as PLAX.
  assert.equal(leftPosteriorPleuralRecess(1.3, 2.5, 0.1, heart.lv.lengthCm), 0);
  const { thorax: subcostal } = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'),
    { ...REST_PATIENT, position: 'subcostal-supine' });
  classifyThorax(subcostal, 5.95, -4.68, -4.33, sample, 0.1);
  assert.equal(sample.structure, Structure.Liver);
  // Smooth RV epicardium places diaphragmY at -3.477 cm here (was -3.509 cm under ±2.5 mm noise), so probe
  // the precordial fat layer cleanly above the dome at y = -3.40 cm.
  classifyThorax(subcostal, 5.95, -3.4, -4.33, sample, 0.1);
  assert.equal(sample.structure, Structure.PericardialFat);
});

test('the fitted right cardiophrenic support fades a pleural seam outside the notch', () => {
  const { thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const x = rightLungBorderX(thorax) - 1.2;
  const fitted = {
    ...thorax,
    diaphragmMap: { x0: -10, z0: -15, h: new Float32Array(DIAPHRAGM_MAP_N ** 2).fill(-3.1) },
  };
  const y = -2.47, z = -7.32;
  assert.ok(lungBoundaryEchoWeight(fitted, x, y, z) < 0.35);
  assert.equal(lungBoundaryEchoWeight(fitted, x, y, -3), 1, 'anterior pleura');
  assert.equal(lungBoundaryEchoWeight(fitted, x, y + 1, z), 1, 'above the fitted contact');
  assert.equal(lungBoundaryEchoWeight(fitted, x - 2, y, z), 1, 'beyond the fitted lateral support');
});

test('the retroaortic support loses its coherent echo only above the descending aorta', () => {
  const { thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const x = 3.145, y = 6.76, z = -15.914;
  assert.ok(lungBoundaryEchoWeight(thorax, x, y, z) < 0.2);
  assert.equal(lungBoundaryEchoWeight(thorax, x, thorax.descAortaTopY - 1, z), 1);
  assert.equal(lungBoundaryEchoWeight(thorax, x, y, -13), 1);
  assert.equal(lungBoundaryEchoWeight(thorax, x, y, -17), 1);
});

test('the synthetic anterior-corridor depth cutoff inside the cardiac notch fades without affecting lateral or deep pleura', () => {
  const { thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), {
    ...REST_PATIENT,
    position: 'left-lateral',
    respiration: 'expiration',
  });
  // Exact A3C 10:30 needle coordinate: inside cardiac notch (x=8.3, y=-5.6), depth ≈ chestWall + ANTERIOR_CORRIDOR_CM
  const wNeedle = lungBoundaryEchoWeight(thorax, 8.3, -5.6, -5.5, 0);
  assert.ok(wNeedle < 0.22, `A3C corridor needle must fade strongly (got ${wNeedle.toFixed(3)})`);
  // Deep posterior pleura on the same x, y stays full coherent 1.0
  assert.equal(lungBoundaryEchoWeight(thorax, 8.3, -5.6, -11.0, 1), 1);
  // Real lateral lung outside cardiac notch stays full coherent 1.0
  assert.equal(lungBoundaryEchoWeight(thorax, leftLungBorderX(thorax, -5.6) + 0.5, -5.6, -5.5, 0), 1);
});

test('softTissueTransmission decreases monotonically with depth, frequency, and harmonic mode', () => {
  assert.equal(softTissueTransmission(0, 2.5, false), 1);
  const shallow = softTissueTransmission(4, 2.5, false);
  const deep = softTissueTransmission(12, 2.5, false);
  const highFreq = softTissueTransmission(12, 4.0, false);
  const harmonic = softTissueTransmission(12, 2.5, true);

  assert.ok(shallow < 1 && shallow > deep);
  assert.ok(highFreq < deep, 'higher frequency attenuates more strongly');
  assert.ok(harmonic < deep, 'harmonic mode increases effective attenuation');
});

test('PSF resolution formulas obey diffraction physics (frequency, focus, harmonics)', () => {
  // Higher frequency sharpens both axial and lateral resolution
  assert.ok(axialFwhmMm(4.0, false) < axialFwhmMm(2.0, false));
  assert.ok(lateralFwhmMm(8, 8, 4.0, false) < lateralFwhmMm(8, 8, 2.0, false));
  // Harmonics narrow lateral beam while slightly trading axial resolution
  assert.ok(lateralFwhmMm(8, 8, 2.5, true) < lateralFwhmMm(8, 8, 2.5, false));
  assert.ok(axialFwhmMm(2.5, true) > axialFwhmMm(2.5, false));
  // Beam width boost widens beam away from focus more than at focus
  const atFocusBoost = lateralFwhmMm(8, 8, 2.5, false, 1) / lateralFwhmMm(8, 8, 2.5, false, 0);
  const farFocusBoost = lateralFwhmMm(14, 8, 2.5, false, 1) / lateralFwhmMm(14, 8, 2.5, false, 0);
  assert.ok(Math.abs(atFocusBoost - 1) < 1e-9);
  assert.ok(farFocusBoost > 2);
});

test('buildPsfKernels produces symmetric, unit-energy axial and lateral kernels', () => {
  const k = buildPsfKernels(SPEC, 2.5, true, 0, SIDE_LOBE_DB);

  // Axial kernel: symmetric and unit energy (Σw² = 1)
  let axialEnergy = 0;
  for (let i = 0; i < k.axial.length; i++) {
    axialEnergy += k.axial[i]! * k.axial[i]!;
    assert.ok(
      Math.abs(k.axial[i]! - k.axial[k.axial.length - 1 - i]!) < 1e-6,
      'axial kernel must be symmetric',
    );
  }
  assert.ok(Math.abs(axialEnergy - 1) < 1e-5, `axial energy ${axialEnergy} should be 1`);

  // Lateral kernel at every sampled depth: symmetric and unit energy (Σw² = 1)
  for (const si of [0, 32, 64, 127]) {
    const R = k.lateralRadius[si]!;
    const centre = si * LATERAL_TAPS + MAX_LATERAL_RADIUS;
    let energy = k.lateral[centre]! ** 2;
    for (let j = 1; j <= R; j++) {
      const wPos = k.lateral[centre + j]!;
      const wNeg = k.lateral[centre - j]!;
      assert.ok(Math.abs(wPos - wNeg) < 1e-6, `lateral kernel symmetric at si=${si}, j=${j}`);
      energy += wPos * wPos + wNeg * wNeg;
    }
    assert.ok(Math.abs(energy - 1) < 1e-5, `lateral energy at si=${si} (${energy}) should be 1`);
  }

  // Side-lobe artifact raises side-lobe level monotonically and changes cache key
  assert.ok(sideLobeLevelDb(1) > sideLobeLevelDb(0));
  const keyBase = psfKey(SPEC, 2.5, true, 0, sideLobeLevelDb(0));
  const keyArtifact = psfKey(SPEC, 2.5, true, 0, sideLobeLevelDb(1));
  assert.notEqual(keyBase, keyArtifact);

  // Noise kernel excludes side lobes so its lateral radius is strictly smaller than full PSF
  const kNoise = buildNoiseKernels(SPEC, 2.5, true);
  assert.ok(kNoise.lateralRadius[64]! < k.lateralRadius[64]!);
});

test('habitus chest-wall attenuation reduces myocardial transmission and lowering frequency recovers signal', () => {
  const diffCase = makeDifficultWindowTestCase();
  const { heart, thorax, tables } = buildCaseModels(diffCase, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
  const renderer = new ProceduralSliceRenderer();
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'low');
  const beam = beamFrameFromPose(
    poseFromControl(thorax, { u: 4.5, v: 2.0, rotationDeg: -30, tiltDeg: 0, rockDeg: 0, pressure: 0.8 }),
    1,
  );

  const meanHeartTrans = (windowAttenuation: number, frequencyMHz: number): number => {
    const out = allocPolarFrame(spec);
    const phys = {
      ...scenePhysicsFor(diffCase, { ...DEFAULT_ACQUISITION, frequencyMHz, harmonics: false }),
      windowAttenuation,
    };
    renderer.render({ heart, heartPose: hp, thorax, physics: phys }, beam, spec, 0, out);
    let sum = 0;
    let cnt = 0;
    for (let i = 0; i < out.transmission.length; i++) {
      if (out.tissue[i] === Tissue.Myocardium) {
        sum += out.transmission[i]!;
        cnt++;
      }
    }
    assert.ok(cnt > 20, `expected myocardium samples in PLAX frame, got ${cnt}`);
    return sum / cnt;
  };

  const tNoExtra = meanHeartTrans(0, 2.5);
  const tDifficult = meanHeartTrans(0.75, 2.5);
  const tLowFreq = meanHeartTrans(0.75, 1.8);

  assert.ok(
    tDifficult < tNoExtra * 0.75,
    `difficult chest wall must meaningfully attenuate heart signal (${tDifficult.toFixed(4)} vs ${tNoExtra.toFixed(4)})`,
  );
  assert.ok(
    tLowFreq > tDifficult * 1.25,
    `lowering frequency to 1.8 MHz must recover transmission (${tLowFreq.toFixed(4)} vs ${tDifficult.toFixed(4)})`,
  );
});

test('free-breathing mode modulates lung curtain continuously over the respiratory cycle', () => {
  const c = makeDifficultWindowTestCase();
  const inp = baseInput();
  inp.rendererBackend = 'procedural';
  inp.quality = 'low';
  inp.patient = { ...REST_PATIENT, respiration: 'free-breathing' };
  const core = new SimulatorCore(c, inp);
  // Capture lung sample counts across 4 seconds (one full respiratory cycle)
  const lungCounts: number[] = [];
  for (let i = 0; i < 40; i++) {
    core.step(0.1);
    const f = core.lastFrame;
    if (f) {
      let nLung = 0;
      for (let j = 0; j < f.tissue.length; j++) if (f.tissue[j] === Tissue.Lung) nLung++;
      lungCounts.push(nLung);
    }
  }
  const minLung = Math.min(...lungCounts);
  const maxLung = Math.max(...lungCounts);
  assert.ok(
    maxLung > minLung,
    `free-breathing should visibly shift lung interposition across the breath cycle (min=${minLung}, max=${maxLung})`,
  );
  core.dispose();
});

test('two-regime Kirchhoff/Beckmann interfaceEcho eliminates sub-sample Moiré and preserves oblique borders vs grazing dropout', () => {
  const dr = 0.05;
  // 1) Partition-of-unity sub-sample invariance: shifting an interface across fractional radial steps keeps sum constant
  const sumAtPhase = (frac: number, nd: number): number => {
    let sum = 0;
    for (let k = -3; k <= 3; k++) {
      const sdf = Math.abs((k - frac) * nd * dr);
      sum += interfaceEcho(sdf, nd, dr);
    }
    return sum;
  };
  const baseSum = sumAtPhase(0, 0.85);
  for (const frac of [0.15, 0.33, 0.5, 0.78]) {
    assert.ok(
      Math.abs(sumAtPhase(frac, 0.85) - baseSum) < 1e-9,
      `expected sub-sample coherent sum invariance, got ${sumAtPhase(frac, 0.85)} vs ${baseSum}`,
    );
  }
  assert.ok(Math.abs(interfaceEcho(0, 1, dr) - SPECULAR_TENT_NORM) < 1e-9);

  // 2) At 60° oblique incidence (nd = 0.5), Beckmann diffuse skirt lifts border echo above pure |n·d|^4 while nd = 0 drops to 0
  const pureFourth = SPECULAR_TENT_NORM * Math.pow(0.5, 4);
  assert.ok(interfaceEcho(0, 0.5, dr) > pureFourth * 1.8);
  assert.equal(interfaceEcho(0, 0, dr), 0);

  // 3) Axial micro-reverberation tail source activates only on strong specular / calcific reflectors
  assert.equal(interfaceTailSource(0.2, 0.1), 0);
  assert.ok(interfaceTailSource(1.1, 0) > 0.08);
  assert.ok(interfaceTailSource(0.2, 0.9) > 0.15);

  // 4) Trans-thoracic phase aberration raises beamWidth & sideLobe in difficult habitus and THI suppresses it
  const diffCase = makeDifficultWindowTestCase();
  const physFund = scenePhysicsFor(diffCase, { frequencyMHz: 2.5, harmonics: false, spatialCompound: 0.5 });
  const physThi = scenePhysicsFor(diffCase, { frequencyMHz: 2.5, harmonics: true, spatialCompound: 0.5 });
  assert.ok((physFund.beamWidth ?? 0) > (physThi.beamWidth ?? 0));
  assert.ok((physFund.sideLobe ?? 0) > (physThi.sideLobe ?? 0));
});

test('finite-aperture lung-curtain penumbra softens transmission and echoes across the pleural edge', () => {
  const diffCase = makeDifficultWindowTestCase();
  const { heart, thorax, tables } = buildCaseModels(diffCase, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
  const renderer = new ProceduralSliceRenderer();
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
  const beam = beamFrameFromPose(
    poseFromControl(thorax, { u: 8.6, v: -3.2, rotationDeg: 105, tiltDeg: -15, rockDeg: 0, pressure: 0.8 }),
    1,
  );
  const out = allocPolarFrame(spec);
  const phys = scenePhysicsFor(diffCase, DEFAULT_ACQUISITION);
  renderer.render({ heart, heartPose: hp, thorax, physics: phys }, beam, spec, 0, out);

  // Locate a depth row crossing a clear tissue → lung boundary
  let foundBoundary = false;
  let sumNearEdgeTr = 0;
  let sumInteriorTr = 0;
  let countEdges = 0;
  for (let si = Math.round(spec.samples * 0.45); si < Math.round(spec.samples * 0.85); si++) {
    for (let li = 8; li < spec.lines - 8; li++) {
      const tCur = out.tissue[li * spec.samples + si];
      const tNext = out.tissue[(li + 1) * spec.samples + si];
      if (tCur !== Tissue.Lung && tCur !== Tissue.None && tNext === Tissue.Lung) {
        // Check a few clear non-lung lines further away from the lung margin
        let allClear = true;
        for (let k = 1; k <= 6; k++) {
          const tk = out.tissue[(li - k) * spec.samples + si];
          if (tk === Tissue.Lung || tk === Tissue.None) {
            allClear = false;
            break;
          }
        }
        if (!allClear) continue;
        foundBoundary = true;
        sumNearEdgeTr += out.transmission[li * spec.samples + si]!;
        sumInteriorTr += out.transmission[(li - 6) * spec.samples + si]!;
        countEdges++;
      }
    }
  }
  assert.ok(foundBoundary && countEdges > 10, `expected lung-margin boundary samples, got ${countEdges}`);
  assert.ok(
    sumNearEdgeTr / countEdges < (sumInteriorTr / countEdges) * 0.85,
    `partial-aperture shadowing should reduce transmission beside the lung margin (${(sumNearEdgeTr / countEdges).toFixed(4)} vs ${(sumInteriorTr / countEdges).toFixed(4)})`,
  );
});

test('compound looks reach the same cardiac target by separate paths and respect a full-width shadow', () => {
  const lines = 61, samples = 64, length = lines * samples, middle = lines >> 1;
  const spec = { ...SPEC, lines, samples, focusCm: 8, sectorRad: 1.2, depthCm: 12 };
  function transmission(contrast: 'uniform' | 'narrow' | 'wide' | 'lung', compound: number) {
    const tissue = new Uint8Array(length).fill(Tissue.Myocardium);
    const loss = new Float32Array(length).fill(0.005);
    const heart = new Uint8Array(length).fill(2);
    for (let line = 0; line < lines; line++) {
      for (let s = 8; s < 38; s++) {
        const i = line * samples + s;
        if (contrast === 'wide' || (contrast === 'narrow' && Math.abs(line - middle) <= 2)) loss[i] = 0.105;
      }
      if (contrast === 'lung') tissue.fill(Tissue.Lung, line * samples + 12, (line + 1) * samples);
    }
    const tr = new Float32Array(length);
    const zero = () => new Float32Array(length);
    beamMarch(zero(), zero(), tr, tissue, loss, spec, 1, new Float32Array((lines + 1) * samples),
      1, { re: zero(), im: zero(), heart, fAtten: 2.5 }, compound);
    return tr[middle * samples + 54]!;
  }
  for (const medium of ['uniform', 'wide', 'lung'] as const)
    assert(Math.abs(transmission(medium, 0.4) - transmission(medium, 0)) < 1e-5, medium);
  assert(transmission('narrow', 0.4) > 1.5 * transmission('narrow', 0));
  assert.equal(transmission('lung', 0.4), 0);
});

test('lateral edge refraction loss activates at curved wave-speed jumps and softens under spatial compounding', () => {
  assert.equal(tissueSpeedRel(Tissue.Lung), 0);
  assert.equal(tissueSpeedRel(Tissue.Bone), 0);
  assert.equal(tissueSpeedRel(Tissue.Valve), 0);
  // Uniform tissue → zero refractive loss
  assert.equal(refractionEdgeLossNp(Tissue.Myocardium, Tissue.Myocardium, Tissue.Myocardium, 0.06, 0), 0);
  assert.equal(refractionEdgeLossNp(Tissue.Blood, Tissue.Blood, Tissue.Blood, 0.06, 0), 0);
  // Curved aortic/vessel wall or fat/pericardium lateral jump → positive refractive divergence loss
  const vesselLoss = refractionEdgeLossNp(Tissue.VesselWall, Tissue.Blood, Tissue.VesselWall, 0.06, 0);
  const fatPeriLoss = refractionEdgeLossNp(Tissue.Pericardium, Tissue.Fat, Tissue.Pericardium, 0.06, 0);
  const compLoss = refractionEdgeLossNp(Tissue.VesselWall, Tissue.Blood, Tissue.VesselWall, 0.06, 0.8);
  assert.ok(vesselLoss > 0.02 && vesselLoss < 0.08, `vessel edge loss ${vesselLoss}`);
  assert.ok(fatPeriLoss > vesselLoss, `fat-pericardium speed mismatch should exceed vessel-blood`);
  assert.ok(compLoss < vesselLoss * 0.7, `spatial compounding should partially fill refractive edge shadows`);
});

test('sub-frame valve snap speeds peak during rapid opening/closing strokes and stay quiet when stationary', () => {
  const c = loadCaseById('normal-excellent');
  const { tables } = buildCaseModels(c, REST_PATIENT);
  let maxMvSnap = 0;
  let maxAvSnap = 0;
  for (let i = 0; i < 200; i++) {
    const st = cycleStateAt(tables, i / 200);
    maxMvSnap = Math.max(maxMvSnap, st.mvSnap ?? 0);
    maxAvSnap = Math.max(maxAvSnap, st.avSnap ?? 0);
  }
  assert.ok(maxMvSnap > 0.4, `expected rapid MV opening/closing snap > 0.4, got ${maxMvSnap}`);
  assert.ok(maxAvSnap > 0.4, `expected rapid AV opening/closing snap > 0.4, got ${maxAvSnap}`);
  // Mid-systole (AV steady open, MV coapted) → mitral snap is quiet
  const midSys = cycleStateAt(tables, 0.22);
  assert.ok((midSys.mvSnap ?? 0) < 0.05, `expected quiet coapted MV in mid-systole, got ${midSys.mvSnap}`);
  assert.equal(valveSnapTrail(Tissue.Myocardium, 1, 1), 0);
  assert.ok(valveSnapTrail(Tissue.Valve, 0.8, 1) > 0.15);
});

test('multi-layer chest-wall near-field reverberation shows concentric bounce arcs and is suppressed by THI', () => {
  // Zero outside (0, CLUTTER_MAX_CM)
  assert.equal(chestWallNearEnvelope(0, 3.4, 0), 0);
  assert.equal(chestWallNearEnvelope(4.6, 3.4, 0), 0);
  // Concentric bounce peak at r = 2 × period (period = clamp(0.42 * 3.4, 0.72, 1.45) = 1.428 cm → 2.856 cm)
  const period = 0.42 * 3.4;
  const peakFund = chestWallNearEnvelope(2 * period, 3.4, 0);
  const troughFund = chestWallNearEnvelope(1.5 * period, 3.4, 0);
  const peakThi = chestWallNearEnvelope(2 * period, 3.4, 1);
  assert.ok(
    peakFund > troughFund * 1.1,
    `fundamental bounce peak (${peakFund.toFixed(4)}) should stand above inter-arc trough (${troughFund.toFixed(4)})`,
  );
  assert.ok(
    peakThi < peakFund * 0.45,
    `THI should strongly suppress near-field chest-wall reverberations (${peakThi.toFixed(4)} vs ${peakFund.toFixed(4)})`,
  );
  // Anterior pericardial effusion in tamponade reads cleaner/darker in THI than in fundamental mode
  const tamp = loadCaseById('pericardial-effusion-tamponade');
  const { heart, thorax, tables } = buildCaseModels(tamp, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
  const renderer = new ProceduralSliceRenderer();
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'low');
  const beam = beamFrameFromPose(
    poseFromControl(thorax, { u: 4.5, v: 2.0, rotationDeg: -30, tiltDeg: 0, rockDeg: 0, pressure: 0.8 }),
    1,
  );
  const antFluidMean = (harmonics: boolean): number => {
    const out = allocPolarFrame(spec);
    const acq = { ...DEFAULT_ACQUISITION, harmonics };
    renderer.render({ heart, heartPose: hp, thorax, physics: scenePhysicsFor(tamp, acq) }, beam, spec, 0, out);
    const dr = spec.depthCm / spec.samples;
    let sum = 0;
    let cnt = 0;
    for (let li = 0; li < spec.lines; li++)
      for (let si = 0; si < spec.samples; si++) {
        const r = (si + 0.5) * dr;
        const i = li * spec.samples + si;
        if (r < 4.0 && out.tissue[i] === Tissue.Fluid) {
          sum += out.amplitude[i]!;
          cnt++;
        }
      }
    assert.ok(cnt > 20, `expected anterior effusion samples, got ${cnt}`);
    return sum / cnt;
  };
  assert.ok(
    antFluidMean(true) < antFluidMean(false) * 0.72,
    `THI should clear near-field clutter inside anterior pericardial effusion`,
  );
});

test('cylindrical elevation lens sliceHalfWidthCm is smooth across focus and THI narrows off-plane slice weight', () => {
  // Exact focal waist at ELEVATION_FOCUS_CM
  assert.ok(Math.abs(sliceHalfWidthCm(ELEVATION_FOCUS_CM) - FOCUS_WAIST_ELEVATION_MM / 10) < 1e-12);
  // Symmetric smooth hyperbolic broadening on either side of focus (no linear V-kink)
  const wAt7 = sliceHalfWidthCm(7);
  const wAt11 = sliceHalfWidthCm(11);
  const wAt2 = sliceHalfWidthCm(2);
  const wAt16 = sliceHalfWidthCm(16);
  assert.ok(Math.abs(wAt7 - wAt11) < 1e-12);
  assert.ok(Math.abs(wAt2 - wAt16) < 1e-12);
  assert.ok(wAt7 > sliceHalfWidthCm(ELEVATION_FOCUS_CM) && wAt7 < 0.26, `tight focal zone at 7 cm: ${wAt7}`);
  assert.ok(wAt2 > 0.5 && wAt16 > 0.5, `broad near/far elevation beam: ${wAt2}`);
  // Unified with focusingGain: on-axis gain peaks at (focus, elevation focus)
  assert.ok(Math.abs(focusingGain(ELEVATION_FOCUS_CM, ELEVATION_FOCUS_CM) - 1) < 1e-12);
  // THI reduces side-plane elevation blending weight compared to fundamental
  assert.ok(elevSideWeight(1) < elevSideWeight(0));
  assert.ok(elevSideWeight(1) > 0 && elevSideWeight(0) <= 0.25);
});

test('Phase 3 chest-wall phase aberration degrades difficult-window PSF and is mitigated by THI without altering excellent windows', () => {
  // Zero window attenuation -> exact identity
  assert.equal(effectiveBeamWidthBoost(0, 0, false), 0);
  assert.equal(effectiveSideLobeDb(0, 0, false), SIDE_LOBE_DB);

  // Difficult window (windowAttenuation = 0.75): widens off-focus main lobe and raises side lobes
  const bwFund = effectiveBeamWidthBoost(0, 0.75, false);
  const bwThi = effectiveBeamWidthBoost(0, 0.75, true);
  const slFund = effectiveSideLobeDb(0, 0.75, false);
  const slThi = effectiveSideLobeDb(0, 0.75, true);
  assert.ok(bwFund > 0.15 && bwThi < bwFund * 0.5, `THI must cut phase-aberration beam boost >50% (fund=${bwFund.toFixed(3)}, thi=${bwThi.toFixed(3)})`);
  assert.ok(slFund > SIDE_LOBE_DB + 3.5 && slThi < slFund - 1.5, `THI must suppress aberrated side lobes (fund=${slFund.toFixed(1)} dB, thi=${slThi.toFixed(1)} dB)`);
});

test('Phase 3 myocardial CVIB modulates viable LV backscatter across ED->ES and is blunted in akinetic infarcted segments', () => {
  // Analytical MYO_CVIB_DB peak-to-trough modulation centered around mid-cycle
  const edGain = myoCvibGain(0, 1);
  const midGain = myoCvibGain(0.5, 1);
  const esGain = myoCvibGain(1, 1);
  const dbSpan = 20 * Math.log10(edGain / esGain);
  assert.ok(Math.abs(dbSpan - MYO_CVIB_DB) < 1e-9, `expected ${MYO_CVIB_DB} dB CVIB span, got ${dbSpan.toFixed(4)}`);
  assert.ok(Math.abs(midGain - 1) < 1e-12);
  // Akinetic segment (segMotion = 0) stays completely flat
  assert.equal(myoCvibGain(0, 0), 1);
  assert.equal(myoCvibGain(1, 0), 1);

  // End-to-end CPU slice check on inferior-rwma (A2C: viable anterior wall vs akinetic inferior wall).
  // Holding 3D wall geometry fixed isolates pure CVIB backscatter modulation from systolic border-angle/focus shifts.
  const c = loadCaseById('inferior-rwma');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const ctrl = canonicalControl(getViewTarget('a2c'), heart, thorax);
  const beam = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'low');
  const rdr = new ProceduralSliceRenderer();
  const baseHp = computeHeartPose(heart, cycleStateAt(tables, 0.0));
  const sampleWallMean = (contraction: number) => {
    const out = allocPolarFrame(spec);
    const hp = { ...baseHp, state: { ...baseHp.state, contraction } };
    rdr.render(
      {
        heart,
        thorax,
        heartPose: hp,
        physics: scenePhysicsFor(c, DEFAULT_ACQUISITION),
      },
      beam,
      spec,
      0,
      out,
    );
    let sumViable = 0;
    let nViable = 0;
    let sumAkin = 0;
    let nAkin = 0;
    for (let i = 0; i < out.tissue.length; i++) {
      if (out.tissue[i] !== Tissue.Myocardium) continue;
      const seg = out.segment[i]!;
      if (seg < 1 || seg > 17) continue;
      const tr = out.transmission[i]!;
      if (tr < 0.01) continue;
      const refl = out.amplitude[i]! / tr;
      if ((heart.segAmp[seg] ?? 1) >= 0.8) {
        sumViable += refl;
        nViable++;
      } else if ((heart.segAmp[seg] ?? 1) <= 0.15) {
        sumAkin += refl;
        nAkin++;
      }
    }
    assert.ok(nViable > 40 && nAkin > 40, `expected both viable (${nViable}) and akinetic (${nAkin}) segments in A2C`);
    return { viable: sumViable / nViable, akin: sumAkin / nAkin };
  };
  const ed = sampleWallMean(0.0);
  const es = sampleWallMean(1.0);
  const viableDropDb = 20 * Math.log10(ed.viable / es.viable);
  const akinDropDb = 20 * Math.log10(ed.akin / es.akin);
  assert.ok(
    viableDropDb > 1.6 && akinDropDb < 0.5 && viableDropDb > akinDropDb + 1.3,
    `viable wall CVIB drop (${viableDropDb.toFixed(2)} dB) must far exceed blunted akinetic wall (${akinDropDb.toFixed(2)} dB)`,
  );
});

test('the scar of an old inferior infarct brightens its akinetic segments and leaves the remote myocardium alone', () => {
  // the same case with and without its scar backscatter: the LV geometry of the infarct case differs from a normal one,
  // so only this comparison isolates the reflectivity (the wall, its motion and its speckle are unchanged)
  const base = loadCaseById('inferior-rwma');
  assert.ok(base.anatomy.lv.scarBackscatterDb >= 5, 'the old infarct carries its scar');
  const unscarred = { ...base, anatomy: { ...base.anatomy, lv: { ...base.anatomy.lv, scarBackscatterDb: 0 } } };
  const median = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1]!;
  const segmentGrey = (c: typeof base, view: string) => {
    const input = baseInput({ quality: 'low', patient: REST_PATIENT });
    const core = new SimulatorCore(c, input);
    const preset = core.request({ kind: 'canonicalControl', viewId: view });
    assert.ok(preset?.kind === 'canonicalControl');
    const settings = { ...input.settings, persistence: 0 };
    core.setInput({ ...input, probe: preset.control, settings });
    const bySeg: Record<number, number[]> = {};
    for (let k = 0; k < 2; k++) {
      core.step(1 / 30);
      const f = core.lastFrame!;
      const grey = new Uint8ClampedArray(f.spec.lines * f.spec.samples);
      applyConsole(f, settings, createConsoleState(k), grey);
      for (let i = 0; i < grey.length; i++) {
        const s = f.segment[i]!;
        if (s >= 1 && s <= 16) (bySeg[s] ??= []).push(grey[i]!);
      }
    }
    core.dispose();
    return bySeg;
  };
  // akinetic: 4 basal inferior, 5 basal inferolateral, 10 mid inferior; remote: anterior, anteroseptal, anterolateral
  for (const [view, akinetic, remote] of [
    ['psax-pm', [10], [7, 8, 12]],
    ['a2c', [4, 10], [1, 7]],
  ] as const) {
    const off = segmentGrey(unscarred, view);
    const on = segmentGrey(base, view);
    for (const s of akinetic) {
      const rise = median(on[s]!) - median(off[s]!);
      assert.ok(on[s]!.length > 100 && rise >= 12, `${view} segment ${s} rises ${rise} grey with its scar`);
    }
    for (const s of remote) {
      const shift = Math.abs(median(on[s]!) - median(off[s]!));
      assert.ok(on[s]!.length > 100 && shift < 2, `${view} remote segment ${s} moves ${shift} grey`);
    }
  }
});

test('Phase 3 pericardial effusion produces calibrated posterior acoustic enhancement without highlight clipping', () => {
  const rdr = new ProceduralSliceRenderer();
  const measurePlax = (caseId: string) => {
    const c = loadCaseById(caseId);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('plax'), heart, thorax);
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'low');
    const out = allocPolarFrame(spec);
    const grey = new Uint8ClampedArray(spec.lines * spec.samples);
    const beam = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
    rdr.render(
      {
        heart,
        thorax,
        heartPose: hp,
        physics: scenePhysicsFor(c, DEFAULT_ACQUISITION),
      },
      beam,
      spec,
      0,
      out,
    );
    applyConsole(out, DEFAULT_ACQUISITION, createConsoleState(c.seed), grey, NO_ARTIFACTS);
    const dr = spec.depthCm / spec.samples;
    let periSum = 0,
      periN = 0,
      periSat = 0,
      postSum = 0,
      postN = 0;
    const hasEffusion = c.anatomy.pericardium.effusionCm > 0;
    for (let li = 0; li < spec.lines; li++) {
      let seenPostFluid = false;
      for (let si = 0; si < spec.samples; si++) {
        const i = li * spec.samples + si;
        const r = (si + 0.5) * dr;
        if (r > 7 && out.structure[i] === Structure.PericardialEffusion) seenPostFluid = true;
        if (out.tissue[i] === Tissue.Pericardium && r > 7 && (!hasEffusion || seenPostFluid)) {
          periSum += grey[i]!;
          periN++;
          if (grey[i]! >= 252) periSat++;
        } else if (out.structure[i] === Structure.PosteriorMediastinum) {
          postSum += grey[i]!;
          postN++;
        }
      }
    }
    return {
      periMean: periSum / Math.max(1, periN),
      periSatFrac: periSat / Math.max(1, periN),
      postMean: postSum / Math.max(1, postN),
    };
  };
  const norm = measurePlax('normal-excellent-window');
  const eff = measurePlax('pericardial-effusion-tamponade');
  assert.ok(
    eff.periMean > norm.periMean + 6 && eff.postMean > norm.postMean + 15,
    `effusion should enhance posterior parietal pericardium (${eff.periMean.toFixed(1)} vs ${norm.periMean.toFixed(1)}) and mediastinum (${eff.postMean.toFixed(1)} vs ${norm.postMean.toFixed(1)})`,
  );
  assert.ok(
    eff.periSatFrac < 0.05,
    `soft-knee compression must prevent flat white clipping on enhanced pericardium (sat ${(eff.periSatFrac * 100).toFixed(1)}%)`,
  );
});




test('the RV-facing septum retains diffuse backscatter at grazing angles', () => {
  const grazing = myoHelixGain(0, 1, 1);
  assert.equal(rvSeptalDiffuseGain(grazing, -1), grazing);
  assert.equal(rvSeptalDiffuseGain(grazing, 0.5), grazing);
  const halfway = rvSeptalDiffuseGain(grazing, 0.75);
  const surface = rvSeptalDiffuseGain(grazing, 1);
  assert.ok(grazing < halfway && halfway < surface && surface < RIGHT_WALL_DIFFUSE);
  assert.ok(rvSeptalDiffuseGain(1, 1) > surface);
});
