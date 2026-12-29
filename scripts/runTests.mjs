#!/usr/bin/env node
/**
 * 3-tier native Node test runner (`node --import tsx --test`) with LPT (longest-first) scheduling.
 *
 * Apple Silicon timings determine the order within each tier.
 *   fast — 127 files (<= 20 s each: unit, math, store, UI, shader mirrors, acoustics, AI) -> ~20–30 s wall
 *   pr   — 196 files (fast + 69 flagship and medium physics, parity, anatomy & Doppler gates) -> ~70–95 s wall
 *   full — all 244 files (adds 48 exhaustive multi-case sweeps, scheduled longest-first) -> ~7–8 min wall
 */
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const ROOT = process.cwd();

/**
 * Exhaustive multi-case sweep tests (> ~20 s; reserved for `full` / nightly runs).
 * Ordered longest-first so LPT scheduling starts multi-minute files at t = 0.
 */
const EXHAUSTIVE_SLOW_TESTS = [
  'src/simulator/measurements/autoPlaxAndLa.test.ts',
  'src/simulator/view-recognition/viewQuality.test.ts',
  'src/simulator/measurements/autoRightHeart.test.ts',
  'src/simulator/core/strip/autoMeasureStrip.test.ts',
  'src/simulator/measurements/autoVolume.test.ts',
  'src/simulator/core/r122Wave27MmodeTapseIvc.test.ts',
  'src/app/nyquistEdgeCapture.test.ts',
  'src/ui/cutMapLabelPlacement.test.ts',
  'src/simulator/measurements/autoDopplerTarget.test.ts',
  'src/simulator/anatomy/thoraxModel.test.ts',
  'src/simulator/core/strip/lvotHaze.test.ts',
  'src/simulator/core/strip/spectralPower.test.ts',
  'src/simulator/core/strip/r31TapseRobust.test.ts',
  'src/simulator/core/stripEngine.test.ts',
  'src/simulator/core/r128Wave33ValvesChordaeMmode.test.ts',
  'src/simulator/renderer/r116Wave21CalcificShadows.test.ts',
  'src/simulator/core/framePresentation.test.ts',
  'src/simulator/doppler/audio/clickStrike.test.ts',
  'src/simulator/anatomy/r121Wave26FineAnatomyWeakViews.test.ts',
  'src/simulator/core/strip/denseWavePeak.test.ts',
  'src/simulator/windows/rightAtrialFocus.test.ts',
  'src/simulator/windows/viewManeuvers.test.ts',
  'src/simulator/doppler/flow-primitives/r31CmmContinuity.test.ts',
  'src/simulator/ai/r70AutoStrainGls.test.ts',
  'src/app/phaseAngleCapture.test.ts',
  'src/simulator/doppler/r49DopplerClinicalPolish.test.ts',
  'src/simulator/renderer/procedural/imageCalibration.test.ts',
  'src/simulator/core/colorSignalPower.test.ts',
  'src/simulator/core/stripCineBound.test.ts',
  'src/simulator/renderer/postprocess/autoOpt.test.ts',
  'src/simulator/core/r26MmodeAndAmm.test.ts',
  'src/ui/navigator/navigatorInput.test.ts',
  'src/education/causes.test.ts',
  'src/simulator/anatomy/rvContraction.test.ts',
  'src/simulator/core/tutorAnalysis.test.ts',
  'src/ui/navigator/thoraxClearance.test.ts',
  'src/simulator/anatomy/mitralShortAxis.test.ts',
  'src/cases/r40HfpefCase.test.ts',
  'src/simulator/anatomy/lvRegionalMotion.test.ts',
  'src/simulator/core/gpuRecovery.test.ts',
  'src/simulator/core/strip/restrictiveMitralA.test.ts',
  'src/simulator/ai/r79StrainMyoAndReport.test.ts',
  'src/simulator/measurements/autoLvotGate.test.ts',
  'src/simulator/view-recognition/breathingReference.test.ts',
  'src/simulator/doppler/spectral/ola1DopplerFidelity.test.ts',
  'src/education/impression.test.ts',
  'src/simulator/anatomy/heartMesh.test.ts',
  'src/education/mitralRegurgitationGrading.test.ts',
];

/**
 * Core flagship & medium-duration PR gates (5–105 s each; run in `pr` and `full`, skipped in `fast`).
 * Ordered longest-first for optimal LPT utilization across workers.
 */
const PR_FLAGSHIP_TESTS = [
  'src/simulator/core/r146Wave51WiggersStrainVisualConcordance.test.ts',
  'src/simulator/core/r145Wave50ReportPisaAse2025.test.ts',
  'src/simulator/core/r144Wave49ManualValidation2dPlanimetry.test.ts',
  'src/simulator/core/r143Wave48DopplerMmodePlacement.test.ts',
  'src/simulator/core/r142Wave47AcquisitionIntegrity.test.ts',
  'src/simulator/doppler/spectral/r125Wave30TdiKinematicClosure.test.ts',
  'src/simulator/core/r141Wave46TdiScaleFraming.test.ts',
  'src/simulator/core/r139Wave44ApexStrainRound4Polish.test.ts',
  'src/simulator/core/r132Wave37MmodeIvcTapseChordae.test.ts',
  'src/simulator/core/r133Wave38SpectralCwMvpTdi.test.ts',
  'src/simulator/core/strip/lvotApicalFlow.test.ts',
  'src/simulator/cardiac-cycle/cycleFlow.test.ts',
  'src/simulator/core/r131Wave36ColorDopplerPaConservation.test.ts',
  'src/simulator/anatomy/r127Wave32AnatomyWeakViews.test.ts',
  'src/simulator/doppler/spectral/r130Wave35SpectralClinicalRealism.test.ts',
  'src/simulator/core/r138Wave43MmodeKinematicsSpectralPolish.test.ts',
  'src/simulator/core/r137Wave42ColorDopplerCoandaPackets.test.ts',
  'src/simulator/ai/r73AbDeepPolishReport.test.ts',
  'src/simulator/renderer/gpu/cpuGpuParity.test.ts',
  'src/simulator/renderer/r126Wave31BmodeAcousticRealism.test.ts',
  'src/simulator/doppler/spectral/r124Wave29SpectralPwCwPhysics.test.ts',
  'src/simulator/cardiac-cycle/annularEPrime.test.ts',
  'src/simulator/ai/r72EchoNavCopilot.test.ts',
  'src/simulator/windows/r25ViewsAcoustics.test.ts',
  'src/simulator/renderer/r119Wave24ValvesSubvalvular.test.ts',
  'src/simulator/anatomy/aorticOpening.test.ts',
  'src/simulator/anatomy/pericardium.test.ts',
  'src/simulator/core/r135Wave40BmodeAcousticPhysics.test.ts',
  'src/simulator/hemodynamics/clinicalInvariants.test.ts',
  'src/simulator/renderer/acoustic/acousticsPsf.test.ts',
  'src/simulator/anatomy/lvWall.test.ts',
  'src/simulator/renderer/r120Wave25PleuraLungPericardium.test.ts',
  'src/simulator/anatomy/r25ThoraxVisual.test.ts',
  'src/simulator/doppler/color/r129Wave34ColorDopplerRealism.test.ts',
  'src/simulator/anatomy/valveMotion.test.ts',
  // Medium-duration (5..20 s) integration gates
  'src/simulator/core/r134Wave39AnatomyPapillariesWeakViews.test.ts',
  'src/simulator/core/r136Wave41AnatomyA4cSubvalvularSurround.test.ts',
  'src/simulator/renderer/r117Wave22NormalsThiDropout.test.ts',
  'src/simulator/ai/r71AiV4DopplerNet.test.ts',
  'src/simulator/core/protocol.test.ts',
  'src/simulator/doppler/color/r25ColorVisual.test.ts',
  'src/ui/navigator/navigatorCamera.test.ts',
  'src/ui/display/rasterLayers.test.ts',
  'src/simulator/core/strip/autoTrace.test.ts',
  'src/cases/impressionTruth.test.ts',
  'src/simulator/renderer/procedural/highElevationFidelity.test.ts',
  'src/simulator/measurements/mitralVenaContracta.test.ts',
  'src/education/reportSections.test.ts',
  'src/simulator/renderer/r66ParasternalPosteriorWall.test.ts',
  'src/simulator/doppler/color/colorDoppler.test.ts',
  'src/simulator/renderer/r115Wave20AnechoicReceiverClutter.test.ts',
  'src/simulator/core/colorFieldDriver.test.ts',
  'src/simulator/doppler/color/r123Wave28ColorDopplerVelVar.test.ts',
  'src/simulator/core/simulatorCore.test.ts',
  'src/simulator/doppler/spectral/scatteringAndAudio.test.ts',
  'src/simulator/renderer/r67PericardialPleuralBalance.test.ts',
  'src/simulator/renderer/procedural/secFidelity.test.ts',
  'src/simulator/core/mmodeStrip.test.ts',
  'src/simulator/measurements/protocol.test.ts',
  'src/simulator/ai/mobileEchoUnet.test.ts',
  'src/education/truthMatching.test.ts',
  'src/simulator/renderer/r96TemporalStability.test.ts',
  'src/ui/console/imagePresets.test.ts',
  'src/simulator/doppler/color/colorClinicalViews.test.ts',
  'src/ui/cutMapShadow.test.ts',
  'src/ui/display/autoMeasureOrchestrator.test.ts',
  'src/simulator/renderer/postprocess/consoleRender.test.ts',
  'src/simulator/doppler/color/aorticColorNeck.test.ts',
  'src/simulator/renderer/r69EchoRealNetV10.test.ts',
  'src/simulator/anatomy/a5cFidelity.test.ts',
  'src/simulator/anatomy/mediastinumRegions.test.ts',
  'src/education/education.test.ts',
  'src/simulator/measurements/aorticVenaContracta.test.ts',
  'src/app/examSummary.test.ts',
];

const SLOW_SET = new Set(EXHAUSTIVE_SLOW_TESTS);
const PR_SET = new Set(PR_FLAGSHIP_TESTS);
const LPT_RANK = new Map([
  ...EXHAUSTIVE_SLOW_TESTS.map((f, i) => [f, i]),
  ...PR_FLAGSHIP_TESTS.map((f, i) => [f, EXHAUSTIVE_SLOW_TESTS.length + i]),
  // Start the real CW acquisitions early, including in the fast tier.
  ['src/ui/r140Wave45AutoMeasureMinimalNav.test.ts', EXHAUSTIVE_SLOW_TESTS.length + PR_FLAGSHIP_TESTS.length],
]);

function walkTests(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walkTests(full, out);
    else if (entry.isFile() && entry.name.endsWith('.test.ts')) {
      out.push(path.relative(ROOT, full).replaceAll(path.sep, '/'));
    }
  }
  return out;
}

const args = process.argv.slice(2);
let tier = 'full';
let concurrency = process.env.TEST_CONCURRENCY
  ? Number(process.env.TEST_CONCURRENCY)
  : Math.max(4, Math.min(10, Math.max(4, os.cpus().length - 2)));
const extraArgs = [];

for (const a of args) {
  if (a === 'fast' || a === 'pr' || a === 'full') tier = a;
  else if (a.startsWith('--concurrency=')) concurrency = Number(a.slice('--concurrency='.length));
  else extraArgs.push(a);
}

const allFiles = walkTests(path.join(ROOT, 'src')).sort();
const selected =
  tier === 'fast'
    ? allFiles.filter((f) => !SLOW_SET.has(f) && !PR_SET.has(f))
    : tier === 'pr'
      ? allFiles.filter((f) => !SLOW_SET.has(f))
      : allFiles;

// LPT scheduling: start longest files first to avoid idle tail workers
const files = [...selected].sort((a, b) => {
  const ra = LPT_RANK.get(a) ?? 1e6;
  const rb = LPT_RANK.get(b) ?? 1e6;
  return ra !== rb ? ra - rb : a.localeCompare(b);
});

const t0 = Date.now();
console.log(`[test:${tier}] Running ${files.length}/${allFiles.length} test files (concurrency=${concurrency})...`);

const res = spawnSync(
  process.execPath,
  ['--import', 'tsx', '--test', `--test-concurrency=${concurrency}`, ...extraArgs, ...files],
  { stdio: 'inherit', cwd: ROOT },
);

const elapsedS = ((Date.now() - t0) / 1000).toFixed(1);
console.log(`[test:${tier}] Finished in ${elapsedS}s (exit=${res.status ?? 1}).`);
process.exit(res.status ?? 1);
