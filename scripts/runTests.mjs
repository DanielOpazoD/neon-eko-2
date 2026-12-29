#!/usr/bin/env node
/**
 * 3-tier native Node test runner (`node --import tsx --test`) with true LPT
 * (Longest Processing Time first) worker-pool dispatch and greedy LPT-balanced
 * sharding (`--shard=i/n`).
 *
 * Why a worker pool instead of passing all files to one `node --test` process?
 * Node's CLI sorts positional test files alphabetically before scheduling, which
 * cancels LPT ordering and leaves slow `src/ui/` & `src/simulator/view-recognition/`
 * files stranded on the tail. Dispatching one isolated `node --import tsx --test`
 * process per file from an LPT queue launches the heaviest files at t = 0 while
 * preserving strict process isolation between files.
 *
 * Tiers (251 test files total):
 *   fast — 130 files (unit, math, store, UI, orchestrator, shader mirrors, acoustics, AI)
 *   pr   — 203 files (fast + 73 flagship physics, parity, anatomy, clinical & Doppler gates)
 *   full — 251 files (pr + 48 exhaustive multi-case sweeps)
 *
 * Flags:
 *   fast | pr | full       Select test tier (default: full)
 *   --concurrency=N        Override worker concurrency (also TEST_CONCURRENCY env var)
 *   --shard=i/n            Run greedy LPT-balanced shard i of n (1-indexed)
 *   --list                 Print selected files and shard summary without executing tests
 *   --verbose              Print per-file pass lines (failures are always printed in full)
 *   <extra args>           Forwarded verbatim to each `node --import tsx --test` invocation
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = process.cwd();
const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));

/**
 * Exhaustive multi-case sweep tests reserved for `full` / nightly runs.
 */
const EXHAUSTIVE_SLOW_TESTS = [
  'src/simulator/core/strip/spectralPower.test.ts',
  'src/simulator/core/stripEngine.test.ts',
  'src/simulator/measurements/autoPlaxAndLa.test.ts',
  'src/simulator/core/r122Wave27MmodeTapseIvc.test.ts',
  'src/simulator/measurements/autoRightHeart.test.ts',
  'src/ui/cutMapLabelPlacement.test.ts',
  'src/simulator/view-recognition/viewQuality.test.ts',
  'src/simulator/measurements/autoVolume.test.ts',
  'src/simulator/core/strip/autoMeasureStrip.test.ts',
  'src/simulator/core/r128Wave33ValvesChordaeMmode.test.ts',
  'src/simulator/core/stripCineBound.test.ts',
  'src/simulator/core/strip/r31TapseRobust.test.ts',
  'src/simulator/doppler/flow-primitives/r31CmmContinuity.test.ts',
  'src/simulator/core/tutorAnalysis.test.ts',
  'src/simulator/anatomy/r121Wave26FineAnatomyWeakViews.test.ts',
  'src/simulator/ai/r70AutoStrainGls.test.ts',
  'src/simulator/renderer/r116Wave21CalcificShadows.test.ts',
  'src/app/phaseAngleCapture.test.ts',
  'src/simulator/core/framePresentation.test.ts',
  'src/simulator/renderer/procedural/imageCalibration.test.ts',
  'src/simulator/core/r26MmodeAndAmm.test.ts',
  'src/simulator/core/strip/lvotHaze.test.ts',
  'src/simulator/renderer/postprocess/autoOpt.test.ts',
  'src/simulator/windows/viewManeuvers.test.ts',
  'src/simulator/windows/rightAtrialFocus.test.ts',
  'src/simulator/measurements/autoDopplerTarget.test.ts',
  'src/education/causes.test.ts',
  'src/simulator/anatomy/thoraxModel.test.ts',
  'src/simulator/anatomy/rvContraction.test.ts',
  'src/simulator/core/colorSignalPower.test.ts',
  'src/cases/r40HfpefCase.test.ts',
  'src/simulator/doppler/r49DopplerClinicalPolish.test.ts',
  'src/simulator/doppler/audio/clickStrike.test.ts',
  'src/simulator/anatomy/mitralShortAxis.test.ts',
  'src/simulator/anatomy/lvRegionalMotion.test.ts',
  'src/simulator/core/strip/restrictiveMitralA.test.ts',
  'src/simulator/measurements/autoLvotGate.test.ts',
  'src/simulator/doppler/spectral/ola1DopplerFidelity.test.ts',
  'src/simulator/ai/r79StrainMyoAndReport.test.ts',
  'src/ui/navigator/thoraxClearance.test.ts',
  'src/simulator/view-recognition/breathingReference.test.ts',
  'src/education/mitralRegurgitationGrading.test.ts',
  'src/app/nyquistEdgeCapture.test.ts',
  'src/ui/navigator/navigatorInput.test.ts',
  'src/simulator/anatomy/heartMesh.test.ts',
  'src/simulator/core/gpuRecovery.test.ts',
  'src/simulator/core/strip/denseWavePeak.test.ts',
  'src/education/impression.test.ts',
];

/**
 * Core flagship & medium-duration PR gates (run in `pr` and `full`, skipped in `fast`).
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

/**
 * Tests asserting strict wall-clock frame/strip latency budgets (e.g. p95 < 15 ms).
 * Dispatched serially after the parallel LPT pool drains so sibling workers never
 * inflate performance.now() measurements on shared CI runners or multi-core hosts.
 */
const LATENCY_ISOLATED_TESTS = new Set([
  'src/simulator/doppler/spectral/r130Wave35SpectralClinicalRealism.test.ts',
  'src/simulator/core/r122Wave27MmodeTapseIvc.test.ts',
  'src/simulator/core/r128Wave33ValvesChordaeMmode.test.ts',
]);

/** @returns {Record<string, number>} */
function loadWeights() {
  const weightsPath = path.join(SCRIPT_DIR, 'testWeights.json');
  try {
    return JSON.parse(fs.readFileSync(weightsPath, 'utf8'));
  } catch {
    return {};
  }
}

const WEIGHTS = loadWeights();

/** @param {string} file */
function weightOf(file) {
  const measured = WEIGHTS[file];
  if (typeof measured === 'number' && Number.isFinite(measured) && measured > 0) return measured;
  if (SLOW_SET.has(file)) return 45;
  if (PR_SET.has(file)) return 15;
  return 0.3;
}

/**
 * @param {string} dir
 * @param {string[]} [out]
 * @returns {string[]}
 */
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

/**
 * Greedy LPT makespan partitioning across `total` shards.
 * Input `lptFiles` must already be sorted descending by `weightOf`.
 * Returns shard `index` (1-indexed) preserving LPT order within the shard.
 * @param {string[]} lptFiles
 * @param {number} index
 * @param {number} total
 */
function pickLptShard(lptFiles, index, total) {
  /** @type {string[][]} */
  const buckets = Array.from({ length: total }, () => []);
  const loads = new Float64Array(total);
  for (const file of lptFiles) {
    let best = 0;
    for (let s = 1; s < total; s++) {
      if ((loads[s] ?? 0) < (loads[best] ?? 0)) best = s;
    }
    buckets[best]?.push(file);
    loads[best] = (loads[best] ?? 0) + weightOf(file);
  }
  return {
    files: buckets[index - 1] ?? [],
    weightS: loads[index - 1] ?? 0,
  };
}

function defaultConcurrency() {
  const cpus = typeof os.availableParallelism === 'function' ? os.availableParallelism() : os.cpus().length;
  if (cpus <= 4) return Math.max(1, cpus);
  // Cap at 12 on high-core hosts so real-time p95 latency tests stay inside P-core budgets.
  return Math.max(4, Math.min(12, cpus - 2));
}

/**
 * Parse Node TAP summary counters (`# tests N`, `# pass N`, `# fail N`, `# skipped N`).
 * @param {string} tapOutput
 */
function parseTapSummary(tapOutput) {
  /** @param {string} name */
  const read = (name) => {
    const matches = [...tapOutput.matchAll(new RegExp(`^# ${name}\\s+(\\d+)\\s*$`, 'gm'))];
    const last = matches.at(-1);
    return last ? Number(last[1]) : 0;
  };
  return {
    tests: read('tests'),
    suites: read('suites'),
    pass: read('pass'),
    fail: read('fail'),
    cancelled: read('cancelled'),
    skipped: read('skipped'),
    todo: read('todo'),
  };
}

const args = process.argv.slice(2);
let tier = 'full';
let concurrency = process.env.TEST_CONCURRENCY ? Number(process.env.TEST_CONCURRENCY) : defaultConcurrency();
/** @type {{ index: number; total: number } | null} */
let shard = null;
let listOnly = false;
let verbose = false;
/** @type {string[]} */
const extraArgs = [];

for (const a of args) {
  if (a === 'fast' || a === 'pr' || a === 'full') tier = a;
  else if (a === '--list') listOnly = true;
  else if (a === '--verbose') verbose = true;
  else if (a.startsWith('--concurrency=')) concurrency = Number(a.slice('--concurrency='.length));
  else if (a.startsWith('--shard=')) {
    const raw = a.slice('--shard='.length);
    const m = /^(\d+)\/(\d+)$/.exec(raw);
    if (!m) {
      console.error(`[test] Invalid --shard="${raw}" (expected i/n with 1 <= i <= n).`);
      process.exit(2);
    }
    const index = Number(m[1]);
    const total = Number(m[2]);
    if (total < 1 || index < 1 || index > total) {
      console.error(`[test] Out-of-range --shard="${raw}" (expected 1 <= i <= n).`);
      process.exit(2);
    }
    shard = { index, total };
  } else {
    extraArgs.push(a);
  }
}

if (!Number.isInteger(concurrency) || concurrency < 1) {
  console.error(`[test] Invalid concurrency="${concurrency}" (expected positive integer).`);
  process.exit(2);
}

const allFiles = walkTests(path.join(ROOT, 'src')).sort();
const selected =
  tier === 'fast'
    ? allFiles.filter((f) => !SLOW_SET.has(f) && !PR_SET.has(f))
    : tier === 'pr'
      ? allFiles.filter((f) => !SLOW_SET.has(f))
      : allFiles;

// True data-driven LPT ordering across all tiers: heaviest files launch at t = 0.
const lptOrdered = [...selected].sort((a, b) => {
  const dw = weightOf(b) - weightOf(a);
  return dw !== 0 ? dw : a.localeCompare(b);
});

const picked = shard
  ? pickLptShard(lptOrdered, shard.index, shard.total)
  : {
      files: lptOrdered,
      weightS: lptOrdered.reduce((sum, f) => sum + weightOf(f), 0),
    };

const label = shard ? `test:${tier} shard ${shard.index}/${shard.total}` : `test:${tier}`;

if (listOnly) {
  console.log(
    `[${label}] ${picked.files.length}/${selected.length} files (est. weight ${picked.weightS.toFixed(1)}s):`,
  );
  for (const f of picked.files) console.log(`${weightOf(f).toFixed(1).padStart(6)}s  ${f}`);
  process.exit(0);
}

const t0 = Date.now();
console.log(
  `[${label}] Running ${picked.files.length}/${selected.length} test files (total repo=${allFiles.length}, est. weight=${picked.weightS.toFixed(1)}s, concurrency=${concurrency})...`,
);

if (picked.files.length === 0) {
  console.log(`[${label}] No test files assigned to this shard.`);
  process.exit(0);
}

const hasCustomReporter = extraArgs.some((a) => a === '--test-reporter' || a.startsWith('--test-reporter='));
const activeChildren = new Set();

/** @param {NodeJS.Signals} sig */
function terminateAll(sig) {
  for (const child of activeChildren) {
    try {
      child.kill(sig);
    } catch {
      // ignore
    }
  }
  process.exit(sig === 'SIGINT' ? 130 : 143);
}
process.on('SIGINT', () => terminateAll('SIGINT'));
process.on('SIGTERM', () => terminateAll('SIGTERM'));

/**
 * Run a single test file in its own isolated Node process.
 * @param {string} file
 */
function runFile(file) {
  return new Promise((resolve) => {
    const startedAt = Date.now();
    const nodeArgs = [
      '--import',
      'tsx',
      '--test',
      '--test-isolation=none',
      ...(hasCustomReporter ? [] : ['--test-reporter=tap']),
      ...extraArgs,
      file,
    ];
    const child = spawn(process.execPath, nodeArgs, {
      cwd: ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    activeChildren.add(child);
    let stdout = '';
    let stderr = '';
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', (chunk) => {
      stdout += chunk;
    });
    child.stderr.on('data', (chunk) => {
      stderr += chunk;
    });
    child.on('close', (code, signal) => {
      activeChildren.delete(child);
      const elapsedMs = Date.now() - startedAt;
      const exitCode = code ?? (signal ? 1 : 0);
      resolve({ file, exitCode, signal, elapsedMs, stdout, stderr, counts: parseTapSummary(stdout) });
    });
  });
}

const parallelQueue = picked.files.filter((f) => !LATENCY_ISOLATED_TESTS.has(f));
const serialLatencyFiles = picked.files.filter((f) => LATENCY_ISOLATED_TESTS.has(f));
/** @type {Array<{ file: string; exitCode: number; signal: string | null; elapsedMs: number; stdout: string; stderr: string; counts: ReturnType<typeof parseTapSummary> }>} */
const results = [];
let completed = 0;

/** @param {string} file */
async function executeAndRecord(file) {
  const res = await runFile(file);
  results.push(res);
  completed++;
  const secs = (res.elapsedMs / 1000).toFixed(1);
  if (res.exitCode !== 0) {
    console.error(`\n✖ FAIL [${completed}/${picked.files.length}] ${file} (${secs}s, exit=${res.exitCode})`);
    if (res.stdout.trim()) console.error(res.stdout.trimEnd());
    if (res.stderr.trim()) console.error(res.stderr.trimEnd());
  } else if (hasCustomReporter && res.stdout) {
    process.stdout.write(res.stdout);
  } else if (verbose) {
    console.log(`✔ PASS [${completed}/${picked.files.length}] ${file} (${secs}s, ${res.counts.pass} tests)`);
  }
}

async function worker() {
  while (parallelQueue.length > 0) {
    const file = parallelQueue.shift();
    if (!file) break;
    await executeAndRecord(file);
  }
}

const workerCount = Math.min(concurrency, parallelQueue.length);
if (workerCount > 0) {
  await Promise.all(Array.from({ length: workerCount }, () => worker()));
}
for (const file of serialLatencyFiles) {
  await executeAndRecord(file);
}

const totals = { tests: 0, suites: 0, pass: 0, fail: 0, cancelled: 0, skipped: 0, todo: 0 };
const failedFiles = [];
for (const r of results) {
  totals.tests += r.counts.tests;
  totals.suites += r.counts.suites;
  totals.pass += r.counts.pass;
  totals.fail += r.counts.fail;
  totals.cancelled += r.counts.cancelled;
  totals.skipped += r.counts.skipped;
  totals.todo += r.counts.todo;
  if (r.exitCode !== 0) failedFiles.push(r);
}

const slowest = [...results].sort((a, b) => b.elapsedMs - a.elapsedMs).slice(0, 5);
const elapsedS = ((Date.now() - t0) / 1000).toFixed(1);

console.log(`ℹ files ${picked.files.length} (passed ${picked.files.length - failedFiles.length}, failed ${failedFiles.length})`);
if (!hasCustomReporter) {
  console.log(`ℹ tests ${totals.tests}`);
  console.log(`ℹ suites ${totals.suites}`);
  console.log(`ℹ pass ${totals.pass}`);
  console.log(`ℹ fail ${totals.fail}`);
  console.log(`ℹ cancelled ${totals.cancelled}`);
  console.log(`ℹ skipped ${totals.skipped}`);
  console.log(`ℹ todo ${totals.todo}`);
}
console.log(
  `ℹ slowest: ${slowest.map((s) => `${path.basename(s.file)} ${(s.elapsedMs / 1000).toFixed(1)}s`).join(', ')}`,
);
if (failedFiles.length > 0) {
  console.error(`✖ failed files (${failedFiles.length}):`);
  for (const f of failedFiles) console.error(`  - ${f.file} (exit=${f.exitCode})`);
}
console.log(`[${label}] Finished in ${elapsedS}s (exit=${failedFiles.length === 0 ? 0 : 1}).`);
process.exit(failedFiles.length === 0 ? 0 : 1);
