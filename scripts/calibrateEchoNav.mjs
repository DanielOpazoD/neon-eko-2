// node --import tsx scripts/calibrateEchoNav.mjs
// Learn the coarse appearance of a single-axis sweep on the procedural renderer.
// Use low-resolution training scans. The classifier gets only grayscale pixels.
import { writeFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeSectorMapping, scanConvert } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { sectorCropBox } from '@/simulator/ai/mobileEchoUnet';

// Hold out HOCM, severe AR, pulmonary hypertension and tamponade.
const cases = [
  'normal-excellent-window', 'inferior-rwma', 'hfref-severe-mr',
  'mvp-primary-mr', 'aortic-stenosis-severe', 'mitral-stenosis-severe', 'hfpef-concentric-lvh',
];
const views = ['plax', 'psax-mv', 'psax-apex', 'a4c', 'a2c', 'suprasternal-arch'];
const axes = ['u', 'v', 'rotationDeg', 'tiltDeg', 'rockDeg'];
const step = [1, 1, 20, 10, 10];
const width = 480, height = 360;

function train(caseId) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const renderer = new ProceduralSliceRenderer();
  const rgba = new Uint8ClampedArray(width * height * 4);
  const data = [];
  for (const view of views) {
    const base = canonicalControl(getViewTarget(view), heart, thorax);
    for (const phase of [0.04, 0.31, 0.64]) {
      const depthCm = view.startsWith('a') && phase !== 0.31 ? 18 : 16;
      const settings = { ...DEFAULT_ACQUISITION, depthCm, persistence: 0, neuralRefiner: 1, neuralStyle: 'vivid' };
      const spec = polarSpecFor(settings, 'low'), frame = allocPolarFrame(spec);
      const display = new Uint8ClampedArray(frame.structure.length);
      const map = computeSectorMapping(spec, width, height, false, 1);
      const { sx, sy, sw, sh } = sectorCropBox(map);
      const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
      const scene = { heart, thorax, heartPose, physics: scenePhysicsFor(c, settings) };
      for (let move = -5; move <= 5; move++) {
        const control = { ...base };
        const axis = Math.abs(move) - 1;
        // Bracket the 20° rotation with 14° and 26° to distinguish smaller twists from tilt or centre.
        const smallTwist = axis === 2 && phase === 0.64 && ['plax', 'psax-apex', 'suprasternal-arch'].includes(view);
        if (move) control[axes[axis]] += Math.sign(move) * step[axis] * (smallTwist ? 0.7 : phase === 0.31 ? 1.3 : 1);
        const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
        renderer.render(scene, beam, spec, phase, frame);
        applyConsole(frame, settings, createConsoleState(c.seed), display);
        scanConvert(display, spec, map, rgba);
        const blocks = new Float64Array(64);
        for (let y = 0; y < height; y++) {
          const row = Math.floor(8 * (y + 0.5 - sy) / sh);
          if (row < 0 || row > 7) continue;
          for (let x = 0; x < width; x++) {
            const col = Math.floor(8 * (x + 0.5 - sx) / sw);
            if (col >= 0 && col < 8) blocks[row * 8 + col] += rgba[(y * width + x) * 4];
          }
        }
        data.push(Buffer.from(blocks.map(x => Math.round(x * 64 / (sh * sw)))).toString('base64'));
      }
    }
  }
  return data;
}

if (process.argv[2]) {
  process.stdout.write(JSON.stringify(train(process.argv[2])));
} else {
  const scan = id => new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ['--import', 'tsx', fileURLToPath(import.meta.url), id], {
      stdio: ['ignore', 'pipe', 'inherit'],
    });
    let json = '';
    child.stdout.on('data', chunk => { json += chunk; });
    child.on('error', reject);
    child.on('close', code => code === 0 ? resolve(json) : reject(new Error(id)));
  });
  const rows = [];
  for (let i = 0; i < cases.length; i += 4) {
    const batch = await Promise.all(cases.slice(i, i + 4).map(scan));
    rows.push(...batch.map(json => JSON.parse(json)));
  }
  const weights = Object.fromEntries(views.map((view, i) => [view, Buffer.concat(rows.flatMap(row =>
    row.slice(i * 33, (i + 1) * 33).map(s => Buffer.from(s, 'base64')))).toString('base64')]));
  writeFileSync(new URL('../src/simulator/ai/echoNavSweep.ts', import.meta.url),
    '// Generated by scripts/calibrateEchoNav.mjs. 8×8 intensity means, grouped by window and probe movement.\n' +
    'export const ECHO_NAV_SWEEP = ' + JSON.stringify(weights, null, 2) + ' as const;\n');
}
