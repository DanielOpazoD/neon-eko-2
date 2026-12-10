#!/usr/bin/env node
// Physical WebGL2 cine bench. The capture pass is separate from the paced run.
import { mkdir, open, readFile, writeFile, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createServer } from 'vite';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const repo = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const root = resolve(process.env.EKO_BENCH_ROOT || repo);
const out = resolve(process.env.EKO_BENCH_OUT || join(repo, 'docs/paso-2/webgl2/medicion'));
const keepRaw = process.env.EKO_BENCH_RAW;
const raw = keepRaw ? resolve(keepRaw) : await mkdtemp(join(tmpdir(), 'eko-webgl2-'));
const captureOnly = process.argv.includes('--capture-only');
const timingOnly = process.argv.includes('--timing-only');
const rates = (process.env.EKO_BENCH_RATES || '24,30').split(',').map(Number);
if (rates.some(rate => ![24,30].includes(rate))) throw Error('Choose 24 and/or 30 Hz');
if (captureOnly && timingOnly) throw Error('Choose one pass or omit both options');
await Promise.all([mkdir(out, { recursive: true }), mkdir(raw, { recursive: true })]);

// This function runs on an otherwise idle page with the simulator source served by Vite.
async function runInBrowser({ mode, view, capture, count, wallHz }) {
  const [{ SimulatorCore }, { baseInput }, { loadCaseById }, { createWebgl2Renderer }, { buildScanLut }] =
    await Promise.all([
      import('/src/simulator/core/simulatorCore.ts'), import('/src/simulator/core/baseInput.ts'),
      import('/src/cases/index.ts'), import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
      import('/src/simulator/renderer/scanConvert.ts'),
    ]);
  const display = { width: 480, height: 400 };
  const input = baseInput({ anatomy: 'analytic', imageFormation: mode, rendererBackend: 'webgl2',
    quality: 'high', display, needStructure: capture, needSegments: false });
  const caseDef = loadCaseById('normal-excellent-window');
  const canvas = new OffscreenCanvas(4, 4);
  const gpu = createWebgl2Renderer(canvas);
  if (!gpu.renderer) throw Error(gpu.reason);
  let actualFormation = null;
  const renderDisplay = gpu.renderer.renderDisplay.bind(gpu.renderer);
  gpu.renderer.renderDisplay = (scene, ...rest) => {
    actualFormation = scene.scatterGpu?.key ?? 'lattice';
    return renderDisplay(scene, ...rest);
  };
  const gl = canvas.getContext('webgl2');
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  if (!ext) throw Error('Unmasked renderer unavailable');
  const gpuName = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL);
  if (/swiftshader|llvmpipe|softpipe|swrast|software|WARP/i.test(gpuName)) throw Error(gpuName);
  const screen = document.createElement('canvas');
  Object.assign(screen, display);
  document.body.replaceChildren(screen);
  const output = screen.getContext(capture ? '2d' : 'bitmaprenderer', capture ? { willReadFrequently: true } : undefined);
  const core = new SimulatorCore(caseDef, input, { createGpu: () => gpu });
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  // Yield to the browser so the fence can change state, without nested timer clamping.
  const channel = new MessageChannel();
  const yieldTask = () => new Promise(resolve => {
    channel.port1.onmessage = resolve;
    channel.port2.postMessage(0);
  });
  async function waitForGpu() {
    const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!fence) throw Error('WebGL2 fence unavailable');
    gl.flush();
    const limit = performance.now() + 10000;
    try {
      for (;;) {
        const s = gl.clientWaitSync(fence, 0, 0);
        if (s === gl.ALREADY_SIGNALED || s === gl.CONDITION_SATISFIED) return;
        if (s !== gl.TIMEOUT_EXPIRED || performance.now() > limit) throw Error('GPU fence failed');
        await yieldTask();
      }
    } finally { gl.deleteSync(fence); }
  }
  function pack(bytes) {
    let result = '';
    for (let i = 0; i < bytes.length; i += 32768)
      result += String.fromCharCode(...bytes.subarray(i, i + 32768));
    return btoa(result);
  }
  const positions = [[0,0],[1,0],[2.5,8],[4,8],[4.75,15],[5.5,8],[6.5,8]];
  function trajectory(t) {
    if (view === 'plax') return { tilt: 0, motion: 'fija' };
    for (let k = 1; k < positions.length; k++) {
      const [t1, a1] = positions[k], [t0, a0] = positions[k - 1];
      if (t < t1) return { tilt: a0 + (a1 - a0) * (t - t0) / (t1 - t0), motion: a0 === a1 ? 'fija' : 'tilt' };
    }
    return { tilt: 8, motion: 'fija' };
  }
  const rows = [];
  const interval = 1 / (view === 'plax' ? 30 : 24);
  const hzMs = 1000 / wallHz;
  const formation = mode === 'cole' ? 'convolución' : 'red';
  let lut, polar, sector;
  try {
    await core.coleReady();
    const initial = core.request({ kind: 'canonicalControl', viewId: view });
    if (initial?.kind !== 'canonicalControl') throw Error('Canonical control unavailable');
    const warm = capture ? 0 : 24;
    let origin = 0, previousCompleted = null;
    for (let i = -warm; i < count; i++) {
      if (!capture && i >= 0) {
        if (i === 0) origin = performance.now();
        const delay = origin + i * hzMs - performance.now();
        if (delay > 0) await pause(delay);
      }
      const { tilt, motion } = trajectory(Math.max(0, i) * interval);
      const probe = { ...initial.control, tiltDeg: initial.control.tiltDeg + tilt };
      actualFormation = null;
      const start = performance.now();
      core.setInput({ ...input, probe });
      const f = core.step(interval);
      if (!f || f.frameId !== i + warm + 1 || Math.abs(f.timeS - (i + warm + 1) * interval) > 1e-8 ||
          f.stats.backend !== 'webgl2-procedural' ||
          f.stats.console !== 'gpu' || f.stats.present !== 'gpu' || f.stats.gpuLive !== 'ok' ||
          f.stats.imagen !== formation || actualFormation !== mode || f.stats.tier !== 'high' || f.stats.anatomy !== 'analítica' ||
          !f.bitmap || f.acquisition?.probe.tiltDeg !== probe.tiltDeg || gl.isContextLost())
        throw Error('Unexpected pipeline at ' + i + ': ' + JSON.stringify(f?.stats));
      const submitted = performance.now();
      if (capture) {
        output.drawImage(f.bitmap, 0, 0);
        f.bitmap.close();
      } else output.transferFromImageBitmap(f.bitmap);
      const transferred = performance.now();
      await waitForGpu();
      const completed = performance.now();
      if (i < 0) continue;
      if (capture) {
        lut ||= buildScanLut(f.polar, f.sector);
        if (f.structure.length !== f.polar.lines * f.polar.samples) throw Error('Missing anatomy labels');
        const labels = new Uint8Array(display.width * display.height);
        for (const p of lut.inPix) labels[p] = f.structure[lut.li[p] * f.polar.samples + lut.si[p]];
        await window.writeFrame(pack(output.getImageData(0, 0, display.width, display.height).data), pack(labels));
      }
      polar ||= f.polar;
      sector ||= f.sector;
      const row = { i, id: f.frameId, timeS: f.timeS, phase: f.phase, tilt, motion,
        backend: f.stats.backend, formador: f.stats.imagen, present: f.stats.present, console: f.stats.console,
        gpuLive: f.stats.gpuLive, shaderVariant: actualFormation };
      if (!capture) Object.assign(row, {
        submitMs: submitted - start, transferMs: transferred - submitted, completeMs: completed - start,
        completeIntervalMs: previousCompleted === null ? null : completed - previousCompleted,
        deadlineOffsetMs: completed - (origin + (i + 1) * hzMs),
      });
      previousCompleted = completed;
      rows.push(row);
    }
    return { mode, view, seed: caseDef.seed, gpuName, glVersion: gl.getParameter(gl.VERSION),
      glVendor: gl.getParameter(ext.UNMASKED_VENDOR_WEBGL), display, polar, sector, intervalS: interval,
      wallHz: capture ? null : wallHz, settings: input.settings, probe: initial.control, warmup: warm, rows };
  } finally {
    core.dispose();
    channel.port1.close();
    channel.port2.close();
  }
}

const json = (dest, obj) => writeFile(dest, JSON.stringify(obj, null, 2) + '\n');
function describe(values) {
  const x = values.slice().sort((a,b) => a-b);
  const at = p => x[Math.max(0, Math.ceil(x.length * p) - 1)];
  return { p05: at(.05), p50: at(.5), p95: at(.95), max: at(1) };
}
function summarize(rows, wallHz) {
  const ms = rows.map(r => r.completeMs);
  const intervals = rows.flatMap(r => r.completeIntervalMs === null ? [] : [r.completeIntervalMs]);
  const full = describe(ms);
  return { frames: rows.length, scheduledHz: wallHz, completeMs: full, submitMs: describe(rows.map(r => r.submitMs)),
    transferMs: describe(rows.map(r => r.transferMs)), completionIntervalMs: describe(intervals),
    fpsFromCompletionIntervals: describe(intervals.map(ms => 1000/ms)),
    meanCompletionHz: 1000 * intervals.length / intervals.reduce((a,b) => a+b,0),
    over30HzBudget: ms.filter(x => x > 1000/30).length,
    lateScheduledDeadlines: rows.filter(r => r.deadlineOffsetMs > 0).length };
}
let browser, server;
try {
  server = await createServer({ root, configFile: join(root, 'vite.config.ts'),
    server: { host: '127.0.0.1', port: 0, hmr: false, watch: null }, logLevel: 'error' });
  await server.listen();
  const origin = 'http://127.0.0.1:' + server.httpServer.address().port;
  const angle = process.env.EKO_ANGLE || (process.platform === 'darwin' ? 'metal' : undefined);
  const args = ['--enable-webgl', '--disable-software-rasterizer', '--disable-background-timer-throttling'];
  if (angle) args.push('--use-gl=angle', '--use-angle=' + angle);
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE,
    headless: true, args });
  const cdp = await browser.newBrowserCDPSession();
  const { gpu } = await cdp.send('SystemInfo.getInfo');
  if (!gpu.featureStatus.webgl?.startsWith('enabled')) throw Error('Hardware WebGL unavailable');
  const sourceSha256 = {};
  for (const path of ['src/simulator/renderer/acoustic/acoustics.ts','src/simulator/renderer/gpu/glslPasses.ts',
      'src/simulator/renderer/procedural/sliceRenderer.ts']) {
    sourceSha256[path] = createHash('sha256').update(await readFile(join(root,path))).digest('hex');
  }
  const environment = { sourceSha256, chrome: browser.version(), args, devices: gpu.devices, features: gpu.featureStatus,
    joinedGpuFence: true, headless: true };
  await json(join(out, 'hardware.json'), environment);
  async function run(mode, view, capture, count, wallHz = 24) {
    const page = await browser.newPage();
    const streamDir = join(raw, mode);
    let rgba, labels;
    const sha = createHash('sha256');
    try {
      await page.route('**/eko-bench.html', route => route.fulfill({ contentType: 'text/html',
        body: '<!doctype html><html><body></body></html>' }));
      await page.goto(origin + '/eko-bench.html');
      if (capture) {
        await mkdir(streamDir, { recursive: true });
        rgba = await open(join(streamDir, view + '.rgba'), 'w');
        labels = await open(join(streamDir, view + '.labels'), 'w');
        await page.exposeFunction('writeFrame', async (encodedRgba, encodedLabels) => {
          const pixels = Buffer.from(encodedRgba, 'base64'), mask = Buffer.from(encodedLabels, 'base64');
          if (pixels.length !== 480 * 400 * 4 || mask.length !== 480 * 400) throw Error('Incomplete frame');
          await Promise.all([rgba.writeFile(pixels), labels.writeFile(mask)]);
          sha.update(pixels);
        });
      }
      const result = await page.evaluate(runInBrowser, { mode, view, capture, count, wallHz });
      if (capture) {
        result.sha256Rgba = sha.digest('hex');
        await json(join(out, view + '-' + mode + '.json'), result);
      }
      return result;
    } finally {
      await Promise.all([page.close(), rgba?.close(), labels?.close()]);
    }
  }
  if (!timingOnly) for (const mode of ['lattice','cole']) {
    for (const view of ['plax','a4c']) {
      const count = view === 'plax' ? 1 : 156;
      const result = await run(mode, view, true, count);
      const args = ['-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgba','-s','480x400',
        '-framerate',String(1/result.intervalS),'-i',join(raw,mode,view + '.rgba')];
      const dest = join(out, view + '-' + mode);
      execFileSync('ffmpeg', [...args,'-frames:v','1',dest + '.png']);
      if (count > 1) {
        execFileSync('ffmpeg', [...args,'-c:v','libx264','-crf','15','-pix_fmt','yuv420p',
          '-movflags','+faststart',dest + '.mp4']);
        const encoded = JSON.parse(execFileSync('ffprobe', ['-v','error','-select_streams','v:0',
          '-count_frames','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames',
          '-of','json',dest + '.mp4'], { encoding: 'utf8' })).streams[0];
        if (Number(encoded.nb_read_frames) !== count || encoded.avg_frame_rate !== '24/1' ||
            encoded.width !== 480 || encoded.height !== 400) throw Error('Encoded cine differs from source');
      }
      console.log('Captured', mode, view, count, result.gpuName);
    }
  }
  if (!captureOnly) for (const wallHz of rates) {
    const runs = [];
    for (const mode of ['lattice','cole','cole','lattice']) {
      const result = await run(mode, 'a4c', false, 156, wallHz);
      runs.push(result);
      console.log('Timed', wallHz, mode, JSON.stringify(summarize(result.rows, wallHz)));
    }
    const prefix = wallHz === 24 ? 'timing-' : 'timing-' + wallHz + 'hz-';
    await json(join(out,prefix + 'frames.json'), runs);
    const summary = {};
    for (const mode of ['lattice','cole']) {
      const rows = runs.filter(r => r.mode === mode).flatMap(r => r.rows);
      summary[mode] = Object.fromEntries(['todas','fija','tilt'].map(group =>
        [group, summarize(group === 'todas' ? rows : rows.filter(r => r.motion === group), wallHz)]));
    }
    await json(join(out,prefix + 'summary.json'), summary);
  }
} finally {
  await browser?.close();
  await server?.close();
  if (!keepRaw) await rm(raw, { recursive: true, force: true });
}
