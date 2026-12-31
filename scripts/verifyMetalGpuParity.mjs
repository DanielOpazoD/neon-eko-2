#!/usr/bin/env node
/**
 * Real hardware Metal WebGL2 CPU <-> GPU parity verification (13 checks).
 * Requires a live dev/preview server (defaults to http://localhost:3001/ or pass URL as argv[2]).
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

function findPlaywrightCore() {
  const candidates = [];
  if (process.env.PLAYWRIGHT_CORE_PATH) candidates.push(process.env.PLAYWRIGHT_CORE_PATH);
  const npxDir = path.join(os.homedir(), '.npm', '_npx');
  if (fs.existsSync(npxDir)) {
    for (const d of fs.readdirSync(npxDir)) {
      candidates.push(path.join(npxDir, d, 'node_modules', 'playwright-core', 'index.mjs'));
    }
  }
  for (const c of candidates) {
    if (fs.existsSync(c)) return pathToFileURL(c).href;
  }
  return 'playwright-core';
}

function findHeadlessChrome() {
  if (process.env.CHROME_HEADLESS_PATH && fs.existsSync(process.env.CHROME_HEADLESS_PATH)) {
    return process.env.CHROME_HEADLESS_PATH;
  }
  const cacheDir = path.join(os.homedir(), 'Library', 'Caches', 'ms-playwright');
  if (fs.existsSync(cacheDir)) {
    for (const d of fs.readdirSync(cacheDir).sort().reverse()) {
      if (!d.startsWith('chromium_headless_shell-')) continue;
      for (const arch of ['chrome-headless-shell-mac-arm64', 'chrome-headless-shell-mac-x64']) {
        const bin = path.join(cacheDir, d, arch, 'chrome-headless-shell');
        if (fs.existsSync(bin)) return bin;
      }
    }
  }
  return undefined;
}

const { chromium } = await import(findPlaywrightCore());
const URL = process.argv[2] || 'http://localhost:3001/';
const executablePath = findHeadlessChrome();

const browser = await chromium.launch({
  headless: true,
  ...(executablePath ? { executablePath } : {}),
  args: ['--use-gl=angle', '--use-angle=metal', '--enable-webgl', '--ignore-gpu-blocklist'],
});
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
const consoleErrors = [];
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
page.on('pageerror', (e) => consoleErrors.push(String(e)));

await page.goto(URL, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => Boolean(window.__echotwin?.compareBackends), { timeout: 25000 });

const res = await page.evaluate(async () => {
  const gl = document.createElement('canvas').getContext('webgl2');
  const dbg = gl?.getExtension('WEBGL_debug_renderer_info');
  const renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl?.getParameter(gl.RENDERER);

  const bPlax = await window.__echotwin.compareBackends('plax', 0.25, 'normal-excellent-window', 'low');
  const bPlaxHi = await window.__echotwin.compareBackends('plax', 0.95, 'normal-excellent-window', 'high');
  const bA4cHi = await window.__echotwin.compareBackends('a4c', 0.95, 'normal-excellent-window', 'high');
  const bTampHi = await window.__echotwin.compareBackends('subcostal-4c', 0.62, 'pericardial-effusion-tamponade', 'high');
  const bAsHi = await window.__echotwin.compareBackends('psax-av', 0.22, 'aortic-stenosis-severe', 'high');
  const bRvEd = await window.__echotwin.compareBackends('rv-focused', 0.00, 'pulmonary-hypertension-rv', 'high');
  const bRvEs = await window.__echotwin.compareBackends('rv-focused', 0.36, 'pulmonary-hypertension-rv', 'high');
  const bMsHi = await window.__echotwin.compareBackends('plax', 0.62, 'mitral-stenosis-severe', 'high');
  const img = await window.__echotwin.compareImageChain('plax', 0.25, 'normal-excellent-window', 'low');
  const imgHi = await window.__echotwin.compareImageChain('a4c', 0.95, 'normal-excellent-window', 'high');
  const imgSri = await window.__echotwin.compareImageChain('plax', 0.25, 'normal-excellent-window', 'low', { sri: 0.85, edgeEnhance: 0.6 });
  const imgRefVivid = await window.__echotwin.compareImageChain('a4c', 0.0, 'normal-excellent-window', 'high', { neuralRefiner: 1, neuralStyle: 'vivid', persistence: 0 });
  const imgRefEpiq = await window.__echotwin.compareImageChain('plax', 0.25, 'normal-excellent-window', 'high', { neuralRefiner: 1, neuralStyle: 'epiq', persistence: 0.35 });
  const imgRefPocus = await window.__echotwin.compareImageChain('subcostal-4c', 0.35, 'normal-excellent-window', 'medium', { neuralRefiner: 1, neuralStyle: 'pocus', harmonics: false, persistence: 0 });
  const dop = await window.__echotwin.compareDeferredDoppler('plax', 0.22, 'normal-excellent-window', 'low');
  const dopMr = await window.__echotwin.compareDeferredDoppler('a4c', 0.22, 'mvp-primary-mr', 'low', { gainDb: 6, baselineShiftMps: 0.2 });

  return { renderer, bPlax, bPlaxHi, bA4cHi, bTampHi, bAsHi, bRvEd, bRvEs, bMsHi, img, imgHi, imgSri, imgRefVivid, imgRefEpiq, imgRefPocus, dop, dopMr };
});

await browser.close();

console.log(`GPU Renderer: ${res.renderer}`);
const failures = [];
const check = (cond, msg) => { if (!cond) failures.push(msg); };
check(typeof res.renderer === 'string' && /metal/i.test(res.renderer), `expected hardware Metal renderer, got ${res.renderer}`);

for (const [label, b] of [
  ['PLAX-low', res.bPlax],
  ['PLAX-high', res.bPlaxHi],
  ['A4C-high', res.bA4cHi],
  ['Tamp-high', res.bTampHi],
  ['AS-high', res.bAsHi],
  ['RV-focused-ED', res.bRvEd],
  ['RV-focused-ES', res.bRvEs],
  ['MS-PLAX-high', res.bMsHi],
]) {
  console.log(`  Backend ${label}: struct=${b.structureAgreement?.toFixed(4)} tissue=${b.tissueAgreement?.toFixed(4)} ampRel=${b.ampRelDiff?.toFixed(5)} trans=${b.transDiff?.toFixed(5)} err=${b.error ?? 'none'}`);
  check(!b.error, `${label} error: ${b.error}`);
  check(b.structureAgreement >= 0.99, `${label} struct ${b.structureAgreement} < 0.99`);
  check(b.tissueAgreement >= 0.99, `${label} tissue ${b.tissueAgreement} < 0.99`);
  check(b.ampRelDiff <= 0.015, `${label} ampRelDiff ${b.ampRelDiff} > 0.015`);
  check(b.transDiff <= 0.005, `${label} transDiff ${b.transDiff} > 0.005`);
}

for (const [label, r] of [
  ['img-plax-low', res.img],
  ['img-a4c-high', res.imgHi],
  ['img-sri-edge', res.imgSri],
  ['img-v11-vivid-hi', res.imgRefVivid],
  ['img-v11-epiq-hi', res.imgRefEpiq],
  ['img-v11-pocus-fund', res.imgRefPocus],
]) {
  const refInfo = r.refinerFp32MaxDiff?.length
    ? ` fp32Max=${Math.max(...r.refinerFp32MaxDiff).toExponential(2)} warmMs=${r.gpuRefinerWarmMs?.toFixed(2)}`
    : '';
  console.log(`  ImageChain ${label}: ids=${r.idsAgreement?.toFixed(4)} maxDiff=${JSON.stringify(r.displayMaxDiff)} fracOver1=${r.presentFracOver1?.toFixed(5)}${refInfo} err=${r.error ?? 'none'}`);
  check(!r.error, `${label} error: ${r.error}`);
  check(r.idsAgreement >= 0.995, `${label} ids ${r.idsAgreement} < 0.995`);
  check(Math.max(...r.displayMaxDiff) <= 2, `${label} maxDiff ${r.displayMaxDiff} > 2`);
  check(r.presentFracOver1 <= 0.005, `${label} fracOver1 ${r.presentFracOver1} > 0.005`);
  if (label.startsWith('img-v11-')) {
    check(r.refinerFp32MaxDiff?.length === 5, `${label} expected 5 GPU refiner FP32 readbacks (valid=0,1,2,3+wrap), got ${r.refinerFp32MaxDiff?.length}`);
    const fp32Vals = r.refinerFp32MaxDiff ?? [];
    check(fp32Vals.length === 5 && fp32Vals.every((v) => Number.isFinite(v)), `${label} non-finite refiner FP32 readback`);
    const fp32Max = Math.max(...fp32Vals);
    check(Number.isFinite(fp32Max) && fp32Max <= 1e-5, `${label} refiner FP32 maxDiff ${fp32Max} > 1e-5`);
  }
}

for (const [label, d] of [['dop-plax', res.dop], ['dop-mr', res.dopMr]]) {
  console.log(`  Doppler ${label}: valid=${d.detValidAgreement?.toFixed(4)} velMax=${d.detVelMaxDiff?.toFixed(5)} varMax=${d.detVarMaxDiff?.toFixed(5)} fracOver1=${d.detPresentFracOver1?.toFixed(5)} err=${d.error ?? 'none'}`);
  check(!d.error, `${label} error: ${d.error}`);
  check(d.detValidAgreement >= 0.99, `${label} valid ${d.detValidAgreement} < 0.99`);
  check(d.detVelMaxDiff <= 0.015, `${label} velMax ${d.detVelMaxDiff} > 0.015`);
  check(d.detVarMaxDiff <= 0.02, `${label} varMax ${d.detVarMaxDiff} > 0.02`);
  check(d.detPresentFracOver1 <= 0.005, `${label} fracOver1 ${d.detPresentFracOver1} > 0.005`);
}

if (consoleErrors.length) {
  console.log('Console errors:', consoleErrors);
  failures.push(`${consoleErrors.length} console errors`);
}

if (failures.length) {
  console.error('\nMETAL GPU PARITY FAILED:\n - ' + failures.join('\n - '));
  process.exit(1);
}
console.log('\nALL METAL WEBGL2 CPU<->GPU PARITY CHECKS PASSED!');
