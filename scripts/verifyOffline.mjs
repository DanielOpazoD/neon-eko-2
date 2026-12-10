// Run a production dist on loopback with a fresh Chromium profile and a deny-only HTTP(S) proxy.
// Usage: node scripts/verifyOffline.mjs [dist-directory] [report.json]
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { dirname, extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const dist = resolve(process.argv[2] || resolve(root, 'dist'));
const reportFile = process.argv[3];
const metal = process.env.EKO_OFFLINE_METAL === '1';
const launcher = process.env.EKO_OFFLINE_URL ? new URL(process.env.EKO_OFFLINE_URL) : null;
if (launcher) {
  assert.ok(launcher.protocol === 'http:' && ['127.0.0.1', 'localhost', '[::1]'].includes(launcher.hostname),
    'EKO_OFFLINE_URL must be a plain HTTP loopback origin');
  assert.ok(launcher.pathname === '/' && !launcher.username && !launcher.password && !launcher.search && !launcher.hash,
    'EKO_OFFLINE_URL must be the root of the local package server');
}
const timeout = 90_000;
const assets = new Set();
const badAssets = [];
const denied = [];
const externalRequests = [];
const pageErrors = [];
const consoleErrors = [];
const probeHost = 'eko-offline-control.invalid';
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.woff2': 'font/woff2', '.webmanifest': 'application/manifest+json' };

const html = await readFile(resolve(dist, 'index.html'));
const staticServer = createServer(async (req, res) => {
  const path = new URL(req.url, 'http://127.0.0.1').pathname;
  const file = resolve(dist, '.' + (path === '/' ? '/index.html' : decodeURIComponent(path)));
  if (!file.startsWith(dist + sep)) { res.writeHead(403).end(); return; }
  try {
    const bytes = await readFile(file);
    assets.add(path);
    res.writeHead(200, { 'Content-Type': mime[extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-store' }).end(bytes);
  } catch {
    badAssets.push(path);
    res.writeHead(404).end();
  }
});

// Nothing is forwarded, including CONNECT requests from module workers or lazy import graphs.
const proxy = createServer((req, res) => {
  denied.push(new URL(req.url).hostname);
  res.writeHead(502).end();
});
proxy.on('connect', (req, socket) => {
  denied.push(req.url.split(':')[0]);
  socket.end('HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n');
});
async function listen(server) {
  await new Promise((ok, fail) => server.once('error', fail).listen(0, '127.0.0.1', ok));
  return 'http://127.0.0.1:' + server.address().port;
}

let browser;
let page;
try {
  const origin = launcher?.origin ?? await listen(staticServer);
  const proxyAddress = await listen(proxy);
  browser = await chromium.launch({
    headless: true, executablePath: process.env.CHROMIUM_EXECUTABLE,
    args: [
      '--proxy-server=' + proxyAddress, '--proxy-bypass-list=127.0.0.1;localhost;[::1]',
      '--disable-background-networking', '--disable-quic', '--disable-dev-shm-usage',
      '--use-gl=angle', ...(metal ? ['--use-angle=metal', '--enable-webgl', '--disable-software-rasterizer']
        : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--disable-gpu-watchdog']),
    ],
  });
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, serviceWorkers: 'block' });
  let gpuDescription = 'ANGLE/SwiftShader software rendering';
  if (metal) {
    const cdp = await browser.newBrowserCDPSession();
    const { gpu } = await cdp.send('SystemInfo.getInfo');
    gpuDescription = gpu.devices.map(d => d.deviceString).join(', ');
    assert.match(gpuDescription, /ANGLE Metal Renderer/);
    assert.match(gpu.featureStatus.webgl, /^enabled/);
  }
  const probe = await context.newPage();
  await assert.rejects(probe.goto('https://' + probeHost, { timeout: 10_000 }), /ERR_TUNNEL_CONNECTION_FAILED/);
  assert.ok(denied.includes(probeHost), 'Control request did not reach the rejecting proxy');
  await probe.close();

  page = await context.newPage();
  page.setDefaultTimeout(timeout);
  page.on('pageerror', e => pageErrors.push(e.message));
  page.on('console', msg => { if (msg.type() === 'error') consoleErrors.push(msg.text()); });
  context.on('request', req => {
    const url = new URL(req.url());
    if (/^https?:$/.test(url.protocol) && url.origin !== origin) externalRequests.push(url.href);
  });
  context.on('response', res => {
    const url = new URL(res.url());
    if (url.origin === origin) {
      if (res.ok()) assets.add(url.pathname);
      else if (res.status() >= 400) badAssets.push(url.pathname);
    }
  });
  const navigation = await page.goto(origin, { waitUntil: 'domcontentloaded' });
  assert.ok(navigation?.ok() && (await navigation.body()).equals(html),
    'Served index.html differs from the specified packaged dist');
  assert.equal(await page.evaluate(() => Boolean(window.__echotwin)), false, 'Expected the production build without test hooks');

  console.error('Cold-loaded the local production document');
  const menuButton = page.getByRole('button', { name: 'Menú', exact: true });
  const panel = page.getByRole('region', { name: 'Panel de desarrollador' });
  async function openPanel() {
    await page.locator('.splash').waitFor({ state: 'detached' });
    if (await panel.isVisible()) return;
    await menuButton.click();
    const dev = page.getByRole('menuitemcheckbox', { name: 'Modo desarrollador', exact: true });
    if ((await dev.getAttribute('aria-checked')) !== 'true') await dev.click();
    await page.getByRole('menuitemcheckbox', { name: 'Panel Dev', exact: true }).press('Enter');
    await menuButton.click();
    await panel.waitFor();
    console.error('Acquisition status panel ready');
  }

  // Frame-formation fields come from SimulatorCore's current HUD, after the asynchronous
  // media have loaded. They are distinct from the pressed state of the requested buttons.
  async function frame(expect = {}, after = 0) {
    const handle = await page.waitForFunction(({ expect, after }) => {
      const table = document.querySelector('.dev table');
      if (!table) return false;
      const r = Object.fromEntries([...table.rows].map(row => [...row.cells].map(c => c.textContent)));
      if (!(Number(r.frame) > after && Number(r.lines) > 0 && Number(r.samples) > 0)) return false;
      if (expect.anatomy === 'Rodero' && !/^Rodero \((CPU|GPU)\)$/.test(r.anatomy)) return false;
      if (expect.anatomy && expect.anatomy !== 'Rodero' && r.anatomy !== expect.anatomy) return false;
      if (expect.imagen && r.imagen !== expect.imagen) return false;
      if (expect.color && (!r.dopplerPipe || r.dopplerPipe === 'off')) return false;
      return { frame: Number(r.frame), anatomy: r.anatomy, imagen: r.imagen, backend: r.backend,
        gpuStatus: r.gpu, presentation: r.present, tier: r.tier, lines: Number(r.lines), samples: Number(r.samples), dopplerPipe: r.dopplerPipe };
    }, { expect, after }, { timeout, polling: 200 });
    return await handle.jsonValue();
  }
  async function signal() {
    const evidence = await page.locator('canvas[aria-label="Imagen ecográfica simulada"]').evaluate(canvas => {
      const small = document.createElement('canvas'); small.width = 96; small.height = 72;
      const ctx = small.getContext('2d'); ctx.drawImage(canvas, 0, 0, 96, 72);
      const { data } = ctx.getImageData(0, 0, 96, 72);
      let aboveBlack = 0, peak = 0;
      for (let i = 0; i < data.length; i += 4) {
        const value = Math.max(data[i], data[i + 1], data[i + 2]);
        if (value > 20) aboveBlack++;
        peak = Math.max(peak, value);
      }
      return { width: canvas.width, height: canvas.height, aboveBlack, peak };
    });
    assert.ok(evidence.peak > 40 && evidence.aboveBlack > 30, 'The ultrasound canvas is blank');
    return evidence;
  }
  let spectralMeasurements;
  if (process.env.EKO_STEP4_UI === '1') {
    spectralMeasurements = [];
    for (const [title, action, unit] of [
      [/Normal.*ventana excelente/i, 'lvot-vti', 'cm'],
      [/Estenosis aórtica severa/i, 'av-vti', 'm/s'],
    ]) {
      await page.locator('.splash').waitFor({ state: 'detached' });
      const caseTitle = page.locator('.topbar-case-label').filter({ hasText: title });
      if (!await caseTitle.isVisible()) {
        await page.getByRole('banner').locator('.case-picker-trigger').click();
        await page.getByRole('menuitemradio', { name: title }).click();
      }
      await caseTitle.waitFor();
      await page.getByRole('tab', { name: 'Medir', exact: true }).first().click();
      const tile = page.locator('[data-auto-action="' + action + '"]');
      await tile.click();
      const reading = tile.locator('.auto-tile-val').filter({ hasText: unit });
      await reading.waitFor();
      const measured = (await reading.innerText()).trim();
      assert.ok(parseFloat(measured.replace(',', '.')) > 0, 'Missing Doppler measurement: ' + measured);
      spectralMeasurements.push({ action, caseTitle: await caseTitle.innerText(), measured });
      await page.reload({ waitUntil: 'domcontentloaded' });
    }
  }
  await openPanel();
  const initial = await frame();
  await frame({}, initial.frame);
  await signal();
  await page.reload({ waitUntil: 'domcontentloaded' });
  await openPanel();
  const reloaded = await frame();
  await frame({}, reloaded.frame);
  console.error('Offline cold start and reload passed');

  const variants = [];
  if (metal) await panel.getByRole('button', { name: 'webgl2', exact: true }).click();
  let maneuvers;
  if (process.env.EKO_STEP3_UI === '1') {
    const { checkProbeManeuversUi } = await import('./checkProbeManeuversUi.mjs');
    maneuvers = await checkProbeManeuversUi(page);
  }
  for (const [anatomy, anatomyButton] of [['analítica', 'analítica'], ['Rodero', 'Rodero (experimental)']]) {
    for (const [imagen, imageButton] of [['red', 'red'], ['convolución', 'convolución (experimental)']]) {
      await panel.getByRole('button', { name: anatomyButton, exact: true }).click();
      await panel.getByRole('button', { name: imageButton, exact: true }).click();
      const first = await frame({ anatomy, imagen });
      const next = await frame({ anatomy, imagen }, first.frame);
      if (metal) {
        assert.equal(next.backend, 'webgl2-procedural');
        assert.equal(next.presentation, 'gpu');
      }
      variants.push({ ...next, previousFrame: first.frame, pixels: await signal() });
      console.error('Offline variant passed:', next.anatomy, next.imagen);
    }
  }

  const caseName = /Estenosis aórtica severa/i;
  await page.getByRole('banner').locator('.case-picker-trigger').click();
  await page.getByRole('menuitemradio', { name: caseName }).click();
  await page.locator('.topbar-case-label').filter({ hasText: caseName }).waitFor();
  const modalities = page.getByRole('group', { name: 'Modalidad', exact: true });
  await modalities.getByRole('button', { name: 'Color', exact: true }).click();
  const color = await frame({ color: true });
  const colorNext = await frame({ color: true }, color.frame);
  const pixels = await signal();

  assert.deepEqual(externalRequests, [], 'The tested application requested external resources');
  assert.deepEqual([...new Set(denied)].sort(), [probeHost], 'Unexpected external traffic reached the proxy');
  assert.deepEqual(badAssets, [], 'Missing local files');
  assert.deepEqual(pageErrors, [], 'Runtime errors');
  assert.deepEqual(consoleErrors, [], 'Browser console errors');
  // Worker dynamic imports and binary volume loads can be absent from a page's timing list.
  // Read successful local paths from the page and from every still-active dedicated worker.
  const resourceNames = () => performance.getEntriesByType('resource').map(entry => entry.name);
  const timings = await Promise.all([page.evaluate(resourceNames), ...page.workers().map(w => w.evaluate(resourceNames))]);
  for (const name of timings.flat()) {
    const url = new URL(name);
    if (url.origin === origin) assets.add(url.pathname);
  }
  const paths = [...assets].sort();
  for (const expected of [/sim\.worker-.*\.js$/, /coleImage-.*\.js$/, /roderoHeart-.*\.js$/,
    /\/rodero-mean\.json$/, /\/rodero-mean\.runs$/, /\.woff2$/]) {
    assert.ok(paths.some(path => expected.test(path)), 'Missing expected local asset ' + expected);
  }

  const result = {
    status: 'passed', chromium: browser.version(), platform: process.platform, arch: process.arch,
    indexSha256: createHash('sha256').update(html).digest('hex'), gpu: gpuDescription,
    server: launcher ? 'package launcher' : 'built-in local static server',
    method: 'Fresh Chromium context, blocked service workers, loopback HTTP, rejecting proxy for external requests including workers.',
    blockedControl: probeHost, deniedProxyHosts: [...new Set(denied)].sort(), externalRequests,
    localAssetCount: paths.length, paths, missingAssets: badAssets, pageErrors, consoleErrors,
    coldStart: initial, reload: reloaded, variants, ...(maneuvers ? { maneuvers } : {}),
    ...(spectralMeasurements ? { spectralMeasurements } : {}),
    caseChange: await page.locator('.topbar-case-label').innerText(), colorDoppler: { ...colorNext, previousFrame: color.frame, pixels },
  };
  const json = JSON.stringify(result, null, 2) + '\n';
  if (reportFile) {
    await mkdir(dirname(resolve(reportFile)), { recursive: true });
    await writeFile(reportFile, json);
  }
  process.stdout.write(json);
} catch (error) {
  if (page && !page.isClosed()) {
    const diagnostic = await page.locator('body').innerText({ timeout: 3000 }).catch(() => '');
    console.error(diagnostic.slice(0, 3500), { pageErrors, consoleErrors, badAssets });
  }
  throw error;
} finally {
  await browser?.close();
  if (staticServer.listening) { staticServer.close(); staticServer.closeAllConnections(); }
  proxy.close(); proxy.closeAllConnections();
}
