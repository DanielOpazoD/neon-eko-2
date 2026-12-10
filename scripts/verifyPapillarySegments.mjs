// Verify the numbers, fill colours and hover names of the real production canvas using the normal controls.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { listCases } from '../src/cases/index.ts';
import { SEGMENT_RGB } from '../src/ui/segmentMap.ts';
import { aha17Info } from '../src/clinical/segmentation/catalog.ts';

const [origin, dir, stage = 'despues', formation = 'red', renderer = 'webgl2'] = process.argv.slice(2);
assert.ok(['antes', 'despues'].includes(stage));
assert.ok(['red', 'cole'].includes(formation));
assert.ok(['webgl2', 'atlas'].includes(renderer));
const expectedBackend = renderer === 'atlas' ? 'atlas' : 'webgl2-procedural';
assert.ok(['127.0.0.1', 'localhost'].includes(new URL(origin).hostname));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: [
    '--use-gl=angle',
    '--use-angle=metal',
    '--disable-software-rasterizer',
    '--disable-background-networking',
  ],
});
const context = await browser.newContext({ viewport: { width: 1440, height: 920 }, serviceWorkers: 'block' });
const page = await context.newPage();
// Keep a read-only reference to the first raster drawn on the cleared overlay.
// With Segmentos VI on, this is the segment paint before numbers and insertion arrows cover it.
await page.addInitScript(() => {
  const rasters = new WeakMap();
  const proto = CanvasRenderingContext2D.prototype;
  const clear = proto.clearRect;
  const draw = proto.drawImage;
  proto.clearRect = function (...args) {
    if (this.canvas.classList?.contains('overlay')) rasters.delete(this.canvas);
    return clear.apply(this, args);
  };
  proto.drawImage = function (source, ...args) {
    if (
      this.canvas.classList?.contains('overlay') &&
      source instanceof HTMLCanvasElement &&
      !rasters.has(this.canvas)
    )
      rasters.set(this.canvas, source);
    return draw.call(this, source, ...args);
  };
  window.readPapillaryRaster = (canvas) => rasters.get(canvas);
});
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => {
  if (m.type() === 'error') errors.push(m.text());
});
await context.route('**/*', (route) => {
  const url = new URL(route.request().url());
  if (/^https?:$/.test(url.protocol) && url.origin !== origin) {
    errors.push(url.href);
    return route.abort();
  }
  return route.continue();
});
page.setDefaultTimeout(20000);
const button = (name, scope = page) => scope.getByRole('button', { name, exact: true });
const model = page.getByRole('group', { name: 'Modelo de segmentación de la imagen' });
const overlay = page.locator('canvas.overlay');
const expected = [7, 8, 9, 10, 11, 12];
await mkdir(dir, { recursive: true });
const records = [];
const menu = button('Menú');
const panel = page.getByRole('region', { name: 'Panel de desarrollador' });
async function togglePanel() {
  await menu.click();
  await page.getByRole('menuitemcheckbox', { name: 'Panel Dev', exact: true }).press('Enter');
  await menu.click();
}
function checkRing(sample, label, caseId) {
  assert.deepEqual(sample.ids, expected, label + ' números');
  assert.deepEqual(
    Object.keys(sample.fills)
      .map(Number)
      .sort((a, b) => a - b),
    expected,
    label + ' colores',
  );
  // In severe aortic regurgitation the dilated LV can extend into the acoustic shadow.
  // Keep measuring and reporting that gap; each of the six walls must still be visible.
  if (caseId !== 'aortic-regurgitation-severe')
    assert.equal(sample.arcDegrees, 360, label + ' continuidad del anillo');
  else assert.ok(sample.arcDegrees > 300, label + ' falta una extensión equivalente a una pared');
}
async function saveCut(sample, phase, prefix) {
  // Close the real inspector so neither the capture nor the tooltip is covered by it.
  await togglePanel();
  await panel.waitFor({ state: 'hidden' });
  await page.mouse.move(8, 8);
  await page.locator('.display-wrap').screenshot({ path: join(dir, prefix + '-' + phase + '.png') });
  const box = await overlay.boundingBox();
  const [w, h] = await overlay.evaluate((el) => [el.width, el.height]);
  const xs = sample.labels.map(([, x]) => box.x + (x * box.width) / w);
  const ys = sample.labels.map(([, , y]) => box.y + (y * box.height) / h);
  const left = Math.max(box.x, Math.min(...xs) - 42),
    top = Math.max(box.y, Math.min(...ys) - 42);
  await page.screenshot({
    path: join(dir, prefix + '-anillo-' + phase + '.png'),
    clip: {
      x: left,
      y: top,
      width: Math.min(box.x + box.width, Math.max(...xs) + 42) - left,
      height: Math.min(box.y + box.height, Math.max(...ys) + 42) - top,
    },
  });
  await togglePanel();
}
async function inspect() {
  return overlay.evaluate((el, palette) => {
    const labels = JSON.parse(el.dataset.segmentLabels).labels;
    const { data } = el.getContext('2d').getImageData(0, 0, el.width, el.height);
    const count = {};
    // A resting wall is tinted at alpha 78. Only count pixels matching a palette entry,
    // allowing 2 RGB levels for the premultiplied-alpha canvas round trip.
    for (let i = 0; i < data.length; i += 4) {
      if (data[i + 3] !== 78) continue;
      const id = palette.findIndex(
        (c, j) =>
          j &&
          Math.abs(data[i] - c[0]) <= 2 &&
          Math.abs(data[i + 1] - c[1]) <= 2 &&
          Math.abs(data[i + 2] - c[2]) <= 2,
      );
      if (id > 0) count[id] = (count[id] || 0) + 1;
    }
    const raster = window.readPapillaryRaster(el);
    const angularBins = new Uint8Array(72);
    if (raster && labels.length) {
      const { width, height } = raster;
      const pixels = raster.getContext('2d').getImageData(0, 0, width, height).data;
      const centreX = labels.reduce((sum, a) => sum + a[1], 0) / labels.length;
      const centreY = labels.reduce((sum, a) => sum + a[2], 0) / labels.length;
      for (let p = 0; p < width * height; p++) {
        if (!pixels[4 * p + 3]) continue;
        const angle = Math.atan2(Math.floor(p / width) - centreY, (p % width) - centreX);
        angularBins[Math.floor(((angle + Math.PI) * 36) / Math.PI) % 72] = 1;
      }
    }
    const rows = document.querySelector('.dev table').rows;
    const stats = Object.fromEntries([...rows].map((r) => [...r.cells].map((c) => c.textContent)));
    return {
      ids: labels.map((l) => l[0]).sort((a, b) => a - b),
      fills: count,
      labels,
      arcDegrees: 5 * angularBins.reduce((sum, b) => sum + b, 0),
      frame: Number(stats.frame),
      beat: Number(stats.beat),
      phase: Number(stats.phase),
      backend: stats.backend,
      view: stats.view,
      probe: stats.probe,
      formation: stats.imagen,
      beamOrigin: stats['beam origin'],
      beamForward: stats['beam fwd'],
      ms: Number(stats.renderFrameMs),
    };
  }, SEGMENT_RGB);
}
try {
  await page.goto(origin);
  await page.locator('.splash').waitFor({ state: 'detached' });
  assert.equal(await page.evaluate(() => !!window.__echotwin), false);
  await menu.click();
  await page.getByRole('menuitemcheckbox', { name: 'Modo desarrollador', exact: true }).click();
  await page.getByRole('menuitemcheckbox', { name: 'Panel Dev', exact: true }).press('Enter');
  await menu.click();
  if (renderer === 'webgl2') await button('webgl2', panel).click();
  const cdp = await browser.newBrowserCDPSession();
  const { gpu } = await cdp.send('SystemInfo.getInfo');
  const devices = gpu.devices.map((d) => d.deviceString);
  assert.match(devices.join(' '), /ANGLE Metal Renderer/);
  assert.match(gpu.featureStatus.webgl, /^enabled/);
  for (const c of listCases()) {
    await page.locator('.topbar-case-btn').click();
    await page.getByRole('menuitemradio').filter({ hasText: c.title }).click();
    await page.getByRole('tab', { name: 'Vistas', exact: true }).click();
    const pm = button('PSAX PM', page.locator('.preset-grid'));
    if (!(await pm.isVisible())) await page.getByText(/^Más vistas \(/).click();
    await pm.click();
    await button(formation === 'cole' ? 'convolución (experimental)' : 'red', panel).click();
    const toggle = button('Segmentos VI');
    if ((await toggle.getAttribute('aria-pressed')) !== 'true') await toggle.click();
    await button('17', model).click();
    await page.mouse.move(8, 8);
    // Wait for the acquired view after the physical preset sweep, then let a full beat settle the labels.
    await page.waitForFunction(() =>
      [...document.querySelectorAll('.dev table:first-of-type tr')].some(
        (r) => r.cells[0].textContent === 'view' && r.cells[1].textContent.startsWith('psax-pm '),
      ),
    );
    // A phase jump searches all 96 stored frames. Wait out the longest preset movement,
    // then replace the entire cine so ED/ES can never come from the approach to this cut.
    await page.waitForTimeout(3500);
    const stable = await inspect();
    await page.waitForFunction(
      (start) => {
        const row = [...document.querySelector('.dev table').rows].find(
          (r) => r.cells[0].textContent === 'frame',
        );
        return Number(row.cells[1].textContent) > start + 96;
      },
      stable.frame,
      { timeout: 60000 },
    );
    const live = await inspect();
    assert.equal(live.backend, expectedBackend);
    assert.ok(formation === 'red' ? live.formation === 'red' : /conv|cole/i.test(live.formation));
    if (stage === 'despues') checkRing(live, c.id + ' en vivo', c.id);
    if (c.id === 'inferior-rwma') await saveCut(live, 'vivo', 'infarto');
    const cases = [];
    for (const m of ['17', '16']) {
      await button(m, model).click();
      await page.mouse.move(8, 8);
      if (await button('Congelar').first().isVisible()) await button('Congelar').first().click();
      for (const [phase, action] of [
        ['TD', 'Ir a telediástole'],
        ['TS', 'Ir a telesístole'],
      ]) {
        await button(action).click();
        await page.waitForFunction((phase) => {
          const r = [...document.querySelectorAll('.dev table:first-of-type tr')].find(
            (r) => r.cells[0].textContent === 'phase',
          );
          return (
            !!r &&
            (phase === 'TD'
              ? Math.min(Number(r.cells[1].textContent), 1 - Number(r.cells[1].textContent)) < 0.085
              : Number(r.cells[1].textContent) > 0.22 && Number(r.cells[1].textContent) < 0.76)
          );
        }, phase);
        const s = await inspect();
        assert.equal(s.backend, expectedBackend);
        assert.equal(s.probe, stable.probe);
        assert.ok(s.frame > stable.frame);
        cases.push({ model: m, bucket: phase, ...s });
        assert.equal(s.beamOrigin, stable.beamOrigin);
        assert.equal(s.beamForward, stable.beamForward);
        if (c.id === 'inferior-rwma' && m === '17') await saveCut(s, phase, 'infarto');
        if (stage === 'despues' && c.id === 'aortic-regurgitation-severe' && m === '17' && phase === 'TD')
          await saveCut(s, phase, 'insuficiencia-aortica');
        if (stage === 'despues') checkRing(s, c.id + ' ' + m + ' ' + phase, c.id);
      }
    }
    const hover = [];
    if (stage === 'despues') {
      await togglePanel();
      await panel.waitFor({ state: 'hidden' });
      const last = cases.at(-1);
      const box = await overlay.boundingBox();
      const scale = await overlay.evaluate((el) => [el.width, el.height]);
      for (const id of expected) {
        const point = last.labels.find((l) => l[0] === id);
        await page.mouse.move(
          box.x + (point[1] * box.width) / scale[0],
          box.y + (point[2] * box.height) / scale[1],
        );
        const tip = page.locator('.seg-tip');
        const label = id + ' · ' + aha17Info(id).nameEs;
        await tip.getByText(label, { exact: true }).waitFor();
        hover.push(label);
      }
      await page.mouse.move(8, 8);
      await togglePanel();
    }
    records.push({ id: c.id, live, samples: cases, hover });
    await writeFile(
      join(dir, 'cine.json'),
      JSON.stringify({ stage, formation, renderer, devices, records, errors }, null, 2) + '\n',
    );
    console.log(c.id, cases.map((s) => s.ids.join(',')).join(' / '));
    await button('Reanudar').first().click();
  }
  assert.deepEqual(errors, []);
} catch (e) {
  console.error(
    e,
    (
      await page
        .locator('body')
        .innerText()
        .catch(() => '')
    ).slice(-1800),
  );
  process.exitCode = 1;
} finally {
  await browser.close();
}
