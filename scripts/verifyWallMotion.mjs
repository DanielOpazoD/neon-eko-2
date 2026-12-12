// Run against a served production build with node --import tsx scripts/verifyWallMotion.mjs URL OUTPUT.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { listCases, loadCaseById } from '../src/cases/index.ts';
import { buildCaseModels, REST_PATIENT } from '../src/simulator/anatomy/caseModels.ts';
import { canonicalControl, getViewTarget } from '../src/simulator/windows/viewTargets.ts';
import { beamFrameFromPose, poseFromControl } from '../src/simulator/probe/pose.ts';

const [origin = 'http://127.0.0.1:4173', output = 'build/motilidad'] = process.argv.slice(2);
assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(new URL(origin).hostname));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: ['--use-gl=angle', '--use-angle=metal', '--disable-software-rasterizer', '--disable-background-networking'],
});
const context = await browser.newContext({ viewport: { width: 1540, height: 1000 }, serviceWorkers: 'block' });
const errors = [];
await context.route('**/*', route => {
  const url = new URL(route.request().url());
  if (/^https?:$/.test(url.protocol) && url.origin !== origin) {
    errors.push(url.href);
    return route.abort();
  }
  return route.continue();
});
await context.addInitScript(() => Object.defineProperty(navigator, 'clipboard', {
  value: { writeText: async text => { window.qaCopiedReport = text; } },
}));
const page = await context.newPage();
page.on('pageerror', error => errors.push(error.message));
page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
page.setDefaultTimeout(16000);
const region = page.getByRole('region', { name: 'Motilidad regional del VI' });
const family = page.getByRole('tablist', { name: 'Familia de controles' });
const worksheet = () => page.getByRole('tablist', { name: 'Vista de mediciones' })
  .getByRole('tab', { name: 'Motilidad VI' }).click();
const button = (name, parent = region) => parent.getByRole('button', { name, exact: true });
const sleep = ms => page.waitForTimeout(ms);
const format = n => n.toFixed(2).replace('.', ',');
const cases = listCases().filter(c => !process.env.EKO_MOTION_CASE || c.id === process.env.EKO_MOTION_CASE);
assert.ok(cases.length);
await mkdir(output, { recursive: true });
const results = [];
const normal = Array(16).fill(1);
const infarct = [1,1,1,3,3,1,1,1,1,3,2,1,1,1,2,1];
const views = [
  { id: 'psax-mv', preset: 'PSAX MV', segments: [1,2,3,4,5,6] },
  { id: 'psax-pm', preset: 'PSAX PM', segments: [7,8,9,10,11,12] },
  { id: 'psax-apex', preset: 'PSAX ápex', segments: [13,14,15,16] },
  { id: 'a2c', preset: 'A2C', segments: [10] },
];

async function openSheet() {
  await family.getByRole('tab', { name: 'Medir', exact: true }).click();
  await worksheet();
}
async function gotoView(view, models) {
  await family.getByRole('tab', { name: 'Vistas', exact: true }).click();
  const preset = page.locator('.preset-grid').getByRole('button', { name: view.preset, exact: true });
  if (!await preset.isVisible()) await page.getByText(/^Más vistas \(/).click();
  await preset.click();
  await openSheet();
  await region.getByLabel('Vista interpretada').selectOption(view.id);
  const probe = canonicalControl(getViewTarget(view.id), models.heart, models.thorax);
  const beam = beamFrameFromPose(poseFromControl(models.thorax, probe));
  const probeText = 'u ' + probe.u.toFixed(1) + ' v ' + probe.v.toFixed(1) + ' rot ' + probe.rotationDeg.toFixed(0)
    + ' tilt ' + probe.tiltDeg.toFixed(0) + ' rock ' + probe.rockDeg.toFixed(0) + ' p ' + probe.pressure.toFixed(2);
  // Verify the acquired beam in the public runtime panel before submitting a grade in this cut.
  const handle = await page.waitForFunction(({ origin, forward, probeText }) => {
    const table = document.querySelector('.dev table');
    if (!table) return false;
    const stats = Object.fromEntries([...table.rows].map(r => [...r.cells].map(c => c.textContent)));
    const matches = (field, vector, tolerance) => {
      const read = stats[field]?.split(',').map(Number);
      return read?.length === 3 && [vector.x, vector.y, vector.z].every((n, i) => Math.abs(n - read[i]) <= tolerance);
    };
    if (stats.probe !== probeText || stats.backend !== 'webgl2-procedural' ||
        !matches('beam origin', origin, 0.051) || !matches('beam fwd', forward, 0.006)) return false;
    return { frame: Number(stats.frame), backend: stats.backend, originCm: stats['beam origin'],
      forward: stats['beam fwd'], probe: stats.probe };
  }, { origin: beam.origin, forward: beam.forward, probeText });
  return handle.jsonValue();
}
async function record(id, grade) {
  await region.getByLabel('Segmento', { exact: true }).selectOption(String(id));
  await region.getByLabel('Motilidad observada').selectOption(String(grade));
  const submit = region.getByRole('button', { name: /^(Guardar|Actualizar) lectura$/ });
  for (let attempt = 0; attempt < 14; attempt++) {
    await submit.click();
    const status = region.getByRole('status');
    await status.filter({ hasText: /Lectura guardada|Faltan TD|No se pudo/ }).waitFor();
    const message = await status.innerText();
    const match = message.match(/guardada\. Latido (\d+) · TD #(\d+) · TS #(\d+)/);
    if (match) {
      const [beat, ed, es] = match.slice(1).map(Number);
      assert.ok(ed < es);
      return { beat, ed, es };
    }
    await sleep(330);
  }
  throw Error('No se adquirió un latido estable para el segmento ' + id);
}
async function runtimeFrame(id) {
  const handle = await page.waitForFunction(id => {
    const table = document.querySelector('.dev table');
    if (!table) return false;
    const stats = Object.fromEntries([...table.rows].map(r => [...r.cells].map(c => c.textContent)));
    if (Number(stats.frame) !== id || stats.backend !== 'webgl2-procedural') return false;
    return { frame: id, backend: stats.backend, anatomy: stats.anatomy, image: stats.imagen, gpu: stats.gpu };
  }, id);
  return handle.jsonValue();
}
async function frameSample(c, phase, id) {
  await button('Ver ' + phase).click();
  const formation = await runtimeFrame(id);
  const percent = parseInt(await page.locator('.cine-read').innerText());
  const canvas = page.locator('canvas[aria-label="Imagen ecográfica simulada"]');
  const sample = await canvas.evaluate(image => {
    const dst = document.createElement('canvas'); dst.width = 128; dst.height = 96;
    const ctx = dst.getContext('2d'); ctx.drawImage(image, 0, 0, dst.width, dst.height);
    return [...ctx.getImageData(0, 0, dst.width, dst.height).data].filter((_, i) => i % 4 === 0);
  });
  assert.ok(sample.filter(v => v > 40).length > 30);
  // Export the ultrasound buffer alone, excluding text or drawings from overlaid DOM/canvas layers.
  const png = await canvas.evaluate(el => el.toDataURL('image/png').split(',')[1]);
  await writeFile(join(output, c.id + '-' + phase + '.png'), Buffer.from(png, 'base64'));
  return { formation, percent, sample };
}
try {
  await page.goto(origin);
  await page.locator('.splash').waitFor({ state: 'detached' });
  assert.equal(await page.evaluate(() => Boolean(window.__echotwin)), false);
  const menu = button('Menú', page);
  await menu.click();
  await page.getByRole('menuitemcheckbox', { name: 'Modo desarrollador', exact: true }).click();
  await page.getByRole('menuitemcheckbox', { name: 'Panel Dev', exact: true }).press('Enter');
  await menu.click();
  const dev = page.getByRole('region', { name: 'Panel de desarrollador' });
  await button('webgl2', dev).click();
  for (const c of cases) {
    await page.locator('.topbar-case-btn').click();
    await page.getByRole('menuitemradio').filter({ hasText: c.title }).click();
    const grades = c.id === 'hfref-severe-mr' ? Array(16).fill(2) : c.id === 'inferior-rwma' ? infarct : normal;
    const sum = grades.reduce((a,b) => a + b, 0);
    const trial = { id: c.id, title: c.title, grades, index: format(sum / 16), cuts: {}, acquisitions: [] };
    const models = buildCaseModels(loadCaseById(c.id), REST_PATIENT);
    await openSheet();
    assert.match(await region.locator('[data-motion-index]').innerText(), /sin calcular · 0\/16/);
    for (const view of views) {
      trial.cuts[view.id] = await gotoView(view, models);
      const segmentInput = region.locator('select[name="segmento"]');
      await segmentInput.locator('option[value="' + view.segments[0] + '"]').waitFor({ state: 'attached' });
      const choices = await segmentInput.locator('option')
        .evaluateAll(ops => ops.map(o => Number(o.value)).filter(Boolean));
      assert.ok(view.segments.every(s => choices.includes(s)) && !choices.includes(17), view.id + ' ' + choices.join(','));
      for (const seg of view.segments) {
        const source = await record(seg, grades[seg - 1]);
        trial.acquisitions.push({ view: view.id, segment: seg, ...source });
      }
    }
    if (c.id === 'inferior-rwma') {
      const file = page.waitForEvent('download');
      await menu.click();
      await page.getByRole('menuitem', { name: 'Exportar clip WebM (3 s)', exact: true }).click();
      await (await file).saveAs(join(output, 'infarto-A2C.webm'));
    }
    const full = 'WMSI ' + trial.index + ' · 16/16 segmentos puntuados';
    assert.equal(await region.locator('[data-motion-index]').innerText(), full);
    await button('Comparar con el caso').click();
    await region.getByText('Coinciden 16/16 segmentos puntuados.').waitFor();

    // Same declared segment from a second cut. A disagreement must survive in the report.
    const different = grades[9] === 4 ? 1 : 4;
    await record(10, different);
    assert.match(await region.locator('[data-motion-index]').innerText(), /15\/16/);
    assert.match(await region.locator('.motion-results').innerText(), /Discordante/);
    await button('Ver informe de motilidad').click();
    const article = page.getByRole('article', { name: 'Informe ecocardiográfico' });
    assert.match(await article.innerText(), /Discordante/);
    await button('← Simulador', page.getByRole('toolbar', { name: 'Acciones del informe' })).click();
    await openSheet();
    await region.getByLabel('Vista interpretada').selectOption('a2c');
    await record(10, 'na');
    assert.equal(await region.locator('[data-motion-index]').innerText(), full);
    await button('Eliminar lectura').click();
    assert.equal(await region.locator('[data-motion-index]').innerText(), full);
    const pair = await record(10, grades[9]);
    await button('Congelar para revisar').click();
    const ed = await frameSample(c, 'TD', pair.ed);
    const es = await frameSample(c, 'TS', pair.es);
    const delta = ed.sample.reduce((acc, v, i) => acc + Math.abs(v - es.sample[i]), 0) / ed.sample.length;
    assert.ok(ed.percent <= 9 && es.percent > ed.percent && delta > 0.5);
    trial.a2c = { pair, ed: ed.formation, es: es.formation, edPhasePct: ed.percent, esPhasePct: es.percent, meanAbsolutePixelDifference: Number(delta.toFixed(3)) };
    await button('Ver informe de motilidad').click();
    assert.equal(await article.locator('[data-motion-index]').innerText(), full);
    const table = article.getByRole('region', { name: 'Motilidad regional del VI' });
    assert.equal(await table.locator('tbody tr').count(), 16);
    await button('Copiar texto', page.getByRole('toolbar', { name: 'Acciones del informe' })).click();
    const copied = await page.evaluate(() => window.qaCopiedReport);
    assert.ok(copied.includes(full) && copied.includes('PSAX papilar') && copied.includes('A2C') && copied.includes('TS #'));
    await page.emulateMedia({ media: 'print' });
    assert.ok(await table.isVisible());
    if (c.id === 'inferior-rwma') await table.screenshot({ path: join(output, 'informe-infarto.png') });
    await page.emulateMedia({ media: 'screen' });
    results.push(trial);
    await writeFile(join(output, 'casos.json'), JSON.stringify(results, null, 2) + '\n');
    console.log(c.id, full, 'TD', ed.percent, 'TS', es.percent, 'Δ píxeles', delta.toFixed(2));
    await button('← Simulador', page.getByRole('toolbar', { name: 'Acciones del informe' })).click();
  }
  // Enter an anonymously assigned exam through the normal product switch, submit a declared reading, then seal it.
  await page.getByLabel('Modo del producto').selectOption('exam');
  // the practice readings would be cleared: the switch asks first
  await page.getByRole('alertdialog').getByRole('button', { name: 'Sí', exact: true }).click();
  await openSheet();
  assert.equal(await region.getByLabel('Vista interpretada').inputValue(), '');
  assert.match(await region.locator('[data-motion-index]').innerText(), /0\/16/);
  await region.getByLabel('Vista interpretada').selectOption('plax');
  await record(2, 4);
  assert.equal(await button('Comparar con el caso').count(), 0);
  await button('Ver informe de motilidad').click();
  const examArticle = page.getByRole('article', { name: 'Informe ecocardiográfico' });
  assert.ok((await examArticle.innerText()).includes('Caso de examen'));
  assert.match(await examArticle.innerText(), /4 · Discinético/);
  await button('Finalizar examen y ver puntuación', page).click();
  await button('Sí, finalizar', page).click();
  await button('← Simulador', page.getByRole('toolbar', { name: 'Acciones del informe' })).click();
  await openSheet();
  assert.equal(await region.getByRole('button', { name: /Guardar lectura|Eliminar lectura|Actualizar lectura/ }).count(), 0);
  await button('Comparar con el caso').click();
  await region.getByText('Coinciden 0/1 segmentos puntuados.').waitFor();
  await page.setViewportSize({ width: 390, height: 844 });
  assert.ok(await region.evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  const { gpu } = await (await browser.newBrowserCDPSession()).send('SystemInfo.getInfo');
  assert.deepEqual(errors, []);
  await writeFile(join(output, 'entorno.json'), JSON.stringify({ browser: browser.version(), gpu: gpu.devices.map(d => d.deviceString), checkedCases: results.length, errors, blindExam: 'passed', printAndClipboard: 'passed', mobileWidth: 390 }, null, 2) + '\n');
} catch (error) {
  console.error(error, '\n', (await page.locator('body').innerText().catch(() => '')).slice(-4600), errors);
  process.exitCode = 1;
} finally {
  await browser.close();
}
