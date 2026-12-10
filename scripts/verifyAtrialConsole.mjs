// Exercise the shipped UI with the normal controls. No test hooks or external requests.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { listCases } from '../src/cases/index.ts';

const [origin, output, engine = 'webgl2', side = 'la'] = process.argv.slice(2);
assert(['127.0.0.1', 'localhost'].includes(new URL(origin).hostname));
assert(['webgl2', 'atlas'].includes(engine));
const { chromium } = createRequire(import.meta.url)(
  process.env.PLAYWRIGHT_MODULE || 'playwright-core',
);
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: [
    '--use-gl=angle',
    '--use-angle=metal',
    '--disable-software-rasterizer',
    '--disable-background-networking',
  ],
});
const page = await browser.newPage({
  viewport: { width: 1500, height: 1020 },
  serviceWorkers: 'block',
});
const button = (name, root = page) => root.getByRole('button', { name, exact: true });
const errors = [],
  rows = [];
page.on('pageerror', (e) => errors.push(e.message));
await page.route('**/*', (route) => {
  const u = new URL(route.request().url());
  if (/^https?:$/.test(u.protocol) && u.origin !== origin) {
    errors.push(u.href);
    return route.abort();
  }
  return route.continue();
});
await mkdir(output, { recursive: true });
try {
  await page.goto(origin);
  await page.locator('.splash').waitFor({ state: 'detached' });
  assert.equal(await page.evaluate(() => !!window.__echotwin), false);
  const menu = button('Menú');
  await menu.click();
  await page.getByRole('menuitemcheckbox', { name: 'Modo desarrollador', exact: true }).click();
  const togglePanel = () =>
    page.getByRole('menuitemcheckbox', { name: 'Panel Dev', exact: true }).press('Enter');
  await togglePanel();
  await menu.click();
  const panel = page.getByRole('region', { name: 'Panel de desarrollador' });
  await button(engine, panel).click();
  const backend = engine === 'webgl2' ? 'webgl2-procedural' : 'atlas';
  await page.waitForFunction(
    (value) =>
      Array.from(document.querySelectorAll('.dev table tr')).some(
        (r) => r.cells[0]?.textContent === 'backend' && r.cells[1]?.textContent === value,
      ),
    backend,
  );
  await menu.click();
  await togglePanel();
  await menu.click();

  const depthStepper = page.locator('.quick-stepper').filter({ has: button('Más profundidad') });
  const depth = async () => parseFloat(await depthStepper.locator('.quick-value').innerText());
  for (const { id, title } of listCases()) {
    await page.locator('.topbar-case-btn').click();
    await page.getByRole('menuitemradio').filter({ hasText: title }).click();
    await page.getByRole('tab', { name: 'Medir', exact: true }).first().click();
    for (const view of (side === 'ra' ? ['rv-focused'] : ['a4c', 'a2c'])) {
      if (await button('Reanudar').first().isVisible()) await button('Reanudar').first().click();
      const previous = await depth();
      const initial = side === 'ra' ? 12 : 16;
      const control = button(previous < initial ? 'Más profundidad' : 'Menos profundidad', depthStepper);
      for (let i = 0; i < Math.abs(previous - initial); i++) await control.press('Enter');
      assert.equal(await depth(), initial);
      const action = side === 'ra' ? 'ra-area' : 'la-' + view;
      const tile = page.locator('[data-auto-action="' + action + '"]');
      await tile.click();
      await page.waitForFunction((action) => {
        const tile = document.querySelector('[data-auto-action="' + action + '"]');
        return (
          !document.querySelector('.auto-run-text') &&
          (tile?.textContent.includes('cm²') || document.querySelector('.auto-notice-row.err'))
        );
      }, action, { timeout: 60000 });
      assert.equal(await page.locator('.auto-notice-row.err').count(), 0, id + '/' + view + ' ' + await page.locator('.auto-notice-row.err').allTextContents());
      const value = await tile.locator('.auto-tile-val').innerText();
      assert.match(value, side === 'ra' ? /^\d+[.,]\d+ cm²$/ : /cm² · .* mL/);
      await button('Reanudar').first().waitFor();
      const readout = await page
        .locator('.display-wrap')
        .getByText(/cm · .*MHz/)
        .first()
        .innerText();
      const finalDepth = Number(readout.match(/(\d+) cm ·/)?.[1]);
      assert(Number.isFinite(finalDepth));
      if (side === 'ra') {
        assert(finalDepth >= initial);
        if (['normal-excellent-window', 'pulmonary-hypertension-rv', 'pericardial-effusion-tamponade'].includes(id)) {
          await page.mouse.move(8, 8);
          await page.locator('.display-wrap').screenshot({ path: join(output, 'area-ad-' + id + '.png') });
        }
      } else if (id === 'normal-excellent-window') {
        // The four-chamber acquisition can deepen to include the atrial roof.
        // The two-chamber control already fits at the starting depth.
        if (view === 'a2c') assert.equal(finalDepth, initial);
        else assert(finalDepth >= initial);
      }
      if (side === 'la' && id === 'hfref-severe-mr') {
        assert(finalDepth > 16);
        if (view === 'a4c') {
          await page.mouse.move(8, 8);
          await page
            .locator('.display-wrap')
            .screenshot({ path: join(output, engine + '-insuficiencia-a4c.png') });
        }
      }
      rows.push({ id, view, initialDepthCm: initial, finalDepthCm: finalDepth, value });
      console.log(id, view, finalDepth, value);
    }
  }
  assert.deepEqual(errors, []);
  assert.equal(rows.length, listCases().length * (side === 'ra' ? 1 : 2));
  await writeFile(
    join(output, engine + '-10-casos.json'),
    JSON.stringify({ engine, rows, errors }, null, 2) + '\n',
  );
} finally {
  await browser.close();
}
