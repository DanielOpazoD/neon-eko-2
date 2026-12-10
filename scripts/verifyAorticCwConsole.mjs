// Run against the development app so the acquired probe and acquisition stamp can be saved for replay.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { listCases } from '../src/cases/index.ts';

const [origin, output, subset = '', models = 'analytic,rodero'] = process.argv.slice(2);
assert(['localhost', '127.0.0.1'].includes(new URL(origin).hostname));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: ['--enable-webgl', '--disable-software-rasterizer', '--use-gl=angle', '--use-angle=metal'],
});
try {
  for (const { id } of listCases().filter((c) => !subset || subset.split(',').includes(c.id))) {
    for (const anatomy of models.split(',')) {
      const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
      try {
        await page.goto(origin);
        await page.waitForFunction(() => window.__echotwin?.useSimStore);
        await page.locator('.splash').waitFor({ state: 'detached' });
        await page.evaluate(
          ({ id, anatomy }) => {
            const s = window.__echotwin.useSimStore.getState();
            s.loadCase(id);
            s.setBackend('webgl2');
            s.setQuality('high');
            s.setAnatomy(anatomy);
          },
          { id, anatomy },
        );
        await page.waitForFunction(
          ({ id, anatomy }) => {
            const h = window.__echotwin.useHudStore.getState().hud;
            return (
              h?.stats.gpu === 'ok' && h.acquisition.caseId === id && h.acquisition.anatomy === anatomy
            );
          },
          { id, anatomy },
          { timeout: 60000 },
        );
        await page.getByRole('tab', { name: 'Vistas', exact: true }).click();
        await page
          .locator('.preset-grid.core')
          .getByRole('button', { name: 'PLAX', exact: true })
          .click();
        await page.waitForFunction(() => {
          const h = window.__echotwin.useHudStore.getState().hud;
          return !window.__echotwin.useSimStore.getState().presetAnim && h?.view?.bestViewId === 'plax';
        });
        await page.evaluate(async () => {
          const { frameBus } = await import('/src/app/frameBus.ts');
          const request = frameBus.request.bind(frameBus);
          window.cwAudit = [];
          frameBus.request = async (query) => {
            const response = await request(query);
            if (query.kind === 'autoDopplerTarget' || query.kind === 'autoStripScale') {
              const s = window.__echotwin.useSimStore.getState();
              window.cwAudit.push({
                query,
                response,
                probe: s.probe,
                view: s.targetViewId,
                settings: s.settings,
              });
            }
            return response;
          };
        });
        await page.getByRole('tab', { name: 'Medir', exact: true }).first().click();
        await page.locator('[data-auto-action="av-vti"]').click();
        await page.waitForFunction(
          () =>
            window.__echotwin.useSimStore
              .getState()
              .measurements.some((m) => m.measurementId === 'av-vti') ||
            document.querySelector('.auto-notice-row.err'),
          null,
          { timeout: 120000 },
        );
        await page.locator('.auto-run-bar').waitFor({ state: 'detached' });
        const record = await page.evaluate(() => {
          const s = window.__echotwin.useSimStore.getState(),
            h = window.__echotwin.useHudStore.getState().hud;
          const m = s.measurements.findLast((m) => m.measurementId === 'av-vti');
          return {
            caseId: s.caseId,
            anatomy: s.anatomy,
            probe: s.probe,
            view: s.targetViewId,
            settings: s.settings,
            patient: s.patient,
            spectral: s.spectral,
            cursor: s.cursorThetaRad,
            depth: s.gateDepthCm,
            acquisition: h.acquisition,
            measurement: m || null,
            notice: document.querySelector('.auto-notice-row')?.textContent,
            queries: window.cwAudit,
          };
        });
        const folder = join(output, id, anatomy);
        await mkdir(folder, { recursive: true });
        await writeFile(join(folder, 'consola.json'), JSON.stringify(record, null, 2));
        console.log(id, anatomy, record.view, record.measurement?.derived || record.notice);
      } finally {
        await page.close();
      }
    }
  }
} finally {
  await browser.close();
}
