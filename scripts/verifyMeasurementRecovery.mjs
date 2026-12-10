// Run with node --import tsx. The public controls acquire and review the traces; the store identifies
// the exact source frames for independent pixel and calibration comparisons against the cine display.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { listCases } from '../src/cases/index.ts';

const root = fileURLToPath(new URL('..', import.meta.url));
const dir = resolve(process.argv[2] || join(root, 'build/mediciones-recuperables'));
const anatomy = process.argv[3] || 'analytic';
const cases = process.argv.slice(4);
const server = await createServer({ root, logLevel: 'error', server: { host: '127.0.0.1', port: 0, hmr: false, watch: null } });
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
let browser;
const failures = [];
try {
  await mkdir(join(dir, anatomy), { recursive: true });
  await server.listen();
  const origin = 'http://127.0.0.1:' + server.httpServer.address().port;
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE, args: [
    '--use-gl=angle', '--use-angle=metal', '--disable-software-rasterizer', '--disable-background-networking',
  ] });
  for (const { id } of listCases().filter(c => !cases.length || cases.includes(c.id))) {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, serviceWorkers: 'block' });
    page.setDefaultTimeout(40000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    const result = { id, anatomy, browser: browser.version(), acquisitions: [], reopened: [], errors };
    let stage = 'inicio';
    try {
      await page.route('**/*', route => {
        const url = new URL(route.request().url());
        if (/^https?:$/.test(url.protocol) && url.origin !== origin) { errors.push(url.href); return route.abort(); }
        return route.continue();
      });
      await page.goto(origin);
      await page.locator('.splash').waitFor({ state: 'detached' });
      await page.evaluate(({ id, anatomy }) => {
        const s = window.__echotwin.useSimStore.getState();
        s.loadCase(id); s.setBackend('webgl2'); s.setQuality('high'); s.setAnatomy(anatomy);
      }, { id, anatomy });
      await page.waitForFunction(() => window.__echotwin.useHudStore.getState().hud?.stats.gpu === 'ok');
      await page.getByRole('tab', { name: 'Medir', exact: true }).first().click();
      for (const action of ['lvot-vti', 'lv-a4c', 'lv-a2c', 'rv-2d']) {
        stage = action;
        const previous = await page.evaluate(() => window.__echotwin.useSimStore.getState().measurements.length);
        const button = action === 'lv-a2c' ? page.getByRole('button', { name: 'Completar Simpson con A2C' }) : page.locator('[data-auto-action="' + action + '"]');
        await button.click();
        await page.waitForFunction(n => window.__echotwin.useSimStore.getState().measurements.length > n || document.querySelector('.auto-notice-row.err'), previous);
        if (action === 'lvot-vti' && await page.locator('.auto-notice-row.err').count()) {
          // Obstruction can alias the subaortic PW. Move upstream using the same anatomical survey used for
          // CW localisation, then measure this actual spectral sample with the usual quality checks.
          result.firstPw = await page.locator('.auto-notice-row.err').innerText();
          await page.evaluate(async () => {
            const { frameBus } = await import('/src/app/frameBus.ts');
            const plan = await frameBus.request({ kind: 'lvotSurvey', view: 'a5c' });
            if (!plan?.aim) throw new Error('Barrido del TSVI no disponible');
            const { useSimStore } = window.__echotwin;
            const s = useSimStore.getState(), gate = plan.aim.gates[1];
            s.setModality('pw'); useSimStore.setState({ probe: plan.aim.pwControl, presetAnim: null });
            s.setSettings({ frequencyMHz: 1.5 }); s.setSpectral({ gateLengthCm: 0.22, hprf: false });
            s.setCursor(gate.thetaRad, gate.depthCm);
          });
          await page.waitForFunction(() => {
            const { useSimStore, useHudStore } = window.__echotwin;
            const s = useSimStore.getState(), h = useHudStore.getState().hud;
            return !h?.frozen && h?.acquisition?.modality === 'pw' && Math.abs(h.strip.gateDepthCm - s.gateDepthCm) < 1e-5;
          });
          await page.getByRole('button', { name: 'Medir en esta muestra' }).click();
          await page.waitForFunction(n => window.__echotwin.useSimStore.getState().measurements.length > n || document.querySelector('.auto-notice-row.err'), previous);
        }
        assert.equal(await page.locator('.auto-notice-row.err').textContent({ timeout: 200 }).catch(() => ''), '', action);
        await page.locator('.auto-run-bar').waitFor({ state: 'detached' });
        const rows = await page.evaluate(n => window.__echotwin.useSimStore.getState().measurements.slice(n)
          .filter(m => ['lvot-vti', 'lv-edv-simpson', 'lv-esv-simpson', 'rv-edv', 'rv-esv'].includes(m.measurementId))
          .map(m => ({ id: m.id, protocol: m.measurementId, view: m.sourceViewId, frame: m.frameId, time: m.timeS,
            value: m.value, area: m.derived?.areaCm2, findings: m.technique?.findings.filter(f => f.level !== 'ok').map(f => f.message) })), previous);
        assert.equal(rows.length, action === 'lvot-vti' ? 1 : 2);
        if (action !== 'lvot-vti') {
          const expectedView = { 'lv-a4c':'a4c', 'lv-a2c':'a2c', 'rv-2d':'rv-focused' }[action];
          assert.ok(rows.every(r => r.view === expectedView), 'Las dos fases deben proceder de ' + expectedView);
        }
        if (action === 'rv-2d') {
          const ed = rows.find(r => r.protocol === 'rv-edv'), es = rows.find(r => r.protocol === 'rv-esv');
          result.fac = 100 * (ed.area - es.area) / ed.area;
          assert.equal(await button.locator('.auto-tile-val').innerText(), result.fac.toFixed(0) + '%');
        }
        if (action === 'lvot-vti') {
          result.quality = (await button.innerText()) + '\n' + (await page.locator('.pw-result').innerText());
          assert.ok(result.quality.includes(rows[0].value.toFixed(1) + ' cm'));
          assert.match(result.quality, /Técnica adecuada|Revisar técnica|Técnica no válida/);
        }
        for (const row of rows) {
          stage = action + ' imagen ' + row.frame;
          await page.waitForFunction(id => window.__echotwin.useSimStore.getState().measurements.find(m => m.id === id)?.evidence, row.id, { timeout: 6000 });
          await page.evaluate(frame => {
            const s = window.__echotwin.useSimStore.getState();
            if (!s.frozen) s.toggleFreeze();
            s.jumpCinePhase('ed', frame, true);
          }, row.frame);
          await page.waitForFunction(frame => {
            const h = window.__echotwin.useHudStore.getState().hud;
            return h?.frozen && h.frameId === frame;
          }, row.frame);
          const source = await page.evaluate(async id => {
            const m = window.__echotwin.useSimStore.getState().measurements.find(m => m.id === id);
            const h = window.__echotwin.useHudStore.getState().hud;
            const canvas = document.querySelector('canvas[aria-label="Imagen ecográfica simulada"]');
            const png = canvas.toDataURL('image/png');
            const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(png));
            return { hash: Array.from(new Uint8Array(bytes), n => n.toString(16).padStart(2,'0')).join(''),
              identical: png === m.evidence.png, caseId: h.acquisition.caseId, anatomy: h.acquisition.anatomy, gpu: h.stats.gpu,
              frame: h.frameId, time: h.timeS, points: m.geometry.length, scale: m.evidence.sector.pxPerCm,
              strip: m.evidence.strip ? [h.strip.topValue, h.strip.bottomValue, h.strip.secondsPerColumn] : undefined };
          }, row.id);
          assert.equal(source.identical, true, 'píxeles distintos al cuadro original ' + row.frame);
          assert.equal(source.caseId, id); assert.equal(source.anatomy, anatomy); assert.equal(source.gpu, 'ok');
          assert.equal(source.time, row.time); assert.ok(source.points >= 5);
          result.acquisitions.push({ ...row, ...source });
        }
        console.log(id, anatomy, action, rows.length);
      }
      stage = 'cambio de modalidad y salida del cine';
      const lastTime = Math.max(...result.acquisitions.map(r => r.time));
      // A new strip replaces PW, a moved probe and a different depth give the following beat a distinct geometry.
      await page.evaluate(() => {
        const s = window.__echotwin.useSimStore.getState();
        s.setModality('cw'); s.nudgeProbe({ tiltDeg: 4 }); s.setSettings({ depthCm: 20 }); s.setCursor(-0.1, 6);
      });
      await page.waitForFunction(t => {
        const h = window.__echotwin.useHudStore.getState().hud;
        return !h.frozen && h.strip.kind === 'spectral' && h.cineWindow.startS > t;
      }, lastTime, { timeout: 60000 });
      result.cineStart = await page.evaluate(() => window.__echotwin.useHudStore.getState().hud.cineWindow.startS);
      await page.getByLabel('Modo del producto').selectOption('guided');
      const search = page.getByRole('searchbox', { name: 'Buscar automedición' });
      for (const [alias, action] of [['CAF', 'rv-2d'], ['FEVI', 'lv-a4c'], ['integral velocidad tiempo', 'lvot-vti']]) {
        await search.fill(alias); assert.ok(await page.locator('[data-auto-action="' + action + '"]').isVisible());
      }
      await search.fill('');
      for (const row of result.acquisitions) {
        const shortcut = page.locator('.auto-hub [data-review-id="' + row.id + '"]');
        assert.ok(await shortcut.isVisible() && await shortcut.isEnabled());
      }
      await page.getByLabel('Modo del producto').selectOption('sandbox');
      await page.getByRole('tab', { name: 'Estudio', exact: true }).click();
      await page.getByRole('button', { name: 'Informe →' }).click();
      await page.getByRole('button', { name: '← Volver al estudio' }).click();
      await page.getByRole('tab', { name: 'Estudio', selected: true }).waitFor();
      for (const row of result.acquisitions) {
        stage = 'reapertura ' + row.protocol + '/' + row.view;
        const link = page.locator('.measure-row [data-review-id="' + row.id + '"]');
        await link.focus(); await link.press('Enter');
        const dialog = page.getByRole('dialog');
        await dialog.waitFor();
        assert.equal(await dialog.getAttribute('data-frame-id'), String(row.frame));
        const review = await dialog.evaluate(async (el, id) => {
          const m = window.__echotwin.useSimStore.getState().measurements.find(m => m.id === id);
          const src = el.querySelector('image').getAttribute('href');
          const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(src));
          const points = Array.from(el.querySelector('[data-trace]').points);
          const maxDelta = points.length === m.geometry.length ? Math.max(...points.map((p,i) =>
            Math.hypot(p.x - m.geometry[i].x, p.y - m.geometry[i].y))) : Infinity;
          return { hash: Array.from(new Uint8Array(bytes), n => n.toString(16).padStart(2,'0')).join(''), maxDelta };
        }, row.id);
        assert.equal(review.hash, row.hash); assert.ok(review.maxDelta < 0.001, 'contorno en otra posición');
        if (row.protocol === 'lvot-vti') {
          const toggle = dialog.getByRole('button', { name: 'Mostrar trazado' });
          await toggle.focus(); await toggle.press('Space');
          assert.equal(await dialog.locator('[data-trace]').count(), 0);
          await toggle.press('Space'); assert.equal(await dialog.locator('[data-trace]').count(), 1);
        }
        result.reopened.push({ id: row.id, maxDelta: review.maxDelta });
        if (['normal-excellent-window','pulmonary-hypertension-rv'].includes(id) && ['lvot-vti','lv-esv-simpson','rv-esv'].includes(row.protocol))
          await dialog.screenshot({ path: join(dir, anatomy, id + '-' + row.protocol + '-' + row.view + '.png') });
        await page.keyboard.press('Escape');
        await dialog.waitFor({ state: 'detached' });
        assert.ok(await link.evaluate(el => document.activeElement === el));
      }
      stage = 'volver a la muestra PW';
      const pw = result.acquisitions[0];
      await page.locator('.measure-row[data-measurement-id="' + pw.id + '"]').getByRole('button', { name: 'Volver a la muestra' }).click();
      await page.waitForFunction(id => {
        const { useSimStore, useHudStore } = window.__echotwin;
        const s = useSimStore.getState(), a = s.measurements.find(m => m.id === id).acquisition;
        const h = useHudStore.getState().hud;
        return !s.frozen && s.modality === 'pw' && h?.strip.kind === 'spectral' &&
          Math.abs(h.strip.gateDepthCm - a.gateDepthCm) < 1e-6 &&
          JSON.stringify(s.probe) === JSON.stringify(a.probe) && s.cursorThetaRad === a.cursorThetaRad &&
          s.spectral.scaleMps === a.spectral.scaleMps && s.spectral.baselineShiftMps === a.spectral.baselineShiftMps &&
          s.settings.depthCm === a.settings.depthCm && JSON.stringify(s.patient) === JSON.stringify(a.patient);
      }, pw.id);
      await page.evaluate(() => window.__echotwin.useSimStore.getState().toggleFreeze());
      await page.waitForFunction(id => {
        const { useSimStore, useHudStore } = window.__echotwin;
        const m = useSimStore.getState().measurements.find(m => m.id === id);
        const h = useHudStore.getState().hud, a = h?.acquisition, old = m.acquisition;
        return h?.frozen && a?.modality === 'pw' && a.caseId === old.caseId &&
          JSON.stringify(a.probe) === JSON.stringify(old.probe) && a.cursorThetaRad === old.cursorThetaRad &&
          a.gateDepthCm === old.gateDepthCm && a.spectral.gateLengthCm === old.spectral.gateLengthCm &&
          h.strip.topValue === m.captureStrip.topValue && h.strip.bottomValue === m.captureStrip.bottomValue &&
          h.strip.secondsPerColumn === m.captureStrip.secondsPerColumn;
      }, pw.id);
      result.sampleRestored = true;
      assert.deepEqual(errors, []);
    } catch (e) {
      result.failure = stage + ' · ' + e.message;
      result.notice = await page.locator('.auto-notice-row').allTextContents().catch(() => []);
      failures.push(id); console.error(id, result.failure, result.notice);
      await page.screenshot({ path: join(dir, anatomy, id + '-fallo.png') }).catch(() => {});
    } finally {
      await writeFile(join(dir, anatomy, id + '.json'), JSON.stringify(result, null, 2) + '\n');
      await page.close();
    }
  }
} finally { await browser?.close(); await server.close(); }
assert.deepEqual(failures, [], 'Casos incompletos');
