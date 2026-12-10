// Measure the real range control, the worker frame for that inclination, and its canvas draw.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFile, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { preview } from 'vite';
const [
  auditRoot,
  baseDist,
  nextDist,
  view = 'rv-focused',
  subset = 'normal-excellent-window,pulmonary-hypertension-rv',
] = process.argv.slice(2);
assert(['plax', 'rv-focused'].includes(view));
const cases = subset.split(',');
assert(auditRoot && baseDist && nextDist);
const { chromium } = createRequire(import.meta.url)(
  process.env.PLAYWRIGHT_MODULE || 'playwright-core',
);
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: ['--enable-webgl', '--use-gl=angle', '--use-angle=metal', '--disable-software-rasterizer'],
});
const rows = [],
  presets = [],
  stationary = [];
try {
  const order = (process.env.EKO_PROBE_BLOCKS || 'antes,final,final,antes')
    .split(',')
    .map((name) => {
      assert(['antes', 'final'].includes(name));
      return [name, name === 'antes' ? baseDist : nextDist];
    });
  for (const [block, [version, dist]] of order.entries()) {
    const server = await preview({
      build: { outDir: resolve(dist) },
      preview: { host: '127.0.0.1', port: 0 },
      logLevel: 'error',
    });
    try {
      const page = await browser.newPage({ viewport: { width: 1450, height: 950 } });
      // Instrument the original worker URL so relative atlas fetches still use its production origin.
      await page.context().route('**/sim.worker-*.js', async (route) => {
        const response = await route.fetch();
        const observe = `(() => {
          let last;
                self.addEventListener('message', ({data}) => {
                  if (data.type === 'input' && (!last || last.tilt !== data.input.probe.tiltDeg || last.rotation !== data.input.probe.rotationDeg))
                    last = {tilt:data.input.probe.tiltDeg, rotation:data.input.probe.rotationDeg, at:performance.timeOrigin+performance.now()};
                });
                const post = self.postMessage.bind(self);
                self.postMessage = (msg, transfer) => {
                  const p=msg?.output?.acquisition?.probe;
                  if (msg.type==='frame' && last && p?.tiltDeg===last.tilt && p.rotationDeg===last.rotation)
                    msg.probeAudit = {received:last.at,posted:performance.timeOrigin+performance.now(),step:msg.output.stats.stepMs};
                  post(msg,transfer);
                };
        })();\n`;
        await route.fulfill({ response, body: observe + (await response.text()) });
      });
      await page.addInitScript(() => {
        const audit = { latest: null, pending: null, result: null };
        window.rvAudit = audit;
        const frames = new WeakMap();
        const WorkerClass = window.Worker;
        window.Worker = class extends WorkerClass {
          constructor(...args) {
            super(...args);
            this.addEventListener('message', ({ data }) => {
              const f = data?.output;
              if (data?.type === 'frame' && f.bitmap && f.acquisition)
                frames.set(f.bitmap, {
                  probe: f.acquisition.probe,
                  anatomy: f.acquisition.anatomy,
                  caseId: f.acquisition.caseId,
                  frame: f.frameId,
                  stepMs: f.stats.stepMs,
                  stamp: data.probeAudit,
                  received: performance.timeOrigin + performance.now(),
                });
            });
          }
          postMessage(message, ...rest) {
            const p = audit.pending;
            if (
              p &&
              !p.sent &&
              message?.type === 'input' &&
              Math.abs(message.input.probe.tiltDeg - p.tilt) < 0.01 &&
              (p.rotation === undefined ||
                Math.abs(message.input.probe.rotationDeg - p.rotation) < 0.01)
            )
              p.sent = performance.timeOrigin + performance.now();
            return super.postMessage(message, ...rest);
          }
        };
        const draw = CanvasRenderingContext2D.prototype.drawImage;
        CanvasRenderingContext2D.prototype.drawImage = function (image, ...args) {
          const result = draw.call(this, image, ...args);
          const f = frames.get(image);
          if (f) {
            audit.latest = f;
            if (
              audit.steady &&
              f.caseId === audit.steady.id &&
              f.anatomy === audit.steady.anatomy &&
              Math.abs(f.probe.tiltDeg - audit.steady.tilt) < 0.01
            )
              audit.steady.steps.push(f.stepMs);
            const pending = audit.pending;
            if (
              pending &&
              f.caseId === pending.caseId &&
              f.anatomy === pending.anatomy &&
              Math.abs(f.probe.tiltDeg - pending.tilt) < 0.01 &&
              (pending.rotation === undefined ||
                Math.abs(f.probe.rotationDeg - pending.rotation) < 0.01)
            ) {
              audit.pending = null;
              const drawMs = performance.now() - pending.start;
              requestAnimationFrame((now) => {
                audit.result = {
                  drawMs,
                  nextRafMs: Math.max(drawMs, now - pending.start),
                  ...(pending.sent &&
                    f.stamp && {
                      sendMs: pending.sent - (performance.timeOrigin + pending.start),
                      relayMs: f.stamp.received - pending.sent,
                      queueMs: f.stamp.posted - f.stamp.received - f.stamp.step,
                      renderMs: f.stamp.step,
                      transferMs: f.received - f.stamp.posted,
                      drawAfterReceiveMs:
                        performance.timeOrigin + pending.start + drawMs - f.received,
                    }),
                  frame: f.frame,
                };
              });
            }
          }
          return result;
        };
      });
      await page.goto('http://127.0.0.1:' + server.httpServer.address().port);
      await page.locator('.splash').waitFor({ state: 'detached' });
      const menu = page.getByRole('button', { name: 'Menú', exact: true });
      await menu.click();
      await page.getByRole('menuitemcheckbox', { name: 'Modo desarrollador', exact: true }).click();
      await page.getByRole('menuitemcheckbox', { name: 'Panel Dev', exact: true }).press('Enter');
      await menu.click();
      await page
        .getByRole('region', { name: 'Panel de desarrollador' })
        .getByRole('button', { name: 'webgl2', exact: true })
        .click();
      await menu.click();
      await page.getByRole('menuitemcheckbox', { name: 'Panel Dev', exact: true }).press('Enter');
      await menu.click();
      for (const anatomy of ['analytic', 'rodero']) {
        const anatomical = page
          .getByRole('button', { name: anatomy === 'rodero' ? 'Rodero' : 'Analítico', exact: true })
          .first();
        await anatomical.click();
        for (const id of cases) {
          const data = JSON.parse(
            await readFile(join(auditRoot, version, id, anatomy, view, 'captura.json'), 'utf8'),
          );
          await page.locator('.topbar-case-btn').click();
          await page.getByRole('menuitemradio').filter({ hasText: data.title }).click();
          await page.waitForFunction(
            ({ id, anatomy }) =>
              window.rvAudit.latest?.caseId === id && window.rvAudit.latest?.anatomy === anatomy,
            { id, anatomy },
            { timeout: 30000 },
          );
          await page.getByRole('tab', { name: 'Vistas', exact: true }).first().click();
          await page.locator('button[data-tip="Apical cuatro cámaras"]').first().click();
          await page.waitForFunction(
            ({ ctrl, id, anatomy }) => {
              const f = window.rvAudit.latest;
              return (
                f?.caseId === id &&
                f.anatomy === anatomy &&
                (Math.abs(f.probe.rotationDeg - ctrl.rotationDeg) > 1 ||
                  Math.abs(f.probe.tiltDeg - ctrl.tiltDeg) > 1)
              );
            },
            { ctrl: data.ctrl, id, anatomy },
          );
          const focusButton = page
            .locator(
              view === 'plax'
                ? 'button[data-tip="Paraesternal eje largo"]'
                : 'button[data-tip="Apical enfocada en ventrículo derecho"]',
            )
            .first();
          await focusButton.evaluate(
            (el, { ctrl, id, anatomy }) => {
              el.addEventListener(
                'click',
                () => {
                  window.rvAudit.result = null;
                  window.rvAudit.pending = {
                    tilt: ctrl.tiltDeg,
                    rotation: ctrl.rotationDeg,
                    caseId: id,
                    anatomy,
                    start: performance.now(),
                  };
                },
                { capture: true, once: true },
              );
            },
            { ctrl: data.ctrl, id, anatomy },
          );
          await focusButton.click();
          await page.waitForFunction(() => !!window.rvAudit.result, null, {
            polling: 'raf',
            timeout: 15000,
          });
          presets.push({
            version,
            block: block + 1,
            id,
            anatomy,
            ...(await page.evaluate(() => window.rvAudit.result)),
          });
          const slider = page.getByRole('slider', { name: 'Tilt (abanico)' });
          if (!(await slider.isVisible()))
            await page.getByText('Ajuste manual de sonda', { exact: true }).click();
          await page
            .waitForFunction(
              ({ ctrl, id, anatomy }) => {
                const f = window.rvAudit.latest;
                return (
                  f?.anatomy === anatomy &&
                  f.caseId === id &&
                  Math.abs(f.probe.tiltDeg - ctrl.tiltDeg) < 0.01 &&
                  Math.abs(f.probe.rotationDeg - ctrl.rotationDeg) < 0.01
                );
              },
              { ctrl: data.ctrl, id, anatomy },
              { timeout: 15000 },
            )
            .catch(async (error) => {
              console.error(
                version,
                id,
                anatomy,
                JSON.stringify(await page.evaluate(() => window.rvAudit.latest)),
                'esperada',
                JSON.stringify(data.ctrl),
              );
              throw error;
            });
          await page.evaluate(
            ({ id, anatomy, tilt }) => {
              window.rvAudit.steady = { id, anatomy, tilt, steps: [] };
            },
            { id, anatomy, tilt: data.ctrl.tiltDeg },
          );
          await page.waitForFunction(() => window.rvAudit.steady.steps.length >= 32, null, {
            timeout: 10000,
          });
          const steps = await page.evaluate(() => {
            const s = window.rvAudit.steady.steps;
            window.rvAudit.steady = null;
            return s.slice(0, 32);
          });
          stationary.push({ version, block: block + 1, id, anatomy, steps });
          const zero = Math.round(data.ctrl.tiltDeg);
          // Leave a full manoeuvre for warm-up in each case and anatomy.
          for (let n = -1; n < 4; n++) {
            for (const delta of [4, -4, 0]) {
              const tilt = zero + delta;
              await slider.evaluate(
                (el, { tilt, anatomy, id }) => {
                  const audit = window.rvAudit;
                  audit.result = null;
                  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(
                    el,
                    String(tilt),
                  );
                  audit.pending = { tilt, anatomy, caseId: id, start: performance.now() };
                  el.dispatchEvent(new Event('input', { bubbles: true }));
                },
                { tilt, anatomy, id },
              );
              await page.waitForFunction(() => !!window.rvAudit.result, null, {
                polling: 'raf',
                timeout: 5000,
              });
              const timing = await page.evaluate(() => window.rvAudit.result);
              if (n >= 0) {
                assert(
                  Number.isFinite(timing.queueMs),
                  'Missing timing for the selected probe frame',
                );
                rows.push({ version, block: block + 1, id, anatomy, delta, ...timing });
              }
            }
          }
          console.log(version, id, anatomy, Math.round(rows.at(-1).drawMs) + ' ms');
        }
      }
      await page.close();
    } finally {
      await server.close();
    }
  }
  await writeFile(join(auditRoot, 'latencia-sonda.json'), JSON.stringify(rows, null, 2) + '\n');
  await writeFile(join(auditRoot, 'latencia-cine-estable.json'), JSON.stringify(stationary) + '\n');
  await writeFile(join(auditRoot, 'latencia-preset.json'), JSON.stringify(presets, null, 2) + '\n');
  const p95 = (values) => [...values].sort((a, b) => a - b)[Math.ceil(0.95 * values.length) - 1];
  const summary = [];
  for (const version of new Set(rows.map((r) => r.version))) {
    for (const anatomy of ['analytic', 'rodero']) {
      const moves = rows.filter((r) => r.version === version && r.anatomy === anatomy);
      const steadySteps = stationary
        .filter((r) => r.version === version && r.anatomy === anatomy)
        .flatMap((r) => r.steps);
      const stages = [
        'sendMs',
        'relayMs',
        'queueMs',
        'renderMs',
        'transferMs',
        'drawAfterReceiveMs',
        'drawMs',
      ];
      const p95Ms = Object.fromEntries(
        stages.map((name) => [name, p95(moves.map((r) => r[name]))]),
      );
      summary.push({
        version,
        anatomy,
        movements: moves.length,
        p95Ms,
        stationaryStepP95Ms: p95(steadySteps),
      });
    }
  }
  await writeFile(
    join(auditRoot, 'latencia-resumen.json'),
    JSON.stringify(summary, null, 2) + '\n',
  );
} finally {
  await browser.close();
}
