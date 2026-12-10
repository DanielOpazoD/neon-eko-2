// Exercise the public one-click PW acquisition, then replay the unchanged probe and sample in live cine.
// Baseline and candidate use the same script. EKO_SOURCE can point at a clean earlier checkout.
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { createServer } from 'vite';
import { listCases } from '../src/cases/index.ts';

const root = process.env.EKO_SOURCE || fileURLToPath(new URL('..', import.meta.url));
const [dest, anatomy, ...ids] = process.argv.slice(2);
if (!dest || !['analytic', 'rodero'].includes(anatomy))
  throw Error('Uso: directorio analytic|rodero [casos]');
const cacheDir = await mkdtemp(join(tmpdir(), 'eko-pw-vite-'));
const server = await createServer({
  root,
  cacheDir,
  logLevel: 'error',
  server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
});
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const negatives = process.env.EKO_PW_NEGATIVE?.split(',') ?? [];
let browser;
try {
  await server.listen();
  const origin = 'http://127.0.0.1:' + server.httpServer.address().port;
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE,
    args: [
      '--use-gl=angle',
      '--use-angle=metal',
      '--disable-software-rasterizer',
      '--disable-background-networking',
    ],
  });
  for (const { id } of listCases().filter((c) => !ids.length || ids.includes(c.id))) {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 850 },
      serviceWorkers: 'block',
    });
    const dir = resolve(dest, anatomy, id);
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.setDefaultTimeout(50000);
    try {
      await mkdir(dir, { recursive: true });
      await page.goto(origin);
      await page.waitForFunction(
        () => window.__echotwin?.useSimStore && document.querySelector('.topbar-case-label'),
        null,
        { timeout: 60000 },
      );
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
            h?.stats.gpu === 'ok' && h.acquisition?.caseId === id && h.acquisition.anatomy === anatomy
          );
        },
        { id, anatomy },
        { timeout: 65000 },
      );
      const startDepth = Number(process.env.EKO_PW_START_DEPTH_CM);
      if (Number.isFinite(startDepth) && startDepth >= 6 && startDepth <= 30) {
        await page.evaluate(
          (cm) => window.__echotwin.useSimStore.getState().setSettings({ depthCm: cm }),
          startDepth,
        );
        await page.waitForFunction(
          (cm) => window.__echotwin.useHudStore.getState().hud?.acquisition?.settings.depthCm === cm,
          startDepth,
        );
      }
      await page.evaluate(async () => {
        const { frameBus } = await import('/src/app/frameBus.ts');
        const request = frameBus.request.bind(frameBus);
        const acquisitions = [];
        window.__pwAudit = acquisitions;
        frameBus.request = async (query) => {
          const response = await request(query);
          if (['autoLvotGate', 'canonicalControl', 'autoStripScale', 'autoTraceBeat'].includes(query.kind)) {
            acquisitions.push({
              query,
              response: query.kind === 'autoTraceBeat' && response?.result?.ok
                ? { kind: query.kind, result: { ok: true, vtiCm: response.result.vtiCm, vmaxMps: response.result.vmaxMps } }
                : response,
              view: window.__echotwin.useHudStore.getState().hud?.view?.bestViewId,
            });
          }
          return response;
        };
      });
      await page.getByRole('tab', { name: 'Medir', exact: true }).first().click();
      await page.locator('[data-auto-action="lvot-vti"]').click();
      await page.waitForFunction(
        () =>
          window.__echotwin.useSimStore
            .getState()
            .measurements.some((m) => m.measurementId === 'lvot-vti') ||
          document.querySelector('.auto-notice-row.err'),
        null,
        { timeout: 65000 },
      );
      await page.locator('.auto-run-bar').waitFor({ state: 'detached' });
      // On refusal the UI may have just returned the probe to the last PW window.
      await page.waitForFunction(() => {
        const s = window.__echotwin.useSimStore.getState();
        const a = window.__echotwin.useHudStore.getState().hud?.acquisition;
        return s.measurements.some((m) => m.measurementId === 'lvot-vti') ||
          (a?.modality === s.modality && Math.abs(a.gateDepthCm - s.gateDepthCm) < 0.01 &&
            Math.abs(a.cursorThetaRad - s.cursorThetaRad) < 0.001 && Math.abs(a.probe.u - s.probe.u) < 0.01);
      });
      const result = await page.evaluate(async () => {
        const { useSimStore, useHudStore } = window.__echotwin;
        const s = useSimStore.getState(),
          h = useHudStore.getState().hud;
        const m = s.measurements.findLast((m) => m.measurementId === 'lvot-vti');
        return {
          trace: m
            ? {
                value: m.value,
                findings: m.technique?.findings,
                sourceView: m.sourceViewId,
                frame: m.frameId,
                vmaxMps: m.derived?.vmaxMps,
                beat: m.beatIndex,
              }
            : null,
          notice: document.querySelector('.auto-notice-row')?.innerText,
          acquisition: m?.acquisition ?? h.acquisition,
          browserGpu: h.stats.gpu,
          acquisitions: window.__pwAudit,
        };
      });
      await writeFile(join(dir, 'adquisicion.json'), JSON.stringify(result, null, 2));
      const data = await page.evaluate(async (original) => {
        const { frameBus } = await import('/src/app/frameBus.ts');
        const { Structure } = await import('/src/simulator/anatomy/tissue.ts');
        const { polarToPixel } = await import('/src/simulator/renderer/scanConvert.ts');
        const { useSimStore } = window.__echotwin;
        const s = useSimStore.getState();
        const saved = s.measurements.findLast((m) => m.measurementId === 'lvot-vti');
        if (saved) {
          if (!s.resumePwSample(saved)) throw Error('No se pudo recuperar la muestra guardada.');
        } else if (s.frozen) s.toggleFreeze();
        const canvas = document.querySelector('canvas[aria-label="Imagen ecográfica simulada"]');
        const copy = document.createElement('canvas');
        copy.width = 840;
        copy.height = 420;
        const ctx = copy.getContext('2d');
        const frames = [],
          rows = [];
        let first = null,
          last = null;
        return await new Promise((resolve, reject) => {
          const timer = setTimeout(() => {
            unsub();
            const actual = window.__echotwin.useHudStore.getState().hud?.acquisition;
            reject(
              Error(
                'Cine insuficiente ' +
                  rows.length +
                  '; profundidad prevista ' +
                  original.gateDepthCm +
                  ', adquirida ' +
                  actual?.gateDepthCm +
                  ', modo ' +
                  actual?.modality,
              ),
            );
          }, 35000);
          const unsub = frameBus.subscribe((f) => {
            const a = f.acquisition;
            if (
              f.frozen ||
              !a ||
              a.caseId !== original.caseId ||
              a.anatomy !== original.anatomy ||
              a.modality !== original.modality ||
              Math.abs(a.gateDepthCm - original.gateDepthCm) > 0.01 ||
              Math.abs(a.cursorThetaRad - original.cursorThetaRad) > 0.001 ||
              Math.abs(a.probe.u - original.probe.u) > 0.01 ||
              f.frameId === last
            )
              return;
            last = f.frameId;
            first ??= f.timeS;
            if (f.stats.gpu !== 'ok') {
              unsub();
              clearTimeout(timer);
              reject(Error('Sin GPU'));
              return;
            }
            const { lines, samples, depthCm, sectorRad } = f.polar;
            const li = Math.max(
              0,
              Math.min(lines - 1, Math.floor((a.cursorThetaRad / sectorRad + 0.5) * lines)),
            );
            const dr = depthCm / samples;
            const at = (cm) =>
              f.structure.length ? f.structure[li * samples + Math.floor(cm / dr)] : null;
            const pw = a.modality === 'pw';
            const map = pw
              ? [
                  at(a.gateDepthCm - a.spectral.gateLengthCm / 2),
                  at(a.gateDepthCm),
                  at(a.gateDepthCm + a.spectral.gateLengthCm / 2),
                ]
              : null;
            const toOutlet = pw
              ? Array.from({ length: Math.ceil(3 / dr) }, (_, i) => i * dr).find((d) =>
                  [Structure.AorticRoot, Structure.AorticValve, Structure.AscendingAorta].includes(
                    at(a.gateDepthCm + d),
                  ),
                )
              : undefined;
            const ej = f.phase >= a.phaseMarks.ejectionStart && f.phase <= a.phaseMarks.ejectionEnd;
            rows.push({
              time: f.timeS,
              rrS: f.rrS,
              phase: f.phase,
              beat: f.beatIndex,
              ejection: ej,
              gate: pw ? f.gate : null,
              polarGate: map,
              outletAlongBeamCm: toOutlet ?? null,
              view: f.view?.bestViewId,
              score: f.view?.score,
              backend: f.stats.backend,
              wallTimeMs: performance.now(),
              renderFrameMs: f.stats.renderFrameMs,
            });
            if (frames.length === 0 || f.timeS - frames.at(-1).time > f.rrS / 18) {
              ctx.fillStyle = '#070a10';
              ctx.fillRect(0, 0, 840, 420);
              const factor = Math.min(640 / canvas.width, 360 / canvas.height),
                w = canvas.width * factor,
                h = canvas.height * factor,
                left = (640 - w) / 2;
              ctx.drawImage(canvas, left, 0, w, h);
              if (pw) {
                ctx.save();
                ctx.translate(left, 0);
                ctx.scale(factor, factor);
                const pt = (d) => polarToPixel(f.sector, d, a.cursorThetaRad);
                const tip = pt(0),
                  end = pt(Math.min(depthCm, a.gateDepthCm + 1.8));
                ctx.strokeStyle = '#6ed4e7';
                ctx.lineWidth = 1.25 / factor;
                ctx.setLineDash([4, 4]);
                ctx.beginPath();
                ctx.moveTo(tip.x, tip.y);
                ctx.lineTo(end.x, end.y);
                ctx.stroke();
                ctx.setLineDash([]);
                for (const sign of [-1, 1]) {
                  const p = pt(a.gateDepthCm + (sign * a.spectral.gateLengthCm) / 2);
                  ctx.beginPath();
                  ctx.moveTo(p.x - 5 / factor, p.y);
                  ctx.lineTo(p.x + 5 / factor, p.y);
                  ctx.stroke();
                }
                ctx.restore();
                const c = pt(a.gateDepthCm),
                  field = 5 * f.sector.pxPerCm;
                ctx.drawImage(canvas, c.x - field / 2, c.y - field / 2, field, field, 635, 55, 200, 200);
                ctx.strokeStyle = '#6ed4e7';
                ctx.setLineDash([3, 4]);
                ctx.beginPath();
                const sx = (f.sector.invertLR ? -1 : 1) * Math.sin(a.cursorThetaRad),
                  sy = Math.cos(a.cursorThetaRad);
                ctx.moveTo(735 - 95 * sx, 155 - 95 * sy);
                ctx.lineTo(735 + 95 * sx, 155 + 95 * sy);
                ctx.stroke();
                ctx.setLineDash([]);
                for (const sign of [-1, 1]) {
                  const d = sign * a.spectral.gateLengthCm * 20;
                  ctx.beginPath();
                  ctx.moveTo(735 + d * sx - 6 * sy, 155 + d * sy + 6 * sx);
                  ctx.lineTo(735 + d * sx + 6 * sy, 155 + d * sy - 6 * sx);
                  ctx.stroke();
                }
                ctx.fillStyle = '#e4edf1';
                ctx.font = '14px system-ui';
                ctx.fillText('Muestra PW · campo de 5 cm', 637, 282);
              }
              ctx.fillStyle = '#ecf2f6';
              ctx.font = '15px system-ui';
              ctx.fillText(
                a.caseId +
                  '  ·  ' +
                  a.anatomy +
                  '  ·  ' +
                  (ej ? 'Eyección' : 'Ciclo') +
                  ' ' +
                  (100 * f.phase).toFixed(0) +
                  ' %',
                12,
                382,
              );
              const angle = f.gate?.pwEjection?.flowAngleDeg ?? f.gate?.flowAngleDeg;
              ctx.fillText(
                pw
                  ? 'PW  ·  ' +
                      (angle == null ? 'sin ángulo' : angle.toFixed(1) + '°') +
                      '  ·  ' +
                      a.gateDepthCm.toFixed(2) +
                      ' cm de profundidad'
                  : 'Sin muestra PW automática',
                12,
                405,
              );
              frames.push({ time: f.timeS, jpeg: copy.toDataURL('image/jpeg', 0.9).split(',')[1] });
            }
            if (f.timeS - first >= 2.05 * f.rrS) {
              clearTimeout(timer);
              unsub();
              resolve({ rows, frames, lvot: Structure.Lvot });
            }
          });
        });
      }, result.acquisition);
      for (const [i, f] of data.frames.entries())
        await writeFile(
          join(dir, 'cine-' + String(i).padStart(3, '0') + '.jpg'),
          Buffer.from(f.jpeg, 'base64'),
        );
      await writeFile(
        join(dir, 'medicion.json'),
        JSON.stringify(
          {
            id,
            anatomy,
            browser: browser.version(),
            ...result,
            errors,
            lvot: data.lvot,
            images: data.frames.map((f) => f.time),
            rows: data.rows,
          },
          null,
          2,
        ),
      );
      execFileSync('ffmpeg', [
        '-loglevel',
        'error',
        '-y',
        '-framerate',
        String((data.frames.length - 1) / (data.frames.at(-1).time - data.frames[0].time)),
        '-i',
        join(dir, 'cine-%03d.jpg'),
        '-pix_fmt',
        'yuv420p',
        '-movflags',
        '+faststart',
        join(dir, 'cine.mp4'),
      ]);
      console.log(
        anatomy,
        id,
        result.trace?.value ?? 'sin VTI',
        result.trace?.findings
          ?.filter((f) => f.level !== 'ok')
          .map((f) => f.message)
          .join(' ') || result.notice,
      );
      if (process.env.EKO_PW_SAM_CONTROL === '1' && id === 'hocm-sam' && result.trace) {
        // Move the acquired physical gate 8 mm toward the obstruction, keeping beam and scale fixed.
        const start = await page.evaluate(() => {
          const s = window.__echotwin.useSimStore.getState(),
            h = window.__echotwin.useHudStore.getState().hud;
          if (s.frozen) s.toggleFreeze();
          s.setCursor(s.cursorThetaRad, s.gateDepthCm + 0.8);
          return { n: s.measurements.length, time: h.timeS, rr: h.rrS, depth: s.gateDepthCm + 0.8 };
        });
        await page.waitForFunction(({ time, rr, depth }) => {
          const f = window.__echotwin.useHudStore.getState().hud;
          return (
            !f?.frozen && f.timeS >= time + 2 * rr && Math.abs(f.acquisition.gateDepthCm - depth) < 0.01
          );
        }, start);
        const fromJet = await page.evaluate(
          () => window.__echotwin.useHudStore.getState().hud.gate?.pwEjection,
        );
        await page.getByRole('button', { name: 'Medir en esta muestra' }).click();
        await page.waitForFunction(
          (n) =>
            document.querySelector('.auto-notice-row.err') ||
            window.__echotwin.useSimStore.getState().measurements.length > n,
          start.n,
        );
        await page.locator('.auto-run-bar').waitFor({ state: 'detached' });
        const resultJet = await page.evaluate((n) => {
          const s = window.__echotwin.useSimStore.getState();
          return {
            saved: s.measurements.length - n,
            depth: s.gateDepthCm,
            theta: s.cursorThetaRad,
            notice: document.querySelector('.auto-notice-row')?.innerText,
          };
        }, start.n);
        await writeFile(
          join(dir, 'control-obstruccion.json'),
          JSON.stringify({ fromJet, ...resultJet }, null, 2),
        );
        if (
          fromJet?.samSite !== 'accelerating' ||
          resultJet.saved !== 0 ||
          Math.abs(resultJet.depth - start.depth) > 0.01 ||
          Math.abs(resultJet.theta - result.acquisition.cursorThetaRad) > 1e-5
        )
          throw Error(
            'El control a 8 mm del PW proximal debe observar el chorro sin guardar un VTI sistémico.',
          );
      }
      if ((negatives.includes('1') || negatives.includes(id)) && result.trace) {
        const n = await page.evaluate(() => {
          const s = window.__echotwin.useSimStore.getState();
          const count = s.measurements.length;
          if (s.frozen) s.toggleFreeze();
          s.setCursor(s.cursorThetaRad, s.gateDepthCm - 2.5);
          return count;
        });
        await page.waitForFunction((original) => {
          const h = window.__echotwin.useHudStore.getState().hud;
          return (
            !h?.frozen &&
            h?.acquisition?.modality === 'pw' &&
            Math.abs(h.acquisition.gateDepthCm - original + 2.5) < 0.01 &&
            h.gate?.structure === 1
          );
        }, result.acquisition.gateDepthCm);
        await page.getByRole('button', { name: 'Medir en esta muestra' }).click();
        await page.waitForFunction(
          (n) =>
            window.__echotwin.useSimStore.getState().measurements.length > n ||
            document.querySelector('.auto-notice-row.err'),
          n,
        );
        await page.locator('.auto-run-bar').waitFor({ state: 'detached' });
        const negative = await page.evaluate((n) => {
          const s = window.__echotwin.useSimStore.getState();
          const m = s.measurements.slice(n).find((x) => x.measurementId === 'lvot-vti');
          return {
            value: m?.value ?? null,
            findings: m?.technique?.findings ?? [],
            notice: document.querySelector('.auto-notice-row')?.innerText,
            actualDepth: s.gateDepthCm,
          };
        }, n);
        if (
          Math.abs(negative.actualDepth - result.acquisition.gateDepthCm + 2.5) > 0.01 ||
          (negative.value !== null && !negative.findings.some((x) => x.level === 'invalid'))
        )
          throw Error('La muestra intracavitaria desplazada se aceptó o se recolocó.');
        await writeFile(join(dir, 'control-intracavitario.json'), JSON.stringify(negative, null, 2));
      }
      if (errors.length) throw Error(errors.join(', '));
    } catch (e) {
      console.error(id, e);
      process.exitCode = 1;
    } finally {
      await page.close();
    }
  }
} finally {
  await browser?.close();
  await server.close();
  await rm(cacheDir, { recursive: true, force: true });
}
