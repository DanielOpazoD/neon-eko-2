// Replay saved stations with identical input, fixed cardiac time steps and hardware WebGL2.
// Compare hashes of the actual calibrated spectrum columns and the derived beat trace.
import assert from 'node:assert/strict';
import { readFile, writeFile, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createRequire } from 'node:module';
import { createServer } from 'vite';

const [recordings, out, ...ids] = process.argv.slice(2);
assert(recordings && out, 'Uso: directorio-de-cines salida.json [casos]');
const cacheDir = await mkdtemp(join(tmpdir(), 'eko-replay-vite-'));
const server = await createServer({
  cacheDir,
  root: process.env.EKO_SOURCE || process.cwd(),
  logLevel: 'error',
  server: { host: '127.0.0.1', port: 0, watch: null, hmr: false },
  plugins: [
    {
      name: 'pw-replay',
      configureServer(v) {
        v.middlewares.use('/pw-replay', (_, r) => r.end('<title>PW</title>'));
      },
    },
  ],
});
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE,
    args: ['--use-angle=metal', '--use-gl=angle', '--disable-software-rasterizer'],
  });
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/pw-replay');
  const cases = await page.evaluate(async () =>
    (await import('/src/cases/index.ts')).listCases().map((c) => c.id),
  );
  const rows = [];
  for (const anatomy of ['analytic', 'rodero'])
    for (const id of cases.filter((c) => !ids.length || ids.includes(c))) {
      const saved = JSON.parse(await readFile(join(recordings, anatomy, id, 'medicion.json'), 'utf8'));
      assert.equal(saved.acquisition.modality, 'pw');
      const row = await page.evaluate(
        async ({ id, anatomy, acq }) => {
          const [{ SimulatorCore }, { baseInput }, cases, { createWebgl2Renderer }] = await Promise.all([
            import('/src/simulator/core/simulatorCore.ts'),
            import('/src/simulator/core/baseInput.ts'),
            import('/src/cases/index.ts'),
            import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
          ]);
          const canvas = new OffscreenCanvas(4, 4),
            gpu = createWebgl2Renderer(canvas),
            gl = canvas.getContext('webgl2');
          const device = gl.getParameter(
            gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
          );
          if (!gpu.renderer || /swiftshader|software|llvmpipe/i.test(device))
            throw Error('Se requiere WebGL2 físico.');
          const input = baseInput({
            anatomy,
            modality: 'pw',
            rendererBackend: 'webgl2',
            quality: 'high',
            display: { width: 384, height: 288 },
            needStructure: true,
            probe: acq.probe,
            patient: acq.patient,
            settings: acq.settings,
            color: acq.color,
            spectral: acq.spectral,
            cursorThetaRad: acq.cursorThetaRad,
            gateDepthCm: acq.gateDepthCm,
          });
          const core = new SimulatorCore(cases.loadCaseById(id), input, { createGpu: () => gpu });
          try {
            if (anatomy === 'rodero') await core.roderoReady();
            const all = [],
              times = [],
              phases = [],
              seen = new Set();
            for (let k = 0; k < 100; k++) {
              const start = performance.now(),
                f = core.step(0.04);
              if (!f) continue;
              f.bitmap?.close();
              if (f.acquisition?.anatomy !== anatomy || f.stats.backend !== 'webgl2-procedural')
                throw Error('Formación distinta de la solicitada.');
              if (k < 12 || !f.spectrumColumn || seen.has(f.frameId)) continue;
              seen.add(f.frameId);
              times.push(performance.now() - start);
              phases.push(f.phase);
              all.push(...f.spectrumColumn);
            }
            if (all.length === 0 || phases.length < 30) throw Error('Cine espectral incompleto');
            const hash = await crypto.subtle.digest('SHA-256', Float32Array.from(all));
            const trace = core.request({ kind: 'autoTraceBeat', outflow: 'lvot' })?.result;
            const sorted = times.sort((a, b) => a - b);
            return {
              id,
              anatomy,
              device,
              frames: phases.length,
              bins: all.length,
              spectrumSha256: Array.from(new Uint8Array(hash), (n) =>
                n.toString(16).padStart(2, '0'),
              ).join(''),
              trace: trace?.ok
                ? { vtiCm: trace.vtiCm, vmaxMps: trace.vmaxMps }
                : { reason: trace?.reason },
              stepP50Ms: sorted[Math.floor(0.5 * sorted.length)],
              stepP95Ms: sorted[Math.floor(0.95 * sorted.length)],
            };
          } finally {
            core.dispose();
          }
        },
        { id, anatomy, acq: saved.acquisition },
      );
      rows.push(row);
      await writeFile(out, JSON.stringify(rows, null, 2) + '\n');
      console.log(anatomy, id, row.trace.vtiCm ?? row.trace.reason);
    }
} finally {
  await browser?.close();
  await server.close();
  await rm(cacheDir, { recursive: true, force: true });
}
