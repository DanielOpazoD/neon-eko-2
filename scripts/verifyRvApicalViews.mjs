// Verify the live view recognizer at the focused RV and at its neighbouring apical presets.
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { createServer } from 'vite';
const [source, output, mode] = process.argv.slice(2);
assert(source && output, 'Indica la raíz del simulador y el archivo JSON de salida.');
assert(mode === undefined || mode === '--a4c-console');
const server = await createServer({
  root: resolve(source),
  configFile: resolve(source, 'vite.config.ts'),
  logLevel: 'error',
  server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
});
const { chromium } = createRequire(import.meta.url)(
  process.env.PLAYWRIGHT_MODULE || 'playwright-core',
);
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE,
    args: [
      '--enable-webgl',
      '--disable-software-rasterizer',
      '--use-gl=angle',
      '--use-angle=metal',
    ],
  });
  const page = await browser.newPage();
  await page.route('**/audit-vistas', (route) =>
    route.fulfill({ contentType: 'text/html', body: '<title>Reconocimiento de vistas</title>' }),
  );
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/audit-vistas');
  const rows = await page.evaluate(async consoleFour => {
    const [
      { listCases, loadCaseById },
      { SimulatorCore },
      { baseInput },
      { REST_PATIENT },
      { createWebgl2Renderer },
      { nudgedControl, steerSectorInPlane },
    ] = await Promise.all([
      import('/src/cases/index.ts'),
      import('/src/simulator/core/simulatorCore.ts'),
      import('/src/simulator/core/baseInput.ts'),
      import('/src/simulator/anatomy/caseModels.ts'),
      import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
      import('/src/simulator/probe/pose.ts'),
    ]);
    const out = [];
    for (const { id } of listCases())
      for (const anatomy of ['analytic', 'rodero']) {
        const model = loadCaseById(id);
        const input = baseInput({
          display: { width: 512, height: 424 },
          patient: REST_PATIENT,
          quality: 'high',
          needStructure: true,
          modality: '2d',
          anatomy,
          imageFormation: 'lattice',
          rendererBackend: 'webgl2',
        });
        input.settings = { ...input.settings, depthCm: consoleFour ? 18 : 20, sectorDeg: consoleFour ? 100 : 80 };
        const surface = new OffscreenCanvas(4, 4);
        const gpu = createWebgl2Renderer(surface);
        const gl = surface.getContext('webgl2');
        const dev = gl.getParameter(
          gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
        );
        if (!gpu.renderer || /swiftshader|software|llvmpipe/i.test(dev))
          throw Error('Se necesita WebGL2 físico');
        const core = new SimulatorCore(model, input, {
          createGpu: () => gpu,
          fetchAsset: async (p) => (await fetch('/' + p)).arrayBuffer(),
        });
        try {
          if (anatomy === 'rodero') await core.roderoReady();
          for (const view of consoleFour ? ['a4c'] : ['rv-focused', 'a4c', 'a5c', 'a3c', 'a2c']) {
            const preset = core.request({ kind: 'canonicalControl', viewId: view }).control;
            const ctrl = consoleFour ? steerSectorInPlane(preset, -6) : preset;
            for (const angle of view === 'rv-focused' || consoleFour ? [0, 4, -4, 0] : [0]) {
              const probe = angle ? nudgedControl(ctrl, angle, 0) : ctrl;
              core.setInput({ ...input, probe });
              let previous = null;
              for (let n = 0; n < 23; n++) {
                const f = core.step(1 / 15);
                if (
                  !f?.bitmap ||
                  f.stats.present !== 'gpu' ||
                  (anatomy === 'rodero' && !f.stats.anatomy.includes('GPU'))
                )
                  throw Error('Fallo WebGL2');
                f.bitmap.close();
                const q = core.lastView;
                if (n > 4 && q !== previous) {
                  const labels = f.structure;
                  const count = (t) => labels.reduce((a, k) => a + Number(k === t), 0);
                  out.push({
                    id,
                    anatomy,
                    view,
                    angle,
                    phase: f.phase,
                    best: q.bestViewId,
                    score: q.score,
                    ranking: q.perView,
                    lvot: count(18),
                    av: count(15),
                    root: count(17),
                  });
                }
                previous = q;
              }
            }
          }
        } finally {
          core.dispose();
        }
      }
    return out;
  }, mode === '--a4c-console');
  await writeFile(output, JSON.stringify(rows));
  assert.equal(new Set(rows.map((r) => r.id)).size, 10);
  for (const row of rows.filter((r) => r.angle === 0)) {
    assert.equal(row.best, row.view, [row.id, row.anatomy, row.view, row.phase].join(' / '));
  }
  for (const row of rows.filter((r) => r.view === 'rv-focused')) {
    assert.ok(['rv-focused', 'a5c', null].includes(row.best));
    if (row.best === null) {
      assert.ok(row.score < 50 && row.ranking[0].score === row.ranking[1].score);
    }
  }
  const mixed = rows.filter(
    (r) =>
      r.id === 'mitral-stenosis-severe' &&
      r.anatomy === 'analytic' &&
      r.view === 'rv-focused' &&
      r.angle === 4,
  );
  if (!mode) assert(mixed.length && mixed.every((r) => r.best === 'a5c' && r.lvot > 0 && r.av > 0));
  console.log(rows.length + ' actualizaciones de reconocimiento');
} finally {
  await browser?.close();
  await server.close();
}
