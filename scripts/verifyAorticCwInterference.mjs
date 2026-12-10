// A separate positive-control mitral beam tests specificity on exactly the same acquired strip.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { writeFile } from 'node:fs/promises';
const [origin, file] = process.argv.slice(2);
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: ['--enable-webgl', '--use-gl=angle', '--use-angle=metal', '--disable-software-rasterizer'],
});
try {
  const page = await browser.newPage();
  await page.route('**/control-mitral', (r) =>
    r.fulfill({ contentType: 'text/html', body: '<title>CW mitral</title>' }),
  );
  await page.goto(new URL('/control-mitral', origin).href);
  const answers = await page.evaluate(async () => {
    const [
      { SimulatorCore },
      { baseInput },
      { loadCaseById },
      { createWebgl2Renderer },
      { spectralDefaultsFor },
    ] = await Promise.all([
      import('/src/simulator/core/simulatorCore.ts'),
      import('/src/simulator/core/baseInput.ts'),
      import('/src/cases/index.ts'),
      import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
      import('/src/simulator/doppler/spectral/spectrum.ts'),
    ]);
    const rows = [];
    for (const caseId of ['mvp-primary-mr', 'hfref-severe-mr'])
      for (const anatomy of ['analytic', 'rodero']) {
        const surface = new OffscreenCanvas(4, 4),
          gpu = createWebgl2Renderer(surface);
        const gl = surface.getContext('webgl2'),
          device = gl.getParameter(
            gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
          );
        if (!gpu.renderer || /software|swiftshader|llvmpipe/i.test(device))
          throw Error('WebGL2 físico requerido');
        const input = baseInput({
          anatomy,
          rendererBackend: 'webgl2',
          quality: 'high',
          display: { width: 480, height: 360 },
          needStructure: true,
        });
        const core = new SimulatorCore(loadCaseById(caseId), input, { createGpu: () => gpu });
        let confirmed;
        try {
          if (anatomy === 'rodero') await core.roderoReady();
          for (const viewId of ['a4c', 'a3c', 'a2c']) {
            const probe = core.request({ kind: 'canonicalControl', viewId, focus: 'mr' }).control;
            for (const steer of [0, -4, 4, -8, 8, -12, 12]) {
              core.setInput({
                ...input,
                probe,
                modality: 'cw',
                cursorThetaRad: (steer * Math.PI) / 180,
                gateDepthCm: 10,
                spectral: { ...spectralDefaultsFor('cw'), scaleMps: 6.5, baselineShiftMps: 0 },
              });
              for (let k = 0; k < 69; k++) core.step(1 / 30)?.bitmap?.close();
              const mitral = core.request({
                kind: 'autoTraceBeat',
                outflow: 'mitral-regurgitation',
              }).result;
              if (!mitral.ok) continue;
              const aortic = core.request({ kind: 'autoTraceBeat', outflow: 'aortic' }).result;
              confirmed = {
                caseId,
                anatomy,
                viewId,
                steer,
                device,
                beat: mitral.beatIndex,
                mitralMps: mitral.vmaxMps,
                aortic: aortic.ok ? 'accepted' : aortic.reason,
              };
              break;
            }
            if (confirmed) break;
          }
        } finally {
          core.dispose();
          gl.getExtension('WEBGL_lose_context')?.loseContext();
        }
        rows.push(confirmed || { caseId, anatomy, aortic: 'no-mitral-control' });
      }
    return rows;
  });
  await writeFile(file, JSON.stringify(answers, null, 2) + '\n');
  console.table(answers.map(({ device, ...row }) => row));
  assert.ok(
    answers.every((row) => row.aortic === 'mixed-jet'),
    'Every positive MR control must be rejected as aortic.',
  );
} finally {
  await browser.close();
}
