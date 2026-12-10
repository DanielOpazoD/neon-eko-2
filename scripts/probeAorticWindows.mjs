// Explore acquired apical CW rays. For a quantitative A/B comparison, replay the selected probes on a shared clock.
import { createRequire } from 'node:module';
import { readFile, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const [origin, recordFile, output, mode = 'coarse'] = process.argv.slice(2);
assert(['localhost', '127.0.0.1'].includes(new URL(origin).hostname));
assert(['coarse', 'fine'].includes(mode));
const record = JSON.parse(await readFile(recordFile, 'utf8'));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: ['--enable-webgl', '--use-gl=angle', '--use-angle=metal', '--disable-software-rasterizer'],
});
try {
  const page = await browser.newPage();
  await page.route('**/ventanas-cw', (p) =>
    p.fulfill({ contentType: 'text/html', body: '<title>Ventanas aórticas</title>' }),
  );
  await page.goto(new URL('/ventanas-cw', origin).href);
  const runs = [];
  for (const view of ['a5c', 'a3c']) {
    const part = await page.evaluate(
      async ({ rec, view, mode }) => {
        const [
          { SimulatorCore },
          { baseInput },
          { loadCaseById },
          { createWebgl2Renderer },
          { nudgedControl, manipulateProbe },
          { cwSourceColumns },
        ] = await Promise.all([
          import('/src/simulator/core/simulatorCore.ts'),
          import('/src/simulator/core/baseInput.ts'),
          import('/src/cases/index.ts'),
          import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
          import('/src/simulator/probe/pose.ts'),
          import('/scripts/aorticCwSiteProfile.mjs'),
        ]);
        const g = new OffscreenCanvas(4, 4),
          gpu = createWebgl2Renderer(g),
          gl = g.getContext('webgl2');
        const device = gl.getParameter(
          gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
        );
        if (!gpu.renderer || /software|swiftshader|llvmpipe/i.test(device)) throw Error(device);
        const input = baseInput({
          anatomy: rec.anatomy,
          quality: 'high',
          modality: '2d',
          rendererBackend: 'webgl2',
          display: { width: 640, height: 512 },
          settings: rec.settings,
          patient: rec.patient,
          imageFormation: 'lattice',
          needStructure: true,
        });
        const core = new SimulatorCore(loadCaseById(rec.caseId), input, { createGpu: () => gpu });
        const rows = [];
        const advance = (steps) => {
          let last;
          for (let i = 0; i < steps; i++) {
            const frame = core.step(1 / 24);
            if (!frame) continue;
            if (
              frame.stats.backend !== 'webgl2-procedural' ||
              frame.acquisition?.anatomy !== rec.anatomy
            )
              throw Error('Adquisición inesperada');
            frame.bitmap?.close();
            last = frame;
          }
          return last;
        };
        try {
          if (rec.anatomy === 'rodero') await core.roderoReady();
          advance(28);
          for (const focus of mode === 'fine'
            ? ['lvot-pw-intercostal', 'lvot-pw']
            : ['lvot-pw-intercostal', 'lvot-pw', 'canonical']) {
            const canonical = core.request({
              kind: 'canonicalControl',
              viewId: view,
              focus: focus === 'canonical' ? undefined : focus,
            }).control;
            for (const [tilt, rock] of mode === 'fine'
              ? [
                  [-2, 0],
                  [2, 0],
                  [0, -3],
                  [0, 3],
                  [-2, -3],
                  [-2, 3],
                  [2, -3],
                  [2, 3],
                ]
              : (focus === 'lvot-pw-intercostal' ? [0, -4, 4] : [0]).map((tilt) => [tilt, 0])) {
              let probe = tilt ? nudgedControl(canonical, tilt, 0) : canonical;
              if (rock) probe = manipulateProbe(probe, { ...probe, rockDeg: probe.rockDeg + rock });
              core.setInput({ ...input, probe });
              advance(46);
              const target = core.request({
                kind: 'autoDopplerTarget',
                target: 'av-cw',
                ejectionCine: true,
              }).result;
              if (!target.ok) {
                rows.push({ view, focus, tilt, rock, locator: target.reason, probe });
                continue;
              }
              for (const steer of mode === 'fine' ? [0, -1, 1, -2, 2] : [0, -2, 2, -4, 4, 14]) {
                const thetaRad = target.thetaRad + (steer * Math.PI) / 180;
                core.setInput({
                  ...input,
                  probe,
                  modality: 'cw',
                  spectral: rec.spectral,
                  cursorThetaRad: thetaRad,
                  gateDepthCm: target.rCm,
                });
                const frame = advance(66);
                const raw = core.request({ kind: 'autoTraceBeat' }).result;
                const guarded = core.request({ kind: 'autoTraceBeat', outflow: 'aortic' }).result;
                // Even a blank or untraceable strip must be tested for a physical jet on its last complete beat.
                const beat = guarded.ok
                  ? guarded.beatIndex
                  : raw.ok
                    ? raw.beatIndex
                    : frame.beatIndex - 1;
                const ejection = cwSourceColumns(core, beat, frame.acquisition.phaseMarks);
                const peak = ['aorta', 'lvot', 'atrium'].map((site) =>
                  Math.max(0, ...ejection.map((column) => column[site])),
                );
                const ratios = ejection
                  .filter(({ aorta }) => aorta > 0 && aorta >= 0.9 * peak[0])
                  .map(({ aorta, lvot }) => lvot / aorta)
                  .sort((a, b) => a - b);
                const mid = Math.floor(ratios.length / 2);
                const proximalAtCrest = ratios.length
                  ? (ratios[mid] + ratios[Math.floor((ratios.length - 1) / 2)]) / 2
                  : null;
                rows.push({
                  view,
                  focus,
                  tilt,
                  rock,
                  steer,
                  probe,
                  device,
                  thetaRad,
                  depth: target.rCm,
                  angle: target.aorticEjection.angleDeg,
                  autoVmax: guarded.ok ? guarded.vmaxMps : null,
                  autoMean: guarded.ok ? guarded.meanGradientMmHg : null,
                  rawBeat: raw.ok ? raw.beatIndex : null,
                  raw: raw.ok ? raw.vmaxMps : null,
                  mean: raw.ok ? raw.meanGradientMmHg : null,
                  result: guarded.ok ? 'aortic' : guarded.reason,
                  peak,
                  proximalAtCrest,
                  sourceColumns: ejection.length,
                  beat,
                });
              }
            }
          }
        } finally {
          core.dispose();
          gl.getExtension('WEBGL_lose_context')?.loseContext();
        }
        return rows;
      },
      { rec: record, view, mode },
    );
    runs.push(...part);
    await writeFile(output, JSON.stringify(runs, null, 2));
    console.log(view, part.filter((a) => a.sourceColumns > 0).length, 'haces con registro de origen');
  }
  assert(runs.some((a) => a.view === 'a3c') && runs.some((a) => a.view === 'a5c'));
} finally {
  await browser.close();
}
