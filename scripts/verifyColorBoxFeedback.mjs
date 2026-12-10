import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { resolve, join } from 'node:path';
import { createServer } from 'vite';

const root = process.cwd();
const archive = resolve(process.argv[2] || 'build/color-encuadre');
await mkdir(archive, { recursive: true });
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const server = await createServer({
  root,
  configFile: join(root, 'vite.config.ts'),
  logLevel: 'error',
  server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
  plugins: [
    {
      name: 'revision-color',
      configureServer(v) {
        v.middlewares.use('/revision-sin-interfaz', (_request, response) =>
          response.end('<title>Adquisición emparejada</title>'),
        );
      },
    },
  ],
});
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE,
    args: ['--enable-webgl', '--disable-software-rasterizer', '--use-gl=angle', '--use-angle=metal'],
  });
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/revision-sin-interfaz');
  const result = [];
  const cases = await page.evaluate(async () =>
    (await import('/src/cases/index.ts')).listCases().map((c) => c.id),
  );
  const acquisitions = cases.flatMap((caseId) =>
    ['rodero', 'analytic'].flatMap((anatomy) => [14.8, 15.8].map((limit) => ({ caseId, anatomy, limit }))),
  );
  for (const settings of acquisitions) {
    const series = await page.evaluate(async ({ caseId, anatomy, limit }) => {
      const [
        catalogue,
        { SimulatorCore },
        { baseInput },
        graphics,
        { steerSectorInPlane },
        { colorBoxForView },
        { pixelToPolar },
        { Structure },
      ] = await Promise.all([
        import('/src/cases/index.ts'),
        import('/src/simulator/core/simulatorCore.ts'),
        import('/src/simulator/core/baseInput.ts'),
        import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
        import('/src/simulator/probe/pose.ts'),
        import('/src/simulator/doppler/color/colorDoppler.ts'),
        import('/src/simulator/renderer/scanConvert.ts'),
        import('/src/simulator/anatomy/tissue.ts'),
      ]);
      const c = catalogue.loadCaseById(caseId);
      const display = { width: 540, height: 400 };
      const base = baseInput({
        display,
        modality: 'color',
        anatomy,
        needStructure: true,
        quality: 'high',
        rendererBackend: 'webgl2',
        imageFormation: 'lattice',
      });
      const depth = 18,
        angle = 100;
      base.settings = { ...base.settings, sectorDeg: angle, depthCm: depth };
      base.color = {
        ...base.color,
        ...colorBoxForView('a4c', depth, (angle * Math.PI) / 180),
        boxRMaxCm: limit,
        scaleMps: 0.68,
      };
      const surface = new OffscreenCanvas(4, 4);
      const gpu = graphics.createWebgl2Renderer(surface);
      const gl = surface.getContext('webgl2');
      const device = gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL);
      if (!gpu.renderer || /software|swiftshader|llvmpipe/i.test(device)) throw Error(device);
      const core = new SimulatorCore(c, base, {
        createGpu: () => gpu,
        fetchAsset: async (p) => (await fetch('/' + p)).arrayBuffer(),
      });
      const screen = document.createElement('canvas');
      Object.assign(screen, display);
      const ctx = screen.getContext('2d', { willReadFrequently: true });
      const readings = [];
      const rr = 60 / c.rhythm.heartRateBpm;
      const { colorContactReader, ColorBoxMonitor } = await import('/src/ui/display/colorBoxFeedback.ts');
      const readContacts = colorContactReader(),
        monitor = new ColorBoxMonitor();
      let prevColor = -1,
        map;
      try {
        await core.roderoReady();
        const control = core.request({ kind: 'canonicalControl', viewId: 'a4c' }).control;
        core.setInput({ ...base, probe: steerSectorInPlane(control, -6) });
        await core.roderoReady();
        for (let i = 0; i < 220; i++) {
          const f = core.step(rr / 24);
          if (!f) continue;
          if (
            !f.bitmap ||
            f.stats.present !== 'gpu' ||
            (anatomy === 'rodero' && !f.stats.anatomy.includes('GPU'))
          )
            throw Error(JSON.stringify(f.stats));
          try {
            const received = f.acquisition.color;
            if (
              Math.abs(received.scaleMps - 0.68) > 1e-9 ||
              received.baselineShiftMps !== 0 ||
              received.gainDb !== 0 ||
              received.boxRMaxCm !== limit
            )
              throw Error('Cambió la calibración de color del cuadro recibido ' + JSON.stringify(received));
            const t = f.acquisition.colorTimeS;
            if (i < 40 || t == null || t === prevColor) continue;
            prevColor = t;
            if (!map) {
              map = [];
              const p = f.polar;
              for (let y = 0; y < display.height; y++)
                for (let x = 0; x < display.width; x++) {
                  const { rCm, thetaRad } = pixelToPolar(f.sector, x, y);
                  const l = Math.floor((thetaRad / p.sectorRad + 0.5) * p.lines),
                    r = Math.floor((rCm / p.depthCm) * p.samples);
                  if (l >= 0 && l < p.lines && r >= 0 && r < p.samples && rCm > 10)
                    map.push([y * display.width + x, l * p.samples + r, rCm]);
                }
            }
            ctx.drawImage(f.bitmap, 0, 0);
            const start = performance.now();
            const contacts = readContacts(screen, f.sector, received, f.acquisition.settings.tintMap);
            const notice = monitor.observe(caseId, t, f.rrS, () => contacts);
            const costMs = performance.now() - start;
            const values = ctx.getImageData(0, 0, display.width, display.height).data;
            let colorLa = 0,
              distalLa = 0;
            const colored = new Uint8Array(display.width * display.height);
            for (const [px, polar, rCm] of map) {
              if (f.structure[polar] !== Structure.LaCavity) continue;
              const n = px * 4,
                rgb = [values[n], values[n + 1], values[n + 2]];
              if (Math.max(...rgb) - Math.min(...rgb) < 28) continue;
              colorLa++;
              colored[px] = rCm > 15 ? 2 : 1;
              if (rCm > 15) distalLa++; // Count with a 2 mm margin beyond the original edge.
            }
            // Is the distal signal continuous with the main color region inside the left atrium?
            let largest = 0,
              largestDistal = 0;
            const w = display.width,
              count = colored.length;
            const queue = new Int32Array(count);
            for (let p = 0; p < count; p++) {
              if (!colored[p]) continue;
              let n = 1,
                tail = 0,
                distal = Number(colored[p] === 2);
              queue[0] = p;
              colored[p] = 0;
              while (tail < n) {
                const cur = queue[tail++],
                  x = cur % w,
                  y = Math.floor(cur / w);
                for (let dy = -1; dy <= 1; dy++)
                  for (let dx = -1; dx <= 1; dx++) {
                    const xx = x + dx,
                      yy = y + dy;
                    if (xx < 0 || xx >= w || yy < 0 || yy >= display.height) continue;
                    const at = yy * w + xx,
                      code = colored[at];
                    if (code) {
                      distal += Number(code === 2);
                      queue[n++] = at;
                      colored[at] = 0;
                    }
                  }
              }
              if (n > largest) {
                largest = n;
                largestDistal = distal;
              }
            }
            const marks = f.acquisition.phaseMarks;
            const phaseColor = (((f.phase + (t - f.timeS) / f.rrS) % 1) + 1) % 1;
            const row = {
              id: f.frameId,
              t,
              phase2d: f.phase,
              phaseColor,
              endSystole: marks.endSystole,
              systolic: phaseColor >= marks.ejectionStart && phaseColor <= marks.endSystole,
              colorLa,
              distalLa,
              largest,
              largestDistal,
              contacts,
              notice,
              costMs,
            };
            readings.push(row);
          } finally {
            f.bitmap.close();
          }
        }
      } finally {
        core.dispose();
      }
      return {
        caseId,
        anatomy,
        limit,
        device,
        depth,
        sectorDeg: angle,
        width: display.width,
        height: display.height,
        scaleMps: base.color.scaleMps,
        gainDb: base.color.gainDb,
        baseline: base.color.baselineShiftMps,
        readings,
      };
    }, settings);
    assert(series.readings.length > 4);
    result.push(series);
    console.log(settings, series.readings.filter((r) => r.notice).length);
  }
  for (let i = 0; i < result.length; i += 2) {
    const [initial, wider] = result.slice(i, i + 2);
    assert.deepEqual(
      result[i].readings.map((r) => [r.t, r.phase2d, r.phaseColor]),
      result[i + 1].readings.map((r) => [r.t, r.phase2d, r.phaseColor]),
    );
    const deep = (series) => series.readings.some((r) => r.notice & 1);
    if (initial.caseId === 'normal-excellent-window') assert(!deep(initial) && !deep(wider));
    if (initial.caseId === 'mvp-primary-mr') {
      assert(deep(initial) && !deep(wider));
      assert(wider.readings.some((r) => r.systolic && r.largestDistal > 0));
    }
  }
  await writeFile(join(archive, 'cajas-color.json'), JSON.stringify(result, null, 2) + '\n');
} finally {
  await browser?.close();
  await server.close();
}
