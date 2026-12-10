// Replays the same case clock on paired duplex/colour consoles and records the spectrum actually received.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createServer } from 'vite';

const [output, source = '.', subset = '', cwView = 'a4c', steer = '0'] = process.argv.slice(2);
const cursorBiasDeg = Number(steer);
assert(['a4c', 'a3c', 'a2c'].includes(cwView));
assert(Number.isFinite(cursorBiasDeg) && Math.abs(cursorBiasDeg) <= 14);
assert(output);
const root = resolve(source),
  out = resolve(output);
const { chromium } = createRequire(import.meta.url)(
  process.env.PLAYWRIGHT_MODULE || 'playwright-core',
);
const cacheDir = await mkdtemp(join(tmpdir(), 'eko-duplex-vite-'));
const server = await createServer({
  cacheDir,
  root,
  configFile: join(root, 'vite.config.ts'),
  logLevel: 'error',
  optimizeDeps: { noDiscovery: true, include: [] },
  server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
  plugins: [
    {
      name: 'valves-duplex',
      configureServer(v) {
        v.middlewares.use('/valves-duplex', (_q, r) => r.end('<title>Duplex</title>'));
      },
    },
  ],
});
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE,
    args: [
      '--enable-webgl',
      '--use-gl=angle',
      '--use-angle=metal',
      '--disable-software-rasterizer',
    ],
  });
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/valves-duplex');
  const cases = await page.evaluate(async () =>
    (await import('/src/cases/index.ts')).listCases().map((x) => x.id),
  );
  for (const id of cases.filter((x) => !subset || subset.split(',').includes(x)))
    for (const anatomy of ['analytic', 'rodero']) {
      const dir = join(out, id, anatomy);
      await mkdir(dir, { recursive: true });
      const result = await page.evaluate(
        async ({ id, anatomy, cwView, cursorBiasDeg }) => {
          const [
            { SimulatorCore },
            { baseInput },
            { loadCaseById },
            { createWebgl2Renderer },
            { spectralDefaultsFor },
            { CwSite },
            { buildScanLut },
          ] = await Promise.all([
            import('/src/simulator/core/simulatorCore.ts'),
            import('/src/simulator/core/baseInput.ts'),
            import('/src/cases/index.ts'),
            import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
            import('/src/simulator/doppler/spectral/spectrum.ts'),
            import('/src/simulator/core/strip/outflowQuality.ts'),
            import('/src/simulator/renderer/scanConvert.ts'),
          ]);
          const model = loadCaseById(id),
            data = [],
            pictures = [];
          const width = 384,
            height = 320,
            dt = 1 / 30;
          const base = baseInput({
            anatomy,
            modality: '2d',
            quality: 'low',
            imageFormation: 'lattice',
            rendererBackend: 'webgl2',
            display: { width, height },
            needStructure: true,
          });
          base.settings = { ...base.settings, depthCm: 19, sectorDeg: 80 };
          const make = (input) => {
            const surface = new OffscreenCanvas(8, 8),
              gpu = createWebgl2Renderer(surface);
            const gl = surface.getContext('webgl2'),
              device = gl.getParameter(
                gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
              );
            if (!gpu.renderer || !/Metal/.test(device))
              throw Error('Se requiere Metal físico: ' + device);
            return {
              core: new SimulatorCore(model, input, {
                createGpu: () => gpu,
                fetchAsset: async (p) => (await fetch('/' + p)).arrayBuffer(),
              }),
              gpu: gpu.renderer,
              device,
            };
          };
          const getFrame = (core) => {
            const f = core.step(dt);
            if (!f) return null;
            if (
              f.stats.backend !== 'webgl2-procedural' ||
              f.stats.gpuLive !== 'ok' ||
              (anatomy === 'rodero' && !f.stats.anatomy.includes('GPU'))
            )
              throw Error(
                'Fallo en adquisición ' +
                  JSON.stringify({ anatomy, stats: f?.stats, time: f?.timeS }),
              );
            return f;
          };
          const release = (core, f) => {
            if (!f) return;
            f.bitmap?.close();
            if (f.rgba?.byteLength) core.recycle(f.rgba);
          };
          const canvas = document.createElement('canvas');
          canvas.width = width;
          canvas.height = height;
          const ctx = canvas.getContext('2d', { willReadFrequently: true });
          const modes = ['cuello', 'desviado14'];
          if (id === 'normal-excellent-window') modes.push('pw-tsvi', 'pw-ventricular');
          if (
            ['normal-excellent-window', 'mvp-primary-mr', 'hfref-severe-mr', 'hocm-sam'].includes(
              id,
            )
          )
            modes.push('ganancia', 'nyquist');
          for (const name of modes) {
            const pw = name.startsWith('pw-'),
              mod = pw ? 'pw' : 'cw',
              scl = name === 'nyquist' ? 0.92 : 0.68,
              gain = name === 'ganancia' ? 3 : 0;
            const col = {
              ...base.color,
              scaleMps: scl,
              gainDb: gain,
              boxThetaMinRad: -0.37,
              boxThetaMaxRad: 0.37,
              boxRMinCm: 3,
              boxRMaxCm: 18,
            };
            const [a, b] = [make(base), make(base)];
            try {
              if (anatomy === 'rodero')
                await Promise.all([a.core.roderoReady(), b.core.roderoReady()]);
              let probe = a.core.request({
                kind: 'canonicalControl',
                viewId: pw ? 'a5c' : cwView,
                focus: pw ? undefined : 'mr',
              }).control;
              for (const v of [a, b]) v.core.setInput({ ...base, probe });
              for (let k = 0; k < 35; k++)
                for (const v of [a, b]) release(v.core, getFrame(v.core));
              let target = pw
                ? a.core.request({ kind: 'autoLvotGate' }).result
                : { ok: true, thetaRad: 0, rCm: 10 };
              let station = 'central';
              if (pw && !target.ok) {
                const { nudgedControl } = await import('/src/simulator/probe/pose.ts');
                const start = probe;
                const a3c = a.core.request({ kind: 'canonicalControl', viewId: 'a3c' }).control;
                for (const [label, pos] of [
                  ['A5C -4.25', nudgedControl(start, -4.25, 0)],
                  ['A5C +4', nudgedControl(start, 4, 0)],
                  ['A3C', a3c],
                ]) {
                  probe = pos;
                  station = label;
                  for (const v of [a, b]) v.core.setInput({ ...base, probe });
                  for (let k = 0; k < 35; k++)
                    for (const v of [a, b]) release(v.core, getFrame(v.core));
                  target = a.core.request({ kind: 'autoLvotGate' }).result;
                  if (target.ok) break;
                }
              }
              if (!target.ok) {
                data.push({ name, target });
                continue;
              }
              const angle =
                target.thetaRad +
                ((pw ? 0 : cursorBiasDeg + (name === 'desviado14' ? 14 : 0)) * Math.PI) / 180;
              const depth = target.rCm - (name === 'pw-ventricular' ? 1.8 : 0);
              a.core.setInput({
                ...base,
                probe,
                modality: mod,
                cursorThetaRad: angle,
                gateDepthCm: depth,
                spectral: {
                  ...spectralDefaultsFor(mod),
                  scaleMps: pw ? 1.8 : 6.5,
                  baselineShiftMps: pw ? -0.25 : 0,
                  gainDb: 0,
                },
              });
              b.core.setInput({ ...base, probe, modality: 'color', color: col });
              const frames = [],
                seen = new Set();
              let last, lut;
              for (let k = 0; k < 131; k++) {
                const sf = getFrame(a.core),
                  f = getFrame(b.core);
                if (sf) {
                  release(a.core, last);
                  last = sf;
                }
                if (!f || !last) {
                  release(b.core, f);
                  continue;
                }
                // The two acquisition cadences differ. Pair the colour frame to a timed CW/PW column of the same beat below.
                if (k >= 70 && !seen.has(f.frameId)) {
                  seen.add(f.frameId);
                  ctx.drawImage(f.bitmap, 0, 0);
                  const rgba = ctx.getImageData(0, 0, width, height).data;
                  lut ??= buildScanLut(f.polar, f.sector);
                  const gray = b.gpu.present({
                    lut,
                    width,
                    height,
                    color: null,
                    tintMap: base.settings.tintMap,
                  });
                  if (!gray) throw Error('Ausencia de 2D apareado');
                  // Count only chromatic pixels well inside the sector; current tissue and blood are acquired simultaneously.
                  let coloured = 0,
                    la = 0,
                    wall = 0,
                    body = 0;
                  for (let j = 0; j < width * height; j++) {
                    const y = Math.floor(j / width),
                      x = j % width,
                      sy = (y - f.sector.apexY) / f.sector.pxPerCm;
                    if (sy < 2) continue;
                    const sx =
                      ((x - f.sector.apexX) / f.sector.pxPerCm) * (f.sector.invertLR ? -1 : 1);
                    const line = Math.floor(
                      (Math.atan2(sx, sy) / f.polar.sectorRad + 0.5) * f.polar.lines,
                    );
                    const sample = Math.floor(
                      (Math.hypot(sx, sy) / f.polar.depthCm) * f.polar.samples,
                    );
                    if (
                      line < 0 ||
                      line >= f.polar.lines ||
                      sample < 0 ||
                      sample >= f.polar.samples
                    )
                      continue;
                    const ix = line * f.polar.samples + sample,
                      label = f.structure[ix];
                    const r = rgba[4 * j],
                      g = rgba[4 * j + 1],
                      bl = rgba[4 * j + 2];
                    if (label === 9) body++;
                    if (Math.max(r, g, bl) - Math.min(r, g, bl) > 50) {
                      coloured++;
                      if (label === 9) la++;
                      if (
                        [2, 3, 4, 5, 6, 8, 10, 12].includes(label) &&
                        line > 1 &&
                        line < f.polar.lines - 2 &&
                        sample > 1 &&
                        sample < f.polar.samples - 2 &&
                        [ix - 2, ix + 2, ix - 2 * f.polar.samples, ix + 2 * f.polar.samples].every(
                          (k) => f.structure[k] === label,
                        )
                      )
                        wall++;
                    }
                  }
                  if (
                    name === 'cuello' &&
                    [
                      'hfref-severe-mr',
                      'mvp-primary-mr',
                      'hocm-sam',
                      'normal-excellent-window',
                    ].includes(id) &&
                    pictures.length < 12 &&
                    k % 2 === 0
                  ) {
                    const color = canvas.toDataURL('image/jpeg', 0.92).split(',')[1];
                    ctx.drawImage(gray, 0, 0);
                    pictures.push({
                      time: f.timeS,
                      phase: f.phase,
                      color,
                      gray: canvas.toDataURL('image/jpeg', 0.92).split(',')[1],
                    });
                  }
                  gray.close();
                  frames.push({
                    id: f.frameId,
                    time: f.timeS,
                    colorTime: f.acquisition.colorTimeS,
                    beat: f.beatIndex,
                    phase: f.phase,
                    coloured,
                    la,
                    wall,
                    body,
                    gate: last.gate?.structure,
                  });
                }
                release(b.core, f);
              }
              const ring = a.core.spectralStrip,
                origins = a.core.strips.cwOrigins;
              const trace = a.core.request({
                kind: 'autoTraceBeat',
                window: pw ? 'ejection' : 'holosystolic',
                outflow: pw ? 'lvot' : 'mitral-regurgitation',
              }).result;
              // Exercise the console's two-point automatic VTI tool on the measured interval.
              const reference = trace.ok
                ? trace
                : a.core.request({
                    kind: 'autoTraceBeat',
                    window: pw ? 'ejection' : 'holosystolic',
                  }).result;
              let selected = null;
              if (reference.ok) {
                const result = a.core.request({
                  kind: 'autoTrace',
                  outflow: pw ? 'lvot' : 'mitral-regurgitation',
                  x0: Math.floor(reference.x0),
                  x1: Math.floor(
                    reference.x0 + (reference.velocitiesMps.length - 1) * reference.pixelsPerColumn,
                  ),
                });
                selected = {
                  ok: !result.failure && result.velocitiesMps.length > 1,
                  reason: result.failure?.reason,
                };
              }
              const marks = last.acquisition.phaseMarks,
                columns = [];
              for (let i = 0; i < ring.cols; i++)
                if (ring.sampleTimeS[i] > 0) {
                  const o = origins[i];
                  columns.push({
                    time: ring.sampleTimeS[i],
                    beat: ring.beatIndex[i],
                    phase: ring.phase[i],
                    atrial: o ? Math.max(o[CwSite.LeftAtrium], o[CwSite.LeftAtrium + 1]) : null,
                    aorta: o ? Math.max(o[CwSite.Aorta], o[CwSite.Aorta + 1]) : null,
                  });
                }
              for (const f of frames) {
                const matches = columns.filter((x) => x.beat === f.beat);
                const at = Number.isFinite(f.colorTime) ? f.colorTime : f.time;
                const closest = matches.reduce(
                  (v, x) => (!v || Math.abs(x.time - at) < Math.abs(v.time - at) ? x : v),
                  null,
                );
                f.column = closest && Math.abs(closest.time - at) < 0.025 ? closest : null;
              }
              if (!frames.some((f) => f.column))
                throw Error(
                  'No hay coincidencias de latido y reloj ' +
                    JSON.stringify([frames[0], columns.at(-1)]),
                );
              let stripPng = null;
              if (name === 'cuello' && pictures.length && last.rgba?.length) {
                const image = ctx.createImageData(width, height);
                image.data.set(last.rgba);
                ctx.putImageData(image, 0, 0);
                stripPng = canvas.toDataURL('image/png').split(',')[1];
              }
              data.push({
                name,
                device: a.device,
                station,
                target,
                angle,
                depth,
                nyquist: scl,
                colorGain: gain,
                marks,
                frames,
                columns,
                selected,
                trace: trace.ok
                  ? { ok: true, vmax: trace.vmaxMps, vti: trace.vtiCm, beat: trace.beatIndex }
                  : trace,
                stripPng,
              });
              release(a.core, last);
            } finally {
              a.core.dispose();
              b.core.dispose();
            }
          }
          return { id, anatomy, cwView, cursorBiasDeg, data, pictures };
        },
        { id, anatomy, cwView, cursorBiasDeg },
      );
      for (const [i, v] of result.pictures.entries())
        for (const key of ['gray', 'color']) {
          await writeFile(join(dir, key + '-' + i + '.jpg'), Buffer.from(v[key], 'base64'));
          delete v[key];
        }
      for (const row of result.data)
        if (row.stripPng) {
          await writeFile(join(dir, row.name + '.png'), Buffer.from(row.stripPng, 'base64'));
          delete row.stripPng;
        }
      await writeFile(join(dir, 'duplex.json'), JSON.stringify(result));
      console.log(id, anatomy, result.data.length);
    }
} finally {
  await browser?.close();
  await server.close();
  await rm(cacheDir, { recursive: true, force: true });
}
