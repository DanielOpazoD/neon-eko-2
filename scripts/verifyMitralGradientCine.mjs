// Record a colour-to-CW acquisition per condition. The two cursor positions share the scanner settings and clock.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createRequire } from 'node:module';
import { createServer } from 'vite';

const [dest, subset] = process.argv.slice(2);
assert(dest, 'Indica la carpeta de salida.');
const reference = JSON.parse(
  await readFile(new URL('./fixtures/mitral-gradient-manual.json', import.meta.url), 'utf8'),
);
const out = resolve(dest);
await mkdir(out, { recursive: true });
const temp = await mkdtemp(join(tmpdir(), 'eko-cine-mitral-'));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const server = await createServer({
  server: { host: '127.0.0.1', port: 0, watch: null, hmr: false },
  logLevel: 'error',
  plugins: [
    {
      name: 'cine-mitral',
      configureServer(vite) {
        vite.middlewares.use('/cine-mitral', (_req, res) => res.end('<title>Cine transmitral</title>'));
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
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/cine-mitral');
  const cases = await page.evaluate(async () => (await import('/src/cases/index.ts')).listCases());
  const rows = [];
  for (const { id, title } of cases.filter((c) => !subset || subset.split(',').includes(c.id))) {
    const windows = ['a4c', 'a3c'];
    if (id === 'aortic-regurgitation-severe') windows.push('aortic-a5c', 'aortic-a3c');
    const tracks = [];
    for (const window of windows) {
      let matched;
      const control = window.startsWith('aortic-');
      for (const offset of control ? [0] : [0, 14]) {
        const data = await page.evaluate(
          async ({ id, title, window, offset, control, matched, colorToCwTimeS }) => {
            const [sim, base, cases, models, views, webgl, spectrum, painter] = await Promise.all([
              import('/src/simulator/core/simulatorCore.ts'),
              import('/src/simulator/core/baseInput.ts'),
              import('/src/cases/index.ts'),
              import('/src/simulator/anatomy/caseModels.ts'),
              import('/src/simulator/windows/viewTargets.ts'),
              import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
              import('/src/simulator/doppler/spectral/spectrum.ts'),
              import('/scripts/dopplerCineFrame.mjs'),
            ]);
            const model = cases.loadCaseById(id),
              { heart, thorax } = models.buildCaseModels(model, models.REST_PATIENT);
            const view = window.replace('aortic-', ''),
              probe = views.canonicalControl(views.getViewTarget(view), heart, thorax);
            const display = { width: 560, height: 448 };
            const input = base.baseInput({
              probe,
              display,
              rendererBackend: 'webgl2',
              quality: 'high',
              needStructure: true,
              anatomy: 'analytic',
              imageFormation: 'lattice',
            });
            const surface = new OffscreenCanvas(4, 4),
              gpu = webgl.createWebgl2Renderer(surface);
            const gl = surface.getContext('webgl2'),
              device = gl.getParameter(
                gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
              );
            if (!gpu.renderer || /software|llvmpipe|swiftshader/i.test(device))
              throw Error('Se requiere WebGL2 físico.');
            const core = new sim.SimulatorCore(model, input, { createGpu: () => gpu });
            const canvas = document.createElement('canvas');
            canvas.width = display.width;
            canvas.height = display.height + 78;
            const ctx = canvas.getContext('2d', { willReadFrequently: true });
            const frames = [],
              phases = [],
              elapsed = [],
              observations = [];
            let snapshot = null,
              reading = null;
            const tickS = 0.05;
            let ticks = 0;
            function advance() {
              ticks++;
              return core.step(tickS);
            }
            function step() {
              for (let attempt = 0; attempt < 10; attempt++) {
                const start = performance.now(),
                  f = advance();
                if (!f) continue;
                if (f.stats.backend !== 'webgl2-procedural')
                  throw Error('Backend de cine ' + f.stats.backend);
                elapsed.push(performance.now() - start);
                return f;
              }
              throw Error('Falta cuadro WebGL2.');
            }
            function skip(n) {
              for (let i = 0; i < n; i++) step().bitmap?.close();
            }
            function paint(f, m, caption, save = false) {
              if (save && m?.ok) {
                // Preserve the native strip BEFORE drawing an automatic edge, for independent reading.
                const roi = document.createElement('canvas');
                roi.width = f.strip.width;
                roi.height = f.strip.height;
                const raw = roi.getContext('2d');
                if (f.bitmap)
                  raw.drawImage(
                    f.bitmap,
                    f.strip.x,
                    f.strip.y,
                    roi.width,
                    roi.height,
                    0,
                    0,
                    roi.width,
                    roi.height,
                  );
                else
                  raw.putImageData(
                    new ImageData(new Uint8ClampedArray(f.rgba), display.width, display.height),
                    -f.strip.x,
                    -f.strip.y,
                  );
                snapshot = roi.toDataURL('image/png').split(',')[1];
                reading = {
                  beat: m.beatIndex,
                  x0: m.x0,
                  dx: m.pixelsPerColumn,
                  n: m.velocitiesMps.length,
                  top: f.strip.topValue,
                  bottom: f.strip.bottomValue,
                  height: roi.height,
                  rrS: m.rrS,
                  secondsPerColumn: f.strip.secondsPerColumn,
                  velocities: m.velocitiesMps,
                  gradient: m.meanGradientMmHg,
                };
              }
              painter.paintDopplerFrame(ctx, display, f, null, {
                name: view.toUpperCase(),
                offset,
                title,
                caption,
              });
              if (m?.ok) {
                ctx.strokeStyle = '#ffe359';
                ctx.lineWidth = 1.25;
                ctx.beginPath();
                m.velocitiesMps.forEach((v, i) => {
                  const x = f.strip.x + m.x0 + i * m.pixelsPerColumn,
                    y =
                      f.strip.y +
                      ((f.strip.topValue - v) * f.strip.height) /
                        (f.strip.topValue - f.strip.bottomValue);
                  if (i) ctx.lineTo(x, y);
                  else ctx.moveTo(x, y);
                });
                ctx.stroke();
              }
              phases.push([f.frameId, f.phase, f.timeS]);
              frames.push(canvas.toDataURL('image/jpeg', 0.89).split(',')[1]);
            }
            try {
              skip(18);
              const requestTarget = (t) =>
                core.request({ kind: 'autoDopplerTarget', target: t })?.result;
              const colourAim = requestTarget(control ? 'av-cw' : 'mitral-cw');
              // A canonical cut can genuinely be contaminated. Record its anatomical line and the rejection.
              const aim = colourAim?.ok ? colourAim : requestTarget('mitral-inflow');
              if (!aim?.ok) throw Error('No se localizó la válvula en ' + id + ' ' + view);
              const angle = aim.thetaRad + (offset * Math.PI) / 180;
              const live = { ...input, cursorThetaRad: angle, gateDepthCm: aim.rCm };
              core.setInput({
                ...live,
                modality: 'color',
                color: {
                  ...input.color,
                  boxRMinCm: aim.rCm - 3,
                  boxRMaxCm: aim.rCm + 2,
                  boxThetaMinRad: aim.thetaRad - 0.13,
                  boxThetaMaxRad: aim.thetaRad + (14 * Math.PI) / 180 + 0.13,
                },
              });
              // The original 42 reference acquisitions switched at exactly this simulated
              // time. A changed colour frame rate must not select a different spectral beat.
              const switchTick = Math.round(colorToCwTimeS / tickS);
              let colorFrames = 0;
              while (ticks < switchTick) {
                const f = advance();
                if (!f) continue;
                if (!(colorFrames++ % 3))
                  paint(f, null, control ? 'Color · chorro aórtico' : 'Color · llenado mitral');
                else f.bitmap?.close();
              }
              const pilot = {
                ...spectrum.spectralDefaultsFor('cw'),
                sweepSpeedMmPerS: 50,
                scaleMps: 4.5,
                baselineShiftMps: 1.25,
              };
              core.setInput({ ...live, modality: 'cw', spectral: pilot });
              skip(38);
              const setup = core.request({
                kind: 'autoStripScale',
                target: 'mitral-mean-gradient',
              })?.setup;
              const settings = matched ?? {
                scaleMps: setup?.scaleMps ?? pilot.scaleMps,
                baselineShiftMps: setup?.baselineShiftMps ?? pilot.baselineShiftMps,
              };
              core.setInput({ ...live, modality: 'cw', spectral: { ...pilot, ...settings } });
              skip(32);
              for (let i = 0; i < 45; i++) {
                const f = step();
                if (i % 2) {
                  f.bitmap?.close();
                  continue;
                }
                const measure = (t) =>
                  core.request({ kind: 'autoMeasureStrip', target: t, checkScale: true })?.result;
                const m = measure('mitral-mean-gradient');
                const pht = control ? measure('mitral-pht') : null,
                  ar = measure('ar-pht');
                observations.push({
                  frame: f.frameId,
                  t: f.timeS,
                  ok: m?.ok,
                  beat: m?.beatIndex,
                  rrS: m?.rrS,
                  gradient: m?.meanGradientMmHg,
                  reason: m?.reason,
                  arBeat: ar?.ok ? ar.beatIndex : undefined,
                  arVmax: ar?.vmax?.velocityMps,
                  arPhtMs: ar?.pht?.phtMs,
                  arAccepted: ar?.ok,
                  arReason: ar?.reason,
                  mitralPhtOk: pht?.ok,
                });
                paint(
                  f,
                  m,
                  m?.ok
                    ? 'Gradiente medio ' +
                        m.meanGradientMmHg.toFixed(1) +
                        ' mmHg · ' +
                        Math.round(60 / m.rrS) +
                        ' lpm'
                    : (m?.message ?? 'Sin tira'),
                  !snapshot && i >= 16,
                );
              }
              elapsed.sort((a, b) => a - b);
              return {
                frames,
                snapshot,
                reading,
                row: {
                  id,
                  title,
                  view,
                  control,
                  offset,
                  thetaDeg: (angle * 180) / Math.PI,
                  depthCm: aim.rCm,
                  colourConfirmed: colourAim?.ok,
                  settings,
                  device,
                  phases,
                  observations,
                  frameP50Ms: elapsed[Math.floor(elapsed.length / 2)],
                  frameP95Ms: elapsed[Math.floor(elapsed.length * 0.95)],
                },
              };
            } finally {
              core.dispose();
            }
          },
          { id, title, window, control, offset, matched, colorToCwTimeS: reference.colorToCwTimeS },
        );
        if (!offset) matched = data.row.settings;
        const name = id + '-' + window + '-' + offset,
          pattern = join(temp, name + '-%02d.jpg');
        for (const [i, frame] of data.frames.entries())
          await writeFile(
            join(temp, name + '-' + String(i).padStart(2, '0') + '.jpg'),
            Buffer.from(frame, 'base64'),
          );
        if (data.snapshot)
          await writeFile(join(out, name + '.png'), Buffer.from(data.snapshot, 'base64'));
        if (!control) tracks.push('-framerate', '10', '-i', pattern);
        else
          execFileSync('ffmpeg', [
            '-loglevel',
            'error',
            '-y',
            '-framerate',
            '10',
            '-i',
            pattern,
            '-pix_fmt',
            'yuv420p',
            '-movflags',
            '+faststart',
            join(out, name + '.mp4'),
          ]);
        const manual = reference.readings.find(
          (r) => r.id === id && r.view === data.row.view && !offset && !control,
        );
        let comparison = null;
        if (manual) {
          const reading = data.reading;
          assert.ok(reading, 'Falta la envolvente esperada de ' + name);
          assert.deepEqual(
            [reading.beat, reading.x0, reading.n],
            [manual.beat, manual.x0, manual.columns],
            'Latido o intervalo distinto en ' + name,
          );
          const values = manual.values;
          assert.equal((values.length - 1) * reference.intervalPercent, 100);
          const mean =
            values.slice(1).reduce((sum, b, i) => {
              const a = values[i];
              return sum + (4 * (a * a + a * b + b * b)) / 3;
            }, 0) /
            (values.length - 1);
          const error = Math.abs(mean - reading.gradient),
            tolerance = Math.max(1, 0.1 * mean);
          assert.ok(error <= tolerance, 'Desacuerdo con el trazado manual en ' + name);
          assert.ok(
            new Set(data.row.observations.filter((o) => o.ok).map((o) => o.beat)).size >= 2,
            'Faltan latidos reproducibles en ' + name,
          );
          comparison = { manualMmHg: mean, absoluteErrorMmHg: error, toleranceMmHg: tolerance };
        } else {
          assert.ok(
            data.row.observations.every((o) => o.ok === false),
            'Medición espuria en ' + name,
          );
          if (!offset)
            assert.ok(
              data.row.observations.some((o) => o.reason === 'aortic-regurgitation'),
              'Sin control positivo de IAo en ' + name,
            );
        }
        rows.push({ ...data.row, reading: data.reading, comparison });
        const obs = data.row.observations;
        if (id === 'mitral-stenosis-severe' && !control) {
          assert(obs.every(o => !o.arAccepted), 'El PHT aórtico aceptó el llenado mitral en ' + name);
        }
        console.log(
          name,
          data.row.colourConfirmed,
          obs.filter((o) => o.ok).length,
          data.reading?.gradient,
          [...new Set(obs.map((o) => o.reason))],
        );
        await writeFile(join(out, 'cine.json'), JSON.stringify(rows, null, 2));
      }
    }
    execFileSync('ffmpeg', [
      '-loglevel',
      'error',
      '-y',
      ...tracks,
      '-filter_complex',
      '[0:v][1:v]hstack[a];[2:v][3:v]hstack[b];[a][b]vstack',
      '-pix_fmt',
      'yuv420p',
      '-c:v',
      'libx264',
      '-crf',
      '17',
      '-movflags',
      '+faststart',
      join(out, id + '.mp4'),
    ]);
    for (const row of rows.filter((r) => r.id === id)) {
      if (row.offset) {
        const centre = rows.find((x) => x.id === id && x.view === row.view && !x.offset && !x.control);
        assert.deepEqual(centre.settings, row.settings);
        assert.deepEqual(centre.phases, row.phases);
      }
      if (row.control) {
        assert(row.observations.every((o) => o.ok === false && o.mitralPhtOk === false));
        assert(
          row.observations.some(
            (o) => Math.abs(o.arVmax ?? 0) > 2.5 && o.reason === 'aortic-regurgitation',
          ),
        );
      }
    }
  }
  if (!subset) {
    assert.equal(rows.filter((r) => !r.control).length, 40);
    assert.equal(rows.filter((r) => r.control).length, 2);
    assert.equal(rows.filter((r) => r.comparison).length, reference.readings.length);
  }
} finally {
  await browser?.close();
  await server.close();
  await rm(temp, { recursive: true, force: true });
}
