// Record the same cardiac cycles in both acoustic windows with the cursor centred and offset.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createServer } from 'vite';

const [, , destination, subset] = process.argv;
assert(destination, 'Indica la carpeta de salida');
const anatomy = process.env.EKO_CW_ANATOMY || 'analytic';
assert(['analytic', 'rodero'].includes(anatomy));
const out = resolve(destination);
await mkdir(out, { recursive: true });
const temp = await mkdtemp(join(tmpdir(), 'eko-tsvi-'));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const server = await createServer({
  root: process.env.EKO_SOURCE || process.cwd(),
  cacheDir: join(temp, 'vite'),
  server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
  logLevel: 'error',
  plugins: [
    {
      name: 'verifica-tsvi',
      configureServer(v) {
        v.middlewares.use('/cine-tsvi', (_req, res) => res.end('<title>Cine TSVI</title>'));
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
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/cine-tsvi');
  const catalogue = await page.evaluate(async () => (await import('/src/cases/index.ts')).listCases());
  const rows = [];
  for (const { id, title } of catalogue.filter((c) => !subset || subset.split(',').includes(c.id))) {
    const videos = [];
    for (const window of ['a5c', 'a3c']) {
      let matched = null;
      for (const offset of [0, 14]) {
        const data = await page.evaluate(
          async ({ id, title, window, offset, matched, anatomy }) => {
            const [coreLib, baseLib, cases, gpuLib, spectrum, painter, truthLib] = await Promise.all([
              import('/src/simulator/core/simulatorCore.ts'),
              import('/src/simulator/core/baseInput.ts'),
              import('/src/cases/index.ts'),
              import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
              import('/src/simulator/doppler/spectral/spectrum.ts'),
              import('/scripts/dopplerCineFrame.mjs'),
              import('/src/simulator/hemodynamics/groundTruth.ts'),
            ]);
            const gpuSurface = new OffscreenCanvas(4, 4),
              gpu = gpuLib.createWebgl2Renderer(gpuSurface);
            const gl = gpuSurface.getContext('webgl2');
            const device = gl.getParameter(
              gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
            );
            if (!gpu.renderer || /swiftshader|software|llvmpipe/i.test(device))
              throw Error('Se requiere WebGL2 físico');
            const model = cases.loadCaseById(id);
            const display = { width: 384, height: 288 };
            const input = baseLib.baseInput({
              rendererBackend: 'webgl2',
              quality: 'high',
              anatomy,
              imageFormation: 'lattice',
              display,
              needStructure: true,
            });
            const core = new coreLib.SimulatorCore(model, input, { createGpu: () => gpu });
            const canvas = document.createElement('canvas');
            canvas.width = display.width;
            canvas.height = display.height + 78;
            const ctx = canvas.getContext('2d');
            const frames = [],
              phases = [],
              beats = new Map();
            const theta = (offset * Math.PI) / 180,
              name = window.toUpperCase(),
              frameTimes = [];
            function step(dt = 0.05) {
              for (let i = 0; i < 12; i++) {
                const start = performance.now();
                const frame = core.step(dt);
                if (!frame) continue;
                if (frame.acquisition?.anatomy !== anatomy)
                  throw Error('Anatomía distinta de la solicitada.');
                if (frame.stats.backend !== 'webgl2-procedural')
                  throw Error('Backend de cine: ' + frame.stats.backend);
                frameTimes.push(performance.now() - start);
                return frame;
              }
              throw Error('La adquisición no presentó ningún cuadro.');
            }
            function skip(n) {
              for (let k = 0; k < n; k++) step().bitmap?.close();
            }
            function paint(f, m, caption) {
              painter.paintDopplerFrame(ctx, display, f, m, { name, offset, title, caption });
              phases.push([f.phase, f.timeS, f.frameId]);
              frames.push(canvas.toDataURL('image/jpeg', 0.9).split(',')[1]);
            }
            try {
              if (anatomy === 'rodero') await core.roderoReady();
              skip(3);
              const goal = core.request({ kind: 'lvotSurvey', view: window });
              if (goal?.kind !== 'lvotSurvey') throw Error('Sin posición');
              const aim = goal.aim;
              const base = {
                ...input,
                probe: aim.control,
                gateDepthCm: aim.cwGate.depthCm,
                cursorThetaRad: theta + aim.cwGate.thetaRad,
              };
              core.setInput({
                ...base,
                modality: 'color',
                color: {
                  ...input.color,
                  boxRMinCm: aim.gates[2].depthCm - 2.1,
                  boxRMaxCm: aim.gates[2].depthCm + 2.5,
                  boxThetaMinRad: -0.31,
                  boxThetaMaxRad: 0.31,
                },
              });
              for (let k = 0; k < 18; k++) {
                const f = step();
                if (k % 2 === 0) paint(f, null, 'Color · trayecto del cursor CW');
                else f.bitmap?.close();
              }
              const pw = [],
                pwSettings = [];
              const survey = await import('/src/simulator/measurements/lvotSurvey.ts');
              const sequence =
                survey.lvotSurveySequence?.(aim) ?? aim.gates.map((gate, index) => ({ index, gate }));
              const cavity = [];
              for (const [attempt, { index: i, gate }] of sequence.entries()) {
                const sampleInput = {
                  ...base,
                  probe: aim.pwControl,
                  modality: 'pw',
                  gateDepthCm: gate.depthCm,
                  cursorThetaRad: theta + gate.thetaRad,
                  settings: { ...base.settings, frequencyMHz: 1.5 },
                  spectral: {
                    ...spectrum.spectralDefaultsFor('pw'),
                    gateLengthCm: 0.22,
                    hprf: false,
                    sweepSpeedMmPerS: 25,
                    scaleMps: 1.4,
                    baselineShiftMps: -0.8,
                  },
                };
                core.setInput(sampleInput);
                skip(40);
                const proposed = core.request({ kind: 'autoStripScale', target: 'lvot' })?.setup;
                const settings = matched?.pw[attempt] ?? {
                  scaleMps: proposed?.scaleMps ?? sampleInput.spectral.scaleMps,
                  baselineShiftMps: proposed?.baselineShiftMps ?? sampleInput.spectral.baselineShiftMps,
                };
                pwSettings.push(settings);
                core.setInput({ ...sampleInput, spectral: { ...sampleInput.spectral, ...settings } });
                skip(32);
                let sample;
                for (let k = 0; k < 15; k++) {
                  const f = step();
                  const trace = core.request({ kind: 'autoTraceBeat', outflow: 'lvot' })?.result;
                  const fit = core.request({ kind: 'autoStripScale', target: 'lvot' })?.setup;
                  const aliased = fit?.currentFits === false || trace?.reason === 'aliased';
                  sample = {
                    depthCm: gate.depthCm,
                    speedMps: trace?.ok && !aliased ? trace.vmaxMps : null,
                    aliased,
                  };
                  if (k % 2 === 0)
                    paint(
                      f,
                      null,
                      'PW ' +
                        survey.LVOT_PW_LABELS[i] +
                        ' · ' +
                        (sample.aliased
                          ? 'aliasing'
                          : sample.speedMps === null
                            ? 'sin señal'
                            : sample.speedMps.toFixed(2) + ' m/s'),
                    );
                  else f.bitmap?.close();
                }
                if (i === 0) cavity.push(sample);
                else pw[i] = sample;
              }
              const referenceIndex =
                matched?.referenceIndex ??
                Math.max(
                  0,
                  cavity.findIndex((s) => s.speedMps !== null && !s.aliased),
                );
              pw[0] = cavity[referenceIndex];
              const localised = survey.pwShowsSubvalvularRise(pw);
              const preset = {
                ...spectrum.spectralDefaultsFor('cw'),
                sweepSpeedMmPerS: 25,
                scaleMps: 3,
                baselineShiftMps: -1.4,
              };
              core.setInput({ ...base, modality: 'cw', spectral: preset });
              skip(32);
              const rec = core.request({ kind: 'autoStripScale', target: 'lvot-peak-velocity' });
              const settings =
                matched?.cw ??
                (rec?.kind === 'autoStripScale' && rec.setup
                  ? { scaleMps: rec.setup.scaleMps, baselineShiftMps: rec.setup.baselineShiftMps }
                  : preset);
              core.setInput({ ...base, modality: 'cw', spectral: { ...preset, ...settings } });
              const cycles = model.rhythm.type === 'atrial-fibrillation' ? 5 : 3;
              // Same elapsed time, probe and velocity scale in the aligned and offset pair.
              let last, bestPeak, rawPeak;
              const n = Math.ceil(((cycles + 1.75) * (60 / model.rhythm.heartRateBpm)) / 0.05);
              for (let k = 0; k < n; k++) {
                const f = step();
                const r = core.request({
                  kind: 'autoMeasureStrip',
                  target: 'lvot-peak-velocity',
                  checkScale: true,
                });
                last = r?.kind === 'autoMeasureStrip' ? r.result : null;
                if (last?.ok && localised) {
                  if (!bestPeak || Math.abs(last.vmax.velocityMps) > Math.abs(bestPeak.vmax.velocityMps))
                    bestPeak = last;
                  beats.set(last.beatIndex, Math.abs(last.vmax.velocityMps));
                }
                if (k === n - 1) {
                  const raw = core.request({ kind: 'autoTraceBeat' });
                  rawPeak = raw?.result?.ok ? raw.result.vmaxMps : null;
                }
                if (k >= Math.ceil(60 / model.rhythm.heartRateBpm / 0.05) && (n - 1 - k) % 2 === 0) {
                  const status =
                    last?.ok && localised
                      ? 'Vmáx ' +
                        Math.abs(last.vmax.velocityMps).toFixed(2) +
                        ' m/s · ' +
                        last.vmax.peakGradientMmHg.toFixed(0) +
                        ' mmHg'
                      : last?.reason === 'mixed-lvot'
                        ? last.message.includes('aurícula')
                          ? 'Señal mitral · TSVI no estimable'
                          : 'Pico aórtico · TSVI no estimable'
                        : 'Gradiente dinámico no estimable';
                  paint(f, localised ? last : null, status + '  ·  CW');
                } else f.bitmap?.close();
              }
              const peaks = [...beats.values()].slice(-cycles);
              const truth = truthLib.computeGroundTruth(model).lvot;
              frameTimes.sort((a, b) => a - b);
              return {
                frames,
                row: {
                  id,
                  anatomy,
                  title,
                  window,
                  offset,
                  device,
                  skin: [aim.control.u, aim.control.v],
                  depthCm: aim.cwGate.depthCm,
                  frameP50Ms: frameTimes[Math.floor(frameTimes.length * 0.5)],
                  frameP95Ms: frameTimes[Math.floor(frameTimes.length * 0.95)],
                  settings: { cw: settings, pw: pwSettings, referenceIndex },
                  cavity,
                  pw,
                  localised,
                  phases,
                  peaks,
                  peakMps: bestPeak ? Math.abs(bestPeak.vmax.velocityMps) : null,
                  peakFraction: bestPeak?.peakFraction ?? null,
                  gradientMmHg: bestPeak?.vmax.peakGradientMmHg ?? null,
                  rawPeak: rawPeak ?? null,
                  caliper: bestPeak?.vmax ?? null,
                  beat: bestPeak?.beatIndex ?? null,
                  lastReason:
                    last?.message ??
                    (localised ? null : 'Recorrido PW sin aceleración subaórtica confirmada.'),
                  reference: truth.vmaxMps,
                  referencePressure: truth.peakGradientMmHg,
                  dynamicObstruction: truth.dynamicObstruction,
                  cycles,
                },
              };
            } finally {
              core.dispose();
            }
          },
          { id, title, window, offset, matched, anatomy },
        );
        if (!offset) matched = data.row.settings;
        const stub = id + '-' + window + '-' + offset;
        for (const [index, img] of data.frames.entries())
          await writeFile(
            join(temp, stub + '-' + String(index).padStart(2, '0') + '.jpg'),
            Buffer.from(img, 'base64'),
          );
        videos.push('-framerate', '8', '-i', join(temp, stub + '-%02d.jpg'));
        rows.push(data.row);
        await writeFile(join(out, 'cine-tsvi.json'), JSON.stringify(rows, null, 2));
        console.log(stub, data.row.peakMps, data.row.reference, data.row.peaks.length);
      }
    }
    execFileSync('ffmpeg', [
      '-hide_banner',
      '-loglevel',
      'error',
      '-y',
      ...videos,
      '-filter_complex',
      '[0:v][1:v]hstack=inputs=2[a];[2:v][3:v]hstack=inputs=2[b];[a][b]vstack=inputs=2',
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
    for (const view of ['a5c', 'a3c']) {
      const [aligned, offset] = rows.filter((r) => r.id === id && r.window === view);
      assert.deepEqual(aligned.settings, offset.settings);
      assert.deepEqual(
        aligned.phases,
        offset.phases,
        'Las fases deben coincidir en las dos adquisiciones.',
      );
      assert.equal(
        offset.peaks.length,
        0,
        'Gradiente aceptado con el haz desviado en ' + id + ' ' + view,
      );
      assert.equal(aligned.pw.length, 3);
      if (aligned.dynamicObstruction) {
        assert.ok(
          aligned.peaks.length >= 2 && aligned.peakFraction >= 0.55,
          'Falta cresta reproducible en ' + id + ' ' + view,
        );
        assert.ok(
          Math.abs(aligned.peakMps / aligned.reference - 1) <= 0.1,
          'Error de velocidad >10 % en ' + id,
        );
        assert.ok(
          Math.abs(aligned.gradientMmHg / aligned.referencePressure - 1) <= 0.1,
          'Error de gradiente >10 % en ' + id,
        );
      } else assert.equal(aligned.peaks.length, 0, 'Gradiente espurio en ' + id);
    }
  }
} finally {
  await browser?.close();
  await server.close();
  await rm(temp, { recursive: true, force: true });
}
