// Replay the acquired console probe twice. Only the spectral cursor angle changes.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { listCases } from '../src/cases/index.ts';

const [origin, source, dest, subset = '', models = 'analytic,rodero'] = process.argv.slice(2);
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: ['--enable-webgl', '--use-gl=angle', '--use-angle=metal', '--disable-software-rasterizer'],
});
try {
  const page = await browser.newPage();
  await page.route('**/cine-cw-aortico', (route) =>
    route.fulfill({ contentType: 'text/html', body: '<title>Cine CW</title>' }),
  );
  await page.goto(new URL('/cine-cw-aortico', origin).href);
  for (const { id } of listCases().filter((c) => !subset || subset.split(',').includes(c.id))) {
    for (const anatomy of models.split(',')) {
      const folder = join(dest, id, anatomy);
      await mkdir(folder, { recursive: true });
      const rec = JSON.parse(await readFile(join(source, id, anatomy, 'consola.json'), 'utf8'));
      const runs = [];
      for (const offset of [0, 14]) {
        const data = await page.evaluate(
          async ({ rec, offset }) => {
            const [
              { SimulatorCore },
              { baseInput },
              { loadCaseById },
              { createWebgl2Renderer },
              painter,
              { ecgX },
            ] = await Promise.all([
              import('/src/simulator/core/simulatorCore.ts'),
              import('/src/simulator/core/baseInput.ts'),
              import('/src/cases/index.ts'),
              import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
              import('/scripts/dopplerCineFrame.mjs'),
              import('/src/ui/ecgTrace.ts'),
            ]);
            const display = { width: 640, height: 512 },
              surface = new OffscreenCanvas(4, 4),
              gpu = createWebgl2Renderer(surface);
            const gl = surface.getContext('webgl2'),
              device = gl.getParameter(
                gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
              );
            if (!gpu.renderer || /software|swiftshader|llvmpipe/i.test(device))
              throw Error('Se requiere WebGL2 físico.');
            const input = baseInput({
              display,
              quality: 'high',
              rendererBackend: 'webgl2',
              anatomy: rec.anatomy,
              probe: rec.probe,
              settings: rec.settings,
              patient: rec.patient,
              needStructure: true,
              imageFormation: 'lattice',
            });
            const core = new SimulatorCore(loadCaseById(rec.caseId), input, { createGpu: () => gpu });
            const raw = document.createElement('canvas'),
              movie = document.createElement('canvas');
            raw.width = display.width;
            raw.height = display.height;
            movie.width = display.width;
            movie.height = display.height + 78;
            const ctx = movie.getContext('2d'),
              pixels = raw.getContext('2d'),
              frames = [],
              times = [],
              beats = new Map();
            const audit = rec.auditSites ? await import('/scripts/aorticCwSiteProfile.mjs') : null;
            const profiles = [];
            const modality = rec.auditSites?.modality ?? 'cw';
            try {
              if (rec.anatomy === 'rodero') await core.roderoReady();
              // Start the spectral strip in late diastole of the preceding cycle. Exactly one complete
              // ejection is then eligible when the blinded comparison asks both tracers about beat 1.
              if (audit) {
                if (rec.anatomy !== 'rodero') throw Error('El perfil de tejidos requiere el volumen Rodero');
                let ready = false;
                for (let step = 0; step < 150 && !ready; step++) {
                  const f = core.step(1 / 24);
                  ready = f?.beatIndex === 0 && f.phase >= 0.72;
                  f?.bitmap?.close();
                }
                if (!ready) throw Error('Falta la diástole previa a la adquisición');
              }
              core.setInput({
                ...input,
                modality,
                spectral: rec.spectral,
                gateDepthCm: rec.depth,
                cursorThetaRad: rec.cursor + (offset * Math.PI) / 180,
              });
              let still;
              for (let i = 0; i < 150; i++) {
                const f = core.step(1 / 24);
                if (!f) continue;
                if (f.acquisition?.anatomy !== rec.anatomy || f.stats.backend !== 'webgl2-procedural')
                  throw Error('Backend incorrecto');
                const b = f.beatIndex,
                  start = f.timeS - f.phase * f.rrS;
                beats.set(b, { start, rr: f.rrS, marks: f.acquisition.phaseMarks });
                const marks = f.acquisition.phaseMarks;
                if (audit && b === 1 && f.phase >= marks.ejectionStart && f.phase <= marks.ejectionEnd) {
                  const frame = core.cine.newest;
                  const theta = f.acquisition.cursorThetaRad;
                  if (profiles.at(-1)?.frameId !== frame.frameId) {
                    const sample = audit.sampleNativeOutflow(frame, theta);
                    if (offset === 0 && rec.auditSites.pwGateSteeringDeg) {
                      sample.neighborRays = rec.auditSites.pwGateSteeringDeg.map((deg) => ({
                        deg,
                        profile: audit.sampleNativeOutflow(frame, theta + (deg * Math.PI) / 180).profile,
                      }));
                    }
                    profiles.push(sample);
                  }
                }
                const chosen =
                  b === 1 && f.phase >= Math.max(0.66, f.acquisition.phaseMarks.ejectionEnd + 0.15);
                if (chosen && !still) {
                  if (f.bitmap) pixels.drawImage(f.bitmap, 0, 0);
                  else
                    pixels.putImageData(
                      new ImageData(new Uint8ClampedArray(f.rgba), f.width, f.height),
                      0,
                      0,
                    );
                  const result = core.request({
                    kind: 'autoTraceBeat',
                    outflow: modality === 'cw' ? 'aortic' : undefined,
                  }).result;
                  const unrestricted = audit
                    ? (modality === 'cw' ? core.request({ kind: 'autoTraceBeat' }).result : result)
                    : undefined;
                  if (audit && [result, unrestricted].some((v) => v.ok && v.beatIndex !== b))
                    throw Error('Trazado fuera del latido elegido');
                  const strip = f.strip,
                    beat = result.ok ? result.beatIndex : b,
                    clock = beats.get(beat);
                  if (!clock) throw Error('Falta el reloj del latido');
                  const layout = {
                    x0: 0,
                    width: strip.width,
                    y: 0,
                    height: strip.height,
                    spanS: strip.secondsPerColumn * strip.columns,
                    headS: strip.headTimeS,
                    sweep: { headColumn: strip.headColumn, columns: strip.columns },
                  };
                  const t0 = clock.start + Math.max(0, clock.marks.ejectionStart - 0.055) * clock.rr;
                  const t1 = clock.start + Math.min(0.9, clock.marks.ejectionEnd + 0.08) * clock.rr;
                  const beatImage = document.createElement('canvas');
                  beatImage.width = 360;
                  beatImage.height = strip.height;
                  const beatCtx = beatImage.getContext('2d');
                  const columns = [];
                  for (let col = 0; col < beatImage.width; col++) {
                    const time = t0 + ((t1 - t0) * col) / (beatImage.width - 1),
                      x = Math.floor(ecgX(time, layout));
                    columns.push(x);
                    beatCtx.drawImage(
                      raw,
                      strip.x + x,
                      strip.y,
                      1,
                      strip.height,
                      col,
                      0,
                      1,
                      strip.height,
                    );
                  }
                  still = {
                    strip,
                    beat,
                    startS: t0,
                    endS: t1,
                    columns,
                    frameId: f.frameId,
                    timeS: f.timeS,
                    phase: f.phase,
                    rrS: clock.rr,
                    result,
                    ...(audit && {
                      modality, unrestricted, profiles,
                      bloodSites: audit.bloodSites,
                      sources: modality === 'cw' ? audit.cwSourceColumns(core, b, marks) : undefined,
                      gateDepthCm: f.acquisition.gateDepthCm,
                      marks,
                    }),
                    image: beatImage.toDataURL('image/png').split(',')[1],
                    full: raw.toDataURL('image/png').split(',')[1],
                  };
                }
                if (b === 1 || (b === 0 && f.phase > 0.72)) {
                  if (b === 0) { frames.length = 0; times.length = 0; }
                  painter.paintDopplerFrame(ctx, display, f, null, {
                    name: rec.view.toUpperCase(),
                    offset,
                    title: rec.caseId,
                    caption: rec.auditSites?.caption ?? 'CW aórtico',
                  });
                  frames.push(movie.toDataURL('image/jpeg', 0.84).split(',')[1]);
                  times.push([f.frameId, f.timeS, f.phase]);
                } else f.bitmap?.close();
                if (b > 1 && still)
                  return {
                    device,
                    view: rec.view,
                    thetaRad: f.acquisition.cursorThetaRad,
                    settings: f.acquisition.spectral,
                    offset,
                    cineStartS: beats.get(1).start,
                    cineDurationS: beats.get(1).rr,
                    frames,
                    times,
                    ...still,
                  };
              }
              throw Error('No se completó el latido');
            } finally {
              core.dispose();
              gl.getExtension('WEBGL_lose_context')?.loseContext();
            }
          },
          { rec, offset },
        );
        const { image, full, frames, ...row } = data;
        await writeFile(join(folder, offset + '-latido.png'), Buffer.from(image, 'base64'));
        await writeFile(join(folder, offset + '-sector.png'), Buffer.from(full, 'base64'));
        const temp = await mkdtemp(join(tmpdir(), 'eko-cw-replay-'));
        try {
          // The acquisition cadence varies. Hold each physical frame until its recorded successor.
          const count = Math.round(row.cineDurationS * 24);
          let sample = 0;
          for (let i = 0; i < count; i++) {
            const when = row.cineStartS + i * row.cineDurationS / count;
            while (sample + 1 < frames.length && row.times[sample + 1][1] <= when) sample++;
            await writeFile(join(temp, String(i).padStart(3, '0') + '.jpg'), Buffer.from(frames[sample], 'base64'));
          }
          execFileSync('ffmpeg', [
            '-loglevel',
            'error',
            '-y',
            '-framerate',
            (count / row.cineDurationS).toFixed(6),
            '-i',
            join(temp, '%03d.jpg'),
            '-pix_fmt',
            'yuv420p',
            '-movflags',
            '+faststart',
            join(folder, offset + '-cine.mp4'),
          ]);
        } finally {
          await rm(temp, { recursive: true, force: true });
        }
        await writeFile(join(folder, offset + '-medida.json'), JSON.stringify(row));
        runs.push(row);
      }
      assert.deepEqual(runs[0].times, runs[1].times);
      assert.deepEqual(runs[0].settings, runs[1].settings);
      assert.ok(Math.abs(((runs[1].thetaRad - runs[0].thetaRad) * 180) / Math.PI - 14) < 1e-6);
      console.log(id, anatomy, runs.map((r) => (r.result.ok ? 'medida' : r.result.reason)).join(' / '));
    }
  }
} finally {
  await browser.close();
}
