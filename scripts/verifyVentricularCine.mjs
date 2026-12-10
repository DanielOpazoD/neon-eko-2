// Export a matched three-plane WebGL2 cine and wall-interface errors, on the acquired frames.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createServer } from 'vite';

const out = process.argv[2];
assert(out, 'Especifica un directorio de salida.');
await mkdir(out, { recursive: true });
const temp = await mkdtemp(join(tmpdir(), 'eko-ventriculos-'));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const server = await createServer({
  server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
  logLevel: 'error',
  plugins: [
    {
      name: 'cine-ventricular',
      configureServer(v) {
        v.middlewares.use('/cine-ventricular', (_req, res) => res.end('<title>Cine ventricular</title>'));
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
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/cine-ventricular');
  const catalogue = await page.evaluate(async () => (await import('/src/cases/index.ts')).listCases());
  const rows = [],
    clips = [];
  for (const { id, title } of catalogue.filter((c) => !process.argv[3] || c.id === process.argv[3])) {
    const inputs = [];
    for (const [view, label] of [
      ['a4c', 'VI · A4C'],
      ['a2c', 'VI · A2C'],
      ['rv-focused', 'VD · apical enfocada'],
    ]) {
      const run = await page.evaluate(
        async ({ id, view, label, title }) => {
          const [
            { SimulatorCore },
            { baseInput },
            { loadCaseById },
            { createWebgl2Renderer },
            { extractChamberContour, sectorCmToPixel },
            { wallDistances },
          ] = await Promise.all([
            import('/src/simulator/core/simulatorCore.ts'),
            import('/src/simulator/core/baseInput.ts'),
            import('/src/cases/index.ts'),
            import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
            import('/src/simulator/measurements/autoVolume.ts'),
            import('/scripts/ventricularWallReference.ts'),
          ]);
          const gpuCanvas = new OffscreenCanvas(4, 4),
            gpu = createWebgl2Renderer(gpuCanvas);
          const gl = gpuCanvas.getContext('webgl2');
          const gpuName = gl.getParameter(
            gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
          );
          if (!gpu.renderer || !gpuName || /swiftshader|software|llvmpipe/i.test(gpuName))
            throw Error('WebGL2 físico no disponible');
          const model = loadCaseById(id);
          const display = { width: 432, height: 360 };
          const inp = baseInput({
            quality: 'high',
            modality: '2d',
            anatomy: 'analytic',
            imageFormation: 'lattice',
            rendererBackend: 'webgl2',
            display,
            needStructure: true,
          });
          const core = new SimulatorCore(model, inp, { createGpu: () => gpu });
          const chamber = view === 'rv-focused' ? 'rv' : 'lv',
            frames = [];
          const canvas = document.createElement('canvas');
          canvas.width = display.width;
          canvas.height = display.height + 56;
          const ctx = canvas.getContext('2d', { willReadFrequently: true });
          try {
            const pose = core.request({ kind: 'canonicalControl', viewId: view });
            core.setInput({ ...inp, probe: pose.control });
            for (let k = 0; k < 32; k++) {
              const f = core.step(0.05);
              if (!f.bitmap || f.stats.backend !== 'webgl2-procedural' || f.stats.present !== 'gpu')
                throw Error('Cuadro sin imagen WebGL2');
              ctx.drawImage(f.bitmap, 0, 0);
              f.bitmap.close();
              const ext = extractChamberContour(f.structure, f.polar, chamber);
              const pts = ext?.contourCm.map((p) => sectorCmToPixel(f.sector, p)) ?? [];
              const wall = pts.length ? wallDistances(f.structure, f.polar, f.sector, chamber, pts) : null;
              if (!wall || wall.count < 25) throw Error('Falta la pared de ' + id + '/' + view);
              const audit =
                wall.p95Mm > 1.5 || wall.maxMm > 3
                  ? { polar: f.polar, raw: Array.from(f.structure) }
                  : undefined;
              frames.push({
                image: ctx.getImageData(0, 0, display.width, display.height),
                pts,
                frameId: f.frameId,
                phase: f.phase,
                wall,
                audit,
              });
            }
            const m = core.request({ kind: 'autoChamberVolume', chamber }).result;
            if (!m.ok || m.ed.beatIndex !== m.es.beatIndex) throw Error('Faltan fases pareadas ' + id);
            for (const s of [m.ed, m.es]) {
              const captured = frames.find((f) => f.frameId === s.frameId);
              if (JSON.stringify(captured.pts) !== JSON.stringify(s.contourPx))
                throw Error('El contorno no pertenece al cuadro seleccionado');
            }
            const images = frames.map((f) => {
              ctx.putImageData(f.image, 0, 0);
              const ph = f.frameId === m.ed.frameId ? 'TD' : f.frameId === m.es.frameId ? 'TS' : '';
              ctx.lineWidth = 1.5;
              ctx.strokeStyle = ph === '' ? '#70d7df' : '#ffbd4b';
              ctx.beginPath();
              for (const [i, p] of f.pts.entries()) i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y);
              ctx.stroke();
              ctx.setLineDash([3, 3]);
              ctx.beginPath();
              if (f.pts.length) {
                ctx.moveTo(f.pts.at(-1).x, f.pts.at(-1).y);
                ctx.lineTo(f.pts[0].x, f.pts[0].y);
                ctx.stroke();
              }
              ctx.setLineDash([]);
              ctx.fillStyle = '#111820';
              ctx.fillRect(0, display.height, display.width, 56);
              ctx.font = 'bold 15px sans-serif';
              ctx.fillStyle = '#e5f5f5';
              ctx.fillText(label + '    ' + ph, 12, display.height + 20);
              ctx.font = '13px sans-serif';
              ctx.fillStyle = '#c0c9d1';
              ctx.fillText(title, 12, display.height + 42, display.width - 24);
              return canvas.toDataURL('image/jpeg', 0.91).split(',')[1];
            });
            return {
              gpuName,
              ed: m.ed.frameId,
              es: m.es.frameId,
              images,
              frames: frames.map(({ frameId, phase, wall, audit }) => ({ frameId, phase, wall, ...audit })),
            };
          } finally {
            core.dispose();
            gl.getExtension('WEBGL_lose_context')?.loseContext();
          }
        },
        { id, view, label, title },
      );
      for (const f of run.frames)
        if (f.raw) {
          await writeFile(join(out, id + '-' + view + '-' + f.frameId + '.bin'), Buffer.from(f.raw));
          delete f.raw;
        }
      for (const [k, base64] of run.images.entries())
        await writeFile(
          join(temp, id + '-' + view + '-' + String(k).padStart(2, '0') + '.jpg'),
          Buffer.from(base64, 'base64'),
        );
      inputs.push('-framerate', '12', '-i', join(temp, id + '-' + view + '-%02d.jpg'));
      rows.push({ id, view, gpu: run.gpuName, ed: run.ed, es: run.es, frames: run.frames });
    }
    const clip = join(temp, id + '.mp4');
    execFileSync('ffmpeg', [
      '-v',
      'error',
      '-y',
      ...inputs,
      '-filter_complex',
      'hstack=inputs=3',
      '-c:v',
      'libx264',
      '-crf',
      '17',
      '-pix_fmt',
      'yuv420p',
      clip,
    ]);
    clips.push("file '" + clip + "'");
    await writeFile(join(out, 'cine-webgl2.json'), JSON.stringify(rows) + '\n');
    console.log(id, '3 planos');
  }
  for (const row of rows)
    for (const f of row.frames) {
      assert(
        f.wall.p95Mm <= 1.5 && f.wall.maxMm <= 3,
        [row.id, row.view, f.frameId, JSON.stringify(f.wall)].join(' '),
      );
    }
  await writeFile(join(temp, 'secuencias.txt'), clips.join('\n'));
  execFileSync('ffmpeg', [
    '-v',
    'error',
    '-y',
    '-f',
    'concat',
    '-safe',
    '0',
    '-i',
    join(temp, 'secuencias.txt'),
    '-c',
    'copy',
    '-movflags',
    '+faststart',
    resolve(out, 'cine-ventricular-10-casos.mp4'),
  ]);
} finally {
  await browser?.close();
  await server.close();
  await rm(temp, { recursive: true, force: true });
}
