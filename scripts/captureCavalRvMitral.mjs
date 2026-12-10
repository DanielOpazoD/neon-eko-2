// Acquire displayed B-mode and colour cines, simultaneous tissue labels and the console's IVC measurements.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { mkdir, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { createServer } from 'vite';
const [
  destination,
  source = '.',
  groups = 'cava,vd,mitral',
  subset = '',
  models = 'analytic,rodero',
] = process.argv.slice(2);
assert(destination);
const out = resolve(destination),
  root = resolve(source);
const { chromium } = createRequire(import.meta.url)(
  process.env.PLAYWRIGHT_MODULE || 'playwright-core',
);
const server = await createServer({
  root,
  configFile: join(root, 'vite.config.ts'),
  logLevel: 'error',
  server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
  plugins: [
    {
      name: 'cava-vd-mitral',
      configureServer(v) {
        v.middlewares.use('/revision-cine', (_q, r) => r.end('<title>Revisión en cine</title>'));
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
      '--disable-software-rasterizer',
      '--use-gl=angle',
      '--use-angle=metal',
    ],
  });
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/revision-cine');
  const cases = await page.evaluate(async () => (await import('/src/cases/index.ts')).listCases());
  for (const { id } of cases.filter((c) => !subset || subset.split(',').includes(c.id)))
    for (const anatomy of models.split(','))
      for (const group of groups.split(',')) {
        const views =
          group === 'cava'
            ? ['subcostal-ivc']
            : group === 'vd'
              ? ['rv-focused', 'subcostal-4c', 'psax-pm']
              : ['plax', 'a4c', 'a3c'];
        for (const view of views) {
          const dir = join(out, id, anatomy, group, view);
          const data = await page.evaluate(
            async ({ id, anatomy, group, view }) => {
              const [cat, sim, base, models, fg, pose, ivc, scan] = await Promise.all([
                import('/src/cases/index.ts'),
                import('/src/simulator/core/simulatorCore.ts'),
                import('/src/simulator/core/baseInput.ts'),
                import('/src/simulator/anatomy/caseModels.ts'),
                import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
                import('/src/simulator/probe/pose.ts'),
                import('/src/simulator/measurements/autoIvc.ts'),
                import('/src/simulator/renderer/scanConvert.ts'),
              ]);
              const c = cat.loadCaseById(id),
                display = { width: 400, height: 336 },
                canvas = document.createElement('canvas');
              Object.assign(canvas, display);
              const ctx = canvas.getContext('2d', { willReadFrequently: true });
              const input = base.baseInput({
                display,
                patient: {
                  ...models.REST_PATIENT,
                  position: group === 'cava' ? 'subcostal-supine' : 'left-lateral',
                },
                modality: '2d',
                anatomy,
                needStructure: true,
                quality: 'high',
                rendererBackend: 'webgl2',
                imageFormation: 'lattice',
              });
              input.settings = {
                ...input.settings,
                depthCm: group === 'cava' || view === 'plax' || view === 'psax-pm' ? 16 : 19,
                sectorDeg: 80,
              };
              input.color = {
                ...input.color,
                boxThetaMinRad: -0.28,
                boxThetaMaxRad: 0.28,
                boxRMinCm: 3,
                boxRMaxCm: input.settings.depthCm,
                scaleMps: 0.68,
              };
              const b64 = (arr) => {
                let s = '';
                for (let off = 0; off < arr.length; off += 12000)
                  s += String.fromCharCode(...arr.subarray(off, off + 12000));
                return btoa(s);
              };
              let device, ctrl, spec, sector, backend;
              const frames = [],
                pairedColor = [],
                measures = [],
                rr = 60 / c.rhythm.heartRateBpm;
              for (const modality of group === 'mitral' ? ['color'] : ['2d']) {
                const surface = new OffscreenCanvas(4, 4),
                  gpu = fg.createWebgl2Renderer(surface),
                  gl = surface.getContext('webgl2');
                device = gl.getParameter(
                  gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
                );
                if (!gpu.renderer || /software|swiftshader|llvmpipe/i.test(device))
                  throw Error('WebGL2 físico requerido');
                const core = new sim.SimulatorCore(
                  c,
                  { ...input, modality },
                  {
                    createGpu: () => gpu,
                    fetchAsset: async (p) => (await fetch('/' + p)).arrayBuffer(),
                  },
                );
                try {
                  if (anatomy === 'rodero') await core.roderoReady();
                  ctrl = core.request({
                    kind: 'canonicalControl',
                    viewId: view,
                    focus: group === 'mitral' ? 'mr' : undefined,
                  }).control;
                  const series =
                    group === 'cava'
                      ? [
                          ['expiration', 0],
                          ['inspiration', 0],
                          ['expiration', 14],
                          ['inspiration', 14],
                          ['free-breathing', 0],
                        ]
                      : [
                          ['expiration', 0],
                          ...(group === 'vd' && view === 'psax-pm'
                            ? [
                                ['expiration', 10],
                                ['expiration', -10],
                              ]
                            : []),
                        ];
                  for (const [resp, tilt] of series) {
                    const probe = tilt ? pose.nudgedControl(ctrl, tilt, 0) : ctrl;
                    core.setInput({
                      ...input,
                      modality,
                      probe,
                      patient: { ...input.patient, respiration: resp },
                    });
                    if (anatomy === 'rodero') await core.roderoReady();
                    const steps =
                      group === 'mitral'
                        ? 480
                        : resp === 'free-breathing'
                          ? Math.ceil((6 * 24) / rr)
                          : group === 'vd'
                            ? 74
                            : 36;
                    let lut;
                    for (let i = 0; i < steps; i++) {
                      const f = core.step(rr / 24);
                      if (!f) continue;
                      if (
                        !f.bitmap ||
                        f.stats.present !== 'gpu' ||
                        f.stats.backend !== 'webgl2-procedural' ||
                        (anatomy === 'rodero' && !f.stats.anatomy.includes('GPU'))
                      )
                        throw Error('Adquisición inesperada ' + JSON.stringify(f.stats));
                      if (i >= 10 && (group !== 'cava' || i % 4 === 0)) {
                        ctx.drawImage(f.bitmap, 0, 0);
                        spec = f.polar;
                        sector = f.sector;
                        backend = f.stats.anatomy;
                        const geom = {
                          phase: f.phase,
                          time: f.timeS,
                          rrS: f.rrS,
                          colorTime: f.acquisition.colorTimeS,
                          ann: f.acquisition.phaseMarks,
                          resp,
                          tilt,
                          modality,
                          beam: f.probeBeam,
                        };
                        const ca =
                          group === 'cava' ? core.request({ kind: 'autoIvc' }).result : null;
                        const frame = {
                          ...geom,
                          id: f.frameId,
                          caliper: ca?.ok ? { cm: ca.valueCm, a: ca.aPx, b: ca.bPx } : null,
                          jpeg: canvas.toDataURL('image/jpeg', 0.9).split(',')[1],
                          labels: b64(f.structure),
                        };
                        if (group === 'mitral') {
                          if (pairedColor.at(-1)?.id !== frame.id) {
                            lut ??= scan.buildScanLut(spec, sector);
                            const gray = gpu.renderer.present({
                              lut,
                              width: display.width,
                              height: display.height,
                              color: null,
                              tintMap: input.settings.tintMap,
                            });
                            if (!gray)
                              throw Error('Falta la presentación 2D del mismo campo adquirido');
                            ctx.drawImage(gray, 0, 0);
                            gray.close();
                            frames.push({
                              ...frame,
                              modality: '2d',
                              jpeg: canvas.toDataURL('image/jpeg', 0.9).split(',')[1],
                            });
                            pairedColor.push(frame);
                          }
                        } else frames.push(frame);
                      }
                      f.bitmap.close();
                      if (group === 'mitral' && pairedColor.length >= 24) break;
                    }
                    if (group === 'cava') {
                      const a = core.request({ kind: 'autoIvc', respiratoryCine: true }).result;
                      let selectedJpeg;
                      if (a.ok && tilt === 0 && resp !== 'free-breathing') {
                        core.setInput({
                          ...input,
                          modality,
                          probe,
                          patient: { ...input.patient, respiration: resp },
                          frozen: true,
                          cineOffset: a.offset,
                        });
                        const frozen = core.step(0);
                        if (
                          frozen?.frameId !== a.frameId ||
                          frozen.rgba.byteLength !== display.width * display.height * 4
                        )
                          throw Error('Falta el cuadro exacto de la VCI');
                        ctx.putImageData(
                          new ImageData(
                            new Uint8ClampedArray(frozen.rgba),
                            display.width,
                            display.height,
                          ),
                          0,
                          0,
                        );
                        selectedJpeg = canvas.toDataURL('image/jpeg', 0.92).split(',')[1];
                        core.recycle(frozen.rgba);
                      }
                      measures.push({
                        selectedJpeg,
                        resp,
                        tilt,
                        ...(a.ok
                          ? { cm: a.valueCm, a: a.aPx, b: a.bPx, phase: a.phase, frame: a.frameId }
                          : { error: a.reason }),
                      });
                    }
                  }
                  if (group === 'mitral') {
                    const cap = await import('/src/app/measurementCapture.ts'),
                      spec = cap.specFor('mr-vena-contracta');
                    for (const shot of pairedColor) {
                      const exact = core.request({
                        kind: 'cinePhaseJump',
                        frameId: shot.id,
                        target: 'es',
                        exact: true,
                      });
                      if (!exact) throw Error('Se perdió el cuadro color ' + shot.id);
                      core.setInput({
                        ...input,
                        modality,
                        probe: ctrl,
                        frozen: true,
                        cineOffset: exact.offset,
                      });
                      const frozen = core.step(0);
                      if (frozen?.frameId !== shot.id) throw Error('El cine eligió otro cuadro');
                      const k = frozen.mitralNeck;
                      const site = k ?? {
                        x: frozen.sector.apexX,
                        y: frozen.sector.apexY + frozen.sector.pxPerCm * 8,
                        dx: 0,
                        dy: 1,
                      };
                      const grade = (shift, parallel) => {
                        const u = parallel ? site.dx : -site.dy,
                          v = parallel ? site.dy : site.dx;
                        const x = site.x + shift * site.dx * frozen.sector.pxPerCm,
                          y = site.y + shift * site.dy * frozen.sector.pxPerCm;
                        const delta = 0.15 * frozen.sector.pxPerCm;
                        return cap
                          .evaluateCapture(spec, frozen, 'color', frozen.acquisition.phaseMarks, {
                            segment: [
                              { x: x - u * delta, y: y - v * delta },
                              { x: x + u * delta, y: y + v * delta },
                            ],
                          })
                          .findings.find((f) => f.code === 'placement')?.level;
                      };
                      shot.vc = {
                        visible: !!k,
                        correcto: grade(0, false),
                        auricula: grade(1.2, false),
                        convergencia: grade(-1.2, false),
                        longitudinal: grade(0, true),
                      };
                      if (
                        shot.vc.auricula !== 'invalid' ||
                        shot.vc.convergencia !== 'invalid' ||
                        shot.vc.longitudinal !== 'invalid' ||
                        (!k && shot.vc.correcto !== 'invalid')
                      )
                        throw Error('Colocación incorrecta aprobada');
                      core.recycle(frozen.rgba);
                    }
                  }
                } finally {
                  core.dispose();
                }
              }
              if (group === 'mitral' && pairedColor.length !== 24)
                throw Error('Cine color incompleto');
              frames.push(...pairedColor);
              return {
                id,
                title: c.title,
                anatomy,
                group,
                view,
                ctrl,
                device,
                spec,
                sector,
                display,
                backend,
                measures,
                frames,
              };
            },
            { id, anatomy, group, view },
          );
          await mkdir(dir, { recursive: true });
          const raw = [];
          for (const [i, f] of data.frames.entries()) {
            raw.push(Buffer.from(f.labels, 'base64'));
            delete f.labels;
            await writeFile(join(dir, i + '.jpg'), Buffer.from(f.jpeg, 'base64'));
            delete f.jpeg;
          }
          for (const m of data.measures) {
            if (!m.selectedJpeg) continue;
            m.selectedImage = 'medida-' + m.resp + '.jpg';
            await writeFile(join(dir, m.selectedImage), Buffer.from(m.selectedJpeg, 'base64'));
            delete m.selectedJpeg;
          }
          await writeFile(join(dir, 'etiquetas.gz'), gzipSync(Buffer.concat(raw), { level: 2 }));
          await writeFile(join(dir, 'cine.json'), JSON.stringify(data) + '\n');
          console.log(
            id,
            anatomy,
            group,
            view,
            data.measures.map((r) => r.cm?.toFixed(2) ?? r.error).join('/'),
          );
        }
      }
} finally {
  await browser?.close();
  await server.close();
}
