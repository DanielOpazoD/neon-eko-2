// Capture the displayed B-mode sector and its simultaneous tissue labels on physical WebGL2.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { createServer } from 'vite';

const [
  destination,
  source = '.',
  subset = '',
  models = 'analytic,rodero',
  side = 'la',
  viewList = '',
  motion = 'sweep',
  apicalWidth = '80',
  sampling = 'native',
  rockBias = '0',
  steering = '0',
  apicalDepthCm = '20',
  plaxWidth = '80',
] = process.argv.slice(2);
assert(destination, 'Indica una carpeta de salida.');
const quality = process.env.EKO_CINE_QUALITY || 'high';
const consolePreset = process.env.EKO_CINE_CONSOLE_PRESET === '1';
assert(['low', 'medium', 'high'].includes(quality), 'Calidad de adquisición desconocida.');
const depthOverride = process.env.EKO_CINE_DEPTH_CM === undefined ? undefined : Number(process.env.EKO_CINE_DEPTH_CM);
assert(depthOverride === undefined || (Number.isFinite(depthOverride) && depthOverride >= 6 && depthOverride <= 30), 'Profundidad fuera del intervalo del equipo.');
const gainOverride = process.env.EKO_CINE_GAIN_DB;
const gainDb = gainOverride === undefined ? undefined : Number(gainOverride);
assert(gainDb === undefined || (Number.isFinite(gainDb) && Math.abs(gainDb) <= 30), 'Ganancia fuera del intervalo del equipo.');
const lvotAngles = (process.env.EKO_CINE_TSVI_TILTS ?? '0,4,-4,0').split(',').map(Number);
assert(lvotAngles.length >= 1 && lvotAngles.every(a => Number.isInteger(a) && Math.abs(a) <= 12),
  'Inclinaciones del barrido TSVI fuera de rango.');
const root = resolve(source),
  out = resolve(destination);
const { chromium } = createRequire(import.meta.url)(
  process.env.PLAYWRIGHT_MODULE || 'playwright-core',
);
const server = await createServer({
  root,
  configFile: join(root, 'vite.config.ts'),
  logLevel: 'error',
  server: { host: '127.0.0.1', port: 0, watch: null, hmr: false },
  plugins: [
    {
      name: 'atrial-audit',
      configureServer(vite) {
        vite.middlewares.use('/atrial-audit', (_req, res) =>
          res.end('<title>Contornos auriculares</title>'),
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
    args: [
      '--enable-webgl',
      '--disable-software-rasterizer',
      '--use-gl=angle',
      '--use-angle=metal',
    ],
  });
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/atrial-audit');
  const cases = await page.evaluate(async () => (await import('/src/cases/index.ts')).listCases());
  for (const { id } of cases.filter((c) => !subset || subset.split(',').includes(c.id))) {
    for (const anatomy of models.split(','))
      for (const view of (
        viewList || (side === 'ra' ? 'a4c,rv-focused,subcostal-4c' : 'a4c,a2c,a3c,plax')
      ).split(',')) {
        const folder = join(out, id, anatomy, view);
        const data = await page.evaluate(
          async ({ id, anatomy, view, replayControl, side, motion, apicalWidth, sampling, rockBias, steering, apicalDepthCm, plaxWidth, quality, gainDb, depthOverride, lvotAngles, consolePreset }) => {
            const [catalog, sim, base, models, gpuFactory, pose, shapes, map] = await Promise.all([
              import('/src/cases/index.ts'),
              import('/src/simulator/core/simulatorCore.ts'),
              import('/src/simulator/core/baseInput.ts'),
              import('/src/simulator/anatomy/caseModels.ts'),
              import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
              import('/src/simulator/probe/pose.ts'),
              import('/src/simulator/measurements/autoLaVolume.ts'),
              import('/src/simulator/measurements/autoVolume.ts'),
            ]);
            const model = catalog.loadCaseById(id);
            const display = { width: 512, height: 424 };
            const patient = view.startsWith('subcostal-')
              ? { ...models.REST_PATIENT, position: 'subcostal-supine' }
              : models.REST_PATIENT;
            const input = base.baseInput({
              display,
              patient,
              quality,
              needStructure: true,
              modality: '2d',
              anatomy,
              imageFormation: 'lattice',
              rendererBackend: 'webgl2',
            });
            const depth = depthOverride ?? (view === 'a4c' ? Number(apicalDepthCm) : view === 'plax' ? 16 : 20);
            input.settings = {
              ...input.settings,
              depthCm: depth,
              ...(gainDb === undefined ? {} : { gainDb }),
              sectorDeg: view === 'a4c' ? Number(apicalWidth) : view === 'plax' ? Number(plaxWidth) : 80,
            };
            const surface = new OffscreenCanvas(4, 4);
            const gpu = gpuFactory.createWebgl2Renderer(surface);
            const gl = surface.getContext('webgl2');
            const device = gl.getParameter(
              gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
            );
            if (!gpu.renderer || /swiftshader|software|llvmpipe/i.test(device))
              throw Error('WebGL2 físico requerido');
            const core = new sim.SimulatorCore(model, input, {
              createGpu: () => gpu,
              fetchAsset: async (p) => (await fetch('/' + p)).arrayBuffer(),
            });
            const canvas = document.createElement('canvas');
            Object.assign(canvas, display);
            const ctx = canvas.getContext('2d', { willReadFrequently: true });
            const encode = (arr) => {
              let s = '';
              for (let i = 0; i < arr.length; i += 12000)
                s += String.fromCharCode(...arr.subarray(i, i + 12000));
              return btoa(s);
            };
            try {
              if (anatomy === 'rodero') await core.roderoReady();
              const atrialFocus = view === 'ra-focused' || view === 'rv-ra-focused';
              const preset = core.request({
                kind: 'canonicalControl',
                viewId: atrialFocus ? 'rv-focused' : view,
                focus: atrialFocus ? 'ra' : undefined,
              }).control;
              const rocked = Number(rockBias)
                ? pose.manipulateProbe(preset, { ...preset, rockDeg: preset.rockDeg + Number(rockBias) })
                : preset;
              const ctrl = replayControl ?? (Number(steering) ? pose.steerSectorInPlane(rocked, Number(steering)) : rocked);
              if (consolePreset) {
                const [{ useSimStore }, { frameBus }, { buildInput }] = await Promise.all([
                  import('/src/app/store.ts'), import('/src/app/frameBus.ts'), import('/src/app/useSimulation.ts'),
                ]);
                const store = useSimStore.getState();
                store.loadCase(id);
                store.setAnatomy(anatomy);
                store.setPatient(patient);
                store.setSettings(input.settings);
                const request = frameBus.request;
                frameBus.request = async (req) => ({
                  kind: 'canonicalControl',
                  control: req.viewId === view ? ctrl : core.request(req).control,
                });
                try {
                  // A PLAX control also exercises the return from the papillary preset.
                  if (view === 'plax') {
                    await store.startPresetView('psax-pm');
                    store.tickPresetAnimation(Infinity);
                  }
                  await store.startPresetView(view);
                  store.tickPresetAnimation(Infinity);
                  input.settings = buildInput(display).settings;
                } finally {
                  frameBus.request = request;
                }
              }
              const frames = [],
                elapsed = [];
              const rr = 60 / model.rhythm.heartRateBpm;
              const fac = side === 'fac';
              const outflow = side === 'tsvi' && view === 'plax';
              const visual = side === 'visual' || side === 'rv-wall';
              // This independent 3D control is recorded only in the offline audit, after the 2D measurement.
              const geometry = outflow && anatomy === 'analytic' ? await Promise.all([
                import('/src/simulator/anatomy/anchors.ts'), import('/src/simulator/anatomy/heartFrame.ts'),
                import('/src/core/vec3.ts'),
              ]) : null;
              const staged = fac || outflow || visual;
              const walls = side === 'walls' || staged;
              const commonClock = staged || (walls && sampling === '15hz');
              const stationaryFrames = commonClock ? 32 : 42;
              const tilts = [], stops = [], stages = [];
              if (staged) {
                const dwell = Math.ceil((visual ? 2.6 : 4) * rr * 15) + 2;
                for (const degrees of outflow ? lvotAngles : [0, 4, -4, 0]) {
                  const from = tilts.at(-1) ?? 0;
                  for (let angle = from; angle !== degrees; angle += Math.sign(degrees - from)) tilts.push(angle);
                  const first = tilts.length;
                  tilts.push(...Array(dwell).fill(degrees));
                  stops.push({ first, last: tilts.length - 1, degrees });
                }
              }
              const count = staged ? tilts.length : walls ? (commonClock ? 68 : 87) : 26;
              const visualSweep = [1, 2, 3, 4, 4, 4, 3, 2, 1, 0, -1, -2, -3, -4, -4, -4, -3, -2, -1, 0];
              let polar, sector, automatic, bundle, controles, measurements;
              for (let i = 0; i < count; i++) {
                const tilt = walls
                  ? (motion === 'fixed' ? 0 : staged ? tilts[i] : visualSweep[i - stationaryFrames] ?? 0)
                  : i < 19 ? 0 : [-4, -3, -1.5, 0, 1.5, 3, 4][i - 19];
                const probe = tilt ? pose.nudgedControl(ctrl, tilt, 0) : ctrl;
                core.setInput({ ...input, probe });
                const t0 = performance.now();
                let f;
                const dt = commonClock ? 1 / 15 : rr / (walls ? 24 : 18);
                for (let attempt = 0; attempt < (commonClock ? 1 : 8) && !f; attempt++) f = core.step(dt);
                if (
                  !f?.bitmap ||
                  f.stats.backend !== 'webgl2-procedural' ||
                  f.stats.present !== 'gpu' ||
                  (anatomy === 'rodero' && !f.stats.anatomy.includes('GPU'))
                )
                  throw Error('Adquisición inesperada ' + JSON.stringify(f?.stats));
                ctx.drawImage(f.bitmap, 0, 0);
                f.bitmap.close();
                const pixels = ctx.getImageData(0, 0, display.width, display.height).data;
                if (i > (walls ? 7 : 1)) elapsed.push(performance.now() - t0);
                const gray = new Uint8Array(pixels.length / 4);
                for (let p = 0; p < gray.length; p++) gray[p] = pixels[4 * p];
                polar ??= f.polar;
                sector ??= f.sector;
                if (f.structure.length !== polar.lines * polar.samples)
                  throw Error('Sin mapa anatómico');
                const contour =
                  side === 'ra'
                    ? shapes.extractRaContour?.(f.structure, polar)
                    : !walls && (view === 'a4c' || view === 'a2c')
                      ? shapes.extractLaContour(f.structure, polar)
                      : null;
                frames.push({
                  i,
                  id: f.frameId,
                  phase: f.phase,
                  beat: staged ? f.beatIndex : undefined,
                  phaseMarks: staged ? f.acquisition.phaseMarks : undefined,
                  t: f.timeS,
                  tilt,
                  es:
                    side === 'ra'
                      ? f.acquisition.phaseMarks.tricuspidOpen
                      : f.acquisition.phaseMarks.mitralOpen,
                  probe,
                  beam: side === 'ra' || walls ? f.probeBeam : undefined,
                  area: contour?.areaCm2,
                  contour: contour?.contourCm.map((p) => map.sectorCmToPixel(f.sector, p)),
                  gray: encode(gray),
                  labels: encode(f.structure),
                });
                if (
                  !walls && i === 18 &&
                  (side === 'ra' ? !!shapes.extractRaContour : view === 'a4c' || view === 'a2c')
                ) {
                  const res = core.request({
                    kind: side === 'ra' ? 'autoRaArea' : 'autoLaVolume',
                  }).result;
                  automatic = res.ok
                    ? {
                        ok: true,
                        frame: res.frameId,
                        phase: res.phase,
                        area: res.areaCm2,
                        volume: res.volumeMl,
                        length: res.longAxisCm,
                        contour: res.contourPx,
                      }
                    : res;
                }
                if (staged && stops[stages.length]?.last === i) {
                  const info = stops[stages.length];
                  const start = performance.now();
                  const result = visual ? Object.fromEntries(
                    (view === 'plax' ? [['plax', {kind:'autoPlax'}]]
                      : view === 'subcostal-ivc' ? [['cava', {kind:'autoIvc'}]]
                      : view === 'a4c' || view === 'a2c' ? [
                        ['vi', {kind:'autoChamberVolume',chamber:'lv'}], ['ai',{kind:'autoLaVolume'}],
                        ...(view === 'a4c' ? [['ad',{kind:'autoRaArea'}]] : []),
                        ...(side === 'rv-wall' && view === 'a4c' ? [['vd',{kind:'autoChamberVolume',chamber:'rv'}]] : [])]
                      : view === 'rv-focused' ? [['vd',{kind:'autoChamberVolume',chamber:'rv'}]] : [])
                      .map(([name, request]) => [name, core.request(request).result]))
                    : core.request(outflow ? {kind:'autoPlax'} : {kind:'autoChamberVolume',chamber:'rv'}).result;
                  const elapsedMs = performance.now() - start;
                  let axisDistanceCm;
                  if (geometry && result.ok) {
                    const [anchors, coords, vec] = geometry;
                    const ed = core.cine.findFrameOffset(result.edFrameId);
                    const beat = ed && core.cine.select(ed.offset)?.beatIndex;
                    const mid = core.cine.findNearestPhaseOffsetMatching(
                      f => f.acquisition.phaseMarks.ejectionStart + 0.42 * (f.acquisition.phaseMarks.ejectionEnd - f.acquisition.phaseMarks.ejectionStart),
                      f => f.beatIndex === beat && f.frameId >= frames[info.first].id && f.frameId <= frames[info.last].id);
                    if (mid) {
                      const f = core.cine.select(mid.offset), heart = f.scene.heart, a = anchors.anchorsCached(heart);
                      const centre = vec.add(a.avCenter, vec.scale(a.avAxis, -0.35));
                      centre.z += f.scene.heartPose.zAnn * coords.ROOT_EXCURSION;
                      axisDistanceCm = Math.abs(vec.dot(vec.sub(coords.heartToTorso(heart.frame, centre), f.beam.origin), f.beam.normal));
                    }
                  }
                  stages.push({ ...info, result, ...(outflow ? { elapsedMs, axisDistanceCm } : {}) });
                }
                if (!staged && walls && i === stationaryFrames - 1) {
                  measurements = {};
                  if (view === 'plax') {
                    measurements.plax = core.request({ kind: 'autoPlax' }).result;
                  }
                  if (view === 'a4c' || view === 'a2c') {
                    measurements.vi = core.request({ kind: 'autoChamberVolume', chamber: 'lv' }).result;
                    measurements.ai = core.request({ kind: 'autoLaVolume' }).result;
                  }
                  if (view === 'rv-focused' || view === 'rv-ra-focused') {
                    measurements.vd = core.request({ kind: 'autoChamberVolume', chamber: 'rv' }).result;
                  }
                  if (view === 'ra-focused' || view === 'a4c') {
                    measurements.ad = core.request({ kind: 'autoRaArea' }).result;
                  }
                }
                bundle = f.stats.anatomy;
              }
              if (fac && motion !== 'fixed') {
                // A deliberately shallow acquisition loses the tricuspid end of the contour.
                core.setInput({ ...input, probe: ctrl, settings: { ...input.settings, depthCm: 6 } });
                for (let j = 0; j < Math.ceil(3 * rr * 15); j++) core.step(1 / 15)?.bitmap?.close();
                controles = { profundidad: core.request({ kind: 'autoChamberVolume', chamber: 'rv' }).result };
                core.setInput({ ...input, probe: ctrl, settings: { ...input.settings, zoom: 2.5, focusCm: 15 } });
                let zoomSector;
                for (let j = 0; j < Math.ceil(3 * rr * 15); j++) {
                  const frame = core.step(1 / 15);
                  if (frame) { zoomSector = frame.sector; frame.bitmap?.close(); }
                }
                controles.zoom = core.request({ kind: 'autoChamberVolume', chamber: 'rv' }).result;
                controles.zoomSector = zoomSector;
              }
              if (side === 'ra' && view === 'ra-focused' && shapes.extractRaContour) {
                controles = {};
                for (const [name, patch] of Object.entries({
                  profundidad: { depthCm: 9 },
                  sector: { sectorDeg: 20 },
                  zoom: { zoom: 2.5 },
                })) {
                  core.setInput({
                    ...input,
                    probe: ctrl,
                    settings: { ...input.settings, ...patch },
                  });
                  for (let i = 0; i < 23; i++) core.step(rr / 20)?.bitmap?.close();
                  const result = core.request({ kind: 'autoRaArea' }).result;
                  controles[name] = result.ok ? { ok: true, area: result.areaCm2 } : result;
                }
              }
              elapsed.sort((a, b) => a - b);
              return {
                id,
                title: model.title,
                view,
                anatomy,
                display,
                quality,
                patient,
                depth,
                sector,
                polar,
                settings: input.settings,
                ctrl,
                device,
                backend: bundle,
                frameP50Ms: elapsed[Math.floor(elapsed.length * 0.5)],
                frameP95Ms: elapsed[Math.floor(elapsed.length * 0.95)],
                targetMl: walls ? undefined : model.anatomy[side].volumeMl,
                apCm: model.anatomy.la.apDiameterCm,
                automatic,
                measurements,
                facStages: fac ? stages : undefined,
                plaxStages: outflow ? stages : undefined,
                viewStages: visual ? stages : undefined,
                controles,
                frames,
              };
            } finally {
              core.dispose();
              gl.getExtension('WEBGL_lose_context')?.loseContext();
            }
          },
          { id, anatomy, view, side, motion, apicalWidth, sampling, rockBias, steering, apicalDepthCm, plaxWidth, quality, gainDb, depthOverride, lvotAngles, consolePreset,
            replayControl: process.env.EKO_REPLAY_CINE
              ? JSON.parse(await readFile(join(process.env.EKO_REPLAY_CINE, id, anatomy, view, 'captura.json'), 'utf8')).ctrl : undefined },
        );
        await mkdir(folder, { recursive: true });
        const raw = [];
        for (const f of data.frames) {
          raw.push(Buffer.from(f.gray, 'base64'), Buffer.from(f.labels, 'base64'));
          delete f.gray;
          delete f.labels;
        }
        await writeFile(join(folder, 'sectores.gz'), gzipSync(Buffer.concat(raw), { level: 2 }));
        await writeFile(join(folder, 'captura.json'), JSON.stringify(data) + '\n');
        console.log(id, anatomy, view, data.automatic?.ok ?? 'plano');
      }
  }
} finally {
  await browser?.close();
  await server.close();
}
