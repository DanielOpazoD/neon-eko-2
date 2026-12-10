// Render the navigator's native mesh worker and clipped Three.js materials on physical WebGL2.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { createServer } from 'vite';

const [destination, filter, side = 'la'] = process.argv.slice(2);
assert(destination, 'Indica la carpeta de salida.');
const { chromium } = createRequire(import.meta.url)(
  process.env.PLAYWRIGHT_MODULE || 'playwright-core',
);
const out = resolve(destination);
const server = await createServer({
  logLevel: 'error',
  server: { host: '127.0.0.1', port: 0, watch: null, hmr: false },
  plugins: [
    {
      name: 'navigator-audit',
      configureServer(v) {
        v.middlewares.use('/mallas', (_req, res) => res.end('<title>Modelo auricular</title>'));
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
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/mallas');
  const cases = await page.evaluate(async () => (await import('/src/cases/index.ts')).listCases());
  for (const { id } of cases.filter((c) => !filter || filter.split(',').includes(c.id))) {
    const frames = await page.evaluate(async ({ id, side }) => {
      const THREE = await import('/node_modules/three/build/three.module.js');
      const [catalog, nav, workerModule, models] = await Promise.all([
        import('/src/cases/index.ts'),
        import('/src/ui/navigator/navigatorHeart.ts'),
        import('/src/workers/heartMesh.worker.ts?worker&url'),
        import('/src/simulator/anatomy/caseModels.ts'),
      ]);
      const c = catalog.loadCaseById(id),
        { tables } = models.buildCaseModels(c, models.REST_PATIENT);
      const right = side === 'ra', cavity = right ? 'ra-cavity' : 'la-cavity';
      const es = ((right ? tables.timings.tricuspidOpenS : tables.timings.mitralOpenS) - 0.004) / tables.rrS,
        phases = [0, es];
      const renderer = new THREE.WebGLRenderer({
        antialias: true,
        stencil: true,
        preserveDrawingBuffer: true,
      });
      renderer.setSize(390, 332);
      renderer.localClippingEnabled = true;
      const gl = renderer.getContext(),
        device = gl.getParameter(
          gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL,
        );
      if (!renderer.capabilities.isWebGL2 || /swiftshader|software|llvmpipe/i.test(device))
        throw Error(device);
      const output = [];
      for (const anatomy of ['analytic', 'rodero']) {
        const worker = new Worker(workerModule.default, { type: 'module' }),
          meshes = [];
        const scene = new THREE.Scene(),
          plane = new THREE.Plane();
        scene.background = new THREE.Color(0x111d2b);
        scene.add(new THREE.HemisphereLight(0xfff5e0, 0x9bafb8, 2.6));
        const light = new THREE.DirectionalLight(0xffeee5, 2.8);
        scene.add(light);
        const heart = nav.createHeartMeshes(scene, plane, phases.length);
        let frame;
        try {
          await new Promise((done, fail) => {
            worker.onerror = (ev) => fail(Error(ev.message));
            worker.onmessage = ({ data }) => {
              if (data.error) {
                fail(Error(data.error));
                return;
              }
              if (data.kind === 'model') {
                frame = data.frame;
                return;
              }
              const groups = data.groups.filter((g) =>
                (right ? ['right-atrium', cavity, 'venae-cavae'] : ['left-atrium', cavity, 'pulmonary-veins']).includes(g.id),
              );
              heart.addPhase({ ...data, groups }, frame);
              meshes.push(Object.fromEntries(groups.map((g) => [g.id, g.indices.length / 3])));
              if (heart.phasesReady() === phases.length) done();
            };
            worker.postMessage({
              caseDef: c,
              patient: models.REST_PATIENT,
              stepCm: 0.3,
              phases,
              anatomy,
            });
          });
          for (let i = 0; i < phases.length; i++)
            for (const cut of [false, true]) {
              const initial = heart.meshByGroup.get(cavity);
              if (!initial || !meshes[i][cavity])
                throw Error('Ausencia de endocardio en el navegador');
              initial.geometry.computeBoundingBox();
              scene.updateMatrixWorld(true);
              const centre = initial.geometry.boundingBox
                .getCenter(new THREE.Vector3())
                .applyMatrix4(initial.matrixWorld);
              const n = new THREE.Vector3(0.34, -0.89, 0.28).transformDirection(
                initial.matrixWorld,
              );
              const up = new THREE.Vector3(0, 0, -1).transformDirection(initial.matrixWorld);
              const cam = new THREE.OrthographicCamera(-4.75, 4.75, 4.04, -4.04, 0.1, 60);
              cam.up.copy(up);
              cam.position.copy(centre).addScaledVector(n, -19);
              cam.lookAt(centre);
              cam.updateProjectionMatrix();
              light.position.copy(cam.position).addScaledVector(up, 7);
              plane.setFromNormalAndCoplanarPoint(n, centre);
              heart.update({
                beam: { origin: centre, normal: n },
                layers: { cut, heart: true, chambers: true, vessels: true, valves: false },
                anatomy: true,
                phase: i / 2,
                segments: { on: false, model: 17, selected: null, hovered: null },
              });
              renderer.render(scene, cam);
              const pixels = renderer.domElement.toDataURL('image/png').split(',')[1];
              let section;
              if (cut) {
                const mesh = heart.meshByGroup.get(cavity),
                  geom = mesh.geometry;
                const localPlane = plane.clone().applyMatrix4(mesh.matrixWorld.clone().invert());
                const position = geom.getAttribute('position'),
                  idx = geom.getIndex();
                const q = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
                let area = 0;
                for (let j = 0; j < idx.count; j += 3) {
                  for (let k = 0; k < 3; k++) q[k].fromBufferAttribute(position, idx.getX(j + k));
                  const h = q.map((v) => localPlane.distanceToPoint(v)),
                    pair = [];
                  for (let k = 0; k < 3; k++) {
                    const l = (k + 1) % 3;
                    if (h[k] > 0 !== h[l] > 0)
                      pair.push([h[k] > 0 ? 1 : -1, q[k].clone().lerp(q[l], h[k] / (h[k] - h[l]))]);
                  }
                  if (pair.length === 2)
                    area += (pair[0][0] * pair[0][1].cross(pair[1][1]).dot(localPlane.normal)) / 2;
                }
                const cap = scene.children.find((o) => o.name === cavity && o.isMesh);
                // Read the isolated lumen pass. Vessel surfaces can legitimately occlude
                // the cap when their mouth crosses this plane in the complete scene above.
                const hidden = right ? [...heart.meshByGroup.values(), ...scene.children.filter(o => o.name && o.name !== cavity)].filter(o => o.visible) : [];
                for (const o of hidden) o.visible = false;
                cap.material.emissive.set(0x00ff00);
                cap.material.emissiveIntensity = 10;
                renderer.render(scene, cam);
                const rgba = new Uint8Array(390 * 332 * 4);
                gl.readPixels(0, 0, 390, 332, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
                let painted = 0;
                for (let k = 0; k < rgba.length; k += 4)
                  if (rgba[k + 1] > 220 && rgba[k] < 200 && rgba[k + 2] < 200) painted++;
                for (const o of hidden) o.visible = true;
                cap.material.emissive.set(0);
                cap.material.emissiveIntensity = 1;
                section = {
                  areaCm2: Math.abs(area),
                  expectedPixels: Math.abs(area) * (390 / 9.5) * (332 / 8.08),
                  painted,
                };
              }
              output.push({
                section,
                anatomy,
                mark: i ? 'es' : 'ed',
                cut,
                pixels,
                triangles: meshes[i],
                device,
              });
            }
        } finally {
          worker.terminate();
          scene.traverse((obj) => {
            obj.geometry?.dispose();
            obj.material?.dispose?.();
          });
        }
      }
      renderer.dispose();
      renderer.forceContextLoss();
      return output;
    }, { id, side });
    const ed = frames.filter((f) => f.mark === 'ed' && !f.cut);
    assert.notDeepEqual(ed[0].triangles, ed[1].triangles, 'El navegador debe cambiar de anatomía');
    const folder = join(out, id, 'navegador');
    await mkdir(folder, { recursive: true });
    for (const f of frames) {
      const file = f.anatomy + '-' + f.mark + '-' + (f.cut ? 'corte' : 'exterior') + '.png';
      if (f.cut)
        assert(
          f.section.painted / f.section.expectedPixels > 0.97 &&
            f.section.painted / f.section.expectedPixels < 1.03,
          id + ' ' + f.anatomy + ' ' + f.mark + ' ' + JSON.stringify(f.section),
        );
      await writeFile(join(folder, file), Buffer.from(f.pixels, 'base64'));
      delete f.pixels;
      f.file = file;
    }
    await writeFile(join(folder, 'mallas.json'), JSON.stringify(frames, null, 2) + '\n');
    console.log(id, frames.length);
  }
} finally {
  await browser?.close();
  await server.close();
}
