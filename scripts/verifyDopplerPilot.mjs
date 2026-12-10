// macOS end-to-end verification of the distributed ZIPs. Test responses stay in a temporary browser profile.
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { loadCaseById } from '../src/cases/index.ts';

const root = fileURLToPath(new URL('..', import.meta.url));
const directory = path.resolve(process.argv[2] ?? path.join(root, 'build/piloto-ciego-doppler'));
const evidence = process.argv[3] && path.resolve(process.argv[3]);
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const cases = JSON.parse(execFileSync('python3', [path.join(root, 'scripts/piloto/auditar.py'), directory]));
const tmp = await mkdtemp(path.join(tmpdir(), 'eko-verificacion-piloto-'));
if (evidence) await mkdir(evidence, { recursive: true });
const listen = (server) => new Promise((resolve, reject) => server.once('error', reject).listen(0, '127.0.0.1', () => resolve(server.address().port)));
const close = (server) => new Promise((resolve) => server.close(resolve));
const proxy = createServer((_req, res) => res.writeHead(502).end());
let blockedControl = false, browser, launcher;
proxy.on('connect', (req, socket) => {
  if (req.url.startsWith('eko-offline-control.invalid:')) blockedControl = true;
  socket.end('HTTP/1.1 502 Bad Gateway\r\n\r\n');
});
const errors = [], external = [], results = [];
let stage = 'inicio', edition;
async function stopLauncher() {
  if (!launcher || launcher.exitCode !== null || launcher.signalCode !== null) return;
  const stopped = new Promise((resolve) => launcher.once('exit', resolve));
  launcher.kill('SIGTERM'); await stopped;
}

try {
  const portFinder = createServer(), port = await listen(portFinder); await close(portFinder);
  const origin = 'http://127.0.0.1:' + port;
  const proxyPort = await listen(proxy);
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE, headless: true,
    args: ['--use-gl=angle', '--use-angle=metal', '--enable-webgl', '--disable-software-rasterizer',
      '--disable-background-networking', '--disable-quic', '--proxy-server=http://127.0.0.1:' + proxyPort,
      '--proxy-bypass-list=127.0.0.1;localhost;[::1]'] });
  const cdp = await browser.newBrowserCDPSession();
  const { gpu } = await cdp.send('SystemInfo.getInfo');
  const device = gpu.devices.map((d) => d.deviceString).join(', ');
  assert.match(device, /Metal/);
  const context = await browser.newContext({ serviceWorkers: 'block', acceptDownloads: true, locale: 'es-CL',
    viewport: { width: 1440, height: 980 } });
  const control = await context.newPage();
  await assert.rejects(control.goto('https://eko-offline-control.invalid'), /ERR_TUNNEL_CONNECTION_FAILED/);
  await control.close(); assert.ok(blockedControl);
  context.on('request', (r) => { if (/^https?:/.test(r.url()) && new URL(r.url()).origin !== origin) external.push(r.url()); });
  context.on('response', (r) => { if (r.status() >= 400) errors.push(r.status() + ' ' + r.url()); });
  // Observe the production app's actual messages to and from the simulation worker. No test hook in the delivered kits.
  await context.addInitScript(() => {
    const observed = new WeakSet(), original = Worker.prototype.postMessage;
    window.pilotQA = {};
    Worker.prototype.postMessage = function (message, ...rest) {
      if (!observed.has(this) && message?.caseDef) {
        observed.add(this);
        this.addEventListener('message', ({ data }) => {
          if (data?.type !== 'frame') return;
          const f = data.output;
          window.pilotQA.frame = { modality: f.acquisition?.modality, tilt: f.acquisition?.probe.tiltDeg,
            gpu: f.stats.gpu, lines: f.stats.lines, frameId: f.frameId, kind: f.strip.kind };
        });
      }
      if (message?.caseDef) window.pilotQA.model = message.caseDef;
      return original.call(this, message, ...rest);
    };
  });
  for (let n = 1; n <= 4; n++) {
    const reader = 'R' + n, unpacked = path.join(tmp, reader);
    stage = reader + ' · arranque';
    execFileSync('/usr/bin/ditto', ['-x', '-k', path.join(directory, 'lectores/EKO-Piloto-' + reader + '-macOS.zip'), unpacked]);
    const kit = path.join(unpacked, 'EKO-OPENAI-offline');
    launcher = spawn(path.join(kit, 'Iniciar-EKO.command'), ['--sin-abrir'], { env: { ...process.env, EKO_PORT: String(port) } });
    let log = ''; launcher.stderr.on('data', (d) => { log += d; });
    launcher.stdout.on('data', (d) => { log += d; });
    for (let i = 0; !log.includes('disponible en') && i < 100; i++) {
      assert.equal(launcher.exitCode, null, log); await delay(100);
    }
    assert.match(log, /disponible en/);
    const study = JSON.parse(await readFile(path.join(kit, 'dist/lectura.json')));
    edition ??= study.edition;
    assert.equal(study.edition, edition);
    const page = await context.newPage(); page.setDefaultTimeout(18000);
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (msg) => { if (msg.type() === 'error') errors.push(msg.text()); });
    await page.goto(origin);
    await page.getByRole('heading', { name: 'Exploración 1', exact: true }).waitFor();
    assert.equal(await page.locator('#progress').textContent(), '0 de 7 observaciones registradas');
    assert.equal(await page.getByRole('button', { name: 'Par 1, pendiente' }).isDisabled(), true);
    const storage = 'eko-piloto/' + study.edition + '/' + reader;
    for (const [j, item] of study.cases.entries()) {
      stage = item.code + ' · simulador';
      await page.locator('#open').click();
      const iframe = page.frameLocator('#scanner iframe');
      await iframe.getByRole('button', { name: 'PW', exact: true }).waitFor();
      const f = page.frames().find((frame) => frame.url().endsWith('#' + item.code));
      await f.waitForFunction(() => window.pilotQA.frame?.gpu === 'ok' && window.pilotQA.frame?.lines > 0);
      const model = await f.evaluate(() => window.pilotQA.model);
      const original = JSON.parse(JSON.stringify(loadCaseById(cases[item.code])));
      assert.deepEqual(model, { ...original, id: item.model, title: 'Exploración', history: '', learningObjectives: [],
        requiredViews: [], requiredMeasurements: [], references: [], difficulty: 1, impressionTruth: [], expectedDeviations: [] });
      const body = await f.locator('body').innerText();
      assert.ok(!body.includes(original.title));
      assert.equal(await iframe.getByRole('button', { name: /finalizar examen|menú|currículo/i }).count(), 0);
      assert.equal(await f.evaluate(() => Boolean(window.__echotwin)), false);
      stage = item.code + ' · maniobra';
      await f.locator('.splash').waitFor({ state: 'detached' });
      await f.getByText('Ajuste manual de sonda', { exact: true }).click();
      const tilt = f.getByRole('slider', { name: 'Tilt (abanico)' }), prior = Number(await tilt.inputValue());
      await tilt.press('ArrowRight');
      await f.waitForFunction((v) => window.pilotQA.frame?.tilt === v, prior + 1);
      for (const mode of ['pw', 'cw']) {
        await iframe.getByRole('button', { name: mode.toUpperCase(), exact: true }).click();
        await f.waitForFunction((m) => window.pilotQA.frame?.modality === m && window.pilotQA.frame?.kind === 'spectral', mode);
      }
      await iframe.getByRole('button', { name: 'Congelar', exact: true }).click();
      await iframe.getByRole('button', { name: 'Reanudar', exact: true }).waitFor();
      if (n === 1 && j === 0) {
        const got = page.waitForEvent('download');
        await iframe.getByRole('button', { name: 'Descargar captura PNG' }).click();
        const capture = await got;
        assert.ok(capture.suggestedFilename().includes(item.code));
        assert.deepEqual([...(await readFile(await capture.path())).subarray(0,4)], [137,80,78,71]);
      }
      await page.locator('#back').click();
      stage = item.code + ' · respuesta';
      await page.waitForFunction(([k, code]) => JSON.parse(localStorage.getItem(k))[code].apertura === 'Imagen recibida', [storage, item.code]);
      await page.locator('[name=adquisicion_pw][value=Interpretable]').check();
      await page.locator('[name=pw_vmax_m_s]').fill('1.05');
      if (j % 2) await page.locator('[name=adquisicion_pw][value="No obtenida"]').check();
      await page.locator('[name=adquisicion_cw][value="No interpretable"]').check();
      const note = 'Línea 1, "prueba"\nLínea 2';
      await page.locator('[name=interpretacion]').fill(note);
      await page.locator('[name=comentario]').fill('=prueba');
      if (j === 0) {
        await page.reload(); await page.locator('[name=interpretacion]').waitFor();
        assert.equal(await page.locator('[name=interpretacion]').inputValue(), note);
        const waiting = page.waitForEvent('download');
        await page.locator('#export').click();
        const draft = await waiting;
        assert.equal(draft.suggestedFilename(), study.edition + '-' + reader + '-borrador.csv');
        assert.ok((await readFile(await draft.path(), 'utf8')).includes('Línea 1, ""prueba""'));
      }
      await page.locator('#confirm').click();
    }
    for (const [j, pair] of study.pairs.entries()) {
      stage = pair.code + ' · comparación';
      await page.waitForFunction(() => document.querySelector('#beat')?.getAttribute('aria-pressed') === 'true');
      assert.equal(await page.locator('[name=preferencia]:checked').count(), 0);
      const pixels = () => page.locator('.plots canvas').evaluateAll((list) => list.map((c) => c.toDataURL()));
      const zoom = await pixels(); assert.notEqual(zoom[0], zoom[1]);
      if (evidence && n === 1) await page.locator('#work').screenshot({ path: path.join(evidence, 'par-' + pair.mode + '.png') });
      await page.locator('#whole').click();
      const full = await pixels(); assert.ok(full.every((v,i) => v !== zoom[i])); assert.notEqual(full[0], full[1]);
      const pick = ['A','B','Sin diferencia apreciable','No valorable'][(n - 1 + j) % 4];
      await page.getByRole('radio', { name: pick, exact: true }).check();
      await page.locator('#confirm').click();
    }
    await page.locator('#final').waitFor();
    const waiting = page.waitForEvent('download'); await page.locator('#final').click();
    const file = await waiting; assert.equal(file.suggestedFilename(), study.edition + '-' + reader + '-final.csv');
    const csv = JSON.parse(execFileSync('python3', ['-c',
      "import csv,json,sys; print(json.dumps(list(csv.DictReader(open(sys.argv[1], encoding='utf-8-sig', newline='')))))", await file.path()]));
    assert.equal(csv.length, 7);
    csv.forEach((r, j) => {
      assert.equal(r.lector, reader); assert.equal(r.edicion, study.edition); assert.equal(r.estado, 'Completada');
      if (j < 5) {
        assert.equal(r.codigo, study.cases[j].code); assert.equal(r.apertura, 'Imagen recibida');
        assert.equal(r.interpretacion, 'Línea 1, "prueba"\nLínea 2'); assert.equal(r.comentario, "'=prueba");
        assert.equal(r.pw_vmax_m_s, j % 2 ? '' : '1.05'); assert.ok(Number(r.segundos_exploracion) > 0);
      } else {
        assert.equal(r.codigo, study.pairs[j-5].code);
        assert.equal(r.preferencia, ['A','B','Sin diferencia apreciable','No valorable'][(n-1+j-5) % 4]);
      }
    });
    await page.reload(); await page.locator('#final').waitFor();
    await page.getByRole('button', { name: 'Exploración 1, registrada', exact: true }).click();
    assert.equal(await page.locator('[name=interpretacion]').isDisabled(), true);
    results.push({ lector: reader, exploraciones: 5, pares: 2, filasCSV: csv.length });
    console.log(reader + ' verificado'); await page.close(); await stopLauncher();
  }
  assert.deepEqual(errors, []); assert.deepEqual(external, []);
  const report = { edicion: edition,
    navegador: browser.version(), gpu: device, lectores: results, peticionesExternas: external.length,
    erroresDeConsolaRedOEjecucion: errors.length, controlProxyBloqueado: blockedControl,
    resultado: 'Verificación técnica con respuestas sintéticas. Sin observaciones de especialistas.' };
  console.log(JSON.stringify(report));
  if (evidence) await writeFile(path.join(evidence, 'verificacion.json'), JSON.stringify(report, null, 2) + '\n');
} catch (e) {
  console.error(stage, errors, external); throw e;
} finally {
  await browser?.close(); await stopLauncher(); if (proxy.listening) await close(proxy);
  await rm(tmp, { recursive: true, force: true });
}
