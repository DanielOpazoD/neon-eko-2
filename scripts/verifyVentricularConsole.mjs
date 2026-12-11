// Exercise the shipped UI with the normal controls. No test hooks or external requests.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { listCases, loadCaseById } from '../src/cases/index.ts';

const [origin, output, subset, anatomy] = process.argv.slice(2);
assert(['127.0.0.1', 'localhost'].includes(new URL(origin).hostname));
const engine = 'webgl2';
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: [
    '--use-gl=angle',
    '--use-angle=metal',
    '--disable-software-rasterizer',
    '--disable-background-networking',
  ],
});
const page = await browser.newPage({
  viewport: { width: 1500, height: 1020 },
  serviceWorkers: 'block',
});
const button = (name, root = page) => root.getByRole('button', { name, exact: true });
// the report prints decimal commas; the console notices it is compared with use points
const point = (text) => text?.replace(/(\d),(\d)/g, '$1.$2') ?? null;
const errors = [],
  rows = [];
page.on('pageerror', (e) => errors.push(e.message));
await page.route('**/*', (route) => {
  const u = new URL(route.request().url());
  if (/^https?:$/.test(u.protocol) && u.origin !== origin) {
    errors.push(u.href);
    return route.abort();
  }
  return route.continue();
});
await mkdir(output, { recursive: true });
try {
  await page.goto(origin);
  assert.ok(await page.title());
  await page.locator('.splash').waitFor({ state: 'detached' });
  assert.equal(await page.evaluate(() => !!window.__echotwin), false);
  const menu = button('Menú');
  await menu.click();
  await page.getByRole('menuitemcheckbox', { name: 'Modo desarrollador', exact: true }).click();
  const togglePanel = () =>
    page.getByRole('menuitemcheckbox', { name: 'Panel Dev', exact: true }).press('Enter');
  await togglePanel();
  await menu.click();
  const panel = page.getByRole('region', { name: 'Panel de desarrollador' });
  await button(engine, panel).click();
  if (anatomy) {
    assert(['analytic', 'rodero'].includes(anatomy));
    const name = anatomy === 'rodero' ? 'Rodero (experimental)' : 'analítica';
    await button(name, panel).click();
    await page.waitForFunction((label) => [...document.querySelectorAll('.dev table tr')].some(
      (row) => row.cells[0]?.textContent === 'anatomy' && row.cells[1]?.textContent === label),
      anatomy === 'rodero' ? 'Rodero (GPU)' : 'analítica');
  }
  const backend = engine === 'webgl2' ? 'webgl2-procedural' : 'atlas';
  await page.waitForFunction(
    (value) =>
      Array.from(document.querySelectorAll('.dev table tr')).some(
        (r) => r.cells[0]?.textContent === 'backend' && r.cells[1]?.textContent === value,
      ),
    backend,
  );
  await menu.click();
  await togglePanel();
  await menu.click();

  const cases = listCases().filter((c) => !subset || subset.split(',').includes(c.id));
  const allActions = ['lv-a4c', 'lv-a2c', 'rv-2d', 'mitral-ea', 'tdi-septal', 'tdi-lateral', 'rv-s-prime', 'tapse'];
  const actions = process.env.EKO_MEASURES?.split(',') ?? allActions;
  const allowed = [...allActions, 'lvot-vti', 'av-vti', 'tr-vmax', 'mitral-mean-gradient', 'lvot-peak-velocity', 'rvot-at','plax-all','ivc-full','la-a4c','la-a2c'];
  assert(actions.length && actions.every(a => allowed.includes(a)));
  for (const { id, title } of cases) {
    await page.locator('.topbar-case-btn').click();
    await page.getByRole('menuitemradio').filter({ hasText: title }).click();
    await page.getByRole('tab', { name: 'Medir', exact: true }).first().click();
    for (const action of actions) {
      const resume = button('Reanudar').first();
      if (await resume.isVisible()) await resume.click();
      if (action === 'mitral-mean-gradient' && process.env.EKO_MITRAL_VIEW === 'a3c') {
        await page.getByRole('tab', {name:'Vistas', exact:true}).click();
        await page.locator('.preset-grid.core').getByRole('button',{name:'A3C',exact:true}).click();
        await page.waitForFunction(()=>document.querySelector('.img-hud .hud-view')?.textContent?.includes('A3C'));
        await page.getByRole('tab', {name:'Medir',exact:true}).first().click();
      }
      let startingProbe;
      if (action === 'plax-all' && process.env.EKO_PLAX_TILT) {
        const tilt = Number(process.env.EKO_PLAX_TILT);
        assert.ok(Number.isFinite(tilt) && Math.abs(tilt) <= 8);
        await page.getByRole('tab', {name:'Vistas', exact:true}).click();
        await button('PLAX', page.locator('.preset-grid.core')).click();
        await page.waitForFunction(() => document.querySelector('.img-hud .hud-view')?.textContent?.includes('PLAX'));
        const pose = async () => {
          await menu.click();
          await togglePanel();
          await menu.click();
          const value = await page.locator('.dev tr').filter({has:page.getByRole('cell',{name:'probe',exact:true})}).innerText();
          await menu.click();
          await togglePanel();
          await menu.click();
          return value;
        };
        const before = await pose();
        const box = await page.locator('.torso-3d canvas').boundingBox();
        assert.ok(box);
        const x = box.x + box.width * 0.18, y = box.y + box.height * 0.4;
        await page.keyboard.down('Alt');
        await page.mouse.move(x,y);
        await page.mouse.down();
        await page.mouse.move(x,y - tilt/0.3);
        await page.mouse.up();
        await page.keyboard.up('Alt');
        const after = await pose();
        const inclination = s => Number(/tilt ([-\d]+)/.exec(s)?.[1]);
        assert.ok(Math.abs(inclination(after) - inclination(before) - tilt) <= 1, before+' / '+after);
        startingProbe = {before, after};
        await page.getByRole('tab', {name:'Medir',exact:true}).first().click();
        await page.evaluate(() => {
          window.plaxMessages = [];
          const observer = new MutationObserver(() => {
            const message = document.querySelector('.auto-run-text')?.textContent;
            if (message && window.plaxMessages.at(-1) !== message) window.plaxMessages.push(message);
          });
          observer.observe(document.body,{childList:true,characterData:true,subtree:true});
          window.stopPlaxMessages = () => { observer.disconnect(); return window.plaxMessages; };
        });
      }
      const tile = page.locator('[data-auto-action="' + action + '"]');
      await tile.click();
      await page.waitForFunction(
        (action) =>
          !document.querySelector('.auto-run-text') &&
          (document.querySelector('.auto-notice-row.err') ||
            (document.querySelector('.auto-notice-row.ok') &&
              document.querySelector('[data-auto-action="' + action + '"] .auto-tile-val'))),
        action,
        { timeout: action === 'lvot-peak-velocity' ? 125000 : 60000 },
      );
      const notice = await page.locator('.auto-notice-row.ok, .auto-notice-row.err').innerText();
      const ok = !(await page.locator('.auto-notice-row.err').count());
      const value = await tile.innerText();
      const panel = page.locator('.display-wrap');
      await page.mouse.move(6, 6);
      const chamber = action.startsWith('lv-') ? 'VI' : action === 'rv-2d' ? 'VD' : null;
      if (chamber && ok) {
        const traces = chamber === 'VD'
          ? page.locator('[aria-label="Trazados de la FAC del VD"]')
          : page.locator('[aria-label="Trazados de Simpson"] > div').filter({ hasText: action.slice(3).toUpperCase() });
        for (const phase of ['TD', 'TS']) {
          if (await traces.isVisible()) {
            const trace = button(phase === 'TD' ? 'Telediástole' : 'Telesístole', traces);
            const record = await trace.getAttribute('data-review-id');
            await trace.click();
            const dialog = page.getByRole('dialog');
            await dialog.waitFor();
            assert.ok(record && (await dialog.getAttribute('data-measurement-id')) === record);
            assert.ok(Number(await dialog.getAttribute('data-frame-id')) > 0);
            assert.ok(await dialog.locator('svg polygon[data-trace]').isVisible());
            await dialog.screenshot({ path: join(output, id + '-' + action + '-' + phase + '.png') });
            await button('Cerrar', dialog).click();
            continue;
          }
          // Older baselines use direct cine frame buttons.
          const control = button(chamber + ' ' + phase);
          if (process.env.EKO_CAPTURE_BASELINE && !(await control.isVisible())) {
            console.log(id, action, phase, 'sin botón de revisión');
            continue;
          }
          await control.waitFor({ timeout: 8000 }).catch(async () => {
            throw new Error(
              'Falta ' +
                chamber +
                ' ' +
                phase +
                ': ' +
                notice +
                ' / ' +
                value +
                ' / ' +
                (await page.locator('.auto-ef-jump').allTextContents()).join(' '),
            );
          });
          await control.click();
          await page.waitForFunction(
            ({ chamber, phase }) =>
              [...document.querySelectorAll('.auto-ef-jump button.active')].some(
                (b) => b.textContent.trim() === chamber + ' ' + phase,
              ),
            { chamber, phase },
          );
          await page.mouse.move(6, 6);
          await panel.screenshot({ path: join(output, id + '-' + action + '-' + phase + '.png') });
        }
      } else {
        await panel.screenshot({ path: join(output, id + '-' + action + '.png') });
      }
      const biplane =
        action === 'lv-a2c' && ok
          ? await page.locator('.auto-group-kpi').filter({ hasText: 'FEVI biplana' }).innerText()
          : undefined;
      const outflow = action === 'av-vti' || action === 'lvot-vti';
      const metrics = outflow || action === 'tr-vmax' ? await tile.locator('xpath=../..').innerText() : undefined;
      let trViewLabel;
      if (action === 'tr-vmax') {
        if (ok && !process.env.EKO_CAPTURE_BASELINE) {
          trViewLabel = notice.includes('(apical, media') ? 'IT apical' : 'IT paraesternal baja';
          await page.locator('.img-hud .hud-view').filter({ hasText: trViewLabel }).waitFor({ timeout: 4000 });
        }
        await page.screenshot({ path: join(output, id + '-comparacion-it.png') });
      }
      if (outflow && !ok) await page.screenshot({path: join(output, id + '-' + action + '-aviso.png')});
      let scale, baseline, sweep, depthFrequency, scaleLimit, prfLimited;
      if (process.env.EKO_VERIFY_SCALE || (action === 'lvot-vti' && !ok)) {
        await page.locator('#console-tab-imagen').click();
        const setting = async label => {
          const control = page.getByRole('slider', {name:label, exact:true});
          return await control.count() ? Number(await control.first().inputValue()) : null;
        };
        scale = await setting('Escala');
        const scaleControl = page.getByRole('slider', {name:'Escala', exact:true});
        if (await scaleControl.count()) scaleLimit = Number(await scaleControl.first().getAttribute('max'));
        prfLimited = await page.getByText(/Límite PRF por profundidad/).isVisible();
        baseline = await setting('Línea base');
        const pressed = page.getByRole('group',{name:'Velocidad de barrido',includeHidden:true}).locator('[aria-pressed="true"]');
        sweep = await pressed.count() ? Number(await pressed.first().textContent()) : null;
        depthFrequency = await page.locator('.img-hud .hud-tr span').nth(1).innerText();
        await page.locator('#console-tab-medir').click();
      }
      let mitralReport;
      if (action === 'mitral-mean-gradient') {
        await page.screenshot({path:join(output, id + '-gradiente-mitral.png')});
        await menu.click();
        await page.getByRole('menuitem', {name:/^Informe/}).click();
        const report = page.getByRole('article', {name:'Informe ecocardiográfico'});
        await report.waitFor();
        const result = report.locator('[data-derived="mitral-mean-gradient"]');
        mitralReport = await result.count() ? {
          value:point(await result.locator('.cr-val-cell').innerText()), context:point(await result.getAttribute('data-tip'))
        } : null;
        if (mitralReport) await result.screenshot({path:join(output, id + '-informe-mitral.png')});
        await button('← Simulador', page.getByRole('toolbar', {name:'Acciones del informe'})).click();
      }
      let lvotReport;
      if (action === 'lvot-peak-velocity') {
        await page.screenshot({path:join(output, id + '-estudio-tsvi.png')});
        await menu.click();
        await page.getByRole('menuitem', { name: /^Informe/ }).click();
        const report = page.getByRole('article', {name:'Informe ecocardiográfico'});
        await report.waitFor();
        const gradient = report.locator('[data-derived="lvot-dynamic-gradient"]');
        lvotReport = (await gradient.count()) ? {
          value:point(await gradient.locator('.cr-val-cell').innerText()), source:point(await gradient.getAttribute('data-tip')),
        } : null;
        if (lvotReport) await report.screenshot({path:join(output, id + '-informe-tsvi.png')});
        await button('← Simulador', page.getByRole('toolbar', {name:'Acciones del informe'})).click();
      }
      let plaxReport;
      if (action === 'plax-all') {
        const messages = startingProbe ? await page.evaluate(() => window.stopPlaxMessages()) : undefined;
        await menu.click();
        await page.getByRole('menuitem', {name:/^Informe/}).click();
        const report = page.getByRole('article', {name:'Informe ecocardiográfico'});
        await report.waitFor();
        const diameters = report.locator('[data-measurement="lvot-diameter"]');
        const area = report.locator('[data-derived="lvot-area"]');
        const measured = /TSVI ([\d.]+) cm/.exec(notice);
        assert.equal(await diameters.count(), measured ? 1 : 0, id + ': lecturas intermedias en el informe');
        assert.equal(await area.count(), measured ? 1 : 0, id + ': área sin diámetro definitivo');
        if (anatomy === 'rodero') assert.equal(measured, null, id + ': TSVI sin mapa nativo');
        plaxReport = {diameters:await diameters.count(), area:await area.locator('.cr-val-cell').allTextContents(),
          note:await report.locator('#informe-nota-lvot-area').allTextContents(), startingProbe, messages};
        if (measured && notice.includes('ambos lados')) assert.deepEqual(plaxReport.note, []);
        if (measured && (notice.includes('solo plano') || notice.includes('solo lado'))) assert.equal(plaxReport.note.length, 1);
        if (startingProbe) await report.screenshot({path:join(output,id + '-informe-plax.png')});
        await button('← Simulador', page.getByRole('toolbar', {name:'Acciones del informe'})).click();
      }
      let trReport;
      if (action === 'tr-vmax' && ok && !process.env.EKO_CAPTURE_BASELINE) {
        await menu.click();
        await page.getByRole('menuitem', { name: /^Informe/ }).click();
        const report = page.getByRole('article', { name: 'Informe ecocardiográfico' });
        const pressure = report.locator('[data-derived="rvsp"]');
        const mean = report.locator('[data-measurement="tr-vmax"] .cr-val-cell');
        await report.locator('[data-derived="rvsp"]').waitFor();
        const measuredRow = report.locator('tbody tr').filter({ hasText: trViewLabel });
        assert.equal(await measuredRow.count(), 1, 'Ventana en el informe: ' + (await report.innerText()));
        trReport = {
          windowLabel: trViewLabel,
          mean: point(await mean.innerText()),
          pressure: await pressure.locator('.cr-val-cell').innerText(),
          pad: await pressure.locator('.cr-param').innerText(),
          source: point(await pressure.getAttribute('data-tip')),
        };
        if (id === 'pulmonary-hypertension-rv') {
          await report.locator('tbody[data-section="pressures"]').screenshot({ path: join(output, 'informe-htp.png') });
        }
        await button('← Simulador', page.getByRole('toolbar', { name: 'Acciones del informe' })).click();
      }
      rows.push({ id, action, ok, value, notice, biplane, metrics, trReport, lvotReport, mitralReport, plaxReport, scale, scaleLimit, prfLimited, baseline, sweep, depthFrequency });
      await writeFile(join(output, 'consola.json'), JSON.stringify({ engine, rows, errors }, null, 2));
      console.log(id, action, ok, notice);
    }
  }
  assert.equal(rows.length, cases.length * actions.length);
  if (!process.env.EKO_CAPTURE_BASELINE)
    for (const r of rows) {
      if (r.action === 'av-vti' || r.action === 'lvot-vti') {
        const pw = r.action === 'lvot-vti';
        // Systolic LVOT flow in severe AR can be resolved in one window and exceed
        // single-gate PRF in another. Verify the displayed physical limit in the latter.
        if (pw && r.id === 'aortic-regurgitation-severe' && !r.ok) {
          assert.match(r.notice, /supera el rango PW sin ambigüedad/);
          assert.equal(r.prfLimited, true);
          assert.ok(Number.isFinite(r.scaleLimit) && Math.abs(r.scale - r.scaleLimit) <= 0.051);
          assert.match(r.depthFrequency, /1[.,]5 MHz/);
          assert.doesNotMatch(r.value, /\d\s*cm/);
          continue;
        }
        const fails = (pw ? ['hocm-sam'] : ['hocm-sam', 'mvp-primary-mr']).includes(r.id);
        assert.equal(r.ok, !fails, r.id + ' ' + r.action + ' ' + r.notice);
        if (fails) {
          assert.match(r.notice, pw ? /aliasing|rango PW/i : r.id === 'hocm-sam' ? /acelerado en el TSVI/ : /aurícula izquierda/);
          assert.doesNotMatch(r.metrics, /ΔPm|DVI/);
        } else if (pw && r.id === 'aortic-regurgitation-severe') {
          const signal = /VTI TSVI (\d+(?:\.\d+)?) cm \(Vmáx (\d+) cm\/s\)/.exec(r.notice);
          assert.ok(signal, r.notice);
          assert.ok(Number(signal[1]) > 25 && Number(signal[2]) > 150, r.notice);
        } else if (r.id === 'aortic-stenosis-severe' && !pw) {
          assert.match(r.notice, /Vmáx 4[.,]/);
          assert.match(r.metrics, /ΔPm 4\d mmHg/);
        }
        continue;
      }
      if (r.action === 'mitral-mean-gradient') {
        // The two canonical lines traverse the aortic regurgitant jet in this case.
        assert.equal(r.ok, r.id !== 'aortic-regurgitation-severe', r.id + ' ' + r.notice);
        if (r.ok) {
          assert.ok(r.mitralReport && r.notice.includes(r.mitralReport.value), r.notice);
          const view = process.env.EKO_MITRAL_VIEW === 'a3c' ? 'A3C' : 'A4C';
          assert.match(r.mitralReport.context, /lpm.*(sinusal|FA).*latido/);
          assert.ok(r.mitralReport.context.includes(view), r.mitralReport.context);
        } else {
          assert.match(r.notice, /no estimable.*insuficiencia aórtica/i);
          assert.equal(r.mitralReport, null);
        }
        continue;
      }
      if (r.action === 'lvot-peak-velocity') {
        assert.equal(r.ok, r.id === 'hocm-sam', r.id + ' ' + r.notice);
        if (r.ok) {
          const peak = r.notice.match(/(A[35]C) · Vmáx TSVI ([\d.]+) m\/s · gradiente pico (\d+) mmHg/);
          assert.ok(peak && r.lvotReport, r.notice);
          assert.ok(Math.abs(Number(peak[2]) / 4 - 1) <= 0.1);
          assert.ok(Math.abs(4 * Number(peak[2]) ** 2 - Number(peak[3])) < 0.7);
          assert.equal(r.lvotReport.value, peak[3] + ' mmHg');
          const compared = r.lvotReport.source.split('Comparación ')[1];
          assert.ok(compared, 'Falta la comparación entre ventanas');
          const speeds = [...compared.matchAll(/A[35]C ([\d.]+) m\/s/g)].map(m => Number(m[1]));
          assert.equal(Math.max(...speeds), Number(peak[2]), r.lvotReport.source);
          for (const label of [peak[1], peak[2], 'pico al', 'Cavidad VI','TSVI proximal','TSVI subaórtico'])
            assert.ok(r.lvotReport.source.includes(label), r.lvotReport.source);
        } else {
          assert.match(r.notice, /no estimable/);
          assert.equal(r.lvotReport, null);
        }
        continue;
      }
      if (r.action === 'tr-vmax') {
        const h = loadCaseById(r.id).hemodynamics;
        if (!h.trPresent) {
          assert.equal(r.ok, false);
          assert.match(r.notice, /no estimable/i);
          continue;
        }
        assert.ok(r.ok, r.id + ' ' + r.notice);
        const speeds = [...r.notice.matchAll(/(?:Apical|Paraesternal) ([\d.]+) m\/s/g)].map(m => Number(m[1]));
        const result = r.notice.match(/Vmáx IT ([\d.]+) m\/s.*?PSVD (\d+) mmHg \(PAD (\d+) mmHg\)/);
        assert.ok(result && speeds.length && r.notice.includes('Apical ') && r.notice.includes('Paraesternal '), r.notice);
        const speed = Number(result[1]), pressure = Number(result[2]), pad = Number(result[3]);
        assert.equal(speed, Math.max(...speeds));
        const reference = Math.sqrt((h.paspMmHg - h.rapMmHg) / 4);
        assert.ok(Math.abs(speed / reference - 1) <= 0.1, r.notice);
        assert.ok(Math.abs(4*speed*speed+pad-pressure)<1, r.notice);
        assert.ok(r.metrics.includes('PSVD ' + pressure + ' mmHg'), r.metrics);
        assert.equal(parseFloat(r.trReport.mean), speed);
        assert.equal(r.trReport.pressure, pressure + ' mmHg');
        assert.ok(r.trReport.pad.includes('PAD ' + pad + ' mmHg'));
        const selected = r.notice.match(/m\/s \((apical|paraesternal), media de (\d+) latidos/);
        assert.ok(selected && r.trReport.source.includes(selected[1]) && r.trReport.source.includes('prom. ' + selected[2] + ' lat.'), r.trReport.source);
        continue;
      }
      const fused = r.action === 'mitral-ea' && r.id === 'pericardial-effusion-tamponade';
      assert.equal(r.ok, !fused, r.id + ' ' + r.action + ' ' + r.notice);
      if (fused) assert.match(r.notice,/fusionadas/i);
      if (r.biplane) assert.match(r.biplane, /FEVI biplana.*%/);
    }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
