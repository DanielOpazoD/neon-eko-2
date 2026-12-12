// Replay real probe controls in an isolated development profile and exercise the normal measurement buttons.
import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const root = fileURLToPath(new URL('..', import.meta.url));
const inputs = resolve(process.argv[2] || join(root,'build/paso4-barrido-piloto'));
const output = resolve(process.argv[3] || join(root,'build/paso4-qa-flujo'));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright');
const server = await createServer({ root, logLevel:'error', server:{host:'127.0.0.1',port:0,hmr:false,watch:null} });
const technicalErrors = [];
let browser, page, step = 'inicio';
try {
  await server.listen();
  const origin = 'http://127.0.0.1:' + server.httpServer.address().port;
  browser = await chromium.launch({headless:true, executablePath:process.env.CHROMIUM_EXECUTABLE,
    args:['--use-gl=angle','--use-angle=metal','--disable-software-rasterizer','--disable-background-networking']});
  page = await browser.newPage({viewport:{width:1440,height:980},serviceWorkers:'block'});
  page.setDefaultTimeout(45000);
  page.on('pageerror',(e)=>technicalErrors.push(e.message));
  await page.route('**/*',(r)=>{
    if (/^https?:/.test(r.request().url()) && new URL(r.request().url()).origin !== origin) {
      technicalErrors.push(r.request().url()); return r.abort();
    }
    return r.continue();
  });
  await page.goto(origin);
  await page.locator('.splash').waitFor({state:'detached'});
  await page.evaluate(()=>window.__echotwin.useSimStore.getState().setMode('exam','normal-excellent-window'));
  const measureTab = page.getByRole('tab',{name:'Medir',exact:true}).first();
  await measureTab.click();
  async function acquire(mode, name) {
    step = mode + '/' + name;
    const data = JSON.parse(await readFile(join(inputs,'normal-excellent-window',mode,name+'.json')));
    const id = mode==='pw' ? 'lvot-vti' : 'av-vti';
    const existing = await page.evaluate((id)=>window.__echotwin.useSimStore.getState().measurements.filter(m=>m.measurementId===id).length,id);
    await page.evaluate((q)=>{
      const st = window.__echotwin.useSimStore.getState();
      if (st.frozen) st.toggleFreeze();
      st.setBackend('webgl2'); st.setQuality('high'); st.setModality(q.modality);
      // A recording contains the grip quaternion as well as the dials. setProbe would instead start
      // a new gesture from the hand's previous orientation, producing a different acoustic beam.
      window.__echotwin.useSimStore.setState({probe:q.probe,presetAnim:null});
      st.setSettings(q.settings); st.setSpectral(q.spectral);
      st.setCursor(q.cursorThetaRad,q.gateDepthCm);
    },data.acquisition);
    await page.waitForFunction(q=>{
      const h=window.__echotwin.useHudStore.getState().hud, a=h?.acquisition;
      return h?.stats.gpu==='ok' && h.strip.kind==='spectral' && !h.frozen && a?.modality===q.modality &&
        JSON.stringify(a.probe)===JSON.stringify(q.probe) && Math.abs(a.gateDepthCm-q.gateDepthCm)<1e-4 &&
        Math.abs(a.cursorThetaRad-q.cursorThetaRad)<1e-4;
    },data.acquisition);
    const start = await page.evaluate(()=>window.__echotwin.useHudStore.getState().hud.timeS);
    await page.waitForFunction(t=>window.__echotwin.useHudStore.getState().hud.timeS>t+4.2,start);
    await page.getByRole('button',{name:mode==='pw'?'Auto VTI TSVI':'Auto VTI VAo',exact:true}).click();
    await page.waitForFunction(({id,existing})=>window.__echotwin.useSimStore.getState().measurements.filter(m=>m.measurementId===id).length>existing ||
      document.querySelector('.auto-notice-row.err'),{id,existing});
    assert.equal(await page.locator('.auto-notice-row.err').count(),0);
    console.log('Medición en consola',mode,name);
    return page.evaluate(id=>{
      const m=window.__echotwin.useSimStore.getState().measurements.filter(m=>m.measurementId===id).at(-1);
      const placement=m.technique.findings.find(f=>f.code==='placement');
      return { id:m.id, vti:m.value, colocacion:placement.level, detalle:placement.message };
    },id);
  }
  const off=await acquire('pw','tilt-p6');
  assert.equal(off.colocacion,'invalid');
  const corrected=await acquire('pw','principal');
  assert.equal(corrected.colocacion,'ok');
  const av=await acquire('cw','principal');
  await page.getByLabel('Modo del producto').selectOption('sandbox');
  // leaving an unfinished exam asks first
  await page.getByRole('alertdialog').getByRole('button',{name:'Sí',exact:true}).click();
  const group=page.locator('.auto-group').filter({has:page.locator('[data-auto-action="lvot-vti"]')});
  const ratio=(corrected.vti/av.vti).toFixed(2);
  await group.getByText('DVI '+ratio,{exact:true}).waitFor();
  async function reportRows() {
    // Navigate to the same report rendered from Menú > Informe.
    await page.evaluate(()=>window.__echotwin.useSimStore.getState().setUi({screen:'report'}));
    await page.locator('.cr-top-actions').waitFor();
    const rows=await page.locator('[data-derived] .cr-param').allTextContents();
    await page.evaluate(()=>window.__echotwin.useSimStore.getState().setUi({screen:'simulator'}));
    await measureTab.click();
    return rows;
  }
  step='DVI sin diámetro';
  const withoutDiameter=await reportRows();
  const dvi='Índice de velocidades (VTI)', sv='Volumen sistólico (Doppler)', ava='AVA por continuidad';
  assert.ok(withoutDiameter.includes(dvi) && !withoutDiameter.includes(ava));
  step='diámetro de TSVI en PLAX';
  await page.locator('[data-auto-action="plax-all"]').click();
  await page.waitForFunction(()=>window.__echotwin.useSimStore.getState().measurements.some(m=>m.measurementId==='lvot-diameter'));
  const diameter=await page.evaluate(()=>window.__echotwin.useSimStore.getState().measurements.find(m=>m.measurementId==='lvot-diameter').value);
  const full=await reportRows();
  assert.ok([sv,ava,dvi].every(label=>full.includes(label)));
  step='hoja con el único PW fuera del TSVI';
  await page.evaluate(id=>window.__echotwin.useSimStore.getState().removeMeasurement(id),corrected.id);
  await group.getByRole('status').filter({hasText:'VTI registrado fuera del TSVI'}).waitFor();
  assert.equal(await group.locator('[data-auto-action="lvot-vti"]').getAttribute('aria-describedby'),
    await group.getByRole('status').getAttribute('id'));
  assert.equal(await group.locator('[data-auto-action="lvot-vti"] .auto-tile-val').innerText(),off.vti.toFixed(1)+' cm');
  assert.doesNotMatch(await group.innerText(),/\b(?:DVI|VS|AVA)\s+\d/);
  await mkdir(output,{recursive:true});
  await group.screenshot({path:join(output,'pw-fuera-del-tsvi.png')});
  const rejected=await reportRows();
  assert.ok([sv,ava,dvi].every(label=>!rejected.includes(label)));
  assert.deepEqual(technicalErrors,[]);
  const report={navegador:browser.version(), PW_descentrado:off, PW_recentrado:corrected, CW:av,
    diametro_PLAX_cm:diameter, DVI_sin_diametro:ratio, tres_derivados_con_PW_centrado:true,
    derivados_con_solo_PW_fuera_de_lugar:0, valor_bruto_conservado:true, errores:technicalErrors};
  await writeFile(join(output,'consola.json'),JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify(report));
} catch (e) {
  console.error(step, page && await page.locator('body').innerText({timeout:3000}).catch(()=>''), technicalErrors); throw e;
} finally {await browser?.close();await server.close();}
