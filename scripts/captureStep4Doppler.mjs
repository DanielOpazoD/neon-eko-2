// Capture calibrated PW/CW acquisitions from the release simulator, using its own gated cursor,
// spectral samples, automatic trace, display painter and Metal B-mode renderer.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { createServer } from 'vite';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const { values } = parseArgs({ options: {
  out: { type: 'string' }, controls: { type: 'boolean' }, 'replay-cursors': { type: 'string' },
  'pilot-sweep': { type: 'boolean' },
} });
const pilot = values['pilot-sweep'];
if (pilot && (values.controls || values['replay-cursors'])) throw Error('El barrido del piloto utiliza su propio cursor central');
const out = resolve(values.out || join(root, pilot ? 'build/paso4-barrido-piloto' :
  values.controls ? 'build/paso4-controles' : 'build/paso4-adquisiciones'));
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright');
const scenarios = [
  { modality: 'pw', caseId: 'normal-excellent-window' },
  { modality: 'cw', caseId: 'aortic-stenosis-severe' },
];
const controls = [
  { modality: 'pw', caseId: 'normal-excellent-window', plane: 'a4c', targetId: 'mitral-inflow', folder: 'pw-mitral-normal' },
  { modality: 'cw', caseId: 'normal-excellent-window', folder: 'cw-aortico-normal' },
  { modality: 'cw', caseId: 'hocm-sam', folder: 'cw-mcho' },
];
const views = [
  { name: 'principal', deltaTiltDeg: 0 }, { name: 'tilt-m4-25', deltaTiltDeg: -4.25 },
  { name: 'tilt-m2', deltaTiltDeg: -2 }, { name: 'tilt-p2', deltaTiltDeg: 2 },
  { name: 'tilt-p4', deltaTiltDeg: 4 },
];
const pilotCases = ['normal-excellent-window','aortic-stenosis-severe','hocm-sam','hfref-severe-mr','inferior-rwma'];
const pilotScenarios = pilotCases.flatMap(caseId => ['pw','cw'].map(modality =>
  ({ caseId, modality, folder: join(caseId, modality) })));
const pilotViews = [0, -6, -3, 3, 6].map(degrees => ({ deltaTiltDeg: degrees,
  name: degrees ? 'tilt-' + (degrees < 0 ? 'm' : 'p') + Math.abs(degrees) : 'principal' }));

async function readCursor(file, scenario, expectedTilt) {
  const source = await readFile(file);
  const previous = JSON.parse(source);
  assert(previous.caseId === scenario.caseId && previous.modality === scenario.modality &&
    previous.deltaTiltDeg === expectedTilt, 'Fuente incompatible para el cursor: ' + file);
  if (!previous.target.ok) return null;
  const { cursorThetaRad: thetaRad, gateDepthCm: depthCm } = previous.acquisition;
  assert(Number.isFinite(thetaRad) && Number.isFinite(depthCm), 'Cursor inválido: ' + file);
  return { target: previous.target, thetaRad, depthCm, sourceSha256: createHash('sha256').update(source).digest('hex') };
}

async function capture({ modality, caseId, deltaTiltDeg, name, plane = 'a5c', targetId, replay, allowEmptyRay }) {
  const [{ SimulatorCore }, { baseInput }, { loadCaseById }, { createWebgl2Renderer },
    { nudgedControl }, { spectralDefaultsFor }, { paintSpectralStripColumn, buildSpectralRowMap },
    { Structure, Tissue, makeSample }, { classifyHeart }, { computeHeartPose }, { torsoToHeart },
    { buildFlowParams, sampleFlow }, { cycleStateAt }, { dot, add, scale }] = await Promise.all([
    import('/src/simulator/core/simulatorCore.ts'), import('/src/simulator/core/baseInput.ts'),
    import('/src/cases/index.ts'), import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
    import('/src/simulator/probe/pose.ts'), import('/src/simulator/doppler/spectral/spectrum.ts'),
    import('/src/simulator/core/strip/stripPainter.ts'), import('/src/simulator/anatomy/tissue.ts'),
    import('/src/simulator/anatomy/classify.ts'),import('/src/simulator/anatomy/heartPose.ts'),
    import('/src/simulator/anatomy/heartFrame.ts'),import('/src/simulator/doppler/flow-primitives/flowField.ts'),
    import('/src/simulator/cardiac-cycle/cycleModel.ts'),import('/src/core/vec3.ts'),
  ]);
  const ensure = (success, msg) => { if (!success) throw Error(msg); };
  const gpuCanvas = new OffscreenCanvas(8, 8);
  const gpu = createWebgl2Renderer(gpuCanvas);
  ensure(gpu.renderer, gpu.reason);
  const gl = gpuCanvas.getContext('webgl2');
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const device = ext && gl.getParameter(ext.UNMASKED_RENDERER_WEBGL);
  ensure(device && /Metal/.test(device) && !/SwiftShader|Software|llvmpipe/i.test(device), 'Expected physical Metal: '+device);
  const model = loadCaseById(caseId);
  ensure(model.id === caseId, 'Unknown case');
  const input = baseInput({ modality:'2d', quality:'high', anatomy:'analytic', imageFormation:'lattice',
    rendererBackend:'webgl2', display:{width:640,height:640}, needStructure:true, needSegments:false });
  const core = new SimulatorCore(model,input,{createGpu:()=>gpu});
  function advance(count, checkDuplex = false) {
    let last;
    for (let i=0;i<count;i++) {
      if (last?.rgba.byteLength) core.recycle(last.rgba);
      last?.bitmap?.close();
      last = core.step(1/30);
      ensure(last?.stats.backend === 'webgl2-procedural' && last.stats.gpuLive === 'ok' && !gl.isContextLost(),
        'Production WebGL2 acquisition lost');
      if (checkDuplex) ensure(last.stats.present === 'cpu' || last.strip.kind === null, 'Expected live spectral raster '+JSON.stringify([last.strip.kind,last.stats.present]));
      else ensure(last.stats.present === 'gpu' && last.stats.imagen === 'red', 'Expected Metal B-mode presentation');
    }
    return last;
  }
  const guidedGate = () => targetId ? core.request({kind:'autoDopplerTarget',target:targetId}).result :
    modality === 'pw' ? core.request({kind:'autoLvotGate'}).result :
    core.request({kind:'autoDopplerTarget',target:'av-cw'}).result;
  try {
    const main = core.request({kind:'canonicalControl',viewId:plane}).control;
    const probe = nudgedControl(main, deltaTiltDeg, 0);
    core.setInput({...input,probe});
    const duplexStart = advance(36);
    duplexStart.bitmap?.close();
    const suggestedTarget = guidedGate();
    // For a paired comparison, repeat the original operator placement even if the valve moved.
    // The new guidance result is recorded separately so its own accuracy can still be assessed.
    const target = replay ? replay.target : suggestedTarget;
    const common = { caseId, modality, deltaTiltDeg, probe, seed:model.seed, device,
      view:duplexStart.view?.bestViewId, input2D:input.settings, target };
    if (replay) common.cursorReplay = { sourceSha256: replay.sourceSha256, suggestedTarget };
    if (!target.ok) return {metadata:common};
    const baselineShiftMps = targetId ? (target.recommendedBaselineShiftMps ?? 0) : (modality === 'pw' ? -0.25 : -1.5);
    const spectral = { ...spectralDefaultsFor(modality), baselineShiftMps,
      gainDb:0, sweepSpeedMmPerS:25, stripTintMap:'gray', reject:0 };
    // On the console the depth dial is graduated in millimetres. Use the first station at
    // or beyond the suggested gate to sample the LVOT side of the ventricular junction.
    const depth = replay ? replay.depthCm : modality==='pw' && !targetId && name!=='guiada' ? Math.ceil(target.rCm*10-1e-8)/10 : target.rCm;
    const theta = replay ? replay.thetaRad : target.thetaRad;
    const acquisition = {...input, probe, modality, spectral, cursorThetaRad:theta, gateDepthCm:depth};
    core.setInput(acquisition);
    const gates = [];
    let last;
    // Four full sweep seconds plus margin to guarantee 3 complete beats and written samples in every column.
    for (let i=0;i<150;i++) {
      if (last?.rgba.byteLength) core.recycle(last.rgba);
      last = advance(1,true);
      if (last.gate && last.strip.kind==='spectral') gates.push({ phase:last.phase, timeS:last.timeS, beatIndex:last.beatIndex, gate:last.gate });
    }
    const strip = last.strip;
    const samples = core.spectralStrip;
    const width = samples.cols, height = strip.height;
    ensure(samples.display?.length === width*256 && width === strip.width, 'Incomplete spectral buffer');
    const head = samples.head % width;
    const order = Array.from({length:width}, (_,i)=>(head+i)%width);
    const columnTimeS = order.map(index=>samples.sampleTimeS[index]);
    const beatIndex = order.map(index=>samples.beatIndex[index]);
    ensure(columnTimeS.every((t,i)=>t>0 && (!i || Math.abs(t-columnTimeS[i-1]-strip.secondsPerColumn)<1e-8)),
      'Gap in time-calibrated raster');
    const rowVelocityMps = Array.from({length:height}, (_,y)=>
      strip.topValue-(y+0.5)/height*(strip.topValue-strip.bottomValue));
    const pixels = new Uint8ClampedArray(width*height*4);
    const rowMap = buildSpectralRowMap(height);
    // Apply the exact native postprocess at each pixel while leaving room for the zero-velocity row
    // and oldest column to show the signal ordinarily covered by the two electronic markers.
    for (let c=0;c<width;c++) paintSpectralStripColumn(c,pixels,rowMap,samples.display,width,0,-1,'neutral-gray');
    const baselineRow = Math.round(height*strip.topValue/(strip.topValue-strip.bottomValue));
    const screen = new Uint8Array(last.rgba);
    const ctx = document.createElement('canvas');
    ctx.width=width; ctx.height=height;
    const raster = ctx.getContext('2d'), img = raster.createImageData(width,height);
    let checked = 0;
    for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
      const col=order[x], dst=4*(y*width+x), src=4*(y*width+col), intensity=pixels[src];
      if(col!==strip.headColumn && y!==baselineRow) {
        ensure(screen[((strip.y+y)*last.width+col)*4]===intensity,'Display mismatch in clean raster');
        checked++;
      }
      img.data[dst]=img.data[dst+1]=img.data[dst+2]=intensity; img.data[dst+3]=255;
    }
    raster.putImageData(img,0,0);
    const phaseMarks = last.acquisition?.phaseMarks ?? core.phaseMarks();
    const centralGates = gates.filter(f=>f.phase>=phaseMarks.ejectionStart+0.2*(phaseMarks.ejectionEnd-phaseMarks.ejectionStart) &&
      f.phase<=phaseMarks.ejectionEnd-0.2*(phaseMarks.ejectionEnd-phaseMarks.ejectionStart));
    const angles = centralGates.map(f=>f.gate.flowAngleDeg).filter(Number.isFinite).sort((a,b)=>a-b);
    const byGateStructure={}, rayHistogram={};
    for (const f of centralGates) {
      const atGate = Structure[f.gate.structure]??String(f.gate.structure);
      byGateStructure[atGate]=(byGateStructure[atGate]??0)+1;
      for(const id of f.gate.lineStructures) {
        const label=Structure[id]??String(id);
        rayHistogram[label]=(rayHistogram[label]??0)+1;
      }
    }
    // Audit the model lumen along the physical central ray, independently of the native
    // trace. CW integrates a beam volume, so this records jet interception rather than
    // reproducing or modifying the strip. PW inspects the selected sample volume only.
    const {heart,thorax,tables} = core.models;
    const beam = last.probeBeam;
    const vector = key=>({x:beam[key][0],y:beam[key][1],z:beam[key][2]});
    const dir = add(scale(vector('forward'),Math.cos(theta)),scale(vector('lateral'),Math.sin(theta)));
    const origin = torsoToHeart(heart.frame,vector('origin'));
    const dirLocal = {x:dot(dir,heart.frame.ex),y:dot(dir,heart.frame.ey),z:dot(dir,heart.frame.ez)};
    const flowModel = buildFlowParams(model,heart,tables,thorax);
    const ts = makeSample(), fs={vx:0,vy:0,vz:0,dispersion:0,present:0};
    const firstDepth = modality==='pw'?depth-spectral.gateLengthCm/2:1.5;
    const lastDepth = modality==='pw'?depth+spectral.gateLengthCm/2:input.settings.depthCm-0.5;
    const rayAudit = {};
    for(let ip=0;ip<32;ip++) {
      const phase=phaseMarks.ejectionStart+(ip+0.5)*(phaseMarks.ejectionEnd-phaseMarks.ejectionStart)/32;
      const pose=computeHeartPose(heart,cycleStateAt(tables,phase));
      for(let ir=0;firstDepth+ir*.025<=lastDepth+1e-8;ir++) {
        const r=firstDepth+ir*.025,p=add(origin,scale(dirLocal,r));
        if (!classifyHeart(heart,pose,p.x,p.y,p.z,ts) || ts.tissue!==Tissue.Blood) continue;
        sampleFlow(flowModel,tables,pose,phase,p.x,p.y,p.z,fs,ts.structure);
        if (!fs.present) continue;
        const projected=-(fs.vx*dirLocal.x+fs.vy*dirLocal.y+fs.vz*dirLocal.z);
        const key=Structure[ts.structure]??String(ts.structure);
        if (!rayAudit[key] || Math.abs(rayAudit[key].projectedMps)<Math.abs(projected)) {
          rayAudit[key]={projectedMps:projected,trueSpeedMps:Math.hypot(fs.vx,fs.vy,fs.vz),depthCm:r,phase};
        }
      }
    }
    if (!allowEmptyRay) ensure(Object.keys(rayAudit).length>0,'No anatomical flow along target ray');
    const nativeTrace = core.request({kind:'autoTraceBeat'}).result;
    if (targetId === 'mitral-inflow') {
      const diastolic = core.request({kind:'autoMeasureStrip',target:targetId}).result;
      ensure(diastolic.ok, 'Missing native mitral E/A measurement');
      common.diastolicMeasurement = diastolic;
    }
    if (nativeTrace.ok) {
      const first = Math.floor(nativeTrace.x0/nativeTrace.pixelsPerColumn);
      nativeTrace.columnIndices = nativeTrace.velocitiesMps.map((_,i)=>(first+i-head+width)%width);
      nativeTrace.firstTimeS=columnTimeS[nativeTrace.columnIndices[0]];
      ensure(nativeTrace.columnIndices.every(i=>beatIndex[i]===nativeTrace.beatIndex),'Native trace to time mapping failed');
    }
    const axes = {columnTimeS, beatIndex, columnPhase:order.map(index=>samples.phase[index]), rowVelocityMps };
    const median = angles.length ? (angles[(angles.length-1)>>1]+angles[angles.length>>1])/2 : null;
    return {metadata:{...common, acquisition, strip, axes, nativeTrace, rayAudit, phaseMarks, rrS:last.rrS,
      midEjection:{frames:centralGates.length,medianFlowAngleDeg:median,structureAtGate:byGateStructure,
        crossedByRay:rayHistogram,peakFlowStructure:modality==='pw'?Structure[last.gate.peakFlowStructure]??null:null},
      pixelCheck:{compared:checked,equal:true,baselineRow,sweepHead:strip.headColumn},
      pipeline:{backend:last.stats.backend,formation:last.stats.imagen,presentDuplex:last.stats.present,
        presentTargeting:duplexStart.stats.present}}, png:ctx.toDataURL('image/png').split(',')[1]};
  } finally {core.dispose();}
}

const server = await createServer({root,configFile:join(root,'vite.config.ts'),logLevel:'error',
  server:{host:'127.0.0.1',port:0,hmr:false,watch:null},plugins:[{name:'step4-acquisition',configureServer(s) {
    s.middlewares.use('/__step4', (_,res)=>{res.setHeader('Content-Type','text/html');res.end('<!doctype html><title>PW/CW</title>');});
  }}]});
let browser;
try {
  await server.listen();
  const url='http://127.0.0.1:'+server.httpServer.address().port+'/__step4';
  browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_EXECUTABLE,
    args:['--disable-software-rasterizer','--enable-webgl','--use-gl=angle','--use-angle=metal']});
  const records=[];
  for (const scenario of pilot ? pilotScenarios : values.controls ? controls : scenarios) {
    const folder=join(out,scenario.folder ?? scenario.modality);
    await mkdir(folder,{recursive:true});
    const acquisitions = pilot ? pilotViews : values.controls ? [views[0]] : scenario.modality==='pw' ? [...views, {name:'guiada',deltaTiltDeg:0}] : views;
    for(const view of acquisitions) {
      const page=await browser.newPage();
      try {
        await page.goto(url);
        let replay, result;
        if (values['replay-cursors']) {
          const file = join(values['replay-cursors'],scenario.folder ?? scenario.modality,view.name+'.json');
          replay = await readCursor(file, scenario, view.deltaTiltDeg);
          assert(replay, 'Falta un cursor en ' + file);
        } else if (pilot && view.deltaTiltDeg !== 0) {
          replay = await readCursor(join(folder, 'principal.json'), scenario, 0);
          if (!replay) result = { metadata: { ...scenario, ...view, target: { ok: false, reason: 'Sin cursor central' } } };
        }
        const {metadata,png}=result ?? await page.evaluate(capture,{...scenario,...view,replay,allowEmptyRay:pilot});
        assert(pilot || metadata.target.ok || view.deltaTiltDeg!==0,'Missing primary target');
        if(png) {
          const bytes=Buffer.from(png,'base64');
          await writeFile(join(folder,view.name+'.png'),bytes);
          metadata.pngSha256=createHash('sha256').update(bytes).digest('hex');
        }
        metadata.chromium=browser.version();
        await writeFile(join(folder,view.name+'.json'),JSON.stringify(metadata,null,2)+'\n');
        const row={modality:scenario.modality,view:view.name,tilt:metadata.deltaTiltDeg,
          angle:metadata.midEjection?.medianFlowAngleDeg??null,peakStructure:metadata.midEjection?.peakFlowStructure??null,
          guided:metadata.target.ok,trace:metadata.nativeTrace?.ok??false,vmax:metadata.nativeTrace?.vmaxMps??null,
          vti:metadata.nativeTrace?.vtiCm??null};
        if (values.controls) row.control = scenario.folder;
        if (pilot) row.caseId = scenario.caseId;
        records.push(row); console.log(row.modality,row.view,JSON.stringify(row));
      } finally {await page.close();}
    }
  }
  await writeFile(join(out,'series.json'),JSON.stringify(records,null,2)+'\n');
} finally {await browser?.close();await server.close();}
