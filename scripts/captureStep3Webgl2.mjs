// Acquire lossless masks and B-mode viewing cines from the simulator's physical WebGL2 pipeline.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, open, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { gzipSync } from 'node:zlib';
import { createServer } from 'vite';

const repo = fileURLToPath(new URL('..', import.meta.url));
const { values } = parseArgs({ options: {
  root: { type: 'string', default: repo }, out: { type: 'string' }, raw: { type: 'string' },
  protocol: { type: 'string', default: 'anatomia' }, case: { type: 'string' }, series: { type: 'string' },
  'controls-from': { type: 'string' },
}});
if (!values.out || !['anatomia', 'maniobras'].includes(values.protocol))
  throw Error('Supply --out <directory> and --protocol anatomia|maniobras');
const project = resolve(values.root);
const out = resolve(values.out);
await mkdir(out, { recursive: true });
const raw = values.raw ? resolve(values.raw) : await mkdtemp(join(tmpdir(), 'eko-cine-'));
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const display = { width: 480, height: 400 };
const fps = 24;
const structures = { lv:1, septal:2, lateral:3, anterior:4, inferior:5, rv:7, la:9, ra:11,
  mlAnterior:13, mlPosterior:14, av:15, tv:16, root:17, lvot:18, papillary:20, pv:32,
  mitralAnnulus:33, tricuspidAnnulus:34, chordae:35, rvPapillary:41 };
const maneuvers = [
  { id:'a4c-a5c', view:'a4c', target:'a5c', axis:'tiltDeg', entryTilt:4.25 },
  { id:'a4c-a2c', view:'a4c', target:'a2c', axis:'rotationDeg' },
  { id:'plax-psax', view:'plax', target:'psax-pm', axis:'rotationDeg' },
];
const digest = data => createHash('sha256').update(data).digest('hex');
const json = (path, obj) => writeFile(path, JSON.stringify(obj, null, 2)+'\n');
async function sourceId() {
  const src = join(project,'src/simulator'), hash = createHash('sha256');
  async function visit(directory) {
    const entries = (await readdir(directory, { withFileTypes:true })).sort((a,b)=>a.name.localeCompare(b.name,'en'));
    for (const entry of entries) {
      const path = join(directory,entry.name);
      if (entry.isDirectory()) await visit(path);
      if (entry.isFile() && !entry.name.includes('.test.')) {
        hash.update(relative(src,path)+'\0'); hash.update(await readFile(path));
      }
    }
  }
  await visit(src);
  return hash.digest('hex');
}

// This function is serialized by Playwright and runs inside the browser.
async function acquire({ task, caseId, controls, frames, fps, display, structures }) {
  const [{ SimulatorCore }, { baseInput }, { loadCaseById }, { createWebgl2Renderer },
    { nudgedControl, poseFromControl, beamFrameFromPose }, { buildCaseModels }] = await Promise.all([
    import('/src/simulator/core/simulatorCore.ts'), import('/src/simulator/core/baseInput.ts'),
    import('/src/cases/index.ts'), import('/src/simulator/renderer/gpu/webgl2Renderer.ts'),
    import('/src/simulator/probe/pose.ts'), import('/src/simulator/anatomy/caseModels.ts'),
  ]);
  const model = loadCaseById(caseId);
  if (model.id !== caseId) throw Error('Unknown case '+caseId);
  const input = baseInput({quality:'high',modality:'2d',anatomy:'analytic',imageFormation:'lattice',
    rendererBackend:'webgl2',display,needStructure:true,needSegments:false});
  if(input.settings.tintMap!=='gray') throw Error('Lossless gray capture requires the achromatic display map');
  const gpuCanvas = new OffscreenCanvas(4,4);
  const gpu = createWebgl2Renderer(gpuCanvas);
  if (!gpu.renderer) throw Error(gpu.reason);
  const gl = gpuCanvas.getContext('webgl2');
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const gpuName = ext && gl.getParameter(ext.UNMASKED_RENDERER_WEBGL);
  if (!gpuName || /swiftshader|llvmpipe|softpipe|swrast|software|WARP/i.test(gpuName)) throw Error('Physical WebGL2 unavailable: '+gpuName);
  let shader;
  const render = gpu.renderer.renderDisplay.bind(gpu.renderer);
  gpu.renderer.renderDisplay = (scene,...args) => {
    shader = scene.scatterGpu?.key ?? 'lattice';
    return render(scene,...args);
  };
  const canvas = document.createElement('canvas');
  Object.assign(canvas,display);
  const ctx = canvas.getContext('2d',{willReadFrequently:true});
  const core = new SimulatorCore(model,input,{createGpu:()=>gpu});
  function canonical(viewId) {
    const response = core.request({kind:'canonicalControl',viewId});
    if(response?.kind!=='canonicalControl') throw Error('Missing '+viewId);
    return response.control;
  }
  const rows=[];
  try {
    const native = canonical(task.view);
    const start = controls?.start ?? (task.fixedTilt ? nudgedControl(native,task.fixedTilt,0) : native);
    const targetPreset = task.target ? canonical(task.target) : null;
    let targetBeam = null;
    if (targetPreset) {
      const { thorax } = buildCaseModels(model,input.patient);
      const beam = beamFrameFromPose(poseFromControl(thorax,targetPreset));
      targetBeam = Object.fromEntries(['origin','forward','lateral','normal'].map(k=>[k,[beam[k].x,beam[k].y,beam[k].z]]));
    }
    let delta = task.axis ? (controls?.delta ?? targetPreset[task.axis]-start[task.axis]) : 0;
    if(task.axis==='rotationDeg') delta=((delta+540)%360)-180;
    let polar, sector;
    for (let i=0;i<frames;i++) {
      const ease = t => {
        const u = Math.max(0, Math.min(1,t));
        return u*u*(3-2*u);
      };
      let amount = task.axis ? ease((i-29)/24)*delta : 0;
      let stage = task.axis ? (i<30?'inicio':i>=53?'destino':'barrido') : 'fija';
      if (task.entryTilt) {
        amount = ease((i-29)/12)*task.entryTilt + ease((i-65)/24)*(delta-task.entryTilt);
        stage = i<30?'inicio':i<41?'barrido':i<=65?'entrada':i<89?'barrido':'destino';
      }
      const probe = task.axis ? nudgedControl(start,task.axis==='tiltDeg'?amount:0,task.axis==='rotationDeg'?amount:0) : start;
      for(const key of ['u','v','pressure','tiltDeg','rotationDeg','rockDeg']) if(key!==task.axis && Math.abs(probe[key]-start[key])>1e-9)
        throw Error('Unexpected movement in '+key);
      shader=null;
      core.setInput({...input,probe});
      const f = core.step(1/fps);
      if (!f || f.frameId!==i+1 || Math.abs(f.timeS-(i+1)/fps)>1e-8 ||
          f.stats.backend!=='webgl2-procedural' || f.stats.console!=='gpu' || f.stats.present!=='gpu' ||
          f.stats.gpuLive!=='ok' || shader!=='lattice' || f.stats.imagen!=='red' || f.stats.anatomy!=='analítica' ||
          f.stats.tier!=='high' || gl.isContextLost() || !f.bitmap || !f.acquisition ||
          JSON.stringify(probe)!==JSON.stringify(f.acquisition.probe)) throw Error('Acquisition mismatch '+caseId+':'+i);
      if(f.structure.length!==f.polar.lines*f.polar.samples) throw Error('Missing structure labels');
      polar??=f.polar; sector??=f.sector;
      ctx.drawImage(f.bitmap,0,0);
      f.bitmap.close();
      const pixels=ctx.getImageData(0,0,display.width,display.height).data;
      const grayLength=pixels.length/4;
      const body=new Uint8Array(grayLength+f.structure.length);
      for(let j=0;j<grayLength;j++) body[j]=pixels[4*j];
      body.set(f.structure,grayLength);
      const response=await fetch('/__step3/frame?i='+i,{method:'POST',body});
      if(!response.ok) throw Error('Frame storage failed: '+await response.text());
      const hist=new Uint32Array(256);
      for(const value of f.structure) hist[value]++;
      const counts=Object.fromEntries(Object.entries(structures).map(([k,v])=>[k,hist[v]]));
      rows.push({i, timeS:f.timeS,phase:f.phase,beat:f.beatIndex,stage,
        delta:amount, probe, beam:f.probeBeam, counts, bestView:f.view?.bestViewId??null, score:f.view?.score??null});
    }
    return {caseId,title:model.title,seed:model.seed,task, gpuName,backend:'webgl2-procedural',console:'gpu',present:'gpu',
      shader:'lattice', anatomy:'analytic',fps,frames,display,polar,sector,input:input.settings,start,delta,targetPreset,targetBeam,rows};
  } finally { core.dispose(); }
}

let browser, server, sink;
try {
  server = await createServer({root:project,configFile:join(project,'vite.config.ts'),server:{host:'127.0.0.1',port:0,hmr:false,watch:null},
    logLevel:'error',plugins:[{name:'step3-cine',configureServer(server) {
      server.middlewares.use(async (req,res,next)=>{
        const url=new URL(req.url,'http://127.0.0.1');
        if(url.pathname==='/__step3/') {res.setHeader('content-type','text/html');res.end('<!doctype html><title>Cine</title>');return;}
        if(url.pathname!=='/__step3/frame') return next();
        try {
          assert.equal(req.method,'POST'); assert(sink);
          const body=[]; for await(const chunk of req) body.push(chunk);
          await sink(Number(url.searchParams.get('i')),Buffer.concat(body));
          res.writeHead(204).end();
        } catch(e) {res.writeHead(500).end(String(e));}
      });
    }}]});
  await server.listen();
  const url='http://127.0.0.1:'+server.httpServer.address().port+'/__step3/';
  const args=['--enable-webgl','--disable-software-rasterizer','--use-gl=angle','--use-angle=metal'];
  browser=await chromium.launch({executablePath:process.env.CHROMIUM_EXECUTABLE,headless:true,args});
  const cdp=await browser.newBrowserCDPSession();
  const {gpu}=await cdp.send('SystemInfo.getInfo');
  assert.match(gpu.featureStatus.webgl,/^enabled/);
  const index=await browser.newPage();
  await index.goto(url);
  const catalogue=await index.evaluate(async()=> (await import('/src/cases/index.ts')).listCases());
  await index.close();
  assert.equal(catalogue.length,10);
  await json(join(out,'adquisicion.json'),{catalogue,structures,chrome:browser.version(),devices:gpu.devices,
    softwareRasterizationDisabled:true,args,sourceTreeSha256:await sourceId(), fps, protocol:values.protocol, display,
    mask:'uint8 [frame,line,sample] gzip; same labels as Structure', gray:'uint8 [frame,y,x], red channel of achromatic presentation'});
  for(const {id:caseId} of catalogue) {
    if(values.case && values.case!==caseId) continue;
    const path=join(out,caseId), scratch=join(raw,caseId);
    await mkdir(path,{recursive:true}); await mkdir(scratch,{recursive:true});
    const targets=values.protocol==='maniobras'?maneuvers:
      ['a4c','plax',...(['aortic-stenosis-severe','aortic-regurgitation-severe'].includes(caseId)?['psax-av']:[]),
        ...(caseId==='mitral-stenosis-severe'?['psax-mv']:[])].map(view=>({id:view,view})).concat([
          {id:'a4c-mitral-oblicua',view:'a4c',fixedTilt:-7},
        ]);
    for(const task of targets) {
      if(values.series && values.series!==task.id) continue;
      const frames = values.protocol === 'anatomia' ? 36 : task.entryTilt ? 120 : 84;
      const stem=join(path,task.id), rawPath=join(scratch,task.id+'.gray');
      const controls=values['controls-from'] ? JSON.parse(await readFile(join(resolve(values['controls-from']),caseId,task.id+'.json'),'utf8')) : null;
      const page=await browser.newPage();
      const fd=await open(rawPath,'w');
      const masks=[], imageHash=createHash('sha256');
      try {
        sink=async (i,bytes)=>{
          assert.equal(i,masks.length);
          const length=display.width*display.height;
          assert(bytes.length>length);
          const gray=bytes.subarray(0,length);
          masks.push(Buffer.from(bytes.subarray(length)));
          await fd.writeFile(gray);
          imageHash.update(gray);
        };
        await page.goto(url);
        const result=await page.evaluate(acquire,{task,caseId,controls:controls && {
          start: values.protocol==='anatomia'?controls.start:undefined,delta:controls.delta},frames,fps,display,structures});
        assert.equal(masks.length,frames);
        assert(masks.every(m=>m.length===result.polar.lines*result.polar.samples));
        result.sha256RawGray=imageHash.digest('hex');
        const mask=Buffer.concat(masks); result.sha256RawPolar=digest(mask);
        await writeFile(stem+'.labels.gz',gzipSync(mask,{level:5}));
        await json(stem+'.json',result);
      } finally {sink=null;await fd.close();await page.close();}
      execFileSync('ffmpeg',['-v','error','-nostdin','-y','-f','rawvideo','-pixel_format','gray','-video_size','480x400',
        '-framerate',String(fps),'-i',rawPath,'-c:v','libx264','-preset','veryfast','-crf','15','-threads','1',
        '-pix_fmt','yuv420p','-movflags','+faststart',stem+'.mp4']);
      const stream=JSON.parse(execFileSync('ffprobe',['-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_read_frames,r_frame_rate','-of','json',stem+'.mp4'])).streams[0];
      assert.equal(Number(stream.nb_read_frames),frames);assert.equal(stream.r_frame_rate,'24/1');
      assert.equal(stream.width,display.width);assert.equal(stream.height,display.height);
      console.log(basename(out),caseId,task.id,frames);
    }
  }
} finally {
  await browser?.close(); await server?.close();
  if(!values.raw) await rm(raw,{recursive:true,force:true});
}
