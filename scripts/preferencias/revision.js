const byId = id => document.getElementById(id);
const cine = byId('cine');
const selector = byId('caso');
const model = byId('modelo');
const position = byId('plano');
const slider = byId('posicion');
const alertBox = byId('aviso');
let round, track, mode = 'detalle', column = 'todas', sourceVersion = 0, animation = 0;
const ink = createMarkTools({
  video: cine,
  caseName(key) { return round?.tracks.find(t => t.caso === key)?.nombre || key; },
  frame(n = activeFrame()) {
    if (!track || cine.seeking || cine.readyState < 2) return null;
    return {caso: track.caso, modelo: track.modelo, etapa: position.selectedIndex,
      vista: mode, cuadro: n + 1, cuadroFuente: stage().ids?.[n] ?? null,
      columna: mode === 'original' ? 'original' : column, nombre: track.nombre};
  },
  pause() { cine.pause(); if (track && cine.readyState >= 2 && !cine.seeking) seekFrame(activeFrame()); },
  navigate(mark) {
    const target = round.tracks.find(t => t.caso === mark.caso && t.modelo === mark.modelo);
    if (!target) return;
    selector.value = target.caso;
    placeOptions(model, round.tracks.filter(t => t.caso === target.caso).map(t =>
      [t.modelo, t.modelo === 'analytic' ? 'Analítica' : 'Rodero']), target.modelo);
    position.selectedIndex = mark.etapa;
    mode = mark.vista;
    column = mode === 'original' ? 'todas' : mark.variante;
    byId('pantalla').dataset.col = column;
    document.querySelectorAll('button[data-col]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.col === column)));
    loadTrack((mark.cuadro - 1) / Math.max(1, target.etapas[mark.etapa].frames - 1), false);
  }
});

function placeOptions(select, pairs, value) {
  select.replaceChildren(...pairs.map(([key, name]) => new Option(name, key)));
  if (pairs.some(([key]) => key === value)) select.value = value;
}
function marker(total) {
  return total.votadas ? total.aciertos + '/' + total.votadas + ' aciertos · ' +
    new Intl.NumberFormat('es', {style:'percent', maximumFractionDigits:1}).format(total.aciertos/total.votadas)
    : '0 rondas votadas';
}
function renderResult(data) {
  round = data;
  byId('marcador').textContent = marker(data.marcador);
  byId('secundario').textContent = 'Elecciones con letra: ' + data.marcador.con_letra +
    ' · Empates: ' + data.marcador.empates + ' · Ninguna: ' + data.marcador.ninguna + '.';
  byId('sello').textContent = data.sello;
  const result = data.resultado;
  byId('votacion').hidden = Boolean(result);
  byId('resultado').hidden = !result;
  if (!result) return;
  const predicted = result.prediccion.letra;
  byId('decision').textContent = 'Elegiste ' + result.eleccion + '. La predicción sellada fue ' + predicted +
    '. ' + (result.eleccion === predicted ? 'Acierto.' : 'Cero puntos en esta ronda.');
  byId('razon').textContent = result.motivo ? 'Tu motivo: ' + result.motivo : '';
  byId('enfoques').replaceChildren(...Object.entries(result.opciones).map(([k,v]) => {
    const p = document.createElement('p');
    p.textContent = k + ' · ' + v.mecanismo + '. ' + v.descripcion;
    return p;
  }));
  const forecast = document.createElement('p');
  forecast.textContent = 'Motivo de la predicción: ' + result.prediccion.motivo;
  byId('enfoques').append(forecast);
  byId('fable').textContent = result.lector ? result.lector.nombre + ' · ' + result.lector.resumen : '';
  byId('recibo').href = '/api/recibo/' + encodeURIComponent(data.id);
}
function stage() { return track.etapas[position.selectedIndex]; }
function activeFrame() {
  if (!track || cine.readyState < 1) return 0;
  return Math.max(0, Math.min(stage().frames-1, Math.floor((cine.currentTime - stage().start)*round.fps + .0001)));
}
function showFrameNumber(n) {
  slider.value = n;
  byId('tiempo').textContent = (n+1)+' / '+stage().frames;
  const id = stage().ids?.[n];
  byId('cuadro-registro').textContent = id == null ? '' : ' · Registro '+id;
}
function paintFrame() {
  if (!track) return;
  showFrameNumber(activeFrame());
  if (cine.paused || !('requestVideoFrameCallback' in cine)) ink.paint();
}
function seekFrame(n) {
  n = Math.max(0, Math.min(stage().frames-1, n));
  if (cine.readyState >= 1) cine.currentTime = stage().start + (n + .04)/round.fps;
  showFrameNumber(n);
}
function loop() {
  if (!cine.paused && !cine.seeking && cine.currentTime >= stage().start + stage().frames/round.fps - .012) seekFrame(0);
  paintFrame();
  if (!cine.paused) animation = requestAnimationFrame(loop);
}
async function play() {
  ink.endDrawing();
  try { await cine.play(); } catch { alertBox.textContent = 'Usa Reproducir para iniciar el cine.'; }
}
cine.addEventListener('play', () => {
  ink.endDrawing();
  byId('play').textContent = 'Pausar';
  cancelAnimationFrame(animation);
  animation=requestAnimationFrame(loop);
});
cine.addEventListener('pause', () => {
  byId('play').textContent = 'Reproducir';
  cancelAnimationFrame(animation);
});
cine.addEventListener('ended', () => { seekFrame(0); play(); });
cine.addEventListener('seeked', paintFrame);
cine.addEventListener('loadeddata', () => ink.paint(true));
cine.addEventListener('seeking', () => ink.paint(true));
if ('requestVideoFrameCallback' in cine) {
  const rendered = (_, {mediaTime}) => {
    if (track && !cine.paused) {
      const frame = Math.floor((mediaTime - stage().start) * round.fps + .001);
      ink.paint(false, frame);
    }
    cine.requestVideoFrameCallback(rendered);
  };
  cine.requestVideoFrameCallback(rendered);
}
cine.addEventListener('error', () => { alertBox.textContent = 'No se pudo abrir este cine.'; });
byId('play').addEventListener('click', () => cine.paused ? play() : cine.pause());
byId('atras').addEventListener('click', () => { cine.pause(); seekFrame(activeFrame()-1); });
byId('adelante').addEventListener('click', () => { cine.pause(); seekFrame(activeFrame()+1); });
slider.addEventListener('input', () => { cine.pause(); seekFrame(Number(slider.value)); });

function loadTrack(phase = 0, resume = !cine.paused) {
  const version = ++sourceVersion;
  track = round.tracks.find(t => t.caso === selector.value && t.modelo === model.value);
  slider.max = stage().frames-1;
  cine.pause();
  ink.resetFrame();
  if (!track[mode]) mode = 'detalle';
  document.querySelectorAll('[data-mode]').forEach(b => {
    b.hidden = !track[b.dataset.mode];
    b.setAttribute('aria-pressed', String(b.dataset.mode === mode));
  });
  byId('pantalla').classList.toggle('individual', mode !== 'original' && column !== 'todas');
  byId('pantalla').classList.toggle('original', mode === 'original');
  document.querySelectorAll('button[data-col]').forEach(b => b.disabled = mode === 'original');
  const file = track[mode];
  cine.onloadedmetadata = () => {
    if (sourceVersion !== version) return;
    seekFrame(Math.round(phase*(stage().frames-1)));
    if (resume) play();
  };
  cine.src = '/medios/' + round.id + '/' + file;
  cine.load();
}
selector.addEventListener('change', () => {
  const activeModel = model.value;
  const models = round.tracks.filter(t=>t.caso===selector.value).map(t=>[t.modelo,t.modelo==='analytic'?'Analítica':'Rodero']);
  placeOptions(model,models,activeModel);
  loadTrack();
});
model.addEventListener('change', () => loadTrack());
position.addEventListener('change', () => { slider.max=stage().frames-1; seekFrame(0); });
document.querySelectorAll('[data-mode]').forEach(b=>b.addEventListener('click', () => {
  if (mode===b.dataset.mode) return;
  const phase = activeFrame()/Math.max(1,stage().frames-1);
  mode=b.dataset.mode;
  document.querySelectorAll('[data-mode]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
  loadTrack(phase);
}));
document.querySelectorAll('button[data-col]').forEach(b=>b.addEventListener('click', () => {
  column=b.dataset.col;
  const screen=byId('pantalla');
  screen.classList.toggle('individual',column!=='todas');
  screen.dataset.col=column;
  cine.setAttribute('aria-label',column==='todas'?'Opciones A, B y C del mismo latido':'Opción '+column+' del mismo latido');
  document.querySelectorAll('button[data-col]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
  ink.paint(true);
}));

byId('votacion').addEventListener('submit', async event => {
  event.preventDefault();
  byId('guardar').disabled=true;
  try {
    const body={id:round.id,eleccion:new FormData(event.currentTarget).get('eleccion'),motivo:byId('motivo').value,
      contexto:{caso:selector.value,modelo:model.value,etapa:position.selectedIndex,vista:mode,cuadro:activeFrame()+1}};
    const response=await fetch('/api/eleccion',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const json=await response.json();
    if (!response.ok) {
      if (response.status===409) renderResult(await (await fetch('/api/ronda?id='+round.id)).json());
      throw Error(json.error || 'No se pudo guardar la elección.');
    }
    renderResult(json);
    alertBox.textContent='Elección guardada en la memoria del proyecto.';
  } catch (e) { alertBox.textContent=e.message; }
  finally { byId('guardar').disabled=false; }
});

async function start() {
  const id=new URLSearchParams(location.search).get('id');
  const response=await fetch('/api/ronda'+(id?'?id='+encodeURIComponent(id):''));
  const data=await response.json();
  if (!response.ok) throw Error(data.error || 'No se pudo abrir la ronda.');
  byId('titulo').textContent=data.titulo;
  byId('ronda').textContent='EKO-OPENAI · Ronda '+data.numero;
  byId('tarea').textContent=data.tarea;
  renderResult(data);
  const cases=new Map(data.tracks.map(t=>[t.caso,t.nombre]));
  placeOptions(selector,[...cases],data.inicio.caso);
  placeOptions(model,data.tracks.filter(t=>t.caso===selector.value).map(t=>[t.modelo,t.modelo==='analytic'?'Analítica':'Rodero']),data.inicio.modelo);
  position.selectedIndex=data.inicio.etapa;
  loadTrack(data.inicio.fraccion ?? 0,false);
  await ink.openRound(data.id);
}
start().catch(e=>{alertBox.textContent=e.message;});
