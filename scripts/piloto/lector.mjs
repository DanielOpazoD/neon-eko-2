import { choices, statuses, responseSheet } from './hoja.mjs';
import { spectra } from './espectro.mjs';

const $ = (selector) => document.querySelector(selector);
const work = $('#work'), dialog = $('#scanner');
let study, items, answers, storageKey, selected, runningSince, frameCode, pairState;

function save() {
  try { localStorage.setItem(storageKey, JSON.stringify(answers)); }
  catch { warn('El navegador no pudo guardar el borrador. Descarga tus respuestas CSV antes de salir.'); }
}
function warn(message) { $('#warning').hidden = false; $('#warning').textContent = message; }
function pending() { return items.findIndex((item) => !answers[item.code]?.complete); }
function nextPosition() { const index = pending(); return index < 0 ? items.length : index; }
function radio(name, values) {
  return '<div class="choices">' + values.map((v) => '<label><input type="radio" required name="' +
    name + '" value="' + v + '">' + v + '</label>').join('') + '</div>';
}
function number(name, label) {
  return '<label class="field">' + label + '<input name="' + name +
    '" type="number" min="0" step="any" inputmode="decimal"></label>';
}
function rating(name, label) {
  return '<label class="field">' + label + '<select name="' + name +
    '"><option value="">Sin puntuar</option>' + [1,2,3,4,5].map((v) => '<option>' + v +
    '</option>').join('') + '</select></label>';
}
function acquisition(mode) {
  const pw = mode === 'pw';
  return '<div class="section"><fieldset><legend>' + (pw ? 'PW del TSVI' : 'CW aórtico') +
    '</legend>' + radio('adquisicion_' + mode, statuses) + '</fieldset><div class="fields">' +
    number(mode + '_vmax_m_s', 'Vmáx (m/s)') + number(mode + '_vti_cm', 'VTI (cm)') +
    (pw ? '' : number('cw_gradiente_medio_mmHg', 'Gradiente medio (mmHg)')) + '</div></div>';
}
function caseContent() {
  return '<p>Mueve la sonda e intenta adquirir un PW del TSVI y un CW aórtico. Desalinea y vuelve a alinear la sonda para valorar cómo cambia la señal.</p>' +
    '<div class="actions"><button id="open" class="primary" type="button">Abrir simulador</button><span id="elapsed"></span></div>' +
    '<form><fieldset class="answers">' + acquisition('pw') + acquisition('cw') +
    '<p class="small">Las mediciones son opcionales. Registra la magnitud de la velocidad.</p>' +
    '<div class="section"><label class="field"><strong>Interpretación de los hallazgos</strong><textarea name="interpretacion" required rows="2" placeholder="Describe lo que observaste. Puedes indicar indeterminada."></textarea></label></div>' +
    '<div class="section"><p class="fieldname">Realismo percibido</p><p class="small">1 = muy bajo · 5 = muy alto. Puedes dejar un aspecto sin puntuar.</p><div class="fields">' +
    rating('realismo_envolvente_1_a_5', 'Envolvente espectral') + rating('realismo_fondo_1_a_5','Fondo espectral') +
    rating('realismo_desalineacion_1_a_5','Respuesta a la desalineación') + '</div></div>' + comment() + '</fieldset>' + confirmButton() + '</form>';
}
function comment(label = 'Observación opcional') {
  return '<label class="field">' + label + '<textarea name="comentario" rows="2"></textarea></label>';
}
function confirmButton() {
  return '<div class="actions"><button class="primary" id="confirm" type="submit">Registrar y continuar</button><span class="small" id="seal">Al registrar se cierra esta respuesta.</span></div><p class="small" id="feedback" role="status"></p>';
}
function pairContent(pair) {
  const mode = pair.mode === 'pw' ? 'PW del TSVI' : 'CW aórtico';
  return '<p>' + mode + ' · Observa ambas tiras con los mismos ejes de velocidad y tiempo.</p>' +
    '<div class="zoom" role="group" aria-label="Intervalo mostrado en ambas tiras"><button type="button" id="beat">Un latido</button><button type="button" id="whole">Barrido completo (4 s)</button></div>' +
    '<div class="plots">' + ['A','B'].map((side) => '<figure><figcaption>Tira ' + side +
      '</figcaption><canvas role="img" aria-label="Espectro ' + mode + ', tira ' + side +
      ' con ejes en m/s y s"></canvas></figure>').join('') + '</div><p id="image-status" class="small" role="status">Cargando las dos tiras…</p>' +
    '<form><fieldset class="answers"><fieldset><legend>¿Cuál se parece más a una adquisición clínica de esta modalidad?</legend>' +
    radio('preferencia', choices) + '</fieldset>' + comment('¿Qué rasgo influyó en tu valoración? (opcional)') +
    '</fieldset>' + confirmButton() + '</form>';
}
function elapsedText() {
  const info = $('#elapsed');
  if (!info || !items[selected]) return;
  const ans = answers[items[selected].code];
  info.textContent = ans?.apertura ? 'Tiempo en el simulador: ' + (ans.segundos_exploracion || 0) + ' s' : '';
}
function clockStop() {
  if (runningSince == null || !frameCode) return;
  const ans = answers[frameCode];
  ans.ms = (ans.ms || 0) + performance.now() - runningSince;
  ans.segundos_exploracion = Math.round(ans.ms / 1000);
  runningSince = null;
  save(); elapsedText();
}
function clockStart() {
  if (runningSince == null && dialog.open && !document.hidden) runningSince = performance.now();
}
function post(message) { $('#frame-host iframe')?.contentWindow?.postMessage(message, location.origin); }
function discardFrame() { clockStop(); $('#frame-host').replaceChildren(); frameCode = null; }
function openCase(item) {
  if (answers[item.code].complete) return;
  if (frameCode !== item.code) {
    discardFrame();
    frameCode = item.code;
    const frame = document.createElement('iframe');
    frame.title = 'Exploración interactiva ' + item.code;
    frame.src = 'sesion.html#' + encodeURIComponent(item.code);
    $('#frame-host').append(frame);
  }
  const ans = answers[item.code];
  ans.apertura ||= 'Intentada';
  save();
  $('#scan-title').textContent = 'Exploración ' + (selected + 1) + ' · ' + item.code;
  dialog.showModal();
  post('eko-reanuda'); clockStart();
}
window.addEventListener('message', (event) => {
  if (event.origin === location.origin && event.source === $('#frame-host iframe')?.contentWindow &&
      event.data?.type === 'eko-imagen' && event.data.code === frameCode) {
    answers[frameCode].apertura = 'Imagen recibida'; save();
  }
});
$('#back').onclick = () => dialog.close();
dialog.addEventListener('close', () => { clockStop(); post('eko-pausa'); });
document.addEventListener('visibilitychange', () => document.hidden ? clockStop() : clockStart());
window.addEventListener('pagehide', clockStop);
window.addEventListener('pageshow', clockStart);
setInterval(() => { if (runningSince != null) { clockStop(); clockStart(); } }, 5000);

function paintNav() {
  const nav = $('#nav'), next = nextPosition();
  nav.replaceChildren();
  for (const [label, list, offset] of [['Exploraciones', study.cases, 0], ['Comparación de tiras', study.pairs, study.cases.length]]) {
    const heading = document.createElement('h2'); heading.textContent = label; nav.append(heading);
    list.forEach((item, j) => {
      const index = j + offset, done = Boolean(answers[item.code]?.complete);
      const b = document.createElement('button'); b.type = 'button'; b.disabled = index > next;
      const title = (offset ? 'Par ' : 'Exploración ') + (j + 1);
      b.setAttribute('aria-label', title + (done ? ', registrada' : index > next ? ', pendiente' : ', disponible'));
      if (index === selected) b.setAttribute('aria-current', 'step');
      const icon = document.createElement('span'); icon.setAttribute('aria-hidden', 'true');
      icon.textContent = done ? '✓' : index > next ? '·' : '○';
      b.append(icon, title); b.onclick = () => show(index, true); nav.append(b);
    });
  }
  $('#progress').textContent = next + ' de ' + items.length + ' observaciones registradas';
}
function applyMeasurements(form, ans, readOnly) {
  for (const mode of ['pw','cw']) {
    const measurable = ans['adquisicion_' + mode] === statuses[0];
    for (const input of form.querySelectorAll('input[name^="' + mode + '_"]')) {
      input.disabled = readOnly || !measurable;
      if (!measurable) { input.value = ''; delete ans[input.name]; }
    }
  }
}
function setupForm(item, isCase) {
  const form = work.querySelector('form'), ans = answers[item.code], readOnly = Boolean(ans.complete);
  for (const el of form.elements) {
    if (!el.name) continue;
    if (el.type === 'radio') el.checked = ans[el.name] === el.value;
    else el.value = ans[el.name] || '';
  }
  if (isCase) {
    $('#open').hidden = readOnly;
    $('#open').onclick = () => openCase(item);
    applyMeasurements(form, ans, readOnly);
    elapsedText();
  }
  form.querySelector('.answers').disabled = readOnly;
  $('#confirm').hidden = readOnly;
  $('#seal').hidden = readOnly;
  if (readOnly) $('#feedback').textContent = 'Respuesta registrada.';
  form.addEventListener('input', ({ target }) => {
    if (readOnly || !target.name) return;
    ans[target.name] = target.value;
    if (isCase && target.name.startsWith('adquisicion_')) applyMeasurements(form, ans, false);
    save();
    $('#feedback').textContent = '';
  });
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    if (readOnly || selected !== nextPosition()) return;
    if (isCase && !ans.apertura) {
      $('#feedback').textContent = 'Abre el simulador antes de registrar la exploración.';
      $('#open').focus(); return;
    }
    if (isCase && !ans.interpretacion?.trim()) {
      $('#feedback').textContent = 'Anota la interpretación o indica indeterminada.';
      form.elements.interpretacion.focus(); return;
    }
    if (!isCase && (pairState === 'cargando' || (pairState === 'error' && ans.preferencia !== 'No valorable'))) return;
    ans.complete = true; save(); discardFrame(); show(nextPosition(), true);
  });
}
function show(index, focus = false) {
  if (index > nextPosition()) return;
  selected = index; paintNav();
  if (index === items.length) {
    work.innerHTML = '<h2 id="task" tabindex="-1">Hoja completa</h2><p>Las cinco exploraciones y las dos comparaciones han quedado registradas. Descarga el archivo y entrégalo a coordinación.</p><div class="actions"><button type="button" id="final" class="primary">Descargar CSV final</button></div>';
    $('#final').onclick = download;
  } else {
    const item = items[index], isCase = index < study.cases.length;
    answers[item.code] ||= {};
    const name = isCase ? 'Exploración ' + (index + 1) : 'Par ' + (index - study.cases.length + 1);
    work.innerHTML = '<h2 id="task" tabindex="-1">' + name + '</h2>' + (isCase ? caseContent() : pairContent(item));
    setupForm(item, isCase);
    if (!isCase) {
      pairState = 'cargando'; $('#confirm').disabled = true;
      const section = work.querySelector('.plots').parentElement;
      const token = $('#task');
      spectra(section, item, () => token === $('#task')).then(() => {
        if (token !== $('#task')) return;
        pairState = 'lista'; $('#image-status').textContent = ''; $('#confirm').disabled = false;
      }).catch(() => {
        if (token !== $('#task')) return;
        pairState = 'error'; $('#image-status').textContent = 'Error al cargar las tiras. Puedes registrar «No valorable».';
        $('#confirm').disabled = false;
        if (!answers[item.code].complete) for (const input of work.querySelectorAll('[name=preferencia]')) {
          if (input.value !== 'No valorable') { input.disabled = true; input.checked = false; }
        }
      });
    }
  }
  if (focus) $('#task').focus();
}
function download() {
  const url = URL.createObjectURL(new Blob([responseSheet(study, answers)], { type: 'text/csv;charset=utf-8' }));
  const a = document.createElement('a'); a.href = url;
  a.download = [study.edition, study.reader, pending() < 0 ? 'final' : 'borrador'].join('-') + '.csv';
  a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
async function init() {
  const response = await fetch('lectura.json', { cache: 'no-store' });
  if (!response.ok) throw Error();
  study = await response.json();
  items = [...study.cases, ...study.pairs];
  storageKey = 'eko-piloto/' + study.edition + '/' + study.reader;
  answers = {};
  try {
    const raw = localStorage.getItem(storageKey);
    if (raw) answers = JSON.parse(raw);
    if (!answers || typeof answers !== 'object' || Array.isArray(answers)) throw Error();
  } catch { answers = {}; warn('No se pudo recuperar el borrador del navegador. Conserva una copia con la descarga CSV.'); }
  $('#identity').textContent = 'Lector ' + study.reader; $('#edition').textContent = 'Edición ' + study.edition;
  $('#export').disabled = false; $('#export').onclick = download;
  show(nextPosition());
}
init().catch(() => warn('No se pudo cargar la sesión. Extrae el ZIP y abre Iniciar-EKO.command.'));
