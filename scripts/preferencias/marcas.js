/* Local annotations for blind comparisons. Each stroke belongs to one native panel. */
function createMarkTools({video, frame, pause, navigate, caseName}) {
  const $ = id => document.getElementById(id);
  const canvas = $('tinta'), screen = $('pantalla'), photo = $('foto');
  const choose = $('mis-marcas'), status = $('estado-marcas'), note = $('comentario-marca');
  const colors = {rojo:'#ff655e', azul:'#4da5ff', verde:'#52df98', amarillo:'#ffce4a'};
  const meanings = {rojo:'Corregir', azul:'Borde esperado', verde:'Está bien', amarillo:'Revisar'};
  const modes = {detalle:'Detalle', forma:'Corte anatómico', sector:'Sector completo', original:'Original'};
  const angles = ['Centro', '+4°', '−4°', 'Regreso'];
  const letters = ['A', 'B', 'C'];
  let rid, marks = [], images = [], image = null, imageVersion = 0;
  let editing = false, visible = false, color = 'rojo', selected = null, draft = null, lastKey = '';
  let saving = false, pendingNote = null, noteTimer = 0;
  const queue = [];

  function context(index) {
    return image ? {vista:'imagen', imagen:image.uid, columna:'imagen', nombre:image.nombre} : frame(index);
  }
  function signature(c) {
    return c ? JSON.stringify([c.caso, c.modelo, c.etapa, c.cuadro, c.vista, c.imagen]) : '';
  }
  function listFor(c) {
    return c ? marks.filter(m => signature(c) === signature(m) &&
      (c.columna === 'todas' || m.variante === c.columna)) : [];
  }
  function imageName(id) {
    return images.find(p => p.uid === id)?.nombre || 'Imagen';
  }
  function description(m) {
    if (m.vista === 'imagen') return imageName(m.imagen);
    return [m.variante, 'cuadro ' + (m.cuadroFuente ?? m.cuadro), angles[m.etapa],
      m.modelo === 'rodero' ? 'Rodero' : 'Analítica', caseName(m.caso), modes[m.vista]].join(' · ');
  }
  function updateList() {
    const opts = [new Option('Ir a una marca…', '')];
    for (const m of [...marks].reverse()) opts.push(new Option(meanings[m.color] + ' · ' + description(m), m.uid));
    for (const im of images) opts.push(new Option('Imagen · ' + im.nombre, 'img:' + im.uid));
    choose.replaceChildren(...opts);
    choose.value = selected || '';
    $('lista-marcas').hidden = marks.length + images.length === 0;
    $('ver-tinta').hidden = !marks.length;
  }

  async function readJSON(url, options) {
    const response = await fetch(url, options);
    const data = await response.json();
    if (!response.ok) throw Error(data.error || 'No se pudo guardar.');
    return data;
  }
  async function save() {
    if (saving || !queue.length) return;
    saving = true;
    $('reintentar-marca').hidden = true;
    try {
      while (queue.length) {
        const op = queue[0];
        const reply = await readJSON('/api/marcas', {method:'POST', headers:{'Content-Type':'application/json'},
          body:JSON.stringify({id:rid, ...op})});
        if (op.accion === 'trazar') {
          const m = marks.find(item => item.uid === op.uid);
          if (m) Object.assign(m, reply);
        }
        queue.shift();
      }
      status.textContent = 'Guardado en esta ronda.';
    } catch (err) {
      status.textContent = 'Por guardar. ' + err.message;
      $('reintentar-marca').hidden = false;
    } finally {
      saving = false;
    }
  }
  function enqueue(op) {
    queue.push(op);
    status.textContent = 'Guardando…';
    save();
  }
  function flushNote() {
    clearTimeout(noteTimer);
    if (pendingNote) { const op = pendingNote; pendingNote = null; enqueue(op); }
  }
  note.addEventListener('input', () => {
    const mark = marks.find(m => m.uid === note.dataset.uid);
    if (!mark) return;
    if (pendingNote && pendingNote.uid !== mark.uid) flushNote();
    mark.comentario = note.value;
    pendingNote = {accion:'comentar', uid:mark.uid, comentario:note.value};
    clearTimeout(noteTimer);
    noteTimer = setTimeout(flushNote, 350);
  });
  note.addEventListener('blur', flushNote);
  note.addEventListener('keydown', e => { if (e.key === 'Enter') note.blur(); });
  $('reintentar-marca').addEventListener('click', save);
  window.addEventListener('beforeunload', e => {
    if (pendingNote || queue.length) { e.preventDefault(); e.returnValue = ''; }
  });

  function panelCount(c) { return ['imagen','original'].includes(c.vista) ? 1 : 3; }
  function renderStroke(ctx, m, width, height, panels) {
    const w = width / panels;
    const left = panels === 1 ? 0 : letters.indexOf(m.variante) * w;
    ctx.save();
    ctx.beginPath(); ctx.rect(left, 0, w, height); ctx.clip();
    ctx.lineWidth = Math.max(2, Math.min(12, w * .009));
    ctx.strokeStyle = ctx.fillStyle = colors[m.color];
    ctx.lineJoin = ctx.lineCap = 'round';
    ctx.beginPath();
    for (let i = 0; i < m.puntos.length; i++) {
      const [x, y] = m.puntos[i];
      if (i === 0) ctx.moveTo(left + x*w, y*height);
      else ctx.lineTo(left + x*w, y*height);
    }
    if (m.puntos.length === 1) {
      const [x, y] = m.puntos[0];
      ctx.arc(left+x*w, y*height, ctx.lineWidth/2, 0, Math.PI*2);
      ctx.fill();
    } else ctx.stroke();
    ctx.restore();
  }
  function paint(force = false, index) {
    const c = context(index);
    const w = image ? photo.naturalWidth : video.videoWidth;
    const h = image ? photo.naturalHeight : video.videoHeight;
    const key = [signature(c), c?.columna, w, h, visible, editing].join('|');
    if (key === lastKey && !force) return;
    lastKey = key;
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    const here = listFor(c);
    const previous = marks.find(m => m.uid === selected);
    const onSelected = previous && here.some(m => m.uid === selected);
    if (c && selected) choose.value = onSelected ? selected : '';
    const back = $('volver-marca');
    back.hidden = !previous || onSelected || !c || !visible || !video.paused || Boolean(image);
    if (!back.hidden) back.textContent = previous.vista === 'imagen' ? 'Volver a la imagen marcada' :
      'Volver al trazo · '+previous.variante+' · '+(previous.cuadroFuente != null ? 'Registro '+previous.cuadroFuente : 'Cuadro '+previous.cuadro);
    if (draft && (!c || signature(c) !== signature(draft.mark))) draft = null;
    if (c && visible && w && h) {
      for (const m of here) renderStroke(ctx, m, w, h, panelCount(c));
      if (draft) renderStroke(ctx, draft.mark, w, h, panelCount(c));
    }
    $('deshacer').disabled = !here.length;
    const target = here.find(m => m.uid === selected) || here.at(-1);
    $('nota-marca').hidden = !editing || !target;
    if (target && note.dataset.uid !== target.uid) {
      flushNote();
      note.dataset.uid = target.uid;
      note.value = target.comentario || '';
    }
    $('descargar-cuadro').disabled = !c || !w || !h;
  }
  function setVisible(show) {
    visible = show;
    $('ver-tinta').setAttribute('aria-pressed', String(show));
    $('ver-tinta').textContent = show ? 'Ocultar trazos' : 'Mostrar trazos';
    paint(true);
  }
  function setEditing(on) {
    if (editing === on) return;
    flushNote(); draft = null; editing = on;
    if (on) { if (!image) pause(); setVisible(true); }
    $('anotar').setAttribute('aria-pressed', String(on));
    $('anotar').textContent = on ? 'Terminar dibujo' : 'Dibujar';
    $('herramientas').hidden = !on;
    screen.classList.toggle('dibujando', on);
    paint(true);
  }
  $('anotar').addEventListener('click', () => setEditing(!editing));
  $('ver-tinta').addEventListener('click', () => {
    if (visible && editing) setEditing(false);
    setVisible(!visible);
  });
  function selectColor(value) {
    color = value;
    document.querySelectorAll('[data-tinta]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.tinta === color)));
  }
  for (const btn of document.querySelectorAll('[data-tinta]')) btn.addEventListener('click', () => selectColor(btn.dataset.tinta));

  function pointerLocation(e, rect, panels) {
    return [(e.clientX-rect.left)/rect.width*panels, (e.clientY-rect.top)/rect.height];
  }
  function addPoint(x,y) {
    const q = a => Math.round(Math.max(0,Math.min(1,a))*100000)/100000;
    const points = draft.mark.puntos, p = [q(x),q(y)], prior = points.at(-1);
    if (prior && p[0] === prior[0] && p[1] === prior[1]) return;
    // Preserve both endpoints on long stylus strokes while bounding the stored path.
    if (points.length >= 2048) draft.mark.puntos = points.filter((_, i) => i % 2 === 0);
    draft.mark.puntos.push(p);
  }
  canvas.addEventListener('pointerdown', e => {
    const c = context();
    if (!editing || !c || draft || !e.isPrimary || e.button !== 0 || !canvas.width) return;
    e.preventDefault();
    const panels = panelCount(c), rect = canvas.getBoundingClientRect();
    const [x,y] = pointerLocation(e, rect, panels);
    const i = Math.max(0, Math.min(panels-1, Math.floor(x)));
    const variant = panels === 1 ? c.columna : letters[i];
    if (c.columna !== 'todas' && c.columna !== variant) return;
    const {columna, nombre, ...source} = c;
    draft = {pointer:e.pointerId, i, panels, mark:{...source, uid:crypto.randomUUID(),
      variante:variant, color, puntos:[], comentario:''}};
    canvas.setPointerCapture(e.pointerId);
    addPoint(x-i,y); paint(true);
  });
  function sample(e) {
    if (!draft || e.pointerId !== draft.pointer) return;
    const rect = canvas.getBoundingClientRect();
    const batch = e.getCoalescedEvents?.() || [];
    for (const ev of [...batch, e]) {
      const [x,y] = pointerLocation(ev, rect, draft.panels);
      addPoint(x-draft.i,y);
    }
  }
  canvas.addEventListener('pointermove', e => {
    if (!draft || draft.pointer !== e.pointerId) return;
    sample(e); paint(true);
  });
  canvas.addEventListener('pointerup', e => {
    if (!draft || draft.pointer !== e.pointerId) return;
    sample(e);
    const mark = draft.mark; draft = null;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    selected = mark.uid; marks.push(mark); updateList(); paint(true);
    enqueue({accion:'trazar', ...mark});
  });
  function cancel(e) {
    if (draft?.pointer === e.pointerId) { draft = null; paint(true); }
  }
  canvas.addEventListener('pointercancel', cancel);
  canvas.addEventListener('lostpointercapture', cancel);
  $('deshacer').addEventListener('click', () => {
    const mark = listFor(context()).at(-1);
    if (!mark) return;
    flushNote();
    marks = marks.filter(m => m.uid !== mark.uid);
    if (selected === mark.uid) selected = null;
    enqueue({accion:'borrar', uid:mark.uid});
    updateList(); paint(true);
  });

  function togglePhoto(on) {
    video.hidden = on; photo.hidden = !on;
    screen.classList.toggle('con-foto', on);
    screen.closest('main').classList.toggle('viendo-foto', on);
    document.querySelector('.transport').hidden = on;
    document.querySelector('.bar').hidden = on;
    document.querySelector('.toolbar').hidden = on;
    $('al-cine').hidden = !on;
  }
  function leavePhoto() {
    imageVersion++;
    image = null; togglePhoto(false); photo.removeAttribute('src'); paint(true);
  }
  async function showPhoto(im) {
    const version = ++imageVersion;
    pause(); flushNote();
    const url = '/api/imagen?' + new URLSearchParams({id:rid, uid:im.uid});
    const loaded = new Image();
    loaded.src = url; await loaded.decode();
    if (version !== imageVersion) return;
    image = im; photo.src = url; photo.alt = im.nombre; togglePhoto(true);
    await photo.decode();
    if (version !== imageVersion) return;
    setEditing(true); setVisible(true);
  }
  $('al-cine').addEventListener('click', () => { leavePhoto(); selected = null; updateList(); });
  $('abrir-foto').addEventListener('click', () => $('archivo-foto').click());
  $('archivo-foto').addEventListener('change', async e => {
    const file = e.target.files[0]; e.target.value = '';
    if (!file) return;
    let local;
    try {
      if (!['image/png','image/jpeg','image/webp'].includes(file.type)) throw Error('Elige un archivo PNG, JPEG o WebP.');
      if (file.size > 32*1024*1024) throw Error('La imagen supera 32 MiB.');
      status.textContent = 'Abriendo imagen…';
      local = URL.createObjectURL(file);
      const input = new Image(); input.src = local; await input.decode();
      const scale = Math.min(1, 4096/Math.max(input.naturalWidth,input.naturalHeight),
        Math.sqrt(8000000/(input.naturalWidth*input.naturalHeight)));
      const normalized = document.createElement('canvas');
      normalized.width = Math.max(1, Math.round(input.naturalWidth*scale));
      normalized.height = Math.max(1, Math.round(input.naturalHeight*scale));
      normalized.getContext('2d').drawImage(input,0,0,normalized.width,normalized.height);
      const png = await new Promise(resolve => normalized.toBlob(resolve,'image/png'));
      if (!png || png.size > 16*1024*1024) throw Error('La captura supera 16 MiB al convertirla a PNG.');
      const im = await readJSON('/api/imagen?' + new URLSearchParams({id:rid,nombre:file.name}), {
        method:'POST',headers:{'Content-Type':'image/png'},body:png
      });
      if (!images.some(p => p.uid === im.uid)) images.push(im);
      selected = null; updateList(); await showPhoto(im); status.textContent = im.nombre;
    } catch (err) { status.textContent = err.message; }
    finally { if (local) URL.revokeObjectURL(local); }
  });
  async function visit(uid) {
    if (!uid) return;
    try {
      const item = marks.find(m => m.uid === uid);
      if (item) selectColor(item.color);
      if (uid.startsWith('img:') || item?.vista === 'imagen') {
        const im = images.find(p => p.uid === (item?.imagen || uid.slice(4)));
        if (!im) return;
        selected = item?.uid || null; await showPhoto(im);
      } else if (item) {
        leavePhoto(); selected = item.uid; setEditing(true); setVisible(true); navigate(item);
      }
      paint(true);
    } catch (err) { status.textContent = err.message; }
  }
  choose.addEventListener('change', () => visit(choose.value));
  $('volver-marca').addEventListener('click', () => visit(selected));

  function captionLines(ctx, text, maxWidth) {
    const lines = [];
    let line = '';
    for (const word of text.split(/\s+/)) {
      if (!word) continue;
      if (line && ctx.measureText(line+' '+word).width > maxWidth) {
        lines.push(line); line = '';
      }
      line += (line ? ' ' : '') + word;
    }
    if (line) lines.push(line);
    return lines;
  }
  $('descargar-cuadro').addEventListener('click', () => {
    const c = context();
    if (!c || !canvas.width) return;
    paint(true);
    const still = image;
    const panels = panelCount(c);
    const single = panels === 3 && c.columna !== 'todas';
    const sx = single ? letters.indexOf(c.columna)*canvas.width/3 : 0;
    const w = single ? canvas.width/3 : canvas.width, h = canvas.height;
    const out = document.createElement('canvas');
    out.width = Math.max(w,320);
    const height = Math.round(h*out.width/w), ctx = out.getContext('2d');
    ctx.font = '14px system-ui';
    const here = visible ? listFor(c) : [];
    const focus = here.find(m => m.uid === selected) || here.at(-1);
    const noteLines = focus ? captionLines(ctx,
      [panels === 3 ? focus.variante : '', meanings[focus.color], focus.comentario].filter(Boolean).join(' · '), out.width-28) : [];
    out.height = height + 54 + 18*noteLines.length;
    ctx.fillStyle = '#122025'; ctx.fillRect(0,0,out.width,out.height);
    for (const layer of [still ? photo : video, canvas]) ctx.drawImage(layer, sx,0,w,h,0,0,out.width,height);
    ctx.fillStyle = '#e9edef'; ctx.font = '14px system-ui';
    const label = still ? still.nombre : c.nombre;
    ctx.fillText(label,8,height+20,out.width-16);
    const detail = still ? 'Imagen anotada' : [c.modelo,angles[c.etapa],modes[c.vista],
      panels === 3 ? c.columna : '', c.cuadroFuente == null ? 'Cuadro '+c.cuadro : 'Registro '+c.cuadroFuente].filter(Boolean).join(' · ');
    ctx.fillText(rid+' · '+detail,8,height+41,out.width-16);
    if (focus) {
      ctx.fillStyle = colors[focus.color]; ctx.fillRect(8,height+52,4,16*noteLines.length);
      ctx.fillStyle = '#e9edef';
      noteLines.forEach((line,i) => ctx.fillText(line,18,height+64+i*18,out.width-26));
    }
    out.toBlob(blob => {
      if (!blob) { status.textContent = 'No se pudo preparar el PNG.'; return; }
      const link = document.createElement('a'), url = URL.createObjectURL(blob);
      link.href = url; link.download = (still ? rid+'-imagen-'+still.uid.slice(0,8) :
        [rid,c.caso,c.modelo,c.vista,c.columna,'etapa'+c.etapa,'cuadro'+(c.cuadroFuente ?? c.cuadro)].join('-'))+'.png';
      link.click(); setTimeout(() => URL.revokeObjectURL(url), 10000);
    });
  });

  return {
    paint, endDrawing: () => setEditing(false),
    resetFrame() { draft = null; lastKey = ''; canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height); },
    async openRound(id) {
      rid = id;
      const data = await readJSON('/api/marcas?id='+encodeURIComponent(id));
      marks = data.marcas; images = data.imagenes;
      updateList(); $('anotar').disabled = false; paint(true);
      const query = new URLSearchParams(location.search);
      if (query.has('marca')) await visit(query.get('marca'));
      else if (query.get('dibujar') === '1') setEditing(true);
    },
  };
}
