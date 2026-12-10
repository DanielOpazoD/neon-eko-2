// A and B share a physical coordinate system and exactly the same integer source-rectangle.
function paint(canvas, image, scale, beat, mode) {
  const width = 760, height = 418, left = 67, top = 29, right = 20, bottom = 52;
  const w = width - left - right, h = height - top - bottom;
  canvas.width = width; canvas.height = height;
  const ctx = canvas.getContext('2d');
  const count = beat ? scale.count : scale.width;
  ctx.fillStyle = '#101b20';
  ctx.fillRect(0, 0, width, height);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(image, beat ? scale.start : 0, 0, count, scale.height, left, top, w, h);
  ctx.strokeStyle = '#a6b8bc'; ctx.fillStyle = '#d7e6e7'; ctx.font = '20px system-ui';
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  const tick = (x1, y1, x2, y2) => { ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke(); };
  for (const value of mode === 'pw' ? [-1, -.5, 0, .5] : [-6, -4, -2, 0, 2, 4]) {
    const y = top + (scale.top - value) / (scale.top - scale.bottom) * h;
    tick(left - 5, y, left, y); ctx.fillText(String(value).replace('.', ','), left - 9, y);
  }
  ctx.textAlign = 'left'; ctx.fillText('m/s', 5, 15);
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  const duration = count * scale.dt, interval = beat ? 0.2 : 1;
  for (let i = 0; i <= Math.floor(duration / interval + 1e-6); i++) {
    const seconds = i * interval, x = left + seconds / duration * w;
    tick(x, top + h, x, top + h + 5);
    ctx.fillText(String(Number(seconds.toFixed(1))).replace('.', ','), x, top + h + 7);
  }
  ctx.font = '16px system-ui'; ctx.fillText('Tiempo (s)', left + w / 2, height - 19);
}

export async function spectra(section, pair, stillCurrent) {
  const images = await Promise.all(['A','B'].map(async (side) => {
    const image = new Image();
    image.src = pair.images[side];
    await image.decode();
    if (image.naturalWidth !== pair.scale.width || image.naturalHeight !== pair.scale.height)
      throw Error('Dimensiones inesperadas');
    return image;
  }));
  if (!stillCurrent()) return;
  function show(beat) {
    const plots = section.querySelectorAll('canvas');
    images.forEach((im, index) => paint(plots[index], im, pair.scale, beat, pair.mode));
    section.querySelector('#beat').setAttribute('aria-pressed', String(beat));
    section.querySelector('#whole').setAttribute('aria-pressed', String(!beat));
  }
  section.querySelector('#beat').onclick = () => show(true);
  section.querySelector('#whole').onclick = () => show(false);
  show(true);
}
