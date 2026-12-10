import * as transform from '/src/simulator/measurements/autoVolume.ts';

/** Paint a rendered frame and its calibrated Doppler caliper in display pixels. */
export function paintDopplerFrame(ctx, display, f, m, { name, offset, title, caption }) {
  const canvas = ctx.canvas;
  ctx.fillStyle = '#070a10';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (f.bitmap) {
    ctx.drawImage(f.bitmap, 0, 0);
    f.bitmap.close();
  } else
    ctx.putImageData(new ImageData(new Uint8ClampedArray(f.rgba), display.width, display.height), 0, 0);
  const from = transform.sectorCmToPixel(f.sector, { x: 0, y: 0 });
  const end = transform.sectorCmToPixel(f.sector, {
    x: f.polar.depthCm * Math.sin(f.acquisition.cursorThetaRad),
    y: f.polar.depthCm * Math.cos(f.acquisition.cursorThetaRad),
  });
  ctx.strokeStyle = '#79cde7';
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(end.x, end.y);
  ctx.stroke();
  ctx.setLineDash([]);
  if (f.acquisition.modality === 'pw') {
    const gate = f.acquisition.gateDepthCm,
      angle = f.acquisition.cursorThetaRad;
    for (const sign of [-1, 1]) {
      const r = gate + (sign * f.acquisition.spectral.gateLengthCm) / 2;
      const p = transform.sectorCmToPixel(f.sector, { x: r * Math.sin(angle), y: r * Math.cos(angle) });
      ctx.beginPath();
      ctx.moveTo(p.x - 4, p.y);
      ctx.lineTo(p.x + 4, p.y);
      ctx.stroke();
    }
  }
  if (m?.ok) {
    const x = f.strip.x + m.vmax.xPx,
      y =
        f.strip.y +
        ((f.strip.topValue - m.vmax.velocityMps) / (f.strip.topValue - f.strip.bottomValue)) *
          f.strip.height;
    ctx.strokeStyle = '#ffe259';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(x, y, 4.5, 0, 2 * Math.PI);
    ctx.stroke();
  }
  if (f.strip.kind === 'spectral') {
    for (let v = Math.ceil(f.strip.bottomValue); v <= f.strip.topValue; v++) {
      const y =
        f.strip.y + ((f.strip.topValue - v) / (f.strip.topValue - f.strip.bottomValue)) * f.strip.height;
      if (y < f.strip.y + 8 || y >= display.height - 3) continue;
      ctx.fillStyle = '#0c1420';
      ctx.fillRect(display.width - 36, y - 8, 36, 13);
      ctx.fillStyle = '#c8d4df';
      ctx.font = '10px sans-serif';
      ctx.fillText(v + ' m/s', display.width - 34, y + 2);
    }
  }
  ctx.fillStyle = '#122036';
  ctx.fillRect(0, display.height, canvas.width, 78);
  ctx.fillStyle = '#fff';
  ctx.font = 'bold 15px sans-serif';
  ctx.fillText(name + ' · ' + (offset ? 'cursor +14°' : 'cursor alineado'), 10, display.height + 20);
  ctx.font = '13px sans-serif';
  ctx.fillStyle = m?.ok ? '#ffe27a' : '#d2e1ed';
  ctx.fillText(caption, 10, display.height + 43, display.width - 20);
  ctx.font = '12px sans-serif';
  ctx.fillStyle = '#c3d0e3';
  ctx.fillText(title, 10, display.height + 66, display.width - 20);
}
