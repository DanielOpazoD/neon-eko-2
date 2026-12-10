"""Export matched physical-GPU sectors and detail crops as offline H.264 cines."""
import subprocess
import sys
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from atrialCapture import Track

FONT = font_manager.findfont('DejaVu Sans')
SMALL = ImageFont.truetype(FONT, 16)
TITLE = ImageFont.truetype(FONT, 20)
WIDTH, HEIGHT = 1170, 1080


def panel(canvas, gray, col, row, title, box=None):
    image = Image.fromarray(gray)
    if box is None:
        image.thumbnail((384, 310), Image.Resampling.LANCZOS)
    else:
        image = image.crop(box).resize((384, 310), Image.Resampling.BILINEAR)
    x, y = 390 * col, 38 + row * 346
    canvas.paste(image, (x + (390-image.width)//2, y+26))
    ImageDraw.Draw(canvas).text((x+9, y+2), title, font=SMALL, fill='white')


def right_heart_boxes(tracks):
    # A fixed crop per acquisition, with the same physical magnification across all three.
    centres = []
    widths_cm = []
    for track in tracks:
        mask = np.isin(track.labels[:32], [7, 8, 11, 12]).any(axis=0)
        y, x = np.nonzero(mask)
        centres.append(((x.min()+x.max())/2, (y.min()+y.max())/2))
        widths_cm.append(max(np.ptp(x), np.ptp(y)*384/310) / track.s['pxPerCm'])
    width_cm = max(widths_cm) * 1.12
    boxes = []
    for (cx, cy), track in zip(centres, tracks, strict=True):
        half = width_cm * track.s['pxPerCm'] / 2
        boxes.append(tuple(round(p) for p in (cx-half, cy-half*310/384, cx+half, cy+half*310/384)))
    return boxes


def clip(root, key):
    routes = [('consola-antes', 'a4c'), ('consola-acustica', 'a4c'), ('panoramica-18cm', 'a4c'),
              ('encuadre-inicial', 'plax'), ('encuadre-ajustado', 'plax')]
    a, b, wide, p, q = [Track(root / version / key / view) for version, view in routes]
    out = root / 'galeria' / key
    out.mkdir(parents=True, exist_ok=True)
    frames = a.d['frames']
    stamps = lambda t: [(f['t'], f['phase'], f['tilt']) for f in t.d['frames']]
    assert len(frames) == 68 and all(stamps(a) == stamps(t) for t in [b, wide, p, q]), key
    dt = (frames[-1]['t'] - frames[0]['t']) / (len(frames) - 1)
    # Give the detail panel the same fixed crop across the sweep; avoid artificial camera tracking.
    y, x = np.nonzero(np.isin(q.labels, [13, 14, 33]).any(axis=0))
    cx, cy = (x.min()+x.max())/2, (y.min()+y.max())/2
    half = max(32, (x.max()-x.min())*.59, (y.max()-y.min())*.73)
    box = tuple(round(v) for v in (cx-half, cy-half*310/384, cx+half, cy+half*310/384))
    right_boxes = right_heart_boxes([a, b, wide])
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
           '-pix_fmt', 'rgb24', '-s', f'{WIDTH}x{HEIGHT}', '-r', f'{1/dt:.6f}', '-i', '-',
           '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', '17',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / 'cine.mp4')]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for i, frame in enumerate(frames):
            canvas = Image.new('RGB', (WIDTH, HEIGHT), (11, 18, 27))
            draw = ImageDraw.Draw(canvas)
            name = a.d['title'].split(' — ')[0]
            anatomy = 'analítica' if key.name == 'analytic' else 'Rodero'
            draw.text((9, 5), f'{name}  ·  {anatomy}', font=TITLE, fill='white')
            pose = 'sonda quieta' if i < 32 else 'inclinación' if i < 52 else 'vuelta al corte'
            draw.text((820, 8), f'{pose}   {frame["tilt"]:+.0f}°   ·   RR {frame["phase"]:.2f}',
                      font=SMALL, fill=(146, 224, 223))
            panel(canvas, a.gray[i], 0, 0, 'A4C inicial · 80° · 16 cm')
            panel(canvas, b.gray[i], 1, 0, 'A4C ajustada · 80° · 16 cm')
            panel(canvas, wide.gray[i], 2, 0, 'A4C panorámica · 100° · 18 cm')
            for col, (track, bbox, label) in enumerate(zip([a, b, wide], right_boxes,
                    ['VD y AD · inicial', 'VD y AD · ajuste acústico', 'VD y AD · panorámica'], strict=True)):
                panel(canvas, track.gray[i], col, 1, label, bbox)
            panel(canvas, p.gray[i], 0, 2, 'PLAX inicial')
            panel(canvas, q.gray[i], 1, 2, 'PLAX ajustada')
            panel(canvas, q.gray[i], 2, 2, 'Detalle mitral · PLAX ajustada', box)
            ff.stdin.write(canvas.tobytes())
            if i == 30:
                canvas.save(out / 'comparacion.jpg', quality=94)
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError(f'No se pudo exportar {key}')
    print(key, flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    for meta in sorted((root / 'encuadre-100').glob('*/*/a4c/captura.json')):
        key = meta.parent.parent.relative_to(root / 'encuadre-100')
        clip(root, key)
