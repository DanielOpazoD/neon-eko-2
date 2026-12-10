"""Make a PLAX contact sheet and a synchronized viewing copy from the WebGL2 benchmark."""
import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[1]
DARK = '#11191f'
TEXT = '#f4f5f5'
ACCENT = '#88d6cb'
SOFT = '#c2cdd0'
SIZE = (480, 400)


def font(size, bold=False):
    for file in (('Arial Bold.ttf' if bold else 'Arial.ttf'),
                 ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')):
        try:
            return ImageFont.truetype(file, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(draw, pos, text, size=20, color=TEXT, bold=False):
    draw.text(pos, text, font=font(size, bold), fill=color, anchor='lt')


def plax(bench, output):
    sheet = Image.new('RGB', (1040, 1090), DARK)
    draw = ImageDraw.Draw(sheet)
    label(draw, (26, 22), 'PLAX   /   Antes y después del ajuste acústico', 30, bold=True)
    label(draw, (26, 67), 'Mismo caso normal, fase, sonda y ganancia. Red · WebGL2 · armónica de 2,5 MHz.', 19, SOFT)
    # One fixed rectangle on the baseline selects the same pixels for both crops.
    box = (205, 152, 345, 252)
    for i, (revision, caption) in enumerate([('antes', 'Paso 1'), ('despues', 'Paso 2')]):
        x = 26 + 508 * i
        src = Image.open(bench / revision / 'plax-lattice.png').convert('RGB')
        if src.size != SIZE:
            raise ValueError('Unexpected image size')
        label(draw, (x, 112), caption, 23, ACCENT, True)
        sheet.paste(src, (x, 148))
        draw.rectangle((x+box[0], 148+box[1], x+box[2]-1, 148+box[3]-1), outline=ACCENT)
        sheet.paste(src.crop(box).resize((280, 200), Image.Resampling.NEAREST), (x+100, 566))
    label(draw, (26, 792), 'Referencias humanas PLAX   /   Open-H-RF, TU/e', 24, bold=True)
    for i, (subject, tag) in enumerate([(2, 'exploración'), (6, 'reservado')]):
        x = 26 + 508*i
        src = Image.open(BASE / f'docs/paso-1/referencias/TUe/plax-sujeto-{subject:03}.png').convert('RGB')
        sheet.paste(src, (x, 838))
        label(draw, (x+257, 863), f'Sujeto {subject}', 22, ACCENT, True)
        label(draw, (x+257, 900), tag, 19, SOFT)
    label(draw, (26, 1030), 'Referencias de aspecto con sujetos y equipos distintos. Sin registro entre imágenes.', 18, SOFT)
    label(draw, (26, 1058), 'Simon Penninga y Ruud van Sloun · CC BY 4.0 · Fotograma 0 extraído de cada GIF.', 16, SOFT)
    sheet.save(output)


def comparison(raw, manifests, output):
    streams = [open(raw / mode / 'a4c.rgba', 'rb') for mode in ('lattice', 'cole')]
    data = [json.loads((manifests / f'a4c-{m}.json').read_text()) for m in ('lattice', 'cole')]
    n = len(data[0]['rows'])
    if n != 156 or len(data[1]['rows']) != n:
        raise ValueError('Unexpected duration')
    size = (990, 504)
    backdrop = Image.new('RGB', size, DARK)
    draw = ImageDraw.Draw(backdrop)
    for x, title in [(8, 'Red'), (502, 'COLE')]:
        label(draw, (x+8, 12), title, 24, ACCENT, True)
    label(draw, (16, 466), 'A4C · sonda apical · anatomía analítica', 19, SOFT)
    ffmpeg = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
              '-s', f'{size[0]}x{size[1]}', '-framerate', '24', '-i', 'pipe:0', '-an', '-c:v',
              'libx264', '-crf', '12', '-threads', '1', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as enc:
        try:
            for i, (a, b) in enumerate(zip(data[0]['rows'], data[1]['rows'])):
                if any(a[k] != b[k] for k in ('timeS', 'tilt', 'phase')):
                    raise ValueError('Acquisition clocks or probe poses differ')
                canvas = backdrop.copy()
                draw = ImageDraw.Draw(canvas)
                for j, stream in enumerate(streams):
                    frame = Image.frombytes('RGBA', SIZE, stream.read(4 * SIZE[0] * SIZE[1]))
                    canvas.paste(frame.convert('RGB'), (8+j*494, 49))
                label(draw, (565, 466), f"Inclinación {a['tilt']:+.1f}°      {i/24:.2f} s", 20)
                enc.stdin.write(canvas.tobytes())
            if any(s.read(1) for s in streams):
                raise ValueError('Unexpected trailing frame')
        finally:
            for stream in streams:
                stream.close()
            enc.stdin.close()
        if enc.wait():
            raise RuntimeError('FFmpeg encoding failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bench', type=Path, default=BASE/'docs/paso-2/webgl2')
    parser.add_argument('--raw', type=Path, help='directory containing final lattice/ and cole/ raw streams')
    parser.add_argument('--out', type=Path, default=BASE/'docs/paso-2')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plax(args.bench, args.out/'PLAX-antes-despues.png')
    if args.raw:
        comparison(args.raw, args.bench/'despues', args.out/'cine-red-COLE-webgl2.mp4')
