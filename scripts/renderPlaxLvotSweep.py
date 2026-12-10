"""Render the native PLAX fan and its exact acquired calipers. Requires Pillow and ffmpeg."""
import argparse
import gzip
import json
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BG = '#121d26'
WHITE = '#e9eff2'
MINT = '#71e4cf'
AMBER = '#ffcf79'


def font(size):
    for name in ('DejaVuSans.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def title(img, xy, words, size=20, color=WHITE):
    ImageDraw.Draw(img).text(xy, words, font=font(size), fill=color)


def num(value, decimals=2):
    return f'{value:.{decimals}f}'.replace('.', ',')


def caliper(stage):
    return next((c for c in stage['result']['calipers'] if c['measurementId'] == 'lvot-diameter'), None)


def marked(im, c):
    copy = im.copy()
    if c:
        edges = [(c[k]['x'], c[k]['y']) for k in ('aPx', 'bPx')]
        pen = ImageDraw.Draw(copy)
        pen.line(edges, fill=MINT, width=2)
        for x, y in edges:
            pen.line((x-4,y,x+4,y), fill=MINT, width=1)
            pen.line((x,y-4,x,y+4), fill=MINT, width=1)
    return copy


def render(before, after, output):
    a, b = (json.loads((f/'captura.json').read_text()) for f in (before, after))
    assert a['frames'] == b['frames'] and [s['degrees'] for s in b['plaxStages']] == [0,4,-4,0]
    width, height = a['display']['width'], a['display']['height']
    label_count = a['polar']['lines'] * a['polar']['samples']
    output.mkdir(parents=True, exist_ok=True)
    video_size = (2*width+36, height+112)
    ff = subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
                           '-video_size',f'{video_size[0]}x{video_size[1]}','-framerate','15','-i','-','-c:v','libx264',
                           '-pix_fmt','yuv420p','-movflags','+faststart',str(output/'barrido-taponamiento.mp4')], stdin=subprocess.PIPE)
    sheet = Image.new('RGB', (1000, 845), BG)
    title(sheet,(18,12),'TSVI en taponamiento · la misma mesosístole en las dos versiones',23)
    selection = {0:0,1:1,3:2}
    try:
        with gzip.open(before/'sectores.gz','rb') as left, gzip.open(after/'sectores.gz','rb') as right:
            for frame in a['frames']:
                raw = left.read(width*height)
                assert raw == right.read(width*height) and left.read(label_count) == right.read(label_count)
                img = Image.frombytes('L',(width,height),raw).convert('RGB')
                index = next((k for k,s in enumerate(b['plaxStages']) if s['first']<=frame['i']<=s['last']), None)
                out = Image.new('RGB', video_size, BG)
                pair = [None,None]
                measured = False
                if index is not None:
                    pair=[caliper(a['plaxStages'][index]),caliper(b['plaxStages'][index])]
                    measured=bool(pair[0] and pair[0]['frameId']==frame['id'])
                for col, (label, c) in enumerate(zip(('Antes','Con comparación de planos'),pair)):
                    x=12+col*(width+12)
                    caption=label
                    if measured:
                        caption += ' · '+(num(c['valueCm'])+' cm' if c else 'TSVI pendiente')
                    title(out,(x,10),caption,20,AMBER if measured and not c else WHITE)
                    out.paste(marked(img, c if measured else None),(x,42))
                desc=f"Inclinación {frame['tilt']:+g}°"
                if measured:
                    desc += '   ·   pausa en el cuadro medido'
                    if not pair[1]: desc += '   ·   se encontró mayor amplitud en los latidos del plano vecino'
                title(out,(12,height+57),desc,17)
                for _ in range(12 if measured else 1):
                    ff.stdin.write(out.tobytes())
                if measured and index in selection:
                    y=59+selection[index]*260
                    stage=b['plaxStages'][index];c=pair[0]
                    midx=sum(c[k]['x'] for k in ('aPx','bPx'))/2;midy=sum(c[k]['y'] for k in ('aPx','bPx'))/2
                    roi=(int(midx)-68,int(midy)-57,int(midx)+68,int(midy)+57)
                    title(sheet,(18,y),('Inicio' if index==0 else 'Inclinado' if index==1 else 'Retorno')+f" · {frame['tilt']:+g}°",20)
                    sheet.paste(img.resize((239,198),Image.Resampling.LANCZOS),(18,y+32))
                    title(sheet,(20,y+231),'Eje 3D a '+num(10*stage['axisDistanceCm'],1)+' mm',16)
                    for col, (label, c) in enumerate(zip(('Antes','Después'), pair)):
                        x=296+col*350
                        title(sheet,(x,y),label+' · '+(num(c['valueCm'])+' cm' if c else 'pendiente'),20,WHITE if c else AMBER)
                        cut=marked(img,c).crop(roi).resize((260,218),Image.Resampling.LANCZOS)
                        sheet.paste(cut,(x,y+32))
            assert not left.read(1) and not right.read(1)
    finally:
        ff.stdin.close()
        if ff.wait() != 0:
            raise RuntimeError('ffmpeg no pudo guardar el cine')
    sheet.save(output/'comparacion.jpg',quality=92,optimize=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('antes',type=Path); parser.add_argument('despues',type=Path); parser.add_argument('salida',type=Path)
    args=parser.parse_args()
    render(args.antes,args.despues,args.salida)
