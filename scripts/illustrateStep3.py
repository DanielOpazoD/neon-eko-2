"""Make paired valve and probe-manoeuvre viewing cines from the verified Step 3 acquisitions."""
import argparse
from functools import lru_cache
import json
import re
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyzeStep3Cine import image_series, manifest, masks, scan_lookup

FPS = 24
BG, FG, MUTED, ACCENT = '#10191e', '#f4f6f6', '#bfcbd0', '#89d9c8'
BEFORE, AFTER = 'anatomia-basal', 'anatomia-final'
CASE_VIEWS = [
    ('normal-excellent-window', 'Corazón normal', 'a4c-mitral-oblicua', 'Valva mitral posterior', [14]),
    ('hfref-severe-mr', 'Disfunción sistólica con insuficiencia mitral', 'a4c', 'Cuerdas subvalvulares', [35]),
    ('inferior-rwma', 'Alteración segmentaria inferior', 'plax', 'Anillo mitral', [33]),
    ('aortic-stenosis-severe', 'Estenosis aórtica severa', 'psax-av', 'Cúspides aórticas calcificadas', [15]),
    ('hocm-sam', 'Miocardiopatía hipertrófica con SAM', 'a4c', 'Cuerdas del aparato auriculoventricular', [35]),
    ('mvp-primary-mr', 'Prolapso mitral con insuficiencia primaria', 'a4c-mitral-oblicua', 'Valva mitral posterior', [14]),
    ('pulmonary-hypertension-rv', 'Hipertensión pulmonar', 'a4c', 'Anillo tricuspídeo', [34]),
    ('pericardial-effusion-tamponade', 'Derrame pericárdico con taponamiento', 'plax', 'Cuerdas subvalvulares', [35]),
    ('aortic-regurgitation-severe', 'Insuficiencia aórtica severa', 'plax', 'Válvula aórtica', [15]),
    ('mitral-stenosis-severe', 'Estenosis mitral reumática severa', 'psax-mv', 'Valvas mitrales y cuerdas', [13, 14, 35]),
]
VIEW_NAMES = {'plax':'PLAX', 'a4c':'A4C', 'a4c-mitral-oblicua':'A4C oblicua (−7°)',
              'psax-av':'PSAX aórtico', 'psax-mv':'PSAX mitral'}
MANEUVERS = [
    ('a4c-a5c', 'A4C → A5C', 'Inclinación anterior', [('lvot','TSVI'),('av','Válvula aórtica'),('root','Raíz aórtica')]),
    ('a4c-a2c', 'A4C → A2C', 'Rotación apical', [('lv','Ventrículo izquierdo'),('anterior','Pared anterior'),('inferior','Pared inferior')]),
    ('plax-psax', 'PLAX → PSAX papilar', 'Rotación paraesternal', [('lv','Ventrículo izquierdo'),('papillary','Músculos papilares'),('la','Aurícula izquierda')]),
]


@lru_cache(maxsize=None)
def font(size, bold=False):
    for name in (('Arial Bold.ttf' if bold else 'Arial.ttf'),
                 ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(draw, xy, text, size, color=FG, bold=False):
    draw.text(xy, text, font=font(size, bold), fill=color, anchor='lt')


def degree(number):
    s = f'{abs(number):.2f}'.rstrip('0').rstrip('.').replace('.', ',')
    sign = '' if abs(number) < 1e-6 else '−' if number < 0 else '+'
    return f'{sign}{s}°'


def encode(destination, size, frames):
    args = ['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{size[0]}x{size[1]}','-framerate',str(FPS),'-i','pipe:0','-an',
            '-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-crf','15','-threads','2',
            '-movflags','+faststart',str(destination)]
    count = 0
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        try:
            for im, copies in frames:
                assert im.mode == 'RGB' and im.size == size
                data = im.tobytes()
                for _ in range(copies):
                    proc.stdin.write(data)
                    count += 1
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError('FFmpeg failed')
    info = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=width,height,r_frame_rate,nb_read_frames,duration','-of','json',str(destination)]))['streams'][0]
    assert int(info['nb_read_frames']) == count and info['r_frame_rate'] == f'{FPS}/1'
    assert (info['width'], info['height']) == size
    print(destination, count, 'frames', info['duration'], 's', flush=True)


def target_box(inputs, metas, ids):
    # Choose one fixed, corresponding crop for the entire paired cine. Centre on
    # the densest cluster (box convolution) of the chosen anatomical labels.
    inside, line, sample = scan_lookup(metas[0])
    series = [masks(p,m)[:,line,sample] for p,m in zip(inputs, metas)]
    union = (np.isin(series[0],ids) | np.isin(series[1],ids)).sum(axis=0)
    assert union.max() > 0
    heat = np.zeros((400,480), dtype=np.int64)
    heat[inside] = union
    # Find the centre on a smaller footprint so the selected cluster has margin.
    w, h = 84, 60
    integral = np.pad(heat, ((1,0),(1,0))).cumsum(0).cumsum(1)
    score = integral[h:,w:] - integral[:-h,w:] - integral[h:,:-w] + integral[:-h,:-w]
    y, x = np.nonzero(score == score.max())
    cx, cy = int(np.median(x) + w/2), int(np.median(y) + h/2)
    left = min(max(cx-66,0),480-132)
    top = min(max(cy-45,0),400-90)
    return left, top, left + 132, top + 90


def decode_cine(manifest_path, meta):
    video = manifest_path.with_suffix('.mp4')
    source = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-i', str(video), '-an',
        '-pix_fmt', 'gray', '-f', 'rawvideo', 'pipe:1'
    ])
    return np.frombuffer(source, np.uint8).reshape(
        meta['frames'], meta['display']['height'], meta['display']['width']
    )


def anatomy_frames(root, raw):
    for serial, (case, name, view, tissue, ids) in enumerate(CASE_VIEWS,1):
        inputs = [root/rev/case/f'{view}.json' for rev in (BEFORE, AFTER)]
        metas = [manifest(p) for p in inputs]
        for k in ('frames','fps','start','display','polar','sector','caseId','seed','input'):
            assert metas[0][k] == metas[1][k], (case,k)
        for a,b in zip(metas[0]['rows'],metas[1]['rows'],strict=True):
            assert all(a[k] == b[k] for k in ('i','phase','timeS','beat','probe'))
            assert all(np.allclose(a['beam'][k],b['beam'][k],atol=1e-10,rtol=0)
                       for k in ('origin','forward','lateral','normal'))
        streams = [
            image_series(raw / rev / case / f'{view}.gray', meta) if raw else decode_cine(path, meta)
            for rev, path, meta in zip((BEFORE, AFTER), inputs, metas)
        ]
        box = target_box(inputs, metas, ids)
        template = Image.new('RGB',(1060,824),BG)
        d = ImageDraw.Draw(template)
        label(d,(30,19),name,33,bold=True)
        label(d,(30,65),f'{VIEW_NAMES[view]}   ·   {tissue}',23,MUTED)
        label(d,(959,27),f'{serial} / 10',20,ACCENT,True)
        for x, tag in [(30,'Antes · anatomía del paso 2'),(550,'Después · anatomía del paso 3')]:
            label(d,(x,108),tag,23,ACCENT,True)
        label(d,(30,557),'Detalle 2× de la región señalada',19,MUTED)
        for copies,speed in [(1,'Tiempo real'),(2,'Repetición a media velocidad')]:
            for i in range(metas[0]['frames']):
                im = template.copy()
                d = ImageDraw.Draw(im)
                for x,stream in zip((30,550),streams):
                    src = Image.fromarray(stream[i])
                    im.paste(src,(x,145))
                    d.rectangle((x+box[0],145+box[1],x+box[2]-1,145+box[3]-1),outline=ACCENT,width=1)
                    detail = src.crop(box).resize((264,180),Image.Resampling.NEAREST)
                    im.paste(detail,(x+108,589))
                label(d,(30,791),f'{speed}   ·   {metas[0]["rows"][i]["timeS"]:.2f} s de adquisición'.replace('.',','),18)
                label(d,(739,791),'Misma sonda, fase y ganancia',18,MUTED)
                yield im,copies


def maneuver_frames(root):
    for serial,(series,name,control,counts) in enumerate(MANEUVERS,1):
        path = root/'despues/normal-excellent-window'/f'{series}.json'
        m = manifest(path)
        assert m['fps']==FPS and m['rows'][0]['delta']==0
        pixels = decode_cine(path, m)
        backend = re.search(r'ANGLE Metal Renderer: ([^,]+)', m['gpuName'])
        device = f'WebGL2 · {backend.group(1)}' if backend else 'WebGL2'
        template = Image.new('RGB',(1040,620),BG)
        d = ImageDraw.Draw(template)
        label(d,(30,22),name,38,bold=True)
        label(d,(30,74),f'Caso normal   ·   {control} con contacto fijo',22,MUTED)
        label(d,(945,31),f'{serial} / 3',22,ACCENT,True)
        label(d,(578,129),'Cambio desde el inicio',21,MUTED)
        label(d,(578,325),'Muestras en el corte',20,MUTED)
        for copies,speed in [(1,'Tiempo real'),(2,'Repetición a media velocidad')]:
            for i,row in enumerate(m['rows']):
                im = template.copy()
                d = ImageDraw.Draw(im)
                im.paste(Image.fromarray(pixels[i]),(30,129))
                label(d,(578,170),degree(row['delta']),52,ACCENT,True)
                if row['stage']=='inicio': stage='Plano inicial'
                elif row['stage']=='entrada': stage='Entrada en A5C'
                elif row['stage']=='destino':
                    stage={'a4c-a5c':'Continuación hacia el TSVI','a4c-a2c':'Plano apical A2C','plax-psax':'Eje corto papilar'}[series]
                else: stage=control
                label(d,(578,247),stage,24,bold=True)
                for n,(key,title) in enumerate(counts):
                    label(d,(578,368+44*n),title,20)
                    label(d,(919,368+44*n),str(row['counts'][key]),20,ACCENT)
                label(d,(30,557),speed+'   ·   '+f'{row["timeS"]:.2f} s de adquisición'.replace('.',','),19)
                label(d,(578,557),device,18,MUTED)
                yield im,copies


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cine',type=Path,default=Path(__file__).resolve().parents[1]/'docs/paso-3/cine')
    parser.add_argument('--raw',type=Path,help='Opcional: grises originales de anatomia-basal/ y anatomia-final/. Por defecto se decodifican sus MP4 locales.')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--series',choices=['anatomia','maniobras','ambas'],default='ambas')
    opts=parser.parse_args()
    opts.out.mkdir(parents=True,exist_ok=True)
    if opts.series!='maniobras':
        encode(opts.out/'EKO-OPENAI-paso-3-anatomia-10-casos.mp4',(1060,824),anatomy_frames(opts.cine,opts.raw))
    if opts.series!='anatomia':
        encode(opts.out/'EKO-OPENAI-paso-3-tres-maniobras.mp4',(1040,620),maneuver_frames(opts.cine))
