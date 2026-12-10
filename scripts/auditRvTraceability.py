"""Compare the RV blood-facing tissues on matched WebGL2 cines, with independent image metrics."""
import argparse
import csv
import json
from pathlib import Path
from subprocess import Popen, PIPE

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont
from scipy import ndimage as nd

from atrialCapture import Track

TISSUES = {'libre': (8,), 'septo': (2,), 'anillo': (34,)}
EXAMPLES = {'normal-excellent-window', 'pulmonary-hypertension-rv'}


def comparison_movie(baseline, current, path):
    font = ImageFont.truetype(findfont('DejaVu Sans'), 18)
    w, h = baseline.s['width'], baseline.s['height']
    size = (2*w, h+60)
    args = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{size[0]}x{size[1]}', '-r', '15', '-i', '-', '-an', '-c:v', 'libx264',
            '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    with Popen(args, stdin=PIPE) as proc:
        for i, frame in enumerate(baseline.d['frames']):
            canvas = Image.new('RGB', size, '#14202c')
            draw = ImageDraw.Draw(canvas)
            draw.text((12,6),'Antes',font=font,fill='white')
            draw.text((w+12,6),'Después',font=font,fill='white')
            for j, track in enumerate((baseline,current)):
                canvas.paste(Image.fromarray(track.gray[i]), (j*w,32))
            draw.text((12,h+33),f"VD enfocado · Hipertensión pulmonar · Rodero    |    Inclinación {frame['tilt']:+g}°    |    {frame['t']:.2f} s",
                      font=font,fill='white')
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('No se pudo generar el cine comparativo.')


def hinge_rows(a, b, ref, context):
    rows = []
    index = {f['id']:i for i,f in enumerate(a.d['frames'])}
    scale = a.s['pxPerCm']
    for phase in ('ed','es'):
        snap = ref[phase]
        i = index[snap['frameId']]
        labels = a.labels[i]
        septum = labels == 2
        blood = labels == 7
        if not septum.any() or not blood.any():
            continue
        ends = [snap['contourPx'][e] for e in (0,-1)]
        ends = [(round(p['y']),round(p['x'])) for p in ends]
        to_septum = nd.distance_transform_edt(~septum)
        order = sorted(ends,key=lambda p: to_septum[p])
        # The open projected contour ends at the actual two hinges. Assign a side only when unambiguous.
        if to_septum[order[1]] - to_septum[order[0]] < .35*scale:
            continue
        for side, (y,x) in zip(('septal','lateral'), order):
            margin = max(5, int(np.ceil(.95*scale)))
            top,left = max(0,y-margin),max(0,x-margin)
            sl = np.s_[top:y+margin+1,left:x+margin+1]
            tissue,blood_local = labels[sl],blood[sl]
            inside = nd.distance_transform_edt(blood_local) >= max(2,.16*scale)
            if not inside.any():
                continue
            dist, nearest = nd.distance_transform_edt(~inside,return_indices=True)
            yy,xx = np.indices(tissue.shape)
            roi = (np.hypot(yy+top-y,xx+left-x)<=.5*scale) & (dist<=.52*scale)
            roi &= np.isin(tissue,(2,8,34))
            if roi.sum()<3:
                continue
            iy,ix = nearest[:,roi]
            values = []
            for track in (a,b):
                gray = nd.gaussian_filter(track.gray[i][sl].astype(float),.8)
                values.append(float(np.median(gray[roi]-gray[iy,ix])))
            rows.append(dict(**context,fase=phase,insercion=side,cuadro=snap['frameId'],pixeles=int(roi.sum()),
                             antes=round(values[0],3),despues=round(values[1],3)))
    return rows


def compare(folder, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    panels = []
    hinges = []
    for src in sorted((folder/'antes').glob('*/*/*/captura.json')):
        rel = src.parent.relative_to(folder/'antes')
        a, b = Track(src.parent), Track(folder/'despues'/rel)
        case, anatomy, view = rel.parts
        assert a.d['frames'] == b.d['frames'] and a.s == b.s and np.array_equal(a.polar,b.polar), rel
        assert all(a.d[k]==b.d[k] for k in ('ctrl','settings','quality','backend','polar')), rel
        if case=='pulmonary-hypertension-rv' and anatomy=='rodero' and view=='rv-focused':
            comparison_movie(a,b,output/'hipertension-pulmonar.mp4')
        for pos, (st, new) in enumerate(zip(a.d['facStages'], b.d['facStages'], strict=True)):
            assert (st['first'],st['last'],st['degrees']) == (new['first'],new['last'],new['degrees'])
            ref, measured = st['result'], new['result']
            assert ref['ok'] == measured['ok'], (rel,pos)
            if ref['ok']:
                for phase in ['ed','es']:
                    assert ref[phase]['frameId'] == measured[phase]['frameId']
                    assert ref[phase]['contourPx'] == measured[phase]['contourPx']
                    assert ref[phase]['areaCm2'] == measured[phase]['areaCm2']
                assert ref['facPct'] == measured['facPct']
                hinges.extend(hinge_rows(a,b,ref,dict(caso=case,anatomia=anatomy,vista=view,posicion=pos)))
            frames = a.d['frames']
            # Use the last whole beat at this fixed pose; skip the transducer transition and startup.
            stable = range(st['first']+3,st['last']+1)
            beats = sorted({frames[i]['beat'] for i in stable})
            beat = beats[-2]
            indices = [i for i in stable if frames[i]['beat']==beat]
            by_region = {(region,phase):[] for region in TISSUES for phase in ('sistole','diastole')}
            for i in indices:
                f=frames[i]; phase='sistole' if f['phase']<=f['phaseMarks']['endSystole'] else 'diastole'
                labels = a.labels[i]; blood=labels==7
                if not blood.any(): continue
                # Crop around the RV to avoid doing whole-field distance transforms per frame.
                ys,xs=np.where(blood); sl=np.s_[max(0,ys.min()-14):ys.max()+15,max(0,xs.min()-14):xs.max()+15]
                labels=labels[sl];blood=blood[sl]; ppc=a.s['pxPerCm']
                interior=nd.distance_transform_edt(blood)>=max(2.0,0.16*ppc)
                if not interior.any():continue
                dist,near=nd.distance_transform_edt(~interior,return_indices=True)
                img=[nd.gaussian_filter(track.gray[i][sl].astype(float),0.8) for track in (a,b)]
                for region,ids in TISSUES.items():
                    on=np.isin(labels,ids)&(dist<=max(5,0.52*ppc))
                    if not on.any():continue
                    iy,ix=near[:,on]
                    # Use the same immediate intraventricular blood region for the two acquisitions.
                    delta=[im[on]-im[iy,ix] for im in img]
                    by_region[(region,phase)].append([np.median(d) for d in delta])
            row={'caso':case,'anatomia':anatomy,'vista':view,'posicion':pos,'inclinacion':st['degrees'],
                 'cuadros_cine_completos':len(frames) if pos==0 else 0,'cuadros_latido_analizado':len(indices),'fac_valida':ref['ok'],
                 'fac_antes':ref.get('facPct',''),'fac_despues':measured.get('facPct','')}
            for (key,phase),values in by_region.items():
                if values:
                    before,after=np.median(values,axis=0)
                    row[key+'_'+phase+'_antes']=round(float(before),3)
                    row[key+'_'+phase+'_despues']=round(float(after),3)
            rows.append(row)
            if case in EXAMPLES and pos==0 and view=='rv-focused' and ref['ok']:
                phase='es'; idx=next(i for i,f in enumerate(frames) if f['id']==ref[phase]['frameId'])
                panels.append((case,anatomy,[track.gray[idx] for track in (a,b)],ref[phase]['contourPx']))
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (output/'posiciones.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
    assert len(rows)==160 and len(panels)==4
    summary={'posiciones':len(rows),'aceptadas':sum(r['fac_valida'] for r in rows),
             'cuadros_por_version':sum(r['cuadros_cine_completos'] for r in rows),
             'cuadros_contraste_por_version':sum(r['cuadros_latido_analizado'] for r in rows),'tejidos':{}}
    for key in TISSUES:
        for phase in ('sistole','diastole'):
            a,b=key+'_'+phase+'_antes',key+'_'+phase+'_despues'
            included=[r for r in rows if a in r]
            summary['tejidos'][key+'_'+phase]=dict(n=len(included),antes=round(float(np.median([r[a] for r in included])),2),
                despues=round(float(np.median([r[b] for r in included])),2),
                cambio_pareado=round(float(np.median([r[b]-r[a] for r in included])),2))
    with (output/'inserciones.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(hinges[0]),lineterminator='\n');w.writeheader();w.writerows(hinges)
    summary['inserciones']={}
    for side in ('lateral','septal'):
        for phase in ('ed','es'):
            selected=[r for r in hinges if r['fase']==phase and r['insercion']==side]
            summary['inserciones'][side+'_'+phase]={'n':len(selected),
                'cambio_pareado':round(float(np.median([r['despues']-r['antes'] for r in selected])),2)}
    (output/'resumen.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
    sheet=Image.new('RGB',(900,4*222+34),'#13202c'); draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype(findfont('DejaVu Sans'),15)
    for j,title in enumerate(('Antes · telesístole','Después · telesístole','Referencia automática')):
        draw.text((12+j*298,8),title,font=font,fill='white')
    for i,(case,model,ims,contour) in enumerate(panels):
        y=34+i*222
        label=('Hipertensión pulmonar' if case.startswith('pulmonary') else 'Sano')+' · '+('Rodero' if model=='rodero' else 'Analítica')
        draw.text((12,y),label,font=font,fill='#d1e7f3')
        dots=[(p['x'],p['y']) for p in contour]
        xs,ys=zip(*dots);cx,cy=(min(xs)+max(xs))/2,(min(ys)+max(ys))/2
        box=tuple(round(p) for p in (cx-145,cy-97,cx+145,cy+97))
        for j,im in enumerate([ims[0],ims[1],ims[1]]):
            tile=Image.fromarray(im).convert('RGB')
            if j==2: ImageDraw.Draw(tile).line(dots+[dots[0]],fill='#53dbc4',width=2)
            sheet.paste(tile.crop(box),(8+j*298,y+22))
    sheet.save(output/'pared-y-anillo.jpg',quality=92)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cines',type=Path); parser.add_argument('salida',type=Path)
    args=parser.parse_args();compare(args.cines,args.salida)
