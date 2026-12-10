"""Compare the apical RV–LV junction on paired B-mode cines and co-acquired label maps."""
import argparse
import csv
import json
from pathlib import Path
from subprocess import Popen, PIPE

import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont

from atrialCapture import Track

RV, LV, LEFT_WALL = (7, 36, 41), (1,20), (2,3,4,5,6)
EXTERNAL = (0,22,25,26,27,28,45,55,56,57)


def principal_span(line):
    idx = np.flatnonzero(line)
    if len(idx) < 2:
        return None
    runs = np.split(idx, np.flatnonzero(np.diff(idx)>1)+1)
    run = max(runs, key=len)
    return (run[0],run[-1]) if len(run)>=2 else None


def external_width(labels, px_cm):
    # Use the largest blood run in the RV. A small, secondary pocket beyond a falsely
    # separated wall must not conceal the intervening tissue. The LV apical wall is
    # the opposite endpoint even on rows above the LV blood pool.
    rv = np.isin(labels, RV)
    lv = np.isin(labels, LV)
    if not rv.any() or not lv.any():
        return None
    ry,rx=np.where(rv);ly,lx=np.where(lv)
    if np.mean(rx)>np.mean(lx):
        return external_width(labels[:,::-1],px_cm)
    left = np.isin(labels, LEFT_WALL + LV)
    top=max(int(ry.min()),int(np.where(left)[0].min()))
    bottom=int(min(ry.min()+.40*(ry.max()-ry.min()),ly.min()+.4*(ly.max()-ly.min())))
    widths=[]
    for y in range(top,bottom+1):
        ventricle=principal_span(rv[y])
        if ventricle is None:
            widths.append(np.nan)
            continue
        start=ventricle[1]+1
        opposite=np.flatnonzero(left[y,start:])
        if not len(opposite):
            widths.append(np.nan)
            continue
        between=labels[y,start:start+opposite[0]]
        widths.append(np.count_nonzero(np.isin(between,EXTERNAL))/px_cm)
    if len(widths)<3:
        return None
    # Require three neighbouring measurement rows so a single polar boundary cell cannot determine the maximum.
    runs = np.minimum.reduce([widths[:-2],widths[1:-1],widths[2:]])
    return float(np.nanmax(runs)) if np.isfinite(runs).any() else None


def phase_frames(track,stage):
    frames=track.d['frames'];indices=range(stage['first']+3,stage['last']+1)
    beats=sorted({frames[i]['beat'] for i in indices})
    return [i for i in indices if frames[i]['beat']==beats[-2]]


def media(a,b,i,dest):
    font=ImageFont.truetype(findfont('DejaVu Sans'),15)
    # Equal scale in both axes, same crop for both acquisitions. The entire apex stays on screen through tilt.
    box=(148,35,359,206)
    def tile(t,i,marked=False):
        gray=t.gray[i]
        im=Image.fromarray(gray).convert('RGB')
        if marked:
            labels=t.labels[i]; rgb=np.asarray(im).copy()
            colors={7:(32,112,166), 1:(151,53,80), 8:(82,189,128), 2:(245,184,89),
                    6:(245,184,89), 3:(245,184,89), 4:(245,184,89), 5:(245,184,89)}
            for k,col in colors.items(): rgb[labels==k]=.58*np.array(col)+.42*rgb[labels==k]
            im=Image.fromarray(rgb)
        return im.crop(box).resize((422,342),Image.Resampling.BICUBIC)
    def frame(idx,marked=False):
        sheet=Image.new('RGB',(844,400),'#14202c');draw=ImageDraw.Draw(sheet)
        for j,t in enumerate((a,b)):
            sheet.paste(tile(t,idx,marked),(j*422,27));draw.text((j*422+12,4),('Antes','Después')[j],font=font,fill='white')
        f=a.d['frames'][idx]
        label='VD y VI · Hipertensión pulmonar · Rodero     '+f"{f['t']:.2f} s      {f['tilt']:+g}°"
        draw.text((12,373),label,font=font,fill='white')
        return sheet
    sheet=Image.new('RGB',(844,783),'#14202c')
    sheet.paste(frame(i),(0,0));sheet.paste(frame(i,True).crop((0,26,844,370)),(0,401))
    ImageDraw.Draw(sheet).text((12,751),'Sangre del VD en azul y del VI en rojo · Pared libre en verde y miocardio del VI en amarillo',font=font,fill='white')
    sheet.save(dest/'mismo-cuadro.jpg',quality=94)
    args=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','844x400','-r','15','-i','-',
          '-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'cine.mp4')]
    with Popen(args,stdin=PIPE) as proc:
        for j in range(len(a.gray)):proc.stdin.write(frame(j).tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError('Falló la exportación del cine.')


def audit(before,after,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[];totals={'cuadros_pareados':0,'cuadros_latidos_estables':0,'cuadros_analiticos_distintos':0,
                    'celdas_con_cambio_en_vi':0,'caso_indice':{}}
    for entry in sorted(before.glob('*/*/*/captura.json')):
        rel=entry.parent.relative_to(before);case,model,view=rel.parts
        a,b=Track(entry.parent),Track(after/rel)
        assert a.s==b.s and a.d['frames']==b.d['frames'] and a.d['settings']==b.d['settings'], rel
        totals['cuadros_pareados']+=len(a.gray)
        if model=='analytic':totals['cuadros_analiticos_distintos']+=int(np.any(a.gray!=b.gray,axis=(1,2)).sum())
        vi=np.isin(a.polar,LV + LEFT_WALL)|np.isin(b.polar,LV + LEFT_WALL)
        totals['celdas_con_cambio_en_vi']+=int(np.count_nonzero(vi&(a.polar!=b.polar)))
        ppc=a.s['pxPerCm']
        if (case,model,view)==('pulmonary-hypertension-rv','rodero','rv-focused'):
            idx=min(range(len(a.gray)),key=lambda i:abs(a.d['frames'][i]['t']-6.4))
            totals['caso_indice']={'segundos':a.d['frames'][idx]['t'],'inclinacion':a.d['frames'][idx]['tilt'],
                                  'antes_cm':external_width(a.labels[idx],ppc),'despues_cm':external_width(b.labels[idx],ppc)}
            media(a,b,idx,dest)
        for pos,(sa,sb) in enumerate(zip(a.d['facStages'],b.d['facStages'],strict=True)):
            ids=phase_frames(a,sa);totals['cuadros_latidos_estables']+=len(ids)
            row=dict(caso=case,anatomia=model,vista=view,posicion=pos,grados=sa['degrees'])
            widths=[[],[]]
            for i in ids:
                xs=[external_width(t.labels[i],ppc) for t in (a,b)]
                if None not in xs:
                    for out,val in zip(widths,xs):out.append(val)
            row['cuadros_comparables']=len(widths[0])
            for j,(name,stage) in enumerate((('antes',sa),('despues',sb))):
                ref=stage['result']
                row['hendidura_mediana_cm_'+name]=round(float(np.median(widths[j])),3) if widths[j] else ''
                row['hendidura_maxima_cm_'+name]=round(max(widths[j]),3) if widths[j] else ''
                row['fac_'+name]=round(ref['facPct'],3) if ref['ok'] else ''
                row['area_td_'+name]=round(ref['edAreaCm2'],3) if ref['ok'] else ''
                row['area_ts_'+name]=round(ref['esAreaCm2'],3) if ref['ok'] else ''
            rows.append(row)
    assert len(rows)==160
    with (dest/'diez-casos.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (dest/'resumen.json').write_text(json.dumps(totals,indent=2)+'\n');print(totals)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('antes','despues','salida'):p.add_argument(k,type=Path)
    args=p.parse_args();audit(args.antes,args.despues,args.salida)
