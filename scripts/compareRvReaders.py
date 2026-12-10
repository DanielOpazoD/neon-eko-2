"""Quantify signed reader offsets from the teaching contour in its own annular coordinates."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from analyzeRvFac import font, pairs, read


def intersections(p, height):
    values=[]
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        if min(a[1],b[1])<=height<max(a[1],b[1]):
            values.append(a[0]+(height-a[1])*(b[0]-a[0])/(b[1]-a[1]))
    if len(values)<2:
        return None
    return min(values),max(values)


def compare(ref, other, ppc):
    left,right=sorted((ref[0],ref[-1]),key=lambda p:p[0])
    u=(right-left)/np.linalg.norm(right-left)
    up=np.array([u[1],-u[0]])
    base=(right+left)/2
    transform=lambda points: (points-base)@np.array([u,up]).T
    a,b=transform(ref),transform(other)
    height=np.max(a[:,1])
    factor=10/ppc
    row={'apexMm':(np.max(b[:,1])-height)*factor}
    for tag,level in [('basal',.30),('middle',.55),('apical',.80)]:
        xr,yr=intersections(a,level*height),intersections(b,level*height)
        row[tag+'FreeWallMm']=(xr[0]-yr[0])*factor if xr and yr else None
        row[tag+'SeptumMm']=(yr[1]-xr[1])*factor if xr and yr else None
    recorded=sorted((b[0],b[-1]),key=lambda p:p[0])
    row['lateralHingeApicalMm']=recorded[0][1]*factor
    row['septalHingeApicalMm']=recorded[1][1]*factor
    return row


def main(root):
    external=root/'claude-fable-5-2'
    outlines={'Codex':read(Path(__file__).parent/'fixtures/fac-vd-final.json'),
              'Fable 5.2':{k:v['puntos'] for k,v in read(external/'contornos-ciegos.json').items()}}
    key=read(root/'ciego-final/clave.json')
    rows=[]
    for code,m in key.items():
        folder=root/'final'/m['case']/m['anatomy']/'rv-focused'
        snap=read(folder/'captura.json')['facStages'][0]['result'][m['phase']]
        ref=np.array(pairs(snap))
        for reader,tracks in outlines.items():
            row={'case':m['case'],'anatomy':m['anatomy'],'phase':m['phase'],'code':code,
                 'reader':reader,'traceable':len(tracks[code])>=3}
            if row['traceable']:
                row.update(compare(ref,np.array(tracks[code]),m['pxPerCm']))
            rows.append(row)
    path=external/'desviaciones-por-pared.csv'
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)
    # Show reference lines to the readers only after their independent polygons have been fixed.
    sheet=Image.new('RGB',(1320,790),'#12212c')
    draw=ImageDraw.Draw(sheet)
    draw.text((15,12),'VD en hipertensión pulmonar · referencia elegida por el usuario',font=font(22),fill='white')
    draw.text((16,44),'Turquesa  automático      Amarillo  Codex      Rosa  Fable 5.2      Líneas blancas  secciones a 30, 55 y 80 %',font=font(16),fill='#e0e6eb')
    j=0
    for anatomy in ['analytic','rodero']:
        for phase in ['ed','es']:
            code=next(k for k,m in key.items() if m['case']=='pulmonary-hypertension-rv' and m['anatomy']==anatomy and m['phase']==phase)
            m=key[code];p=root/'final'/m['case']/anatomy/'rv-focused/captura.json';snap=read(p)['facStages'][0]['result'][phase]
            ref=np.array(pairs(snap))
            im=Image.open(root/'ciego-final'/(code+'.png')).convert('RGB')
            draw.text((10+j*330,82),('Analítica' if anatomy=='analytic' else 'Rodero')+' · '+('diástole' if phase=='ed' else 'sístole'),font=font(18),fill='white')
            # Show the unchanged grayscale directly above the same crop with coordinates marked.
            bbox=(125,47,300,248);sheet.paste(im.crop(bbox).resize((278,314),Image.Resampling.LANCZOS),(20+j*330,111))
            dx=ImageDraw.Draw(im)
            for pts,col in [(outlines['Codex'][code],'#ffbd64'),(outlines['Fable 5.2'][code],'#f298da'),(ref.tolist(),'#54ecd9')]:
                vertices=list(map(tuple,pts))
                if vertices:dx.line(vertices+[vertices[0]],fill=col,width=1)
            a,b=sorted((ref[0],ref[-1]),key=lambda v:v[0]);mid=(a+b)/2;u=(b-a)/np.linalg.norm(b-a);v=np.array([u[1],-u[0]])
            arr=(ref-mid)@np.array([u,v]).T
            for frac in (.3,.55,.8):
                h=frac*arr[:,1].max();xs=intersections(arr,h)
                if xs:
                    p1=mid+h*v+xs[0]*u;p2=mid+h*v+xs[1]*u;dx.line((tuple(p1),tuple(p2)),fill='#e5eeef',width=1)
            sheet.paste(im.crop(bbox).resize((278,314),Image.Resampling.LANCZOS),(20+j*330,438));j+=1
    sheet.save(external/'aprendizaje-por-pared.jpg',quality=94)


if __name__=='__main__':
    main(Path(sys.argv[1]))
