"""Build four independent offline RV reading kits from paired acquisitions; keep their reference at coordination."""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import secrets
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

from PIL import Image
from atrialCapture import Track

CASES = ('normal-excellent-window', 'pulmonary-hypertension-rv')


def selected(track, stage):
    frames=track.d['frames']
    valid=stage['result']['ok']
    if valid:
        ids={k:stage['result'][k]['frameId'] for k in ('ed','es')}
        indices={k:next(i for i,f in enumerate(frames) if f['id']==v) for k,v in ids.items()}
    else:
        middle=(stage['first']+stage['last'])//2
        beat=frames[middle]['beat']
        indices={}
        for phase in ('ed','es'):
            candidates=[i for i in range(stage['first'],stage['last']+1) if frames[i]['beat']==beat]
            target=0 if phase=='ed' else frames[middle]['phaseMarks']['endSystole']
            indices[phase]=min(candidates,key=lambda i:abs(frames[i]['phase']-target))
    beat=frames[indices['es']]['beat']
    loop=[i for i in range(stage['first'],stage['last']+1) if frames[i]['beat']==beat]
    return indices,loop


def prepare(root, dest):
    if (dest/'coordinacion/clave.json').exists():
        raise ValueError('La edición ya tiene una clave. Para una nueva asignación usa otra carpeta.')
    assets=dest/'coordinacion/imagenes';assets.mkdir(exist_ok=True,parents=True)
    master={}
    for case in CASES:
        for anatomy in ('analytic','rodero'):
            for view in ('rv-focused','a4c'):
                reference = {}
                for version in ('antes','despues'):
                    folder=root/version/case/anatomy/view
                    tr=Track(folder)
                    for pos,stage in enumerate(tr.d['facStages']):
                        code=secrets.token_hex(6)
                        if version=='antes':
                            reference[pos]=selected(tr,stage)
                            if pos==0: clock=tr.d['frames']
                        elif clock!=tr.d['frames']:
                            raise ValueError(f'Los cuadros del par no coinciden en {folder}')
                        points,loop=reference[pos]
                        images=[Image.fromarray(tr.gray[i]) for i in loop]
                        images[0].save(assets/(code+'-cine.webp'),save_all=True,append_images=images[1:],loop=0,
                                       duration=round(1000/15),lossless=True,method=2)
                        item={'caso':case,'anatomia':anatomy,'vista':view,'posicion':pos,'grados':stage['degrees'],
                              'version':version,'pxPorCm':tr.s['pxPerCm'],'fases':{},
                              'ancho':tr.s['width'],'alto':tr.s['height'],'fac':stage['result'].get('facPct')}
                        for key,i in points.items():
                            Image.fromarray(tr.gray[i]).save(assets/(code+'-'+key+'.png'))
                            snap=stage['result'].get(key,{})
                            frame_id=tr.d['frames'][i]['id']
                            if stage['result']['ok'] and snap['frameId']!=frame_id:
                                helper=Path(__file__).resolve().with_name('piloto')/'rvFrameReference.mjs'
                                args=['node','--import','tsx',str(helper),str(folder.resolve()),str(frame_id)]
                                snap=json.loads(subprocess.check_output(args,cwd=helper.parents[2]))
                            item['fases'][key]={'frameId':frame_id,'fase':tr.d['frames'][i]['phase'],
                                                'autoCm2':snap.get('areaCm2'),'contorno':snap.get('contourPx')}
                        ed=item['fases']['ed']['autoCm2'];es=item['fases']['es']['autoCm2']
                        item['fac']=100*(1-es/ed) if ed is not None and ed>0 and es is not None else None
                        master[code]=item
    edition=secrets.token_hex(6)
    template=Path(__file__).with_name('piloto').joinpath('lector-vd.html').read_text()
    key={'edicion':edition,'muestras':master,'ordenes':{}}
    (dest/'lectores').mkdir(exist_ok=True)
    rng=random.SystemRandom()
    for n in range(1,5):
        reader=f'L{n}';order=[]
        for view in ('rv-focused','a4c'):
            contexts={}
            for code,item in master.items():
                if item['vista']==view:
                    pair=(item['caso'],item['anatomia'],item['posicion'])
                    contexts.setdefault(pair,[]).append(code)
            # Balance the first version and separate paired clips by a complete block.
            pairs=list(contexts.values());rng.shuffle(pairs)
            for i,pair in enumerate(pairs):
                if (i+n)%2:pair.reverse()
            first=[pair[0] for pair in pairs]
            # Randomise within the same half-block in both passes. Each pair is at least nine clips apart.
            early=[pair[1] for pair in pairs[:8]];late=[pair[1] for pair in pairs[8:]]
            rng.shuffle(early);rng.shuffle(late);order.extend(first+early+late)
        key['ordenes'][reader]=order
        data={'edicion':edition,'lector':reader,'orden':order}
        with ZipFile(dest/'lectores'/f'{reader}.zip','w',ZIP_STORED) as z:
            z.writestr('index.html',template.replace('/*DATOS*/null',json.dumps(data)))
            for file in sorted(assets.iterdir()):z.write(file,'imagenes/'+file.name)
    (dest/'coordinacion/clave.json').write_text(json.dumps(key,indent=2)+'\n')
    shutil.copyfile(Path(__file__).with_name('scoreRvTracingPilot.py'), dest/'coordinacion/scoreRvTracingPilot.py')
    protocol = Path(__file__).resolve().parents[1]/'docs/validacion/vd-trazable/protocolo-lectores.md'
    shutil.copyfile(protocol, dest/'coordinacion/INSTRUCCIONES.md')
    fingerprint=hashlib.sha256((dest/'coordinacion/clave.json').read_bytes()).hexdigest()
    print(edition,len(master),'cines por lector, huella de la clave',fingerprint)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cines',type=Path);p.add_argument('salida',type=Path)
    args=p.parse_args();prepare(args.cines,args.salida)
