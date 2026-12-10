"""Compare blind RV polygons, live WebGL2 FAC and matched stationary recovery frames."""
import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from analyzeCavalRvMitral import Cine, eccentricity


def read(path):
    return json.loads(path.read_text())


def area(vertices, ppc):
    p = np.asarray(vertices)
    return abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / (2 * ppc**2)


def pairs(snap):
    return [(p['x'], p['y']) for p in snap['contourPx']]


def overlap(a, b, size, ppc):
    masks = []
    for pts in (a, b):
        im = Image.new('1', size)
        ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=1)
        masks.append(np.asarray(im))
    x, y = masks
    edges = [m ^ nd.binary_erosion(m) for m in masks]
    distances = np.concatenate([nd.distance_transform_edt(~edges[1-i])[edges[i]] for i in (0, 1)])
    return round(2 * (x & y).sum() / (x.sum() + y.sum()), 4), round(np.percentile(distances, 95) * 10 / ppc, 2)


def annotation_table(root, version, folder, source):
    key = read(root / folder / 'clave.json')
    trace = read(Path(__file__).parent / 'fixtures' / ('fac-vd-' + version + '.json'))
    assert key.keys() == trace.keys()
    results, outlines = {}, {}
    for code, item in key.items():
        case, anatomy, phase = item['case'], item['anatomy'], item['phase']
        d = read(source / case / anatomy / 'rv-focused/captura.json')
        res = d['facStages'][0]['result'] if version == 'final' else d['measurements']['vd']
        snap = res[phase]
        assert snap['frameId'] == item['frameId']
        pts = trace[code]
        manual = area(pts, item['pxPerCm'])
        dice, surface = overlap(pts, pairs(snap), (d['display']['width'], d['display']['height']), item['pxPerCm'])
        row = results.setdefault((case, anatomy), {'id': case, 'anatomy': anatomy, 'version': version, 'autoPct': res['facPct']})
        row.update({phase+'Code': code, phase+'Frame': item['frameId'], phase+'ManualCm2': manual,
                    phase+'AutoCm2': snap['areaCm2'], phase+'Dice': dice, phase+'P95Mm': surface})
        outlines[(case, anatomy, phase)] = [tuple(p) for p in pts]
    for row in results.values():
        row['manualPct'] = 100 * (1-row['esManualCm2']/row['edManualCm2'])
        row['autoMinusManualPp'] = row['autoPct'] - row['manualPct']
    return results, outlines


def sectors(folder):
    d = read(folder / 'captura.json')
    h, w = d['display']['height'], d['display']['width']
    raw = np.frombuffer(gzip.decompress((folder/'sectores.gz').read_bytes()), np.uint8)
    data = raw.reshape(len(d['frames']), w*h+d['polar']['lines']*d['polar']['samples'])
    return d, data[:, :h*w].reshape(-1,h,w), data[:, h*w:]


def write_csv(p, rows):
    with p.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for r in rows for k in r))
        writer.writeheader()
        writer.writerows(rows)


def font(size):
    try:
        return ImageFont.truetype('Arial.ttf', size)
    except OSError:
        return ImageFont.load_default(size=size)


def movie(root, path, d, gray, manual, row):
    old, before, _ = sectors(root/'antes'/path)
    assert [(f['t'], f['phase'], f['tilt']) for f in old['frames']] == [(f['t'], f['phase'], f['tilt']) for f in d['frames']]
    tracks = json.loads(gzip.decompress((root/'final'/path/'trazados.json.gz').read_bytes()))
    case, anatomy = path.parts[:2]
    out = root/'galeria'/case/anatomy
    out.mkdir(parents=True, exist_ok=True)
    canvas = Image.new('RGB', (1024, 500), '#14232d')
    draw = ImageDraw.Draw(canvas)
    title = d['title'].split(' (')[0] + '   ·   ' + ('Rodero' if anatomy == 'rodero' else 'Analítica')
    draw.text((15,8), title, font=font(19), fill='white')
    for x, label in zip([10,264,518,772], ['Anterior · imagen gris','Actual · contorno en cine','Diástole · cuadro medido','Sístole · cuadro medido']):
        draw.text((x,62),label,font=font(16),fill='#ebf2f4')
    draw.text((512,420),'Manual',font=font(15),fill='#ffbd64')
    draw.text((586,420), 'Automático',font=font(15),fill='#50f0d8')
    res = d['facStages'][0]['result']
    # All four columns use a common fixed crop in original display pixels, never a per-frame fit.
    crop = (90,30,345,340)
    def panel(values, trace=None, human=None):
        im = Image.fromarray(values).convert('RGB')
        painter = ImageDraw.Draw(im)
        for line, colour in [(human, '#ffbd64'), (trace, '#50f0d8')]:
            if line:
                loop = [tuple(p) for p in line]
                painter.line(loop + [loop[0]],fill=colour,width=1)
        return im.crop(crop)
    for x, phase in [(512,'ed'),(768,'es')]:
        snap=res[phase]
        j=next(i for i,f in enumerate(d['frames']) if f['id']==snap['frameId'])
        canvas.paste(panel(gray[j],pairs(snap),manual[(case,anatomy,phase)]),(x,95))
        draw.text((x+6,445), f"{row[phase+'ManualCm2']:.1f} / {snap['areaCm2']:.1f} cm²",font=font(16), fill='white')
    draw.text((516,476), f"FAC manual {row['manualPct']:.1f} %    ·    FAC automática {row['autoPct']:.1f} %",font=font(16),fill='white')
    proc = subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1024x500','-r','15','-i','-','-an','-vcodec','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'cine.mp4')],stdin=subprocess.PIPE)
    for i,f in enumerate(d['frames']):
        im=canvas.copy()
        im.paste(panel(before[i]),(0,95));im.paste(panel(gray[i],tracks[i]),(256,95))
        draw=ImageDraw.Draw(im)
        draw.text((15,35),f"Inclinación {f['tilt']:+.0f}°    ·    t {f['t']:.2f} s    ·    latido {f['beat']+1}",font=font(15),fill='#b4d4e2')
        stage=next((s for s in d['facStages'] if s['first']<=i<=s['last']),None)
        if stage:
            result=stage['result']
            status=(f"FAC del tramo {result['facPct']:.1f} %" if result['ok'] else 'Corte rechazado · VD incompleto')
            draw.text((12,423),status,font=font(16),fill='white')
        if i==res['es']['frameId']-1:
            im.save(out/'comparacion.jpg',quality=92)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError('ffmpeg falló')


def main(root, previous):
    basal, _ = annotation_table(root,'basal','ciego-basal',previous)
    final, manual = annotation_table(root,'final','ciego-final',root/'final')
    assert len(basal)==4 and len(final)==20
    write_csv(root/'manual-automatico.csv',[*basal.values(),*final.values()])
    stages, returns, negatives, short = [], [], [], []
    for (case, anatomy), row in sorted(final.items()):
        path=Path(case,anatomy,'rv-focused')
        d, gray, labels=sectors(root/'final'/path)
        fixed, refgray, reflabels=sectors(root/'fijo-final'/path)
        old=read(root/'antes'/path/'captura.json')
        assert [(f['id'],f['phase'],f['t']) for f in d['frames']]==[(f['id'],f['phase'],f['t']) for f in fixed['frames']]
        assert np.all([f['tilt']==0 for f in fixed['frames']])
        assert [s['degrees'] for s in d['facStages']]==[0,4,-4,0]
        for idx,s in enumerate(d['facStages']):
            result=s['result']
            if result['ok']:
                assert result['ed']['beatIndex']==result['es']['beatIndex'] and result['ed']['timeS']<result['es']['timeS']
                assert abs(100*(1-result['esAreaCm2']/result['edAreaCm2'])-result['facPct'])<1e-9
                assert all(s['first']<=next(f['i'] for f in d['frames'] if f['id']==result[t]['frameId'])<=s['last'] for t in ['ed','es'])
            oldval=old['facStages'][idx]['result']
            stages.append(dict(id=case,anatomy=anatomy,segment=idx+1,tilt=s['degrees'],frames=s['last']-s['first']+1,
                valid=result['ok'],reason=result.get('reason'),edCm2=result.get('edAreaCm2'),esCm2=result.get('esAreaCm2'),facPct=result.get('facPct'),
                beforePct=oldval.get('facPct'),beforeRejection=oldval.get('reason')))
        ret=d['facStages'][-1]['result']
        assert ret['ok'] and d['facStages'][0]['result']['ok']
        same=[next(f['i'] for f in d['frames'] if f['id']==ret[t]['frameId']) for t in ['ed','es']]
        assert np.array_equal(labels[same],reflabels[same]), (case,anatomy,'ED/ES at return')
        grey_error=float(np.abs(gray[-8:].astype(np.int16)-refgray[-8:].astype(np.int16)).mean())
        assert np.array_equal(labels[-8:],reflabels[-8:]) and grey_error<1
        returns.append(dict(id=case,anatomy=anatomy,frames=len(gray),lastEightGrayMae=grey_error,
            sameLabelsOnSelectedFrames=True,edFrame=ret['ed']['frameId'],esFrame=ret['es']['frameId'],fixedIndependentFac=fixed['facStages'][-1]['result']['facPct'],returnFac=ret['facPct']))
        c=d['controles'];zoom=c['zoomSector']
        assert c['profundidad']['reason']=='insufficient-depth' and c['zoom']['reason']=='display-clipped'
        # Reproject the neutral endocardial tip into the actual cropped display.
        apexY=min(p['y'] for p in ret['ed']['contourPx'])
        cropped=zoom['apexY']+(apexY-d['sector']['apexY'])*zoom['pxPerCm']/d['sector']['pxPerCm']
        assert cropped<0
        negatives.append(dict(id=case,anatomy=anatomy,shallow=c['profundidad']['reason'],zoom=c['zoom']['reason'],apexZoomY=cropped))
        if (root/'psax-final'/case/anatomy/'vd/psax-pm/cine.json').exists():
            cine=Cine(root/'psax-final'/case/anatomy/'vd/psax-pm')
            short.append(dict(id=case,anatomy=anatomy,ed=eccentricity(cine,cine.near(0))['ei'],
                es=eccentricity(cine,cine.near(cine.frames[0]['ann']['endSystole']))['ei']))
        movie(root,path,d,gray,manual,row)
    write_csv(root/'maniobras.csv',stages)
    (root/'verificacion.json').write_text(json.dumps(dict(stages=stages,returns=returns,negatives=negatives,psax=short),indent=2)+'\n')
    assert len(stages)==80 and len(negatives)==20 and len(returns)==20


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
