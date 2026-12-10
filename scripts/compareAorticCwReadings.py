"""Integrate blinded, independently placed landmarks in the displayed PW/CW coordinate system."""
import argparse
import bisect
import csv
import json
import math
import statistics
from pathlib import Path

def shared_cw_gradient(meta, points, auto):
    """Sample both curves on the same received columns of the ejection."""
    times = {s['column']: s['timeS'] for s in meta.get('sources', [])}
    x = [p[0] for p in points]
    paired = []
    for i, velocity in enumerate(auto.get('velocitiesMps', [])):
        col = (math.floor(auto['x0'] / auto['pixelsPerColumn']) + i) % meta['strip']['columns']
        if not velocity or col not in times:
            continue
        pct = 100 * (times[col] - meta['startS']) / (meta['endS'] - meta['startS'])
        if pct < x[0] or pct > x[-1]:
            continue
        j = min(len(points)-2, bisect.bisect_right(x, pct)-1)
        (x0, v0), (x1, v1) = points[j:j+2]
        manual = v0 + (v1-v0) * (pct-x0) / (x1-x0)
        paired.append((4*manual**2, 4*velocity**2))
    if paired:
        return dict(shared_columns=len(paired), shared_manual_mean=round(statistics.mean(v[0] for v in paired),4),
                    shared_auto_mean=round(statistics.mean(v[1] for v in paired),4))
    return {}

def compare(folder, keys, readings, dest, spectral_edge=False):
    rows = []
    for code, filename in keys.items():
        path = folder / filename
        meta = json.loads(path.with_name(path.name.replace('latido.png', 'medida.json')).read_text())
        strip, attributed = meta['strip'], meta['result']
        auto = meta['unrestricted'] if spectral_edge else attributed
        knots = readings[code]
        top, bottom = strip['topValue'], strip['bottomValue']
        case, anatomy = path.parent.parent.name, path.parent.name
        row = dict(code=code, case=case, anatomy=anatomy, view=meta['view'], deviation_deg=meta['offset'],
                   beat=meta['beat'], time_s=round(meta['timeS'], 6), auto=attributed.get('reason', 'accepted' if spectral_edge else 'aortic'),
                   manual_vmax='', auto_vmax='', delta_vmax='', manual_mean='', auto_mean='', delta_mean='')
        if spectral_edge:
            if attributed['ok']:
                assert attributed['beatIndex'] == meta['beat']
            valvar = attributed if meta['modality'] == 'cw' else {}
            row.update(mode=meta['modality'], probe=Path(filename).parts[0],
                       attributed_vmax=valvar.get('vmaxMps', ''),
                       attributed_mean=valvar.get('meanGradientMmHg', ''),
                       shared_columns='', shared_manual_mean='', shared_auto_mean='')
        if knots:
            assert all(0 <= x <= 100 and 0 <= y <= 100 for x,y in knots)
            points = [(x, top - (top - bottom) * y / 100) for x,y in knots]
            assert all(b[0] > a[0] for a,b in zip(points,points[1:]))
            # Exact mean of 4v² on each manually drawn straight segment, weighted by its duration.
            total = sum(4*(x1-x0)*(v0*v0 + v0*v1 + v1*v1)/3
                        for (x0,v0),(x1,v1) in zip(points, points[1:]))
            row.update(manual_vmax=round(max(abs(v) for _,v in points),4),
                       manual_mean=round(total/(points[-1][0]-points[0][0]),4))
            if spectral_edge and meta['modality']=='cw':
                row.update(shared_cw_gradient(meta, points, auto))
        if auto['ok']:
            assert auto['beatIndex'] == meta['beat']
            row.update(auto_vmax=round(auto['vmaxMps'],4), auto_mean=round(auto['meanGradientMmHg'],4))
            if knots:
                row.update(delta_vmax=round(row['auto_vmax']-row['manual_vmax'],4),
                           delta_mean=round(row['auto_mean']-row['manual_mean'],4))
        rows.append(row)
    rows.sort(key=lambda r:(r['case'],r['anatomy'],r['deviation_deg']))
    with dest.open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n"); out.writeheader();out.writerows(rows)
    paired=[r for r in rows if r['delta_mean']!='']
    if not paired:
        return
    for field in ['delta_vmax','delta_mean']:
        worst=max(paired,key=lambda r:abs(r[field]))
        print(field, 'n',len(paired),'median absolute',statistics.median(abs(r[field]) for r in paired),
              'largest',worst['case'],worst['anatomy'],worst[field])

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['replay','key','landmarks','output']: parser.add_argument(name,type=Path)
    parser.add_argument('--spectral-edge', action='store_true',
                        help='Compare the visible edge, retaining the site-checked result separately.')
    args=parser.parse_args()
    compare(args.replay,json.loads(args.key.read_text()),json.loads(args.landmarks.read_text()),args.output,args.spectral_edge)
