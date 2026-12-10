"""Track measurement changes from the archived step 2 cohorts at each revision's canonical pose."""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def delta(a, b):
    return dict(before=a, after=b, delta=b-a)


def compare_clinical(baseline, after, panel, after_panel):
    results = {}
    for key, old in panel['cases'].items():
        new = after_panel['cases'][key]
        a, b = old['result'], new['result']
        if isinstance(b, dict):
            raise ValueError(f'PLAX failed for {key}: {b}')
        old_ids, new_ids = [c['measurementId'] for c in a], [c['measurementId'] for c in b]
        if old_ids != new_ids:
            raise ValueError(f'Missing PLAX measurements in {key}: {old_ids}, {new_ids}')
        results[key] = {'startProbeBefore': old['probe'], 'startProbeAfter': new['probe'],
                        'calipersCm': {i:delta(x['valueCm'], y['valueCm']) for i,x,y in zip(old_ids,a,b)},
                        'largestAbsoluteDeltaMm': 10*max(abs(x['valueCm']-y['valueCm']) for x,y in zip(a,b))}
    biplane = {}
    for key, a in baseline['biplane'].items():
        b = after['biplane'][key]
        biplane[key] = {'edvMl':delta(a['ed']['volumeMl'],b['ed']['volumeMl']),
                        'esvMl':delta(a['es']['volumeMl'],b['es']['volumeMl']), 'efPercent':delta(a['efPct'],b['efPct'])}
    same_poses = all(old['probe'] == current['cases'][key]['probe']
                     for reference, current in ((baseline, after), (panel, after_panel))
                     for key, old in reference['cases'].items())
    protocol = 'matched archived controls' if same_poses else 'canonical views of each revision'
    return dict(baseline='672cc6c', cohort=f'CPU analytic; verifyBModeMeasurements.ts; {protocol}',
                plax=results, biplane=biplane,
                severeAorticGeometricAreaCm2=delta(baseline['valve']['minimumAreaCm2'],after['valve']['minimumAreaCm2']))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('principal',type=Path)
    ap.add_argument('panel',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    with ZipFile(ROOT/'docs/paso-2/mediciones/capturas-mediciones.zip') as z:
        base, panel_base = [json.loads(gzip.decompress(z.read(f'{kind}/ajustado/acquisition.json.gz')))
                            for kind in ('principal','PLAX')]
    def manifest(path):
        with gzip.open(path/'acquisition.json.gz','rt') as source:
            return json.load(source)
    report=compare_clinical(base,manifest(args.principal),panel_base,manifest(args.panel))
    args.out.write_text(json.dumps(report, indent=2,allow_nan=False)+'\n')
    for key, row in report['plax'].items():
        print(key, round(row['largestAbsoluteDeltaMm'],3), 'mm')
    print(report['biplane'], report['severeAorticGeometricAreaCm2'])
