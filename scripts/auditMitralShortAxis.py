"""Compare paired WebGL2 mitral short-axis cines acquired with captureAtrialMorphology.mjs."""
import argparse
import csv
from pathlib import Path

import numpy as np
from atrialCapture import Track


def leaflet_echo(labels, gray, px_per_cm):
    """Require a patch of each leaflet and measure its contrast against nearby LV blood."""
    contrasts = []
    for code in (13, 14):
        y, x = np.nonzero(labels == code)
        if len(y) < 0.025 * px_per_cm**2:
            return False, False
        margin = round(0.6 * px_per_cm)
        box = (slice(max(0, y.min() - margin), y.max() + margin + 1),
               slice(max(0, x.min() - margin), x.max() + margin + 1))
        blood = gray[box][labels[box] == 1]
        contrasts.append(len(blood) > 0 and np.percentile(gray[y, x], 75) >= np.median(blood) + 8)
    return True, all(contrasts)


def stages(folder):
    track = Track(folder)
    frames = track.d['frames']
    results = []
    for stage in track.d['viewStages']:
        sample = range(stage['first'] + 3, stage['last'] + 1)
        rows = []
        for i in sample:
            frame = frames[i]
            marks = frame['phaseMarks']
            filling = marks['mitralOpen'] <= frame['phase'] <= marks['eEnd']
            seen, echo = leaflet_echo(track.labels[i], track.gray[i], track.s['pxPerCm'])
            rows.append((filling, seen, echo))
        flags = np.array(rows)
        results.append(dict(grados=stage['degrees'], cuadros=len(rows),
                            llenado=int(flags[:, 0].sum()), dos_velos=int(flags[:, 1].sum()),
                            eco_dos_velos=int(flags[:, 2].sum()),
                            dos_velos_llenado=int((flags[:, 0] & flags[:, 1]).sum()),
                            eco_dos_velos_llenado=int((flags[:, 0] & flags[:, 2]).sum())))
    return track.d, results


def main(before, after, output):
    folders = sorted(before.glob('*/*/psax-mv/captura.json'))
    assert folders and {p.relative_to(before) for p in folders} == {
        p.relative_to(after) for p in after.glob('*/*/psax-mv/captura.json')}
    rows = []
    for meta in folders:
        rel = meta.parent.relative_to(before)
        left, a = stages(before / rel)
        right, b = stages(after / rel)
        for key in ('settings', 'device', 'polar', 'sector'):
            assert left[key] == right[key], (rel, key)
        assert len(left['frames']) == len(right['frames'])
        assert all((p['t'], p['phase'], p['tilt']) == (q['t'], q['phase'], q['tilt'])
                   for p, q in zip(left['frames'], right['frames']))
        for i, (p, q) in enumerate(zip(a, b, strict=True)):
            row = dict(caso=left['id'], anatomia=left['anatomy'], posicion=i)
            for key in p:
                if key in ('grados', 'cuadros', 'llenado'):
                    assert p[key] == q[key]
                    row[key] = p[key]
                else:
                    row[key + '_antes'] = p[key]
                    row[key + '_despues'] = q[key]
            rows.append(row)
    with output.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('before', 'after', 'output'):
        parser.add_argument(arg, type=Path)
    main(**vars(parser.parse_args()))
