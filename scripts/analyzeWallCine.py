"""Compare recorded gray values at the same tissue interfaces throughout a WebGL2 sweep."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from atrialCapture import Track


def median(values):
    return round(float(np.median(values)), 3) if len(values) else None


def corr(a, b):
    if a.size < 20 or min(a.std(), b.std()) < 0.1:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def crossings(labels, wall, cavity, scale, axis):
    # Corresponding spokes leave the lumen centroid toward either the RV free
    # wall (screen left in A4C) or the RA roof (away from the tricuspid annulus).
    y, x = np.nonzero(labels == cavity)
    if len(x) < 40:
        return None
    center = np.array([y.mean(), x.mean()])
    angles = axis + np.linspace(-1.0, 1.0, 81)
    dirs = np.stack((np.sin(angles), np.cos(angles)))
    radii = np.arange(0, 7 * scale, .5)
    coords = center[:, None, None] + dirs[:, :, None] * radii
    ids = nd.map_coordinates(labels, coords, order=0, mode='constant')
    present = ids == cavity
    index = radii.size - 1 - present[:, ::-1].argmax(1)
    radius = radii[index] + .25
    offsets = np.arange(-3, 3.01, .25)  # mm relative to the labelled blood–wall interface
    coords = center[:, None, None] + dirs[:, :, None] * (radius[:, None] + offsets * scale / 10)
    ids = nd.map_coordinates(labels, coords, order=0)
    useful = present.any(1) & (ids[:, 4] == cavity) & (ids[:, 16] == wall)
    return coords, ids, useful, offsets


def profiles(gray, coords):
    # Filtering and interpolation operate on the same lossless Cartesian raster.
    lo = np.maximum(0, np.floor(coords.min(axis=(1, 2))).astype(int) - 10)
    hi = np.minimum(gray.shape, np.ceil(coords.max(axis=(1, 2))).astype(int) + 11)
    crop = gray[lo[0]:hi[0], lo[1]:hi[1]].astype(np.float32)
    relative = coords - lo[:, None, None]
    g = nd.map_coordinates(crop, relative, order=1)
    texture = nd.map_coordinates(crop - nd.gaussian_filter(crop, 2), relative, order=1)
    return g, texture


def edge_location(profile, offsets):
    # Half-height of the frame's mean rising interface, interpolated in mm.
    blood = profile[:5].mean()
    peak = profile[15:21].mean()
    if peak - blood < 6:
        return None
    half = (peak + blood) / 2
    candidates = np.where((profile[:-1] < half) & (profile[1:] >= half))[0]
    if not candidates.size:
        return None
    i = min(candidates, key=lambda j: abs(offsets[j] + .125))
    return offsets[i] + .25 * (half - profile[i]) / (profile[i + 1] - profile[i])


def apical_metrics(before, after, wall, cavity):
    contrasts = [[], []]
    shifts = []
    ncc = {k: [[], []] for k in ['quieta', 'barrido', 'regreso']}
    prev = None
    axis = np.pi if wall == 8 else np.pi / 2
    if wall == 12:
        # One hinge can disappear as the valve opens. Orient the roof spokes once
        # from the median visible annulus-to-atrium direction of the resting cut.
        vectors = []
        for lab in after.labels[:42]:
            hinge, body = np.argwhere(lab == 34), np.argwhere(lab == cavity)
            if len(hinge) >= 3 and len(body) >= 40:
                vectors.append(body.mean(0) - hinge.mean(0))
        if vectors:
            dy, dx = np.median(vectors, axis=0)
            axis = np.arctan2(dy, dx)
    for i, lab in enumerate(after.labels):
        sampled = crossings(lab, wall, cavity, after.s['pxPerCm'], axis)
        if sampled is None:
            prev = None
            continue
        coords, ids, use, offsets = sampled
        if use.sum() < 5:
            prev = None
            continue
        mask = (ids[:, 14:21] == wall) & use[:, None]
        pair = []
        positions = []
        for k, tr in enumerate([before, after]):
            g, tex = profiles(tr.gray[i], coords)
            contrasts[k].append(float(np.median(g[:, 14:21][mask]) - np.median(g[use, :5])))
            positions.append(edge_location(g[use].mean(0), offsets))
            pair.append(tex[:, 14:21])
        if None not in positions:
            shifts.append(abs(positions[0] - positions[1]))
        if prev is not None:
            common = mask & prev[0]
            period = 'quieta' if i < 42 else 'barrido' if i < 62 else 'regreso'
            for k in range(2):
                c = corr(prev[1][k][common], pair[k][common])
                if c is not None:
                    ncc[period][k].append(c)
        prev = mask, pair
    return dict(contraste=list(map(median, contrasts)), cuadros=len(contrasts[0]),
                desplazamientos_mm=shifts,
                ncc={k: list(map(median, v)) for k, v in ncc.items()})


def valve_metrics(a, b):
    masks = (a.labels == 13) | (a.labels == 14)
    threshold = np.percentile(a.gray[masks], 75)
    rows = []
    for track in [a, b]:
        areas, visible = [], []
        for im, lab, m in zip(track.gray, track.labels, masks):
            if m.sum() < 8:
                continue
            y, x = np.nonzero(m)
            box = np.s_[y.min():y.max()+1, x.min():x.max()+1]
            components, count = nd.label((im[box] >= threshold) & m[box], np.ones((3, 3)))
            areas.append(int(np.bincount(components.ravel())[1:].max()) if count else 0)
            blood = ((lab == 9) | (lab == 1)) & nd.binary_dilation(m, iterations=6)
            if blood.any():
                visible.append(float(np.median(im[m]) - np.median(im[blood])))
        rows.append(dict(brillo_contiguo_px=median(areas), contraste=median(visible)))
    return rows


def at_sector_edge(track, label):
    return int((track.polar[:, [0, -1], :] == label).any(axis=(1, 2)).sum())


def analyze(root):
    rows = []
    for path in sorted((root / 'antes').glob('*/*/*/captura.json')):
        key = path.parent.relative_to(root / 'antes')
        case, anatomy, view = key.parts
        a, b = Track(path.parent), Track(root / 'despues' / key)
        assert len(b.gray) == 87 and np.array_equal(a.polar, b.polar), key
        row = dict(caso=case, anatomia=anatomy, vista=view, cuadros=len(b.gray))
        if view == 'a4c':
            row['VD'] = apical_metrics(a, b, 8, 7)
            row['AD'] = apical_metrics(a, b, 12, 11)
        if view == 'plax':
            row['mitral'] = valve_metrics(a, b)
        fixed = root / 'fija' / key
        if fixed.is_dir():
            control = Track(fixed)
            assert [f['t'] for f in control.d['frames']] == [f['t'] for f in b.d['frames']], key
            periods = [slice(0, 42), slice(42, 61), slice(70, None)]
            row['error_gris_sonda_fija'] = [
                round(float(np.abs(b.gray[sl].astype(np.int16) - control.gray[sl]).mean()), 5)
                for sl in periods]
            assert np.array_equal(b.polar[70:], control.polar[70:]), key
        rows.append(row)
    assert len(rows) == 100 and len({r['caso'] for r in rows}) == 10
    (root / 'apariencia.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1) + '\n')
    print(f'{len(rows)} series, {sum(r["cuadros"] for r in rows)} pares y mapas anatómicos idénticos')


def framing(root):
    rows = []
    for path in sorted((root / 'encuadre-100').glob('*/*/a4c/captura.json')):
        key = path.parent.relative_to(root / 'encuadre-100')
        narrow, wide = [Track(root / v / key) for v in ['encuadre-ajustado', 'encuadre-100']]
        overview = Track(root / 'panoramica-20cm' / key)
        assert narrow.d['ctrl'] == wide.d['ctrl']
        stamp = lambda t: [(f['t'], f['phase'], f['tilt'], f['beam']) for f in t.d['frames']]
        assert stamp(narrow) == stamp(wide) and len(wide.gray) == 68, key
        for a, b in zip(narrow.d['frames'], overview.d['frames'], strict=True):
            assert (a['t'], a['phase'], a['tilt']) == (b['t'], b['phase'], b['tilt'])
            for vec in ['origin', 'normal']:
                assert np.allclose(a['beam'][vec], b['beam'][vec], atol=1e-12, rtol=0), key
        structures = [(1, 'luz_VI'), (2, 'septo_VI'), (3, 'lateral_VI'), (4, 'anterior_VI'),
                      (5, 'inferior_VI'), (6, 'apex_VI'), (7, 'luz_VD'), (8, 'pared_VD'),
                      (9, 'luz_AI'), (10, 'pared_AI'), (11, 'luz_AD'), (12, 'pared_AD'),
                      (13, 'mitral_anterior'), (14, 'mitral_posterior'), (33, 'anillo_mitral'),
                      (34, 'anillo_tricuspide')]
        counts = {name: [at_sector_edge(t, code) for t in [narrow, wide, overview]]
                  for code, name in structures}
        initial, short, final = [Track(root / folder / key) for folder in
                                 ['consola-antes', 'panoramica-16cm', 'panoramica-18cm']]
        # The three acquisitions run at the same instants and cut the same anatomical plane.
        for track in [initial, short, final]:
            for f, g in zip(overview.d['frames'], track.d['frames'], strict=True):
                assert (f['t'], f['phase'], f['tilt']) == (g['t'], g['phase'], g['tilt'])
                assert all(np.allclose(f['beam'][v], g['beam'][v], atol=1e-12, rtol=0)
                           for v in ['origin', 'normal']), key
        console = {}
        for code, name in structures:
            console[name] = [
                {'lateral': at_sector_edge(track, code),
                 'fondo': int((track.polar[:, :, -2:] == code).any(axis=(1, 2)).sum())}
                for track in [initial, short, final]]
            assert not any(console[name][-1].values()), (key, name)
        pairs = {}
        for metric, field in [('vi', 'edvMl'), ('vi', 'esvMl'), ('ai', 'areaCm2'), ('ad', 'areaCm2')]:
            pairs[metric + '_' + field] = [t.d['measurements'][metric].get(field) for t in [narrow, overview]]
        hold_error = None
        if key.parts[0] in ['normal-excellent-window', 'pulmonary-hypertension-rv']:
            hold = Track(root / 'panoramica-fija' / key)
            assert [f['t'] for f in hold.d['frames']] == [f['t'] for f in final.d['frames']]
            assert np.array_equal(hold.polar[60:], final.polar[60:])
            hold_error = [float(np.abs(final.gray[sl].astype(np.int16) - hold.gray[sl]).mean())
                          for sl in [slice(0, 32), slice(32, 52), slice(60, None)]]
        rows.append(dict(caso=key.parts[0], anatomia=key.parts[1], cuadros=68,
                         medidas=pairs, consola=console, regreso_panoramica=hold_error, **counts))
    assert len(rows) == 20
    (root / 'encuadre.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--framing', action='store_true')
    args = parser.parse_args()
    (framing if args.framing else analyze)(args.root)
