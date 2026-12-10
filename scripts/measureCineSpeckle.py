"""Lag-one speckle correlation on lossless Cartesian WebGL2 cine and structure labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates

W, H = 480, 400
# Structure.LvWallSeptal, LvWallLateral, LvWallAnterior, LvWallInferior
WALLS = (2, 3, 4, 5)


def texture(frame):
    gray = frame[:, :, 0].astype(np.float32)
    return gray - gaussian_filter(gray, sigma=2)


def wall_geometry(labels, wall):
    mask = labels == wall
    # Rows intersecting one uninterrupted chord of the labelled wall.
    present = np.where(mask.any(axis=1))[0]
    if present.size < 7:
        return None
    left = np.argmax(mask, axis=1)
    right = W - 1 - np.argmax(mask[:, ::-1], axis=1)
    rows = present[(mask.sum(axis=1)[present] == (right - left + 1)[present])
                   & ((right - left)[present] >= 4)]
    if rows.size < 7:
        return None
    y, x = np.where(binary_erosion(mask, iterations=3))
    keep = np.isin(y, rows)
    return rows, left, right, y[keep], x[keep], binary_erosion(mask, iterations=2)


def aligned_samples(first, second, wall, prev, curr):
    a, b = first[wall], second[wall]
    if a is None or b is None:
        return None
    rows, left, right, y, x, _ = a
    target_rows, new_left, new_right, _, _, inside = b
    # Register by the visible wall's long-axis extent and fractional width only.
    # No image intensities are used to select a displacement.
    yn = np.interp(y, [rows[0], rows[-1]], [target_rows[0], target_rows[-1]])
    xn_left = np.interp(yn, target_rows, new_left[target_rows])
    xn_right = np.interp(yn, target_rows, new_right[target_rows])
    xn = xn_left + (x - left[y]) * (xn_right - xn_left) / (right[y] - left[y])
    # The common intersection ensures fixed and tracked NCC sample the same set.
    floor_y, ceil_y = np.floor(yn).astype(int), np.ceil(yn).astype(int)
    keep = (inside[y, x] & np.isin(floor_y, target_rows) & np.isin(ceil_y, target_rows)
            & (map_coordinates(inside.astype(np.float32), [yn, xn], order=1) > .999))
    if keep.sum() < 80:
        return None
    return (prev[y[keep], x[keep]], curr[y[keep], x[keep]],
            map_coordinates(curr, [yn[keep], xn[keep]], order=1))


def summarize(series):
    result = {}
    for group in ('fija', 'tilt'):
        selection = [r for r in series if r['probe'] == group]
        def stats(key):
            return {k: float(v) for k, v in zip(('p25', 'p50', 'p75'),
                    np.percentile([r[key] for r in selection], [25, 50, 75]))}
        result[group] = dict(pairs=len(selection), pixelsPerPair=stats('pixels'),
                             fixedPixelNcc=stats('fixedPixelNcc'), anatomicalWarpNcc=stats('anatomicalWarpNcc'))
    return result


def analyze(raw, manifests, mode):
    meta = json.loads((manifests / f'a4c-{mode}.json').read_text())
    rows = meta['rows']
    count = len(rows)
    if meta['display'] != {'width': W, 'height': H} or count != 156:
        raise ValueError('Unexpected input resolution or frame count')
    inputs = [raw / mode / f'a4c.{ext}' for ext in ('rgba', 'labels')]
    for path, channels in zip(inputs, [4, 1]):
        if path.stat().st_size != count * H * W * channels:
            raise ValueError(f'Incomplete capture: {path}')
    rgba = np.memmap(inputs[0], np.uint8, mode='r', shape=(count, H, W, 4))
    labels = np.memmap(inputs[1], np.uint8, mode='r', shape=(count, H, W))
    if hashlib.sha256(rgba).hexdigest() != meta['sha256Rgba']:
        raise ValueError(f'Raw pixels differ from WebGL2 manifest: {inputs[0]}')
    series = []
    for i, row in enumerate(rows):
        curr = texture(rgba[i])
        geom = {wall: wall_geometry(labels[i], wall) for wall in WALLS}
        if i:
            by_wall = [s for w in WALLS
                       if (s := aligned_samples(prev_geom, geom, w, prev, curr)) is not None]
            if not by_wall:
                raise ValueError(f'No eligible myocardial region at frame {i}')
            a, b, c = [np.concatenate(parts) for parts in zip(*by_wall)]
            series.append({'frame': i, 'probe': 'fija' if abs(row['tilt'] - rows[i-1]['tilt']) < 1e-8 else 'tilt',
                           'pixels': len(a), 'fixedPixelNcc': float(np.corrcoef(a, b)[0, 1]),
                           'anatomicalWarpNcc': float(np.corrcoef(a, c)[0, 1])})
        prev_geom, prev = geom, curr
    return {'summary': summarize(series), 'pairs': series, 'sourceSha256Rgba': meta['sha256Rgba']}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('raw', 'manifests', 'out'):
        ap.add_argument('--' + arg, type=Path, required=True)
    args = ap.parse_args()
    result = {'lagFrames': 1, 'lagMs': 1000/24, 'highPassSigmaPx': 2,
              'wallStructureIDs': list(WALLS), 'erosionSourcePx': 3, 'erosionTargetPx': 2,
              'mode': {m: analyze(args.raw, args.manifests, m) for m in ('lattice', 'cole')}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for mode, data in result['mode'].items():
        print(mode, json.dumps(data['summary']))


if __name__ == '__main__':
    main()
