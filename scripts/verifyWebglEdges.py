"""Compare visible radial edge profiles of matched, lossless WebGL2 captures."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from compareBModeMeasurements import summarize

W, H = 480, 400
BLOOD = [1, 7, 9, 11, 17, 18, 47]
WALL = [2, 3, 4, 5, 6, 8, 10, 12]
LEAFLET = [13, 14, 15, 16]


def sample_locations(mask, polar, sector):
    line = np.arange(2, polar['lines'] - 2, 4)
    theta = ((line + .5) / polar['lines'] - .5) * polar['sectorRad']
    dx = np.sin(theta) * (-1 if sector['invertLR'] else 1)
    dy = np.cos(theta)
    step = sector['pxPerCm'] * polar['depthCm'] / polar['samples']
    distances = (np.arange(polar['samples']) + .5) * step
    x = sector['apexX'] + dx[:, None] * distances
    y = sector['apexY'] + dy[:, None] * distances
    ids = map_coordinates(mask, [y, x], order=0)
    a, b = ids[:, :-1], ids[:, 1:]
    pool_a, pool_b = np.isin(a, BLOOD), np.isin(b, BLOOD)
    selected = ((pool_a & np.isin(b, WALL+LEAFLET)) | (pool_b & np.isin(a, WALL+LEAFLET))
                | ((a == 17) & ~pool_b) | ((b == 17) & ~pool_a))
    l, s = np.nonzero(selected)
    distance = (s + 1) * step
    xc, yc = sector['apexX'] + dx[l] * distance, sector['apexY'] + dy[l] * distance
    valid = (xc > 10) & (xc < W-10) & (yc > 10) & (yc < H-10)
    return [v[valid, None] for v in (xc, yc, dx[l], dy[l])]


def profiles(frame, xc, yc, dx, dy):
    # Same 0.5 px radial spacing and three-sample tangential filter as the CPU test.
    offsets = np.arange(-8, 8.1, .5)[None, :]
    gray = frame[:, :, 0].astype(np.float32)
    xx, yy = xc + offsets * dx, yc + offsets * dy
    def sample(k):
        return map_coordinates(gray, [yy+k*dx, xx-k*dy], order=1)
    return (sample(-1) + 2*sample(0) + sample(1)) / 4


def compare_pair(a, b):
    ac = a[:, 6:-6]
    bc = b[:, 6:-6]
    contrast = np.ptp(ac, axis=1)
    keep = contrast >= 12
    ac, bc, b = ac[keep], bc[keep], b[keep]
    ratios = np.ptp(bc, axis=1) / contrast[keep]
    ac = ac - ac.mean(axis=1, keepdims=True)
    energy = (ac**2).sum(axis=1)
    # Prefer the smallest displacement when correlations tie.
    shifts = sorted(range(-6, 7), key=abs)
    score = []
    for k in shifts:
        bb = b[:, 6+k:b.shape[1]-6+k]
        bb = bb - bb.mean(axis=1, keepdims=True)
        norm = np.sqrt(energy*(bb**2).sum(axis=1))
        score.append(np.divide((ac*bb).sum(axis=1), norm, out=np.full_like(norm, -1), where=norm>0))
    scores = np.asarray(score)
    best = scores.argmax(axis=0)
    return list(zip((np.asarray(shifts)[best]/2).tolist(), ratios.tolist(), scores.max(axis=0).tolist()))


def capture(raw, bench, version, mode, view):
    stem = raw / version / mode / view
    meta = json.loads((bench / version / f'{view}-{mode}.json').read_text())
    n = len(meta['rows'])
    pixels = np.memmap(stem.with_suffix('.rgba'), np.uint8, mode='r', shape=(n,H,W,4))
    mask = np.memmap(stem.with_suffix('.labels'), np.uint8, mode='r', shape=(n,H,W))
    if hashlib.sha256(pixels).hexdigest() != meta['sha256Rgba']:
        raise ValueError(f'Different pixels from benchmark: {stem}')
    return meta, pixels, mask


def study(raw, bench, view, v1, f1, v2, f2):
    meta, pixel, mask = capture(raw, bench, v1, f1, view)
    newmeta, newpixel, newmask = capture(raw, bench, v2, f2, view)
    keys = ('phase','timeS','tilt')
    for r, s in zip(meta['rows'], newmeta['rows'], strict=True):
        if any(r[k] != s[k] for k in keys):
            raise ValueError('Mismatched acquisition')
    if meta['sector'] != newmeta['sector'] or meta['polar'] != newmeta['polar'] or not np.array_equal(mask,newmask):
        raise ValueError('Structure labels/geometry differ')
    data = []
    for i in range(0,len(pixel),6):
        xy = sample_locations(mask[i], meta['polar'], meta['sector'])
        data.extend(compare_pair(profiles(pixel[i],*xy), profiles(newpixel[i],*xy)))
    return dict(identicalLabelFrames=len(mask), profiledFrames=len(range(0,len(mask),6)), **summarize(data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('raw', 'bench', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    result = {}
    comparisons = [('antes','lattice','despues','lattice'), ('antes','cole','despues','cole'),
                   ('despues','lattice','despues','cole')]
    for pair in comparisons:
        result['/'.join(pair)] = {v:study(args.raw,args.bench,v,*pair) for v in ['plax','a4c']}
    print(json.dumps(result,indent=2))
    args.out.write_text(json.dumps(result, indent=2,allow_nan=False)+'\n')
    for same_mode in list(result.values())[:2]:
        if any(s['p95AbsolutePx'] > 1 or abs(s['medianSignedPx']) > .25 for s in same_mode.values()):
            raise SystemExit('Visible-edge criterion exceeded for before/after')
