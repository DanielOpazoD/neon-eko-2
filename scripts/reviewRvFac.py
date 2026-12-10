"""Prepare anonymous grayscale frames for point-by-point review of the RV endocardium."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from atrialCapture import Track


def sheets(folder, output, baseline):
    output.mkdir(parents=True, exist_ok=True)
    items = []
    for path in sorted(folder.glob('*/*/rv-focused/captura.json')):
        case, anatomy = path.parts[-4:-2]
        if baseline and case not in ['normal-excellent-window', 'pulmonary-hypertension-rv']:
            continue
        tr = Track(path.parent)
        result = tr.d['measurements']['vd'] if baseline else tr.d['facStages'][0]['result']
        if not result['ok']:
            continue
        for phase in ['ed', 'es']:
            snap = result[phase]
            i = next(i for i, f in enumerate(tr.d['frames']) if f['id'] == snap['frameId'])
            image = Image.fromarray(tr.gray[i])
            code = hashlib.sha256(f'{output.name}|{case}|{anatomy}|{phase}'.encode()).hexdigest()[:5]
            image.save(output / (code + '.png'))
            items.append((code, {'case': case, 'anatomy': anatomy, 'phase': phase, 'frameId': snap['frameId'],
                                 'pxPerCm': tr.s['pxPerCm']}, image))
    items.sort(key=lambda item: item[0])
    (output / 'clave.json').write_text(json.dumps({k: m for k, m, _ in items}, indent=2))
    font = ImageFont.load_default(size=14)
    for i in range(0, len(items), 4):
        sheet = Image.new('RGB', (900, 620), '#12212d')
        for j, (code, _, im) in enumerate(items[i:i+4]):
            # Same crop for all readers and cases, with coordinates in original display pixels.
            x0, y0, w, h = 50, 32, 400, 264
            crop = im.crop((x0, y0, x0+w, y0+h)).convert('RGB')
            draw = ImageDraw.Draw(crop, 'RGBA')
            for x in range(60, 450, 10):
                draw.line((x-x0, 0, x-x0, h), fill=(54, 148, 187, 54 if x % 20 == 0 else 24))
            for y in range(40, 296, 10):
                draw.line((0, y-y0, w, y-y0), fill=(54, 148, 187, 54 if y % 20 == 0 else 24))
            sx, sy = j % 2 * 450 + 31, j // 2 * 310 + 30
            sheet.paste(crop,(sx,sy)); d=ImageDraw.Draw(sheet)
            d.text((sx+2,sy-28),code,font=font,fill='#ffd47f')
            for x in range(60,450,40): d.text((sx+x-x0-8,sy-15),str(x),font=font,fill='white')
            for y in range(40,296,20): d.text((sx-29,sy+y-y0-7),str(y),font=font,fill='white')
        sheet.save(output / f'lamina-{i//4+1:02d}.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline', action='store_true')
    args = parser.parse_args()
    sheets(args.folder, args.output, args.baseline)
