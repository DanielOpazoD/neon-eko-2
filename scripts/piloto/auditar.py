"""Verify the actual archives, the blank answer sheets and the coordinator's assignment."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

root = Path(__file__).resolve().parents[2]
edition = Path(sys.argv[1])
private = edition / 'coordinacion'
expected = {'normal-excellent-window', 'aortic-stenosis-severe', 'hocm-sam', 'hfref-severe-mr', 'inferior-rwma'}
digest = lambda data: hashlib.sha256(data).hexdigest()

def sheet(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline='')))

key = sheet((private / 'clave.csv').read_bytes())
assert len(key) == 28 and len({r['codigo'] for r in key}) == 28 and len({r['edicion'] for r in key}) == 1
expected_zips = {f'EKO-Piloto-R{i}-macOS.zip' for i in range(1, 5)}
assert {p.name for p in (edition / 'lectores').glob('*.zip')} == expected_zips
assert not (edition / 'lectores' / 'clave.csv').exists()
fingerprints = dict(line.split('  ')[::-1] for line in (private / 'huellas.sha256').read_text().splitlines())
orders = []
sides = []
case_orders = []
for i in range(1, 5):
    reader = f'R{i}'
    zip_path = f'lectores/EKO-Piloto-{reader}-macOS.zip'
    data = (edition / zip_path).read_bytes()
    assert digest(data) == fingerprints[zip_path]
    rows = [r for r in key if r['lector'] == reader]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        dist = 'EKO-OPENAI-offline/dist/'
        names = archive.namelist()
        assert not any(any(t in n.lower() for t in ('clave', 'coordinacion', 'despues', 'antes', '.map')) for n in names)
        public = json.loads(archive.read(dist + 'lectura.json'))
        assert set(public) == {'edition', 'reader', 'cases', 'pairs'} and public['reader'] == reader
        assert [len(public[k]) for k in ('cases', 'pairs')] == [5, 2]
        source = b''.join(archive.read(n) for n in names if n.endswith(('.js', '.mjs', '.html', '.csv', '.json')))
        assert all(case_id.encode() not in source for case_id in expected)
        assert b'__echotwin' not in source
        blank = archive.read(dist + 'hoja-en-blanco.csv')
        assert blank == (private / 'hojas' / (reader + '.csv')).read_bytes()
        blank = sheet(blank)
        cases = [r for r in rows if r['bloque'] == 'exploracion']
        pairs = [r for r in rows if r['bloque'] == 'comparacion']
        assert expected == {r['caso'] for r in cases}
        assert len({c['model'] for c in public['cases']}) == 5
        case_orders.append([c['caso'] for c in cases])
        assert len(blank) == 7 and len(cases) == 5 and len(pairs) == 2
        for item, row, template in zip(public['cases'] + public['pairs'], cases + pairs, blank):
            assert all(row[field] == template[field] for field in ('edicion', 'lector', 'bloque', 'orden', 'codigo', 'modalidad'))
            assert item['code'] == row['codigo'] and row['edicion'] == public['edition']
            assert template['estado'] == 'Pendiente' and not template['preferencia']
        orders.append([p['modalidad'] for p in pairs])
        sides.append({p['modalidad']: p['A'] for p in pairs})
        published_pngs = set()
        for pair, row in zip(public['pairs'], pairs):
            mode = pair['mode']
            assert mode.upper() == row['modalidad'] and {row['A'], row['B']} == {'antes', 'despues'}
            assert set(pair) == {'mode', 'code', 'images', 'scale'}
            for side, filename in pair['images'].items():
                prefix = 'ajustes' if row[side] == 'despues' else ''
                ref = root / 'docs/paso-4' / prefix / 'eko' / mode / 'principal.png'
                assert archive.read(dist + filename) == ref.read_bytes()
                assert digest(ref.read_bytes()) == row['sha256_' + side]
                published_pngs.add(dist + filename)
            meta = json.loads(ref.with_suffix('.json').read_text())
            scale = pair['scale']
            assert [scale['top'], scale['bottom'], scale['dt']] == [meta['strip'][k] for k in ('topValue', 'bottomValue', 'secondsPerColumn')]
            axis = meta['axes']['beatIndex']
            start, end = scale['start'], scale['start'] + scale['count']
            assert axis[start-1] != axis[start] == axis[end-1] != axis[end]
        assert published_pngs == {n for n in names if n.startswith(dist + 'tiras/') and n.endswith('.png')}
        assert len(published_pngs) == 4
for first in (0, 2):
    assert orders[first] == orders[first+1][::-1]
    assert all(sides[first][m] != sides[first+1][m] for m in ('PW', 'CW'))
assert all(len(set(column)) == 4 for column in zip(*case_orders))
print(json.dumps({r['codigo']: r['caso'] for r in key if r['bloque'] == 'exploracion'}))
