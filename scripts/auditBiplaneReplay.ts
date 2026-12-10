// Compare clinical biplane Simpson on the two native image contours of the same acquisition station.
import { readFile, readdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { simpsonBiplaneVolume } from '../src/clinical/formulas';
import { discProfileFromContour } from '../src/simulator/measurements/simpson';

const root = process.argv[2]!;
const rows = [];
for (const id of await readdir(join(root, 'antes')))
  for (const anatomy of ['analytic', 'rodero']) {
    for (const version of ['antes', 'despues']) {
      const [four, two] = await Promise.all(
        ['a4c', 'a2c'].map(async (view) =>
          JSON.parse(
            await readFile(join(root, version, id, anatomy, view, 'captura.json'), 'utf8'),
          ),
        ),
      );
      for (let i = 0; i < four.viewStages.length; i++) {
        const a = four.viewStages[i].result.vi,
          b = two.viewStages[i].result.vi;
        const volumes = ['ed', 'es'].map((ph) => {
          if (!a.ok || !b.ok) return null;
          const p = discProfileFromContour(a[ph].contourPx, four.sector.pxPerCm);
          const q = discProfileFromContour(b[ph].contourPx, two.sector.pxPerCm);
          return p && q
            ? simpsonBiplaneVolume(
                p.diametersCm,
                q.diametersCm,
                Math.max(p.longAxisCm, q.longAxisCm),
              )
            : null;
        });
        const [ed, es] = volumes;
        rows.push({
          id,
          anatomy,
          version,
          i,
          degrees: four.viewStages[i].degrees,
          ed,
          es,
          ef: ed && es ? 100 * (1 - es / ed) : null,
        });
      }
    }
  }
await writeFile(join(root, 'resultados', 'simpson-biplano.json'), JSON.stringify(rows));
