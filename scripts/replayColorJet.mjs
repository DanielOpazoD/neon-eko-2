// Compare the displayed pixels with a simultaneous acquisition suppressing only the target flow source.
import { createRequire } from 'node:module';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const [
  origin,
  directory,
  subset = '',
  models = 'analytic,rodero',
  persistence = '0.35',
  valves = 'mr,ar',
  preset = 'standard',
  analysis = 'neck',
  framing = '',
] = process.argv.slice(2);
if (!['127.0.0.1', 'localhost', '[::1]'].includes(new URL(origin).hostname))
  throw Error('Se requiere un servidor Vite local');
if (
  !['standard', 'rapid'].includes(preset) ||
  !['neck', 'signal', 'signal-canonical', 'signal-axis'].includes(analysis) ||
  !['', 'fixed', 'fit', 'wide'].includes(framing) ||
  !valves.split(',').every(v => ['ar', 'mr', 'plax', 'a3c', 'a5c', 'a4c'].includes(v)) ||
  !Number.isFinite(Number(persistence)) ||
  Number(persistence) < 0 ||
  Number(persistence) > 1
)
  throw Error('Ajustes de adquisición inválidos');
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: ['--enable-webgl', '--use-gl=angle', '--use-angle=metal', '--disable-software-rasterizer'],
});
try {
  const page = await browser.newPage();
  // Both revisions must use the same measuring instrument, including checkouts that predate it.
  for (const file of ['colorJetAcquisition.mjs', 'colorJetVisibility.mjs', 'colorFramingStudy.mjs']) {
    const body = await readFile(new URL('./' + file, import.meta.url), 'utf8');
    await page.route('**/scripts/' + file, route => route.fulfill({ contentType: 'application/javascript', body }));
  }
  await page.route('**/replay-valve-color', (route) =>
    route.fulfill({ contentType: 'text/html', body: '<title>Color</title>' }),
  );
  await page.goto(new URL('/replay-valve-color', origin).href);
  const cases = subset
    ? subset.split(',')
    : await page.evaluate(async () =>
        (await import('/src/cases/index.ts')).listCases().map((c) => c.id),
      );
  for (const id of cases)
    for (const anatomy of models.split(','))
      for (const target of valves.split(',')) {
        const valve = target === 'mr' || target === 'a4c' ? 'mr' : 'ar';
        const view = target === 'mr' ? 'a4c' : target === 'ar' ? 'plax' : target;
        const dir = join(directory, id, anatomy, target);
        await mkdir(dir, { recursive: true });
        const config = {
          id,
          anatomy,
          valve,
          view,
          preset,
          analysis,
          framing,
          texture: process.env.EKO_COLOR_TEXTURE === '1',
          persistence: Number(persistence),
          pictures: [
            'mvp-primary-mr',
            'aortic-regurgitation-severe',
            'normal-excellent-window',
          ].includes(id),
        };
        const series = await page.evaluate(
          async (config) => (await import('/scripts/colorJetAcquisition.mjs')).capture(config),
          config,
        );
        for (const [i, row] of series.frames.entries()) {
          if (!row.image) continue;
          const name = String(i).padStart(3, '0');
          row.file = name + (row.controlImage ? '.png' : '.jpg');
          if (row.controlImage) {
            row.controlFile = name + '-sin-fuente.png';
            await writeFile(join(dir, row.controlFile), Buffer.from(row.controlImage, 'base64'));
            delete row.controlImage;
          }
          await writeFile(join(dir, row.file), Buffer.from(row.image, 'base64'));
          delete row.image;
        }
        await writeFile(join(dir, 'serie.json'), JSON.stringify(series));
        console.log(id, anatomy, view, series.frames.length);
      }
} finally {
  await browser.close();
}
