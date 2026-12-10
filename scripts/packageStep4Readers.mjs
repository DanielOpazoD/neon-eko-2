// Build an offline study copy using the simulator's existing examiner-assigned exam mode.
import { execFileSync } from 'node:child_process';
import { randomInt, randomUUID } from 'node:crypto';
import { mkdir, mkdtemp, rename, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';

const root = fileURLToPath(new URL('..', import.meta.url));
const output = path.resolve(process.argv[2] ?? path.join(root, 'build', 'piloto-' + randomUUID()));
const cases = ['normal-excellent-window', 'aortic-stenosis-severe', 'hocm-sam', 'hfref-severe-mr', 'inferior-rwma'];
for (let i = cases.length - 1; i > 0; i--) {
  const j = randomInt(i + 1);
  [cases[i], cases[j]] = [cases[j], cases[i]];
}
const assignments = [];
for (let reader = 0; reader < 4; reader++) {
  for (let order = 0; order < cases.length; order++) {
    assignments.push({
      reader: 'R' + (reader + 1), order: order + 1, token: randomUUID(),
      caseId: cases[(reader + order) % cases.length],
    });
  }
}
await mkdir(path.dirname(output), { recursive: true });
await mkdir(output); // Never replace a key or the observations of a previous study.
const temp = await mkdtemp(path.join(tmpdir(), 'eko-lectores-'));
const dist = path.join(temp, 'dist');
try {
  const casesByToken = Object.fromEntries(assignments.map(({ token, caseId }) => [token, caseId]));
  await build({
    root, configFile: path.join(root, 'vite.config.ts'), build: { outDir: dist },
    plugins: [{
      name: 'exam-at-assigned-case',
      transform(source, id) {
        if (path.resolve(id) !== path.join(root, 'src/main.tsx')) return;
        // The module already imports useSimStore. Select the case before mounting React or its worker.
        const mount = 'createRoot(document.getElementById';
        if (!source.includes(mount)) throw Error('Could not locate application mount');
        const start = [
          'const assigned = ' + JSON.stringify(casesByToken) + '[window.location.hash.slice(1)];',
          "if (!assigned) throw new Error('Abre la sesión desde el índice de lectores.');",
          "useSimStore.getState().setMode('exam', assigned);",
          'useSimStore.getState().setUi({ tutorialDone: true });',
        ].join('\n');
        return { code: source.replace(mount, start + '\n' + mount), map: null };
      },
      enforce: 'pre',
    }],
  });
  await rename(path.join(dist, 'index.html'), path.join(dist, 'sesion.html'));
  const lists = [...new Set(assignments.map(row => row.reader))].map(reader => {
    const items = assignments.filter(row => row.reader === reader).map(row =>
      `<li><a href="sesion.html#${row.token}">Exploración ${row.order}</a></li>`).join('');
    return `<section><h2>${reader}</h2><ol>${items}</ol></section>`;
  }).join('');
  await writeFile(path.join(dist, 'index.html'), `<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Lectura Doppler</title>
<style>body{font:1rem/1.55 system-ui,sans-serif;max-width:56rem;margin:3rem auto;padding:0 1.2rem;color:#18232b}main{display:flex;flex-wrap:wrap;gap:2.5rem}li{padding:.2rem 0}h2{margin-bottom:0}</style>
<h1>Lectura Doppler</h1><p>Usa el código de lector asignado. En cada exploración mueve la sonda, consigue un PW del TSVI y un CW aórtico y guarda las tiras. Anota tu valoración en la <a href="respuestas.csv" download>hoja de respuestas</a> antes de salir. Vuelve a esta lista con el botón Atrás del navegador sin finalizar el examen.</p><main>${lists}</main></html>\n`);
  const fields = 'lector,exploracion,adquirio_pw,adquirio_cw,pw_vmax_m_s,pw_vti_cm,cw_vmax_m_s,cw_vti_cm,cw_gradiente_medio_mmHg,segundos,realismo_envolvente_1_a_5,realismo_fondo_1_a_5,realismo_al_desalinear_1_a_5,interpretacion,comentario';
  await writeFile(path.join(dist, 'respuestas.csv'), fields + '\n' +
    assignments.map(({ reader, order }) => [reader, order, ...Array(13).fill('')].join(',')).join('\n') + '\n');
  const zip = path.join(output, 'EKO-lectura-interactiva-macOS.zip');
  execFileSync(process.execPath, [path.join(root, 'scripts/packageOffline.mjs'), zip, dist], { stdio: 'inherit' });
  await writeFile(path.join(output, 'clave-coordinacion.csv'), 'lector,exploracion,codigo,caso\n' +
    assignments.map(row => [row.reader,row.order,row.token,row.caseId].join(',')).join('\n') + '\n');
  console.log('Guarda la clave con el coordinador. Entrega a cada lector el ZIP y su código R1–R4.');
} finally {
  await rm(temp, { recursive: true, force: true });
}
