import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

export function swBuildFlags(mode, env) {
  const pilot = mode === 'pilot' || Boolean(env.ECHOTWIN_PILOT);
  return { pilot, disableSw: pilot || Boolean(env.VITE_DISABLE_SW || env.VITE_TEST_HOOKS) };
}

/** Run after Vite and the atlas copy have both finished, including for custom outDirs. */
export function buildSw(distDir) {
  // Only direct children of assets/ are Vite output. Never cache public/assets/aistudio/.
  function files(dir, pattern) {
    return readdirSync(join(distDir, dir), { withFileTypes: true })
      .filter(file => file.isFile() && pattern.test(file.name))
      .map(file => '/' + dir + '/' + file.name);
  }
  const urls = [
    '/', '/index.html', '/manifest.webmanifest',
    ...files('icons', /./),
    ...files('assets', /\.(css|woff2|js)$/),
    ...files('src/assets/images', /^echo_ref_.*\.jpg$/),
  ].sort();

  const worker = readFileSync(new URL('./sw.js', import.meta.url), 'utf8');
  const hash = createHash('sha256').update(worker);
  for (const url of urls) {
    if (url !== '/') hash.update(url).update(readFileSync(join(distDir, url)));
  }
  const cacheName = 'echotwin-' + hash.digest('hex').slice(0, 8);
  writeFileSync(join(distDir, 'sw.js'),
    `const CACHE_NAME = '${cacheName}';\nconst PRECACHE = ${JSON.stringify(urls, null, 2)};\n\n${worker}`);
  return { cacheName, urls };
}
