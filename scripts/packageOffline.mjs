// Assemble the tested production assets and the macOS system-Apache launcher.
import { cpSync, copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';

const root = fileURLToPath(new URL('..', import.meta.url));
const zipPath = resolve(process.argv[2] ?? join(root, 'build/EKO-OPENAI-offline-macOS.zip'));
const dist = resolve(process.argv[3] ?? join(root, 'dist'));
const temporary = mkdtempSync(join(tmpdir(), 'eko-offline-package-'));
const folder = join(temporary, 'EKO-OPENAI-offline');
const libraries = ['react', 'react-dom', 'scheduler', 'three', 'zustand', 'zod',
  '@fontsource-variable/inter', '@fontsource-variable/jetbrains-mono'];
try {
  cpSync(join(root, 'scripts/offline'), folder, {recursive: true});
  if (process.argv[4]) copyFileSync(resolve(process.argv[4]), join(folder, 'LEEME.txt'));
  cpSync(dist, join(folder, 'dist'), {recursive: true});
  const licenses = join(folder, 'licencias');
  mkdirSync(licenses);
  for (const lib of libraries) {
    const prefix = lib.replace('/', '-').replace('@', '');
    const version = JSON.parse(readFileSync(join(root, 'node_modules', lib, 'package.json'))).version;
    copyFileSync(join(root, 'node_modules', lib, 'LICENSE'), join(licenses, prefix + '-' + version + '.txt'));
  }
  copyFileSync(join(root, 'public/anatomy/rodero-mean.json'), join(licenses, 'anatomia-Rodero.json'));
  copyFileSync(join(root, 'LICENSE'), join(folder, 'LICENSE'));
  mkdirSync(dirname(zipPath), {recursive: true});
  execFileSync('/usr/bin/ditto', ['-c', '-k', '--norsrc', '--keepParent', folder, zipPath]);
  console.log(zipPath);
} finally {
  rmSync(temporary, {recursive:true, force:true});
}
