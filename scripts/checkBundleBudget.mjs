#!/usr/bin/env node
/**
 * CI bundle budget guardrail for EchoTwin production builds (`dist/assets/*.js`).
 * Enforces raw & gzip size limits on the main entry bundle and strain worker while
 * reporting workers and largest lazy chunks for visibility.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const KB = 1000;
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ASSETS_DIR = path.join(ROOT, 'dist', 'assets');

const BUDGETS = [
  {
    label: 'Entry bundle',
    pattern: /^index-.*\.js$/,
    maxRawBytes: 1200 * KB,
    maxGzipBytes: 420 * KB,
  },
  {
    label: 'Strain worker',
    pattern: /^echoStrain\.worker-.*\.js$/,
    maxRawBytes: 160 * KB,
    maxGzipBytes: 100 * KB,
  },
];

function fmtKb(bytes) {
  return `${(bytes / KB).toFixed(1)} kB`;
}

function pad(str, width, alignRight = false) {
  const s = String(str);
  if (s.length >= width) return s;
  const fill = ' '.repeat(width - s.length);
  return alignRight ? fill + s : s + fill;
}

if (!fs.existsSync(ASSETS_DIR) || !fs.statSync(ASSETS_DIR).isDirectory()) {
  console.error(`ERROR: ${ASSETS_DIR} does not exist. Run "npm run build" first.`);
  process.exit(1);
}

const jsFiles = fs
  .readdirSync(ASSETS_DIR, { withFileTypes: true })
  .filter((entry) => entry.isFile() && entry.name.endsWith('.js'))
  .map((entry) => {
    const fullPath = path.join(ASSETS_DIR, entry.name);
    const buf = fs.readFileSync(fullPath);
    const rawBytes = buf.byteLength;
    const gzipBytes = zlib.gzipSync(buf, { level: 9 }).byteLength;
    return { name: entry.name, rawBytes, gzipBytes };
  })
  .sort((a, b) => b.rawBytes - a.rawBytes);

if (jsFiles.length === 0) {
  console.error(`ERROR: No .js chunks found in ${ASSETS_DIR}.`);
  process.exit(1);
}

const failures = [];
const budgetedNames = new Set();

console.log('\nEchoTwin Bundle Budget Report (dist/assets/*.js)');
console.log('='.repeat(88));
console.log(
  `${pad('Target / Chunk', 38)} ${pad('Raw', 12, true)} ${pad('Limit', 11, true)} ${pad('Gzip', 11, true)} ${pad('Limit', 10, true)} Status`,
);
console.log('-'.repeat(88));

for (const budget of BUDGETS) {
  const matches = jsFiles.filter((f) => budget.pattern.test(f.name));
  if (matches.length === 0) {
    failures.push(`Missing required chunk matching ${budget.pattern} (${budget.label})`);
    console.log(
      `${pad(`${budget.label} (MISSING)`, 38)} ${pad('-', 12, true)} ${pad(fmtKb(budget.maxRawBytes), 11, true)} ${pad('-', 11, true)} ${pad(fmtKb(budget.maxGzipBytes), 10, true)} FAIL`,
    );
    continue;
  }
  for (const chunk of matches) {
    budgetedNames.add(chunk.name);
    const rawOk = chunk.rawBytes <= budget.maxRawBytes;
    const gzipOk = chunk.gzipBytes <= budget.maxGzipBytes;
    const ok = rawOk && gzipOk;
    if (!rawOk) {
      failures.push(
        `${chunk.name} raw ${fmtKb(chunk.rawBytes)} exceeds budget ${fmtKb(budget.maxRawBytes)}`,
      );
    }
    if (!gzipOk) {
      failures.push(
        `${chunk.name} gzip ${fmtKb(chunk.gzipBytes)} exceeds budget ${fmtKb(budget.maxGzipBytes)}`,
      );
    }
    console.log(
      `${pad(chunk.name, 38)} ${pad(fmtKb(chunk.rawBytes), 12, true)} ${pad(fmtKb(budget.maxRawBytes), 11, true)} ${pad(fmtKb(chunk.gzipBytes), 11, true)} ${pad(fmtKb(budget.maxGzipBytes), 10, true)} ${ok ? 'PASS' : 'FAIL'}`,
    );
  }
}

const otherWorkers = jsFiles.filter(
  (f) => /\.worker-.*\.js$/.test(f.name) && !budgetedNames.has(f.name),
);
if (otherWorkers.length > 0) {
  console.log('\nOther Workers:');
  for (const w of otherWorkers) {
    console.log(
      `  ${pad(w.name, 36)} ${pad(fmtKb(w.rawBytes), 12, true)}   gzip ${pad(fmtKb(w.gzipBytes), 10, true)}`,
    );
  }
}

const lazyChunks = jsFiles.filter(
  (f) => !budgetedNames.has(f.name) && !/\.worker-.*\.js$/.test(f.name),
);
if (lazyChunks.length > 0) {
  console.log('\nLargest Lazy Chunks (top 12):');
  for (const c of lazyChunks.slice(0, 12)) {
    console.log(
      `  ${pad(c.name, 36)} ${pad(fmtKb(c.rawBytes), 12, true)}   gzip ${pad(fmtKb(c.gzipBytes), 10, true)}`,
    );
  }
}

const totalRaw = jsFiles.reduce((acc, f) => acc + f.rawBytes, 0);
const totalGzip = jsFiles.reduce((acc, f) => acc + f.gzipBytes, 0);
console.log('-'.repeat(88));
console.log(
  `Total (${jsFiles.length} JS chunks): raw ${fmtKb(totalRaw)}, gzip ${fmtKb(totalGzip)}`,
);

if (failures.length > 0) {
  console.error('\nBUNDLE BUDGET FAILED:');
  for (const msg of failures) console.error(`  - ${msg}`);
  process.exit(1);
}

console.log('\nBUNDLE BUDGET PASSED.');
