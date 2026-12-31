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
  {
    label: 'Sim worker',
    pattern: /^sim\.worker-.*\.js$/,
    maxRawBytes: 1550 * KB,
    maxGzipBytes: 600 * KB,
  },
];

const REFINER_WEIGHTS_PATH = path.join(
  ROOT,
  'src',
  'simulator',
  'renderer',
  'postprocess',
  'neuralRefinerWeights.ts',
);
const MAX_REFINER_FILE_BYTES = 45 * KB;
const MAX_REFINER_B64_CHARS = 38 * KB;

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

if (!fs.existsSync(REFINER_WEIGHTS_PATH)) {
  failures.push(`Missing required refiner weights artifact: ${REFINER_WEIGHTS_PATH}`);
} else {
  const refSrc = fs.readFileSync(REFINER_WEIGHTS_PATH, 'utf8');
  const refBytes = Buffer.byteLength(refSrc, 'utf8');
  const b64Match = /REFINER_WEIGHTS_FP16_B64\s*=\s*'([^']*)'/.exec(refSrc);
  const b64Chars = b64Match ? b64Match[1].length : -1;
  const refOk =
    b64Match !== null &&
    b64Chars >= 30 * KB &&
    b64Chars <= MAX_REFINER_B64_CHARS &&
    refBytes <= MAX_REFINER_FILE_BYTES;
  console.log(
    `Refiner weights artifact: file ${fmtKb(refBytes)} (limit ${fmtKb(MAX_REFINER_FILE_BYTES)}), FP16 Base64 ${b64Chars >= 0 ? fmtKb(b64Chars) : 'MISSING'} (limit ${fmtKb(MAX_REFINER_B64_CHARS)}) ${refOk ? 'PASS' : 'FAIL'}`,
  );
  if (!b64Match || b64Chars < 30 * KB) {
    failures.push(`REFINER_WEIGHTS_FP16_B64 missing or unpopulated (${b64Chars} chars)`);
  }
  if (refBytes > MAX_REFINER_FILE_BYTES) {
    failures.push(`neuralRefinerWeights.ts (${fmtKb(refBytes)}) exceeds ${fmtKb(MAX_REFINER_FILE_BYTES)}`);
  }
  if (b64Chars > MAX_REFINER_B64_CHARS) {
    failures.push(`REFINER_WEIGHTS_FP16_B64 (${fmtKb(b64Chars)}) exceeds ${fmtKb(MAX_REFINER_B64_CHARS)}`);
  }
}

// Enforce zero leakage of test-only parity probe fixtures (including minified string keys) into production JS chunks.
const FORBIDDEN_PROBE_MARKERS = [
  'REFINER_V11_PARITY_PROBES',
  'neuralRefinerParityProbes',
  'vivid_thi_v0',
  'epiq_fund_v3',
  'pocus_thi_v3',
];
for (const chunk of jsFiles) {
  const text = fs.readFileSync(path.join(ASSETS_DIR, chunk.name), 'utf8');
  for (const marker of FORBIDDEN_PROBE_MARKERS) {
    if (text.includes(marker)) {
      failures.push(`Production chunk ${chunk.name} leaked test-only refiner parity probes (${marker})`);
      break;
    }
  }
}

if (failures.length > 0) {
  console.error('\nBUNDLE BUDGET FAILED:');
  for (const msg of failures) console.error(`  - ${msg}`);
  process.exit(1);
}

console.log('\nBUNDLE BUDGET PASSED.');
