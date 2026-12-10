// On-axis unit point in complex IQ. Measure the same linear-envelope stage used by
// the CPU B-mode renderer, before display compression, scan conversion or noise.
import { readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { coleArray, buildColeKernels } from '../src/simulator/renderer/acoustic/colePsf';
import { buildPsfKernels } from '../src/simulator/renderer/acoustic/psf';
import { pointPhantom } from './pointPhantom';
import { pointResponse } from '../src/clinical/realism/dasReference';
import { DEFAULT_ACQUISITION, polarSpecFor } from '../src/simulator/renderer/types';

type Mode = 'procedural' | 'cole';
type Widths = { axialMm: number; lateralMm: number };
type Baseline = Record<string, Record<Mode | 'reference', Widths>>;
const baseline: Baseline = JSON.parse(readFileSync(new URL('./fixtures/psf-baseline.json', import.meta.url), 'utf8'));
const { values } = parseArgs({ options: { 'strict-reference': { type: 'boolean', default: false } } });
const maxBaselineChangePct = 5;
const referenceTargetPct = 15;
const scenarios = [
  { id: 'focus-2MHz', frequencyMHz: 2, targetCm: 6 },
  { id: 'focus-2.5MHz', frequencyMHz: 2.5, targetCm: 6 },
  { id: 'focus-3.5MHz', frequencyMHz: 3.5, targetCm: 6 },
  { id: 'proximal-2.5MHz', frequencyMHz: 2.5, targetCm: 4 },
  { id: 'distal-2.5MHz', frequencyMHz: 2.5, targetCm: 9 },
];
const modes: Mode[] = ['procedural', 'cole'];
const axes = ['axialMm', 'lateralMm'] as const;

const spec = polarSpecFor({
  ...DEFAULT_ACQUISITION, depthCm: 12, focusCm: 6, lineDensity: 'high', sectorDeg: 60, harmonics: false,
}, 'high');
const failures: string[] = [];
const percent = (value: number, reference: number): number => 100 * (value / reference - 1);

function checkBaseline(id: string, path: Mode | 'reference', width: Widths): void {
  const saved = baseline[id]?.[path];
  for (const axis of axes) {
    if (!Number.isFinite(width[axis]) || width[axis] <= 0) throw new Error(`Invalid FWHM: ${id} ${path} ${axis}`);
    if (!saved || !(saved[axis] > 0) || Math.abs(percent(width[axis], saved[axis])) > maxBaselineChangePct) {
      failures.push(`${id} ${path} ${axis}: ${width[axis]} mm vs baseline ${saved?.[axis]} mm`);
    }
  }
}

const rows = [];
for (const { id, frequencyMHz, targetCm } of scenarios) {
  const target = Math.round(targetCm * spec.samples / spec.depthCm - 0.5);
  const targetDepthMm = (target + 0.5) * 10 * spec.depthCm / spec.samples;
  const array = coleArray(frequencyMHz, spec.focusCm);
  const { axialMm, lateralMm } = pointResponse(array, targetDepthMm);
  const reference: Widths = { axialMm, lateralMm };
  checkBaseline(id, 'reference', reference);
  for (const mode of modes) {
    const kernels = mode === 'procedural'
      ? buildPsfKernels(spec, frequencyMHz, false)
      : buildColeKernels(spec, frequencyMHz, false);
    const { widths: width } = pointPhantom(spec, target, kernels);
    checkBaseline(id, mode, width);
    const errorPct = { axial: percent(width.axialMm, axialMm), lateral: percent(width.lateralMm, lateralMm) };
    const meetsReferenceTarget = Object.values(errorPct).every(error => Math.abs(error) <= referenceTargetPct);
    if (values['strict-reference'] && !meetsReferenceTarget) {
      failures.push(`${id} ${mode} exceeds ±${referenceTargetPct}% of numerical reference`);
    }
    rows.push({ id, frequencyMHz, targetDepthMm, mode, width, reference, errorPct, meetsReferenceTarget });
  }
}

for (const mode of modes) {
  const focused = rows.filter(row => row.mode === mode && row.id.startsWith('focus-'));
  for (const axis of axes) {
    if (!focused.every((row, i) => i === 0 || row.width[axis] < focused[i - 1]!.width[axis])) {
      failures.push(`${mode} ${axis}: FWHM failed to narrow as frequency increased at the focus`);
    }
  }
}
console.log(JSON.stringify({
  fixture: 'Synthetic on-axis IQ point, linear envelope FWHM. No acquired RF/IQ.',
  reference: 'Internal broadband delay-and-sum model (64 rectangular point elements, two-cycle pulse). COLE shares its array/pulse model.',
  baseline: 'EKO-neon 0fffa48, measured CPU envelope widths (mm)',
  maxBaselineChangePct, referenceTargetPct, strictReference: values['strict-reference'], spec, harmonics: false, rows, failures,
}, null, 2));
if (failures.length) process.exitCode = 1;
