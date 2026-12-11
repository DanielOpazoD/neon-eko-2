import surfaces from './ctLeftAtrialShoulder.json';
import { FAT, type LabelVolumeHeader } from './volumeFields';

const surfacesByVolume: Record<string, string> = surfaces;
const atrialMaterial = (label: number): boolean =>
  label === 0 || label === 3 || label === 33 || (label >= 12 && label <= 15) || (label >= 19 && label <= 22);
const roderoGrid = (h: LabelVolumeHeader): boolean =>
  h.voxelMm === 1 && h.dims[0] === 141 && h.dims[1] === 120 && h.dims[2] === 137;

/**
 * Fingerprint of a fitted end-diastolic Rodero field (141 × 120 × 137 voxels of 1 mm), the key of its curated edits:
 * voxel count, LA blood voxels and FNV-1a of every label. Null for any other grid.
 */
export function ctLeftAtrialShoulderKey(h: LabelVolumeHeader, labels: Uint8Array): string | null {
  if (!roderoGrid(h)) return null;
  let fingerprint = 2166136261;
  let bloodVoxels = 0;
  for (const label of labels) {
    fingerprint = Math.imul(fingerprint ^ label, 16777619);
    if (label === 33) bloodVoxels++;
  }
  return labels.length + '-' + bloodVoxels + '-' + (fingerprint >>> 0).toString(16).padStart(8, '0');
}

/** Whether the curated table holds edits for the fitted field with this key. */
export function hasCtLeftAtrialShoulder(key: string): boolean {
  return Object.hasOwn(surfacesByVolume, key);
}

/** The sparse edits of one table entry in increasing voxel order: [step from the previous index, index, material]. */
function* shoulderEdits(encoded: string): Generator<[number, number, number]> {
  const edits = atob(encoded);
  let cursor = 0;
  let index = -1;
  while (cursor < edits.length) {
    let step = 0;
    let scale = 1;
    let byte: number;
    do {
      byte = edits.charCodeAt(cursor++);
      step += (byte & 127) * scale;
      scale *= 128;
    } while (byte & 128);
    index += step;
    yield [step, index, edits.charCodeAt(cursor++)];
  }
}

/**
 * The key of the curated edits a fitted Rodero field carries in full, or null when it carries none: tells whether a
 * built volume received its shoulder. Groove fat, laid over the exterior after the fit, reads as exterior.
 */
export function ctLeftAtrialShoulderApplied(h: LabelVolumeHeader, labels: Uint8Array): string | null {
  if (!roderoGrid(h)) return null;
  for (const [key, encoded] of Object.entries(surfacesByVolume)) {
    let edits = 0;
    let carried = true;
    for (const [, index, material] of shoulderEdits(encoded)) {
      const label = labels[index];
      if (label !== material && !(material === 0 && label === FAT)) {
        carried = false;
        break;
      }
      edits++;
    }
    if (carried && edits > 0) return key;
  }
  return null;
}

const warned = new Set<string>();
/** A field the table misses keeps the uncurated wall without notice: say so once per field, in development only. */
function warnUncurated(key: string, reason: string): void {
  // Vite defines import.meta.env; tests and node scripts have none, and production builds fold DEV to false.
  if (!import.meta.env?.DEV || warned.has(key)) return;
  warned.add(key);
  console.warn(
    `Rodero LA shoulder: ${reason} (${key}), so this heart keeps its uncurated anterolateral LA wall. The table is ` +
      'made from the left lateral, end-expiratory fit of each built-in case: regenerate ctLeftAtrialShoulder.json when ' +
      'a change moves that fit (see src/simulator/anatomy/ctLeftAtrialShoulder.test.ts).',
  );
}

/** Anterolateral shoulder and posterolateral roof in the fitted end-diastolic Rodero volume.
 * Only an exact reference material field can receive its sparse changes; any other Rodero field keeps its labels and,
 * in development, logs one warning.
 * Returns the pre-fit material labels for the native motion landmarks.
 */
export function fitCtLeftAtrialShoulder(h: LabelVolumeHeader, labels: Uint8Array): Uint8Array {
  const key = ctLeftAtrialShoulderKey(h, labels);
  if (key === null) return labels;
  const selected = surfacesByVolume[key];
  if (!selected) {
    warnUncurated(key, 'no curated edits for this fitted field');
    return labels;
  }

  const prior = labels.slice();
  for (const [step, index, material] of shoulderEdits(selected)) {
    if (step === 0 || index >= labels.length || !atrialMaterial(prior[index]!) || !atrialMaterial(material)) {
      // The header can belong to older/custom data. Keep an unapplied copy on any mismatch.
      labels.set(prior);
      warnUncurated(key, 'the curated edits do not fit this field and were not applied');
      return labels;
    }
    labels[index] = material;
  }
  return prior;
}
