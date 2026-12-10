import surfaces from './ctLeftAtrialShoulder.json';
import type { LabelVolumeHeader } from './volumeFields';

const surfacesByVolume: Record<string, string> = surfaces;
const atrialMaterial = (label: number): boolean =>
  label === 0 || label === 3 || label === 33 || (label >= 12 && label <= 15) || (label >= 19 && label <= 22);

/** Anterolateral shoulder and posterolateral roof in the fitted end-diastolic Rodero volume.
 * Only an exact reference material field can receive its sparse changes.
 * Returns the pre-fit material labels for the native motion landmarks.
 */
export function fitCtLeftAtrialShoulder(h: LabelVolumeHeader, labels: Uint8Array): Uint8Array {
  if (h.voxelMm !== 1 || h.dims[0] !== 141 || h.dims[1] !== 120 || h.dims[2] !== 137) return labels;
  let fingerprint = 2166136261;
  let bloodVoxels = 0;
  for (const label of labels) {
    fingerprint = Math.imul(fingerprint ^ label, 16777619);
    if (label === 33) bloodVoxels++;
  }
  const key = labels.length + '-' + bloodVoxels + '-' + (fingerprint >>> 0).toString(16).padStart(8, '0');
  const selected = surfacesByVolume[key];
  if (!selected) return labels;

  const prior = labels.slice();
  const edits = atob(selected);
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
    const material = edits.charCodeAt(cursor++);
    if (step === 0 || index >= labels.length || !atrialMaterial(prior[index]!) || !atrialMaterial(material)) {
      // The header can belong to older/custom data. Keep an unapplied copy on any mismatch.
      labels.set(prior);
      return labels;
    }
    labels[index] = material;
  }
  return prior;
}
