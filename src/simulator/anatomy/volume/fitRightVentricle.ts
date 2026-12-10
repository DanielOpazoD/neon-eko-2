import { dot, edt, meshFrame, sub, type LabelVolumeHeader, type V3 } from './volumeFields';

const rvBody = (label: number) => label === 2 || label === 32 || label === 41 || label === 42;
function ramp(t: number): number {
  const x = Math.max(0, Math.min(1, t));
  return x * x * (3 - 2 * x);
}

/**
 * Fit the end-diastolic basal width in the native four-chamber plane. The global CT
 * registration uses LV length, which otherwise makes the RV shrink when the LV is small.
 * Carry the compact wall, blood and intracavitary structures together. The septal side,
 * tricuspid hinge, outflow and neighbouring organs anchor the displacement.
 */
export function fitCtRightVentricle(h: LabelVolumeHeader, labels: Uint8Array,
  cmPerMm: number, basalCm: number, lengthCm: number): void {
  const { o, ex, ey, ez, far } = meshFrame(h);
  const [nx, ny, nz] = h.dims, layer = nx * ny, vox = h.voxelMm;
  const tvZ = dot(sub(h.landmarks.tricuspid, o), ez);
  const basalZ = tvZ + 0.22 * far;
  const origin: V3 = [h.origin[0] + vox / 2 - o[0], h.origin[1] + vox / 2 - o[1], h.origin[2] + vox / 2 - o[2]];
  const coord = (axis: V3, i: number, j: number, k: number) =>
    dot(origin, axis) + vox * (i * axis[0] + j * axis[1] + k * axis[2]);
  const basal: number[] = [];
  let tipZ = -Infinity;
  for (let v = 0; v < labels.length; v++) {
    if (labels[v] !== 32) continue;
    const i = v % nx, j = Math.floor(v / nx) % ny, k = Math.floor(v / layer);
    const z = coord(ez, i, j, k);
    tipZ = Math.max(tipZ, z);
    if (Math.abs(z - basalZ) < 0.03 * far && Math.abs(coord(ey, i, j, k)) < 0.04 * far)
      basal.push(coord(ex, i, j, k));
  }
  if (basal.length < 12 || !(basalCm > 0)) return;
  basal.sort((a, b) => a - b);
  const septum = basal[Math.floor(0.995 * basal.length)]!;
  const span = septum - basal[Math.floor(0.005 * basal.length)]!;
  if (span <= vox || tipZ <= tvZ + vox) return;
  const stretch = basalCm / (cmPerMm * span);
  let tipX = 0, tipY = 0, tips = 0;
  for (let v = 0; v < labels.length; v++) {
    if (labels[v] !== 32) continue;
    const i = v % nx, j = Math.floor(v / nx) % ny, k = Math.floor(v / layer);
    if (coord(ez, i, j, k) < tipZ - 2 * vox) continue;
    tipX += coord(ex, i, j, k); tipY += coord(ey, i, j, k); tips++;
  }
  const tvX = dot(sub(h.landmarks.tricuspid, o), ex);
  const transverse = Math.hypot(tipX / tips - tvX, tipY / tips);
  const axisSpan = Math.sqrt(Math.max(vox * vox, (lengthCm / cmPerMm) ** 2 - transverse ** 2));
  const lengthStretch = axisSpan / (tipZ - tvZ);
  const toFixed = edt(h.dims, v => labels[v] !== 0 && !rvBody(labels[v]!));
  const source = labels.slice();
  const tricuspidY = dot(sub(h.landmarks.tricuspid, o), ey);
  const apicalY = tipY / tips;
  const at = (i: number, j: number, k: number) =>
    i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz ? source[k * layer + j * nx + i]! : 0;

  // Stop on this side of fixed myocardium. A single inverse-warp step can jump through the
  // LV apex, sampling extracardiac tissue on the opposite side of an intact insertion.
  function sampleRight(i: number, j: number, k: number, dx: number, dy: number, dz: number): number {
    const distance = Math.hypot(dx, dy, dz);
    let a = i, b = j, c = k, travelled = 0;
    while (travelled < distance) {
      const clearance = toFixed[c * layer + b * nx + a]! - 1;
      if (clearance < 0.1) break;
      travelled = Math.min(distance, travelled + Math.max(0.15, 0.6 * clearance));
      const t = travelled / distance;
      const ai = Math.round(i + dx * t), bj = Math.round(j + dy * t), ck = Math.round(k + dz * t);
      if (ai < 0 || ai >= nx || bj < 0 || bj >= ny || ck < 0 || ck >= nz) return 0;
      if (toFixed[ck * layer + bj * nx + ai] === 0) break;
      a = ai; b = bj; c = ck;
    }
    return at(a, b, c);
  }

  // With null, sample the volume implied by the prescribed width and length, before attaching
  // the two apices. For the final shape, retain the native common cap and redistribute length
  // into the anteroposterior body. The inlet, outflow and septal anchors stay fixed.
  function fitted(i: number, j: number, k: number, apExpansion: number | null): number {
    const v = k * layer + j * nx + i, original = source[v]!;
    if (original !== 0 && !rvBody(original)) return original;
    const z = coord(ez, i, j, k), y = coord(ey, i, j, k);
    const weight = ramp((z - tvZ) / (0.16 * far)) * (1 - ramp((y - 0.25 * far) / (0.30 * far))) *
      ramp((toFixed[v]! - 1) * vox / 6);
    if (weight <= 0) return original;
    const outward = Math.max(0, septum - coord(ex, i, j, k));
    const lateral = outward * (1 - 1 / (1 + (stretch - 1) * weight)) / vox;
    const level = Math.max(0, Math.min(1, (z - tvZ) / (tipZ - tvZ)));
    const mobile = apExpansion === null ? 1 : 1 - ramp((level - 0.48) / (0.86 - 0.48));
    const axial = (tvZ - z) * (1 - 1 / (1 + (lengthStretch - 1) * weight * mobile)) / vox;
    const axisY = tricuspidY + (apicalY - tricuspidY) * level;
    const ap = (axisY - y) * (1 - 1 / (1 + (apExpansion ?? 0) * weight)) / vox;
    const dx = lateral * ex[0] + axial * ez[0] + ap * ey[0];
    const dy = lateral * ex[1] + axial * ez[1] + ap * ey[1];
    const dz = lateral * ex[2] + axial * ez[2] + ap * ey[2];
    const label = apExpansion === null
      ? at(Math.round(i + dx), Math.round(j + dy), Math.round(k + dz))
      : sampleRight(i, j, k, dx, dy, dz);
    return rvBody(label) ? label : 0;
  }

  // Match the 3D end-diastolic cavity on a regular 2-voxel grid. Intracavitary muscles are
  // included, as they are in the model's stroke-volume calibration. No imaging plane is used.
  function cavitySize(apExpansion: number | null): number {
    let count = 0;
    for (let k = 0; k < nz; k += 2) for (let j = 0; j < ny; j += 2) for (let i = 0; i < nx; i += 2) {
      const label = fitted(i, j, k, apExpansion);
      if (label === 32 || label === 41 || label === 42) count++;
    }
    return count;
  }
  const target = cavitySize(null);
  let lo = -0.5, hi = 1.0, expansion = 0;
  for (let n = 0; n < 8; n++) {
    const measured = cavitySize(expansion);
    if (Math.abs(measured - target) <= 0.005 * target) break;
    if (measured < target) lo = expansion;
    else hi = expansion;
    expansion = (lo + hi) / 2;
  }
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++)
    labels[k * layer + j * nx + i] = fitted(i, j, k, expansion);
}
