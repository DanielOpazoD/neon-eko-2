import { ATRIAL_TISSUE, ATRIAL_WALL_MM, edt, edtBounded, meshFrame, type LabelVolumeHeader } from './volumeFields';

/** Distance in voxels to the native common atrial wall, before either reservoir is resized. */
export function ctAtrialSeptumDistance(
  h: LabelVolumeHeader,
  labels: Uint8Array,
  maxDistMm?: number,
): Float32Array {
  const [nx, ny] = h.dims;
  const slice = nx * ny;
  const pred = (v: number): boolean => {
    const own = labels[v];
    if (own !== 3 && own !== 4) return false;
    const other = own === 3 ? 4 : 3;
    const x = v % nx;
    const y = Math.floor(v / nx) % ny;
    return (
      (x > 0 && labels[v - 1] === other) || (x + 1 < nx && labels[v + 1] === other) ||
      (y > 0 && labels[v - nx] === other) || (y + 1 < ny && labels[v + nx] === other) ||
      labels[v - slice] === other || labels[v + slice] === other
    );
  };
  return maxDistMm !== undefined
    ? edtBounded(h.dims, pred, maxDistMm / h.voxelMm + 1)
    : edt(h.dims, pred);
}

/**
 * The mean CT labels the right appendage continuously with the body. Mark its existing
 * anterior lobe beyond the anterior lips of the SVC and tricuspid inlet. This teaching
 * ostial plane changes tissue identity only. It neither cuts nor adds a surface.
 */
export function markCtRightAppendage(h: LabelVolumeHeader, labels: Uint8Array): void {
  const { o, ey, ez } = meshFrame(h),
    [nx, ny] = h.dims;
  const lip = { svc: { y: -Infinity, z: 0 }, tv: { y: -Infinity, z: 0 } };
  const local = (i: number, axis: typeof ey) =>
    (h.origin[0] + ((i % nx) + 0.5) * h.voxelMm - o[0]) * axis[0] +
    (h.origin[1] + ((Math.floor(i / nx) % ny) + 0.5) * h.voxelMm - o[1]) * axis[1] +
    (h.origin[2] + (Math.floor(i / (nx * ny)) + 0.5) * h.voxelMm - o[2]) * axis[2];
  for (let i = 0; i < labels.length; i++) {
    const l = labels[i];
    if (l !== 16 && l !== 8 && l !== 38) continue;
    const end = l === 16 ? lip.svc : lip.tv,
      y = local(i, ey);
    if (y > end.y) {
      end.y = y;
      end.z = local(i, ez);
    }
  }
  if (!Number.isFinite(lip.svc.y + lip.tv.y) || Math.abs(lip.tv.z - lip.svc.z) < h.voxelMm) return;
  for (let i = 0; i < labels.length; i++) {
    const l = labels[i];
    if (l !== 34 && l !== 4) continue;
    const w = Math.max(0, Math.min(1, (local(i, ez) - lip.svc.z) / (lip.tv.z - lip.svc.z)));
    if (local(i, ey) > lip.svc.y + w * (lip.tv.y - lip.svc.y) + 2 * h.voxelMm)
      labels[i] = l === 34 ? 43 : 44;
  }
}

/**
 * Fit the labelled CT at end diastole once, before computing distance fields or motion tables.
 * Coordinates are voxel centres. The inverse deformation is anchored at the corresponding AV hinge and
 * fades to identity beside neighbouring chambers and towards the distal ends of the veins.
 * Only the chamber body counts towards the volume target.
 */
export function fitCtAtrium(
  h: LabelVolumeHeader,
  labels: Uint8Array,
  cmPerMm: number,
  targetMl: number,
  side: 'la' | 'ra',
  septum = ctAtrialSeptumDistance(h, labels),
  watertight = false,
): void {
  const left = side === 'la';
  const body = left ? 33 : 34;
  const wallLabel = left ? 3 : 4;
  const otherBody = left ? 34 : 33;
  const [nx, ny, nz] = h.dims;
  const voxelMl = (h.voxelMm * cmPerMm) ** 3;
  const family = new Uint8Array(256);
  for (const l of ATRIAL_TISSUE[left ? 0 : 1]!) family[l] = 1;
  if (!(targetMl > 0) || !labels.includes(body)) return;
  const useLegacySqrt = left && !watertight;
  const toBody = useLegacySqrt
    ? edt(h.dims, (v) => labels[v] === body)
    : edtBounded(h.dims, (v) => labels[v] === body, 30 / h.voxelMm + 1);
  const toFixed = useLegacySqrt
    ? edt(h.dims, (v) => labels[v] !== 0 && !family[labels[v]!])
    : edtBounded(h.dims, (v) => labels[v] !== 0 && !family[labels[v]!], (left ? 10 : 8) / h.voxelMm + 1);
  const ramp = (t: number) => {
    const u = Math.max(0, Math.min(1, t));
    return u * u * (3 - 2 * u);
  };
  const hinge = h.landmarks[left ? 'mitral' : 'tricuspid'].map(
    (m, i) => (m - h.origin[i]!) / h.voxelMm - 0.5,
  );
  const weight = new Float32Array(labels.length);
  // The transition cannot occupy more than one target reservoir radius (native CT mm).
  const septalFalloffMm = Math.min(18, Math.cbrt(3 * targetMl / (4 * Math.PI)) / cmPerMm);
  // The displacement reaches the atrial wall and proximal venous cuffs; the great vessels,
  // ventricular and valvular labels are fixed. Distances pertain to the native CT (mm).
  for (let v = 0; v < labels.length; v++) {
    if (labels[v] !== 0 && !family[labels[v]!]) continue;
    // Legacy Rodero keeps its validated LA square-root falloff; watertight TC 4D uses physical
    // Euclidean mm on both LA and RA so displacements stay well-conditioned without extreme strides.
    const bodyMm = (useLegacySqrt ? Math.sqrt(toBody[v]!) : toBody[v]!) * h.voxelMm;
    if (bodyMm >= 30) continue;
    const hingeWeight = useLegacySqrt
      ? ramp((Math.sqrt(toFixed[v]!) * h.voxelMm) / 14)
      : ramp((toFixed[v]! * h.voxelMm) / (left ? 10 : 8));
    // The two walls share this native attachment. Independent shrinkage about the AV
    // hinges used to pull it apart, admitting the pericardium into the atrial septum.
    // Anchor its muscular thickness, then transfer the size adjustment to each free wall.
    // Protect both native wall layers. A gradual falloff avoids folding the free wall
    // back into the blood when fitting the smallest atria. Lengths are native CT mm.
    const septalWeight = ramp((septum[v]! * h.voxelMm - 2 * ATRIAL_WALL_MM) / septalFalloffMm);
    weight[v] = hingeWeight * septalWeight * (1 - ramp((bodyMm - 8) / 22));
  }
  const sample = (i: number, j: number, k: number, displacement: number): number => {
    const x = Math.round(i + (i - hinge[0]!) * displacement);
    const y = Math.round(j + (j - hinge[1]!) * displacement);
    const z = Math.round(k + (k - hinge[2]!) * displacement);
    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return 0;
    const l = labels[(z * ny + y) * nx + x]!;
    return family[l] ? l : 0;
  };
  // Offset the calibration lattice from the origin. The final resampling uses the native resolution.
  const volume = (d: number) => {
    let n = 0;
    const shrinking = watertight && d > 0;
    for (let k = 1; k < nz; k += 2)
      for (let j = 1; j < ny; j += 2)
        for (let i = 1; i < nx; i += 2) {
          const v = (k * ny + j) * nx + i;
          if (shrinking && !family[labels[v]!]) continue;
          const w = weight[v]!;
          if ((w ? sample(i, j, k, d * w) : labels[v]) === body) n++;
        }
    return 8 * n * voxelMl;
  };
  let lo = -0.45,
    hi = 1.8;
  // Some small reservoirs need a larger free-wall displacement once their septum is fixed.
  while (hi < 7.2 && volume(hi) > targetMl) hi *= 2;
  for (let it = 0; it < 17; it++) {
    const mid = (lo + hi) / 2;
    if (volume(mid) > targetMl) lo = mid;
    else hi = mid;
  }
  const result = labels.slice(),
    d = (lo + hi) / 2;
  const shrinking = watertight && d > 0;
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const v = (k * ny + j) * nx + i;
        // When shrinking (d > 0), exterior air voxels never belong to the smaller reservoir;
        // skipping them prevents non-monotonic pullback folding (detached double-wall shells).
        if (shrinking && !family[labels[v]!]) continue;
        const w = weight[v]!;
        if (w) result[v] = sample(i, j, k, d * w);
      }
  if (left || watertight) {
    // Nearest-centre resampling can jump over a thin muscular wall. Only inspect holes
    // that expose blood to exterior across a voxel face. At an oblique surface, a missed
    // wall can occupy the corner of the next exterior voxel as well as its face.
    const slice = nx * ny;
    const faces = [-1, 1, -nx, nx, -slice, slice];
    const offsets = [-1, 0, 1].flatMap(dz =>
      [-1, 0, 1].flatMap(dy => [-1, 0, 1].map(dx => ({
        dx, dy, dz, index: dx + dy * nx + dz * slice, isFace: Math.abs(dx) + Math.abs(dy) + Math.abs(dz) === 1,
      }))),
    ).filter(offset => offset.index !== 0);
    const missingWall = new Set<number>();
    for (let v = 0; v < result.length; v++) {
      if (result[v] !== body) continue;
      const i = v % nx, j = Math.floor(v / nx) % ny, k = Math.floor(v / slice);
      if (i < 1 || i >= nx - 1 || j < 1 || j >= ny - 1 || k < 1 || k >= nz - 1) continue;
      if (!faces.some(offset => result[v + offset] === 0)) continue;
      const displacement = d * weight[v]!;
      for (const { dx, dy, dz, index, isFace } of offsets) {
        const neighbor = v + index;
        if (result[neighbor] !== 0 || missingWall.has(neighbor)) continue;
        const delta = d * (weight[neighbor]! - weight[v]!);
        const span = Math.max(
          Math.abs(dx * (1 + displacement) + (i + dx - hinge[0]!) * delta),
          Math.abs(dy * (1 + displacement) + (j + dy - hinge[1]!) * delta),
          Math.abs(dz * (1 + displacement) + (k + dz - hinge[2]!) * delta),
        );
        const steps = Math.max(4, 2 * Math.ceil(2 * span));
        // For diagonal neighbors require source muscle on their own half of the segment.
        const first = isFace ? 1 : steps / 2;
        for (let n = first; n < steps; n++) {
          const t = n / steps;
          if (sample(i + t * dx, j + t * dy, k + t * dz, displacement + t * delta) === wallLabel) {
            missingWall.add(neighbor);
            break;
          }
        }
      }
    }
    for (const v of missingWall) result[v] = wallLabel;
    if (watertight) {
      // Keep only the primary 6-connected cavity component so resampling never leaves stray blood droplets.
      const seen = new Uint8Array(result.length);
      const queue = new Int32Array(result.length);
      let bestStart = -1;
      let bestCount = 0;
      const comps: number[][] = [];
      for (let v = 0; v < result.length; v++) {
        if (result[v] !== body || seen[v]) continue;
        let head = 0;
        let tail = 0;
        queue[tail++] = v;
        seen[v] = 1;
        const members: number[] = [];
        while (head < tail) {
          const cur = queue[head++]!;
          members.push(cur);
          const ci = cur % nx;
          const cj = Math.floor(cur / nx) % ny;
          const ck = Math.floor(cur / slice);
          if (ci > 0 && result[cur - 1] === body && !seen[cur - 1]) { seen[cur - 1] = 1; queue[tail++] = cur - 1; }
          if (ci + 1 < nx && result[cur + 1] === body && !seen[cur + 1]) { seen[cur + 1] = 1; queue[tail++] = cur + 1; }
          if (cj > 0 && result[cur - nx] === body && !seen[cur - nx]) { seen[cur - nx] = 1; queue[tail++] = cur - nx; }
          if (cj + 1 < ny && result[cur + nx] === body && !seen[cur + nx]) { seen[cur + nx] = 1; queue[tail++] = cur + nx; }
          if (ck > 0 && result[cur - slice] === body && !seen[cur - slice]) { seen[cur - slice] = 1; queue[tail++] = cur - slice; }
          if (ck + 1 < nz && result[cur + slice] === body && !seen[cur + slice]) { seen[cur + slice] = 1; queue[tail++] = cur + slice; }
        }
        if (members.length > bestCount) {
          bestCount = members.length;
          bestStart = comps.length;
        }
        comps.push(members);
      }
      for (let ci = 0; ci < comps.length; ci++) {
        if (ci === bestStart) continue;
        for (const v of comps[ci]!) result[v] = wallLabel;
      }
      // Guarantee 26-connected watertight wall coverage around all atrial blood & zero direct 33<->34 touches.
      const toSeal: number[] = [];
      for (let v = 0; v < result.length; v++) {
        if (result[v] !== body) continue;
        const i = v % nx, j = Math.floor(v / nx) % ny, k = Math.floor(v / slice);
        if (i < 1 || i >= nx - 1 || j < 1 || j >= ny - 1 || k < 1 || k >= nz - 1) continue;
        if (faces.some((o) => result[v + o] === otherBody)) {
          result[v] = wallLabel;
          continue;
        }
        for (const { index } of offsets) {
          const nb = v + index;
          if (result[nb] === 0) toSeal.push(nb);
        }
      }
      for (const v of toSeal) result[v] = wallLabel;
    }
  }
  labels.set(result);
}
