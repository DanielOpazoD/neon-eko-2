import { classifyHeart, type HeartModel, type HeartPose } from '../heartModel';
import { makeSample, Structure, Tissue } from '../tissue';

export type V3 = [number, number, number];

/** The header the voxeliser writes next to the labels: the grid (mm, mesh coordinates) and the frame's landmarks. */
export interface LabelVolumeHeader {
  voxelMm: number;
  origin: V3;
  dims: V3;
  landmarks: Record<'mitral' | 'tricuspid' | 'aortic' | 'pulmonary' | 'apex', V3>;
}

/** A label volume: one byte per voxel, x fastest, the labels of rodero-voxelize.ts. */
export interface LabelVolume {
  header: LabelVolumeHeader;
  labels: Uint8Array;
}

export interface Fields {
  h: LabelVolumeHeader;
  label: Uint8Array;
  dEpi: Float32Array;
  dIf: Float32Array;
}

/** Radius (mm, mesh scale) of the ball that closes the silhouette: what it adds outside the walls is epicardial fat. */
export const EPI_CLOSING_MM = 4;

export const ROOT_WALL = 5;

/** Tissue and structure of each label of the volume (rodero-voxelize.ts); 0 and unknown labels are outside. */
export const LABELS: Record<number, [Tissue, Structure]> = {
  1: [Tissue.Myocardium, Structure.LvWallLateral],
  2: [Tissue.Myocardium, Structure.RvWall],
  3: [Tissue.Myocardium, Structure.LaWall],
  4: [Tissue.Myocardium, Structure.RaWall],
  [ROOT_WALL]: [Tissue.VesselWall, Structure.AorticRoot],
  6: [Tissue.VesselWall, Structure.PulmonaryArtery],
  7: [Tissue.Blood, Structure.LvCavity],
  8: [Tissue.Blood, Structure.RvCavity],
  9: [Tissue.Valve, Structure.AorticValve],
  10: [Tissue.Valve, Structure.PulmonaryValve],
  11: [Tissue.Blood, Structure.LaAppendage],
  12: [Tissue.Blood, Structure.PulmonaryVein],
  13: [Tissue.Blood, Structure.PulmonaryVein],
  14: [Tissue.Blood, Structure.PulmonaryVein],
  15: [Tissue.Blood, Structure.PulmonaryVein],
  16: [Tissue.Blood, Structure.Svc],
  17: [Tissue.Blood, Structure.Ivc],
  18: [Tissue.Myocardium, Structure.LaAppendage],
  19: [Tissue.VesselWall, Structure.PulmonaryVein],
  20: [Tissue.VesselWall, Structure.PulmonaryVein],
  21: [Tissue.VesselWall, Structure.PulmonaryVein],
  22: [Tissue.VesselWall, Structure.PulmonaryVein],
  23: [Tissue.VesselWall, Structure.Svc],
  24: [Tissue.VesselWall, Structure.Ivc],
  40: [Tissue.Myocardium, Structure.PapillaryMuscle],
  41: [Tissue.Myocardium, Structure.RvPapillary],
  42: [Tissue.Myocardium, Structure.ModeratorBand],
  43: [Tissue.Blood, Structure.RaAppendage],
  44: [Tissue.Myocardium, Structure.RaAppendage],
  37: [Tissue.Fibrous, Structure.MitralAnnulus],
  38: [Tissue.Fibrous, Structure.TricuspidAnnulus],
  39: [Tissue.Fibrous, Structure.AortomitralCurtain],
  31: [Tissue.Blood, Structure.LvCavity],
  32: [Tissue.Blood, Structure.RvCavity],
  33: [Tissue.Blood, Structure.LaCavity],
  34: [Tissue.Blood, Structure.RaCavity],
  35: [Tissue.Blood, Structure.AorticRoot],
  36: [Tissue.Blood, Structure.PulmonaryArtery],
};

export const MITRAL_ANNULUS_MM = 1.1;
export const TRICUSPID_ANNULUS_MM = 0.9;
const ANNULUS_WALLS = new Set([1, 2, 3, 4, 5]);
export const FAT = 254;
export const ATRIAL_WALL_MM = 2;
export const ATRIAL_WALLS = new Set([3, 4]);
const ATRIAL_BLOOD = new Set([33, 34, 11, 12, 13, 14, 15, 16, 17]);
export const GROOVE_REACH_MM = 6;
export const SEPTUM_MM = 4;
export const SEPTUM_GAP_MM = 16;
const SEPTUM_FACING_COS = -0.8;
const LA_BLOOD = new Set([33, 11, 12, 13, 14, 15]);
const RA_BLOOD = new Set([34, 16, 17]);
const HINGE_SECTORS = 36;
const HINGE_TOLERANCE_MM = 0.5;
const JUNCTION_REACH_MM = 5;
const JUNCTION_PASSES = 6;
export const CURTAIN = 39;
export const CURTAIN_MM = 2;
export const AORTIC_VALVE_LABEL = 9;
export const ROOT_BLOOD = 35;
export const PULMONARY_VALVE_LABEL = 10;
export const TRUNK_BLOOD = 36;
const INNER_WALLS = [1, 2, 3, 4, 5];
export const CRUX_REACH_MM = 10;
export const SEPTUM_REACH_MM = 5;
const GROOVE_ATRIAL = new Set([3, 4, 18, 37, 38]);
const GROOVE_VENTRICULAR = new Set([1, 2]);

export const APPARATUS = new Set<Structure>([
  Structure.MitralAnterior,
  Structure.MitralPosterior,
  Structure.TricuspidValve,
  Structure.Chordae,
  Structure.PapillaryMuscle,
  Structure.RvPapillary,
  Structure.ModeratorBand,
]);

export const LEAFLETS = new Set<Structure>([
  Structure.MitralAnterior,
  Structure.MitralPosterior,
  Structure.TricuspidValve,
  Structure.Chordae,
]);

export const APPARATUS_HOSTS = new Set([7, 8, 31, 32, 33, 34]);
export const LEFT_HOSTS = new Set([7, 31, 33]);
export const RIGHT_HOSTS = new Set([8, 32, 34]);

export const ATRIAL_TISSUE = [
  new Set([33, 3, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22]),
  new Set([34, 4, 16, 17, 23, 24, 43, 44]),
];

export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const scale = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
export const unit = (a: V3): V3 => scale(a, 1 / Math.hypot(...a));
export const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

/** The anatomical frame of the mesh (mm): origin, axes and LV length. */
export function meshFrame(h: LabelVolumeHeader): { o: V3; ex: V3; ey: V3; ez: V3; far: number } {
  const L = h.landmarks;
  const far = Math.hypot(...sub(L.apex, L.mitral));
  const ez = unit(sub(L.apex, L.mitral));
  let ex = sub(L.mitral, L.tricuspid);
  ex = unit(sub(ex, scale(ez, dot(ex, ez))));
  let ey = cross(ez, ex);
  if (dot(sub(L.aortic, L.mitral), ey) < 0) ey = scale(ey, -1);
  return { o: L.mitral, ex, ey, ez, far };
}

/** Squared Euclidean distance transform along one line (Felzenszwalb & Huttenlocher 2012). */
function edtLine(
  f: Float64Array,
  n: number,
  d: Float64Array,
  v: Int32Array,
  z: Float64Array,
): void {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = (f[q]! + q * q - (f[v[k]!]! + v[k]! * v[k]!)) / (2 * q - 2 * v[k]!);
    while (s <= z[k]!) {
      k--;
      s = (f[q]! + q * q - (f[v[k]!]! + v[k]! * v[k]!)) / (2 * q - 2 * v[k]!);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1]! < q) k++;
    d[q] = (q - v[k]!) ** 2 + f[v[k]!]!;
  }
}

const LUT_ANNULUS_WALLS = new Uint8Array(256);
for (const l of ANNULUS_WALLS) LUT_ANNULUS_WALLS[l] = 1;
const LUT_ATRIAL_WALLS = new Uint8Array(256);
for (const l of ATRIAL_WALLS) LUT_ATRIAL_WALLS[l] = 1;
const LUT_ATRIAL_BLOOD = new Uint8Array(256);
for (const l of ATRIAL_BLOOD) LUT_ATRIAL_BLOOD[l] = 1;
const LUT_LA_BLOOD = new Uint8Array(256);
for (const l of LA_BLOOD) LUT_LA_BLOOD[l] = 1;
const LUT_RA_BLOOD = new Uint8Array(256);
for (const l of RA_BLOOD) LUT_RA_BLOOD[l] = 1;
const LUT_GROOVE_ATRIAL = new Uint8Array(256);
for (const l of GROOVE_ATRIAL) LUT_GROOVE_ATRIAL[l] = 1;
const LUT_GROOVE_VENT = new Uint8Array(256);
for (const l of GROOVE_VENTRICULAR) LUT_GROOVE_VENT[l] = 1;
const LUT_OWN = new Uint8Array(256);
for (const l of [33, 3, 7, 31, 37, CURTAIN, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22]) LUT_OWN[l] = 1;
const LUT_CLS = new Uint8Array(256);
for (let l = 0; l < 256; l++) LUT_CLS[l] = l === FAT ? 1 : (LABELS[l]?.[0] ?? 0) + 2;

let edtScratchCap = 0;
let edtF = new Float64Array(0);
let edtD = new Float64Array(0);
let edtZ = new Float64Array(0);
let edtW = new Int32Array(0);

function ensureEdtScratch(m: number): void {
  if (m <= edtScratchCap) return;
  edtScratchCap = m;
  edtF = new Float64Array(m);
  edtD = new Float64Array(m);
  edtZ = new Float64Array(m + 1);
  edtW = new Int32Array(m);
}

/** Distance (voxels) from every voxel to the nearest voxel where `feature` holds. */
export function edt(dims: V3, feature: (v: number) => boolean): Float32Array {
  const [nx, ny, nz] = dims;
  const layer = nx * ny;
  const total = layer * nz;
  const out = new Float32Array(total);
  const BIG = 1e20;
  ensureEdtScratch(Math.max(nx, ny, nz));
  const f = edtF,
    d = edtD,
    z = edtZ,
    w = edtW;
  // Pass 1 (X): initialize row directly and skip all-BIG rows (100% bit-identical in Float32)
  for (let base = 0; base < total; base += nx) {
    let any = false;
    for (let q = 0; q < nx; q++) {
      if (feature(base + q)) {
        f[q] = 0;
        any = true;
      } else {
        f[q] = BIG;
      }
    }
    if (!any) {
      out.fill(BIG, base, base + nx);
      continue;
    }
    edtLine(f, nx, d, w, z);
    for (let q = 0; q < nx; q++) out[base + q] = d[q]!;
  }
  // Pass 2 (Y): skip all-BIG columns
  for (let k = 0; k < nz; k++) {
    const zBase = k * layer;
    for (let i = 0; i < nx; i++) {
      let idx = zBase + i;
      let any = false;
      for (let q = 0; q < ny; q++, idx += nx) {
        const val = out[idx]!;
        f[q] = val;
        if (val < BIG) any = true;
      }
      if (!any) continue;
      edtLine(f, ny, d, w, z);
      idx = zBase + i;
      for (let q = 0; q < ny; q++, idx += nx) out[idx] = d[q]!;
    }
  }
  // Pass 3 (Z): skip all-BIG pillars
  for (let base = 0; base < layer; base++) {
    let idx = base;
    let any = false;
    for (let q = 0; q < nz; q++, idx += layer) {
      const val = out[idx]!;
      f[q] = val;
      if (val < BIG) any = true;
    }
    if (!any) continue;
    edtLine(f, nz, d, w, z);
    idx = base;
    for (let q = 0; q < nz; q++, idx += layer) out[idx] = d[q]!;
  }
  for (let v = 0; v < total; v++) out[v] = Math.sqrt(out[v]!);
  return out;
}

/**
 * Exact 3D Euclidean distance transform within `maxDistVox` of any feature voxel (voxels strictly farther
 * than `maxDistVox` are guaranteed > maxDistVox, filled with 1e10). Runs only over the tight expanded
 * bounding box of the feature set — bit-identical inside `maxDistVox` and 5–20× faster for localized structures.
 */
export function edtBounded(dims: V3, feature: (v: number) => boolean, maxDistVox: number): Float32Array {
  const [nx, ny, nz] = dims;
  const layer = nx * ny;
  const total = layer * nz;
  const BIG = 1e20;
  const out = new Float32Array(total);
  out.fill(BIG);
  let x0 = nx,
    x1 = -1,
    y0 = ny,
    y1 = -1,
    z0 = nz,
    z1 = -1;
  for (let k = 0; k < nz; k++) {
    const zBase = k * layer;
    for (let j = 0; j < ny; j++) {
      const yBase = zBase + j * nx;
      for (let i = 0; i < nx; i++) {
        const v = yBase + i;
        if (feature(v)) {
          out[v] = 0;
          if (i < x0) x0 = i;
          if (i > x1) x1 = i;
          if (j < y0) y0 = j;
          if (j > y1) y1 = j;
          if (k < z0) z0 = k;
          if (k > z1) z1 = k;
        }
      }
    }
  }
  if (x1 < x0) return out;
  const pad = Math.ceil(maxDistVox) + 1;
  const bx0 = Math.max(0, x0 - pad),
    bx1 = Math.min(nx - 1, x1 + pad);
  const by0 = Math.max(0, y0 - pad),
    by1 = Math.min(ny - 1, y1 + pad);
  const bz0 = Math.max(0, z0 - pad),
    bz1 = Math.min(nz - 1, z1 + pad);
  const bnx = bx1 - bx0 + 1,
    bny = by1 - by0 + 1,
    bnz = bz1 - bz0 + 1;
  ensureEdtScratch(Math.max(bnx, bny, bnz));
  const f = edtF,
    d = edtD,
    z = edtZ,
    w = edtW;
  // Pass 1 (X) inside [bx0..bx1, y0..y1, z0..z1]
  for (let k = z0; k <= z1; k++) {
    const zBase = k * layer;
    for (let j = y0; j <= y1; j++) {
      const base = zBase + j * nx + bx0;
      let any = false;
      for (let q = 0; q < bnx; q++) {
        const val = out[base + q]!;
        f[q] = val;
        if (val < BIG) any = true;
      }
      if (!any) continue;
      edtLine(f, bnx, d, w, z);
      for (let q = 0; q < bnx; q++) out[base + q] = d[q]!;
    }
  }
  // Pass 2 (Y) inside [bx0..bx1, by0..by1, z0..z1]
  for (let k = z0; k <= z1; k++) {
    const zBase = k * layer + by0 * nx;
    for (let i = bx0; i <= bx1; i++) {
      let idx = zBase + i;
      let any = false;
      for (let q = 0; q < bny; q++, idx += nx) {
        const val = out[idx]!;
        f[q] = val;
        if (val < BIG) any = true;
      }
      if (!any) continue;
      edtLine(f, bny, d, w, z);
      idx = zBase + i;
      for (let q = 0; q < bny; q++, idx += nx) out[idx] = d[q]!;
    }
  }
  // Pass 3 (Z) inside [bx0..bx1, by0..by1, bz0..bz1]
  for (let j = by0; j <= by1; j++) {
    const yBase = bz0 * layer + j * nx;
    for (let i = bx0; i <= bx1; i++) {
      let idx = yBase + i;
      let any = false;
      for (let q = 0; q < bnz; q++, idx += layer) {
        const val = out[idx]!;
        f[q] = val;
        if (val < BIG) any = true;
      }
      if (!any) continue;
      edtLine(f, bnz, d, w, z);
      idx = yBase + i;
      for (let q = 0; q < bnz; q++, idx += layer) out[idx] = Math.sqrt(d[q]!);
    }
  }
  return out;
}

/**
 * The volume's fields over labels the caller owns (the bound heart's copy): the fibrous annuli and the groove fat written
 * into them, the distance beyond the epicardium and to the nearest interface (mm).
 */
export function volumeFields(
  h: LabelVolumeHeader,
  label: Uint8Array,
  fitChambers?: () => void,
  watertight = false,
): Fields {
  const dims = h.dims;
  const [nx, ny] = dims;
  const vox = h.voxelMm;
  const cls = (l: number): number => (l === FAT ? 1 : (LABELS[l]?.[0] ?? 0) + 2);
  // the fibrous annuli: the voxels of the mitral (7) and tricuspid (8) planes within reach of a wall
  {
    const nz = dims[2];
    const at = (i: number, j: number, k: number): number => i + nx * (j + ny * k);
    const rim: [number, number][] = [];
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const l = label[at(i, j, k)]!;
          if (l !== 7 && l !== 8) continue;
          const reach = Math.max((l === 7 ? MITRAL_ANNULUS_MM : TRICUSPID_ANNULUS_MM) / vox, 1);
          const n = Math.ceil(reach);
          let near = false;
          for (let w = -n; w <= n && !near; w++)
            for (let u = -n; u <= n && !near; u++)
              for (let t = -n; t <= n && !near; t++) {
                if (t * t + u * u + w * w > reach * reach) continue;
                const a = i + t,
                  b = j + u,
                  c = k + w;
                if (a < 0 || b < 0 || c < 0 || a >= nx || b >= ny || c >= nz) continue;
                if (ANNULUS_WALLS.has(label[at(a, b, c)]!)) near = true;
              }
          if (near) rim.push([at(i, j, k), l === 7 ? 37 : 38]);
        }
    for (const [v, l] of rim) label[v] = l;
  }
  // the atrial walls thinned from outside to ATRIAL_WALL_MM from their cavity (decision 358)
  {
    const keep = Math.max(ATRIAL_WALL_MM / vox, 2);
    const dCav = edtBounded(dims, (v) => LUT_ATRIAL_BLOOD[label[v]!] === 1, keep + 1);
    for (let v = 0; v < label.length; v++)
      if (LUT_ATRIAL_WALLS[label[v]!] && dCav[v]! > keep) label[v] = 0;
  }
  // the heart's inner walls (decision 364)
  {
    const [sx, sy, sz] = [1, nx, nx * ny];
    const faces6 = [sx, -sx, sy, -sy, sz, -sz];
    const facing = (a: Float32Array, b: Float32Array, v: number): boolean => {
      const ax = a[v + sx]! - a[v - sx]!,
        ay = a[v + sy]! - a[v - sy]!,
        az = a[v + sz]! - a[v - sz]!,
        bx = b[v + sx]! - b[v - sx]!,
        by = b[v + sy]! - b[v - sy]!,
        bz = b[v + sz]! - b[v - sz]!;
      const n = Math.hypot(ax, ay, az) * Math.hypot(bx, by, bz);
      return n > 0 && (ax * bx + ay * by + az * bz) / n < SEPTUM_FACING_COS;
    };
    const reach = SEPTUM_GAP_MM / 2 / vox;
    const apply = (changes: [number, number][]): void => {
      for (const [v, l] of changes) label[v] = l;
    };
    let dLShared: Float32Array;
    let dRShared: Float32Array;
    {
      const Mf = meshFrame(h);
      const o0 = h.origin[0] + 0.5 * vox - Mf.o[0];
      const o1 = h.origin[1] + 0.5 * vox - Mf.o[1];
      const o2 = h.origin[2] + 0.5 * vox - Mf.o[2];
      const [ex0, ex1, ex2] = Mf.ex;
      const [ey0, ey1, ey2] = Mf.ey;
      const [ez0, ez1, ez2] = Mf.ez;
      const inv2PiSectors = HINGE_SECTORS / (2 * Math.PI);
      const hinge = new Array<number>(HINGE_SECTORS).fill(Infinity);
      for (let v = 0; v < label.length; v++)
        if (label[v] === 37) {
          const i = v % nx;
          const t0 = (v - i) / nx;
          const j = t0 % ny;
          const kk = (t0 - j) / ny;
          const m0 = o0 + i * vox,
            m1 = o1 + j * vox,
            m2 = o2 + kk * vox;
          const ax = m0 * ex0 + m1 * ex1 + m2 * ex2;
          const ay = m0 * ey0 + m1 * ey1 + m2 * ey2;
          const az = m0 * ez0 + m1 * ez1 + m2 * ez2;
          const sec = Math.floor((Math.atan2(ay, ax) + Math.PI) * inv2PiSectors) % HINGE_SECTORS;
          if (az < hinge[sec]!) hinge[sec] = az;
        }
      const aboveHinge = (v: number): boolean => {
        const i = v % nx;
        const t0 = (v - i) / nx;
        const j = t0 % ny;
        const kk = (t0 - j) / ny;
        const m0 = o0 + i * vox,
          m1 = o1 + j * vox,
          m2 = o2 + kk * vox;
        const ax = m0 * ex0 + m1 * ex1 + m2 * ex2;
        const ay = m0 * ey0 + m1 * ey1 + m2 * ey2;
        const az = m0 * ez0 + m1 * ez1 + m2 * ez2;
        const sec = Math.floor((Math.atan2(ay, ax) + Math.PI) * inv2PiSectors) % HINGE_SECTORS;
        const hz = hinge[sec]!;
        return Number.isFinite(hz) && az <= hz - HINGE_TOLERANCE_MM;
      };
      // `label[v] === 31` is never mutated by JUNCTION_PASSES, so `isOutflow` and `dOutflow` are invariant across passes.
      const isOutflow = new Uint8Array(label.length);
      for (let v = 0; v < label.length; v++) {
        if (label[v] === 31 && aboveHinge(v)) isOutflow[v] = 1;
      }
      const dOutflow = edtBounded(dims, (v) => isOutflow[v] === 1, CURTAIN_MM / vox + 2);
      const dL0 = edt(dims, (v) => LUT_LA_BLOOD[label[v]!] === 1);
      const dR0 = edt(dims, (v) => LUT_RA_BLOOD[label[v]!] === 1);
      const leftSide = (v: number): boolean => dL0[v]! <= dR0[v]!;
      let dL = dL0;
      let dLDirty = false;
      const sheet = new Uint8Array(label.length);
      const isTaken = new Uint8Array(label.length);
      for (let pass = 0; pass < JUNCTION_PASSES; pass++) {
        if (dLDirty) {
          dL = edt(dims, (v) => LUT_LA_BLOOD[label[v]!] === 1);
          dLDirty = false;
        }
        sheet.fill(0);
        let sheetCount = 0;
        for (let v = sz; v < label.length - sz; v++) {
          if (label[v] === 1 && dL[v]! <= reach && leftSide(v) && aboveHinge(v)) {
            sheet[v] = 1;
            sheetCount++;
          }
        }
        if (sheetCount === 0) break;
        const dSheet = edtBounded(dims, (v) => sheet[v] === 1, JUNCTION_REACH_MM / vox + 2);
        const taken: number[] = [];
        isTaken.fill(0);
        for (let v = sz; v < label.length - sz; v++) {
          const l = label[v]!;
          if (sheet[v]) {
            taken.push(v);
            isTaken[v] = 1;
          } else if (
            (l === 0 || l === 3) &&
            dSheet[v]! * vox <= JUNCTION_REACH_MM &&
            dL[v]! <= reach &&
            leftSide(v) &&
            aboveHinge(v)
          ) {
            taken.push(v);
            isTaken[v] = 1;
          }
        }
        const dForeign = edtBounded(
          dims,
          (v) => (!LUT_OWN[label[v]!] || isOutflow[v] === 1) && !isTaken[v],
          ATRIAL_WALL_MM / vox + 2,
        );
        for (const v of taken) {
          const next =
            dOutflow[v]! * vox <= CURTAIN_MM
              ? CURTAIN
              : dForeign[v]! * vox <= ATRIAL_WALL_MM
                ? 3
                : 33;
          if (next === 33 && label[v] !== 33) dLDirty = true;
          label[v] = next;
        }
      }
      dLShared = dLDirty ? edt(dims, (v) => LUT_LA_BLOOD[label[v]!] === 1) : dL;
      dRShared = dR0;
    }
    let dLDirty = false;
    let dRDirty = false;
    {
      const dL = dLShared;
      const dR = dRShared;
      const changes: [number, number][] = [];
      for (let v = sz; v < label.length - sz; v++) {
        const l = label[v]!;
        if (l !== 0 && !LUT_ATRIAL_WALLS[l]) continue;
        if (dL[v]! > reach || dR[v]! > reach || !facing(dL, dR, v)) continue;
        const d = (dL[v]! - dR[v]!) * vox;
        const next = Math.abs(d) <= SEPTUM_MM ? (d <= 0 ? 3 : 4) : d < 0 ? 33 : 34;
        if (next === 33 && l !== 33) dLDirty = true;
        if (next === 34 && l !== 34) dRDirty = true;
        changes.push([v, next]);
      }
      apply(changes);
    }
    {
      const dL = dLDirty ? edtBounded(dims, (v) => LUT_LA_BLOOD[label[v]!] === 1, reach + 3) : dLShared;
      const dR = dRDirty ? edtBounded(dims, (v) => LUT_RA_BLOOD[label[v]!] === 1, reach + 3) : dRShared;
      const dAo = edtBounded(dims, (v) => label[v] === 5, reach + 3);
      const changes: [number, number][] = [];
      for (let v = sz; v < label.length - sz; v++) {
        const l = label[v]!;
        if ((l !== 0 && !LUT_ATRIAL_WALLS[l]) || dAo[v]! > reach) continue;
        const left = dL[v]! <= dR[v]!;
        const dA = left ? dL : dR;
        if (dA[v]! > reach || !facing(dA, dAo, v)) continue;
        const inSeptum = watertight && Math.abs((dL[v]! - dR[v]!) * vox) <= SEPTUM_MM;
        changes.push([v, inSeptum || dAo[v]! * vox <= ATRIAL_WALL_MM ? (left ? 3 : 4) : left ? 33 : 34]);
      }
      apply(changes);
    }
    {
      const changes: [number, number][] = [];
      for (let v = sz; v < label.length - sz; v++) {
        const l = label[v]!;
        if ((l === 33 || l === 34) && faces6.some((st) => label[v + st] === 0))
          changes.push([v, l === 33 ? 3 : 4]);
      }
      apply(changes);
    }
    {
      const dL = edtBounded(dims, (v) => LUT_LA_BLOOD[label[v]!] === 1, reach + 2);
      const dR = edtBounded(dims, (v) => LUT_RA_BLOOD[label[v]!] === 1, reach + 2);
      const r0 = EPI_CLOSING_MM / vox;
      const out0 = edtBounded(dims, (v) => label[v] !== 0, r0 + 2);
      const inside = edtBounded(dims, (v) => out0[v]! > r0, r0 + 2);
      const walls = INNER_WALLS.map((w) => edt(dims, (v) => label[v] === w));
      const changes: [number, number][] = [];
      for (let v = sz; v < label.length - sz; v++) {
        if (label[v] !== 0 || dL[v]! > reach || dR[v]! > reach || inside[v]! <= r0) continue;
        let best = 0;
        for (let w = 1; w < walls.length; w++) if (walls[w]![v]! < walls[best]![v]!) best = w;
        changes.push([v, INNER_WALLS[best]!]);
      }
      apply(changes);
    }
  }
  // Fit the complete atrial body, including the reconstructed atrioventricular junction,
  // before deriving the common CPU/GPU distances, tissue normals and groove fat.
  fitChambers?.();
  // epicardial fat in the grooves
  const r = EPI_CLOSING_MM / vox;
  const dOut = edtBounded(dims, (v) => label[v] !== 0, r + 2);
  const dIn = edtBounded(dims, (v) => dOut[v]! > r, r + 2);
  const reach = GROOVE_REACH_MM / vox;
  const dAtrium = edtBounded(dims, (v) => LUT_GROOVE_ATRIAL[label[v]!] === 1, reach + 2);
  const dVentricle = edtBounded(dims, (v) => LUT_GROOVE_VENT[label[v]!] === 1, reach + 2);
  const dLv = edtBounded(dims, (v) => label[v] === 1, reach + 2);
  const dRv = edtBounded(dims, (v) => label[v] === 2, reach + 2);
  const dLa = edtBounded(dims, (v) => label[v] === 3, reach + 2);
  const dRa = edtBounded(dims, (v) => label[v] === 4, reach + 2);
  for (let v = 0; v < label.length; v++)
    if (
      label[v] === 0 &&
      dIn[v]! > r &&
      ((dAtrium[v]! <= reach && dVentricle[v]! <= reach) ||
        (dLv[v]! <= reach && dRv[v]! <= reach)) &&
      !(dLa[v]! <= reach && dRa[v]! <= reach)
    )
      label[v] = FAT;
  if (watertight) {
    // Seal enclosed interatrial air wedges (eliminates specular Pericardium lines inside the IAS)
    // and guarantee 26-connected watertight walls around LA (33) and RA (34) after chamber fitting.
    const iasGapReach = 3.0 / vox;
    for (let v = 0; v < label.length; v++) {
      if (label[v] === 0 && dIn[v]! > r && dLa[v]! <= iasGapReach && dRa[v]! <= iasGapReach) {
        label[v] = dLa[v]! <= dRa[v]! ? 3 : 4;
      }
    }
    const nz = dims[2];
    const sz = nx * ny;
    const nbr26: number[] = [];
    for (let dz = -1; dz <= 1; dz++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++)
          if (dx || dy || dz) nbr26.push(dx + dy * nx + dz * sz);
    const faces6Post = [-1, 1, -nx, nx, -sz, sz];
    const sealLa: number[] = [];
    const sealRa: number[] = [];
    for (let k = 1; k < nz - 1; k++) {
      for (let j = 1; j < ny - 1; j++) {
        const row = k * sz + j * nx;
        for (let i = 1; i < nx - 1; i++) {
          const v = row + i;
          const l = label[v]!;
          if (l !== 33 && l !== 34) continue;
          const other = l === 33 ? 34 : 33;
          if (faces6Post.some((o) => label[v + o] === other)) {
            label[v] = l === 33 ? 3 : 4;
            continue;
          }
          for (let ni = 0; ni < nbr26.length; ni++) {
            const nb = v + nbr26[ni]!;
            const nl = label[nb]!;
            if (nl === 0 || nl === FAT) {
              if (l === 33) sealLa.push(nb);
              else sealRa.push(nb);
            }
          }
        }
      }
    }
    for (const v of sealLa) label[v] = 3;
    for (const v of sealRa) label[v] = 4;
  }
  const dEpi = edt(dims, (v) => label[v] !== 0);
  for (let v = 0; v < dEpi.length; v++) dEpi[v] = dEpi[v]! * vox;
  const step = [1, -1, nx, -nx, nx * ny, -nx * ny];
  const dIf = edt(dims, (v) => {
    const c = LUT_CLS[label[v]!]!;
    for (let si = 0; si < 6; si++) {
      const w = v + step[si]!;
      if (w >= 0 && w < label.length && LUT_CLS[label[w]!] !== c) return true;
    }
    return false;
  });
  for (let v = 0; v < dIf.length; v++) dIf[v] = (dIf[v]! + 0.5) * vox;

  return { h, label, dEpi, dIf };
}

const BAKE_STRIDE = 3;
const BAKED: Partial<Record<Structure, number>> = {
  [Structure.PapillaryMuscle]: 40,
  [Structure.RvPapillary]: 41,
  [Structure.ModeratorBand]: 42,
};

/**
 * A copy of the volume's labels with the analytic heart's papillary muscles and moderator band at end diastole written
 * into its cavity voxels.
 */
export function bakeApparatus(
  vol: LabelVolume,
  heart: HeartModel,
  ed: HeartPose,
  M: { o: V3; ex: V3; ey: V3; ez: V3 },
  F: { origin: V3; ex: V3; ey: V3; ez: V3 },
  k: number,
): Uint8Array {
  const h = vol.header;
  const label = Uint8Array.from(vol.labels);
  const [nx, ny, nz] = h.dims;
  const q = makeSample();
  const bakedAt = (i: number, j: number, kk: number): number => {
    const m: V3 = [
      h.origin[0] + (i + 0.5) * h.voxelMm - M.o[0],
      h.origin[1] + (j + 0.5) * h.voxelMm - M.o[1],
      h.origin[2] + (kk + 0.5) * h.voxelMm - M.o[2],
    ];
    const ax = dot(m, M.ex) * k,
      ay = dot(m, M.ey) * k,
      az = dot(m, M.ez) * k;
    const hx = F.origin[0] + ax * F.ex[0] + ay * F.ey[0] + az * F.ez[0];
    const hy = F.origin[1] + ax * F.ex[1] + ay * F.ey[1] + az * F.ez[1];
    const hz = F.origin[2] + ax * F.ex[2] + ay * F.ey[2] + az * F.ez[2];
    if (!classifyHeart(heart, ed, hx + ed.swingX, hy, hz, q)) return 0;
    return BAKED[q.structure] ?? 0;
  };
  const S = BAKE_STRIDE;
  const bx = Math.ceil(nx / S),
    by = Math.ceil(ny / S),
    bz = Math.ceil(nz / S);
  const hit = new Uint8Array(bx * by * bz);
  for (let kk = 0; kk < nz; kk += S)
    for (let j = 0; j < ny; j += S)
      for (let i = 0; i < nx; i += S)
        if (APPARATUS_HOSTS.has(label[i + nx * (j + ny * kk)]!) && bakedAt(i, j, kk))
          hit[i / S + bx * (j / S + by * (kk / S))] = 1;
  for (let c = 0; c < bz; c++)
    for (let b = 0; b < by; b++)
      for (let a = 0; a < bx; a++) {
        let near = false;
        for (let w = -1; w <= 1 && !near; w++)
          for (let u = -1; u <= 1 && !near; u++)
            for (let t = -1; t <= 1 && !near; t++) {
              const A = a + t,
                B = b + u,
                C = c + w;
              if (
                A >= 0 &&
                B >= 0 &&
                C >= 0 &&
                A < bx &&
                B < by &&
                C < bz &&
                hit[A + bx * (B + by * C)]
              )
                near = true;
            }
        if (!near) continue;
        for (let kk = c * S; kk < Math.min(nz, (c + 1) * S); kk++)
          for (let j = b * S; j < Math.min(ny, (b + 1) * S); j++)
            for (let i = a * S; i < Math.min(nx, (a + 1) * S); i++) {
              const v = i + nx * (j + ny * kk);
              if (!APPARATUS_HOSTS.has(label[v]!)) continue;
              const l = bakedAt(i, j, kk);
              if (l) label[v] = l;
            }
      }
  return label;
}
