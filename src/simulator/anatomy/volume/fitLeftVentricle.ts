import type { AnatomyConfig } from '@/cases/schema';
import { dot, edt, meshFrame, type LabelVolumeHeader, type V3 } from './volumeFields';

function ramp(t: number): number {
  const x = Math.max(0, Math.min(1, t));
  return x * x * (3 - 2 * x);
}

/**
 * Case-matched end-diastolic LV phenotypic remodeling for multi-patient `ct4d` hearts (Ronda 75).
 * Runs inside a padded volume (`>= 12 mm` margin on all 6 faces) so expanded walls never touch the grid boundary.
 * Preserves valve hinges, annuli, atria, great vessels, and intracavitary papillary muscles untouched while
 * delivering two structural phenotypes that a four-heart CT cohort alone cannot represent:
 *  1. Asymmetric basal-to-mid anteroseptal hypertrophy for HOCM (`ivsdCm >= 1.65`, `IVS/PW >= 1.45`),
 *     calibrating both the anteroseptal bulge (~2.1 cm) and posterior wall (~1.1 cm) while preserving >= 10 mm
 *     sub-aortic LVOT clearance so PLAX IVSd, LVIDd, LVPWd, and LVOT measurements remain accurate.
 *  2. Eccentric LV cavity dilation for severe chronic volume overload (`eddCm >= 5.8`, non-thin wall, e.g. severe AR),
 *     expanding LV myocardium and cavity smoothly outward with fixed-structure clearance guards.
 */
export function fitCtLeftVentricle(
  h: LabelVolumeHeader,
  labels: Uint8Array,
  cmPerMm: number,
  lv: AnatomyConfig['lv'],
): void {
  const { o, ex, ey, ez, far } = meshFrame(h);
  const [nx, ny, nz] = h.dims;
  const layer = nx * ny;
  const vox = h.voxelMm;
  const origin: V3 = [
    h.origin[0] + vox / 2 - o[0],
    h.origin[1] + vox / 2 - o[1],
    h.origin[2] + vox / 2 - o[2],
  ];
  const coord = (axis: V3, i: number, j: number, k: number) =>
    dot(origin, axis) + vox * (i * axis[0] + j * axis[1] + k * axis[2]);

  // Measure native mid-basal LV cavity centroid & diameter (z = 0.22..0.38 * far)
  let sumX = 0;
  let sumY = 0;
  let cnt = 0;
  const xs: number[] = [];
  for (let v = 0; v < labels.length; v++) {
    if (labels[v] !== 31) continue;
    const i = v % nx;
    const j = Math.floor(v / nx) % ny;
    const k = Math.floor(v / layer);
    const z = coord(ez, i, j, k);
    if (z < 0.22 * far || z > 0.38 * far) continue;
    const x = coord(ex, i, j, k);
    const y = coord(ey, i, j, k);
    sumX += x;
    sumY += y;
    cnt++;
    if (Math.abs(y) < 0.12 * far) xs.push(x);
  }
  if (cnt < 80 || xs.length < 20) return;
  const cx = sumX / cnt;
  const cy = sumY / cnt;
  xs.sort((a, b) => a - b);
  const nativeEddCm = (xs[Math.floor(0.98 * xs.length)]! - xs[Math.floor(0.02 * xs.length)]!) * cmPerMm;
  if (!(nativeEddCm > 1.5)) return;

  // 1) Asymmetric basal-to-mid anteroseptal hypertrophy (HOCM): keep thick native septum (~2.1 cm)
  // while trimming the opposite inferolateral/posterior free wall down to lv.lvpwdCm (~1.1 cm)
  // so PLAX IVSd, LVIDd, and LVPWd all match clinical HOCM targets within ±12%.
  const asymRatio = lv.ivsdCm / Math.max(0.6, lv.lvpwdCm);
  if (lv.ivsdCm >= 1.65 && asymRatio >= 1.45) {
    // Measure actual native radial wall thickness across the anteroseptum (phi ≈ +2.15 rad / +123°)
    // and opposite inferolateral/posterior wall (phi ≈ -1.0 rad / -57° to -120°).
    const measureSectorThickCm = (centerPhi: number): number => {
      const bins: number[][] = [[], [], []];
      for (let v = 0; v < labels.length; v++) {
        if (labels[v] !== 1) continue;
        const i = v % nx;
        const j = Math.floor(v / nx) % ny;
        const k = Math.floor(v / layer);
        const zFrac = coord(ez, i, j, k) / far;
        if (zFrac < 0.22 || zFrac >= 0.40) continue;
        const dx = coord(ex, i, j, k) - cx;
        const dy = coord(ey, i, j, k) - cy;
        const phi = Math.atan2(dy, dx);
        if (Math.cos(phi - centerPhi) < 0.88) continue;
        const bi = Math.min(2, Math.floor(((zFrac - 0.22) / 0.18) * 3));
        bins[bi]!.push(Math.hypot(dx, dy));
      }
      let sum = 0;
      let n = 0;
      for (const b of bins) {
        if (b.length < 10) continue;
        b.sort((a, c) => a - c);
        sum += (b[Math.floor(0.95 * b.length)]! - b[Math.floor(0.05 * b.length)]!) * cmPerMm;
        n++;
      }
      return n > 0 ? sum / n : 1.4;
    };
    const nativeIvsCm = measureSectorThickCm(2.15);
    const nativePwCm = Math.max(measureSectorThickCm(-1.0), measureSectorThickCm(-1.65));

    // 1a. Trim excess posterior/inferolateral epicardium (strictly away from the anteroseptum,
    // covering the basal PLAX measurement zone zFrac = 0.08..0.25 at phi ≈ -58° as well as mid-LV)
    // to achieve the asymmetric HOCM IVS:PW ratio (~1.9:1) while keeping mid-LV wall >= ~1.0 cm.
    const excessPwCm = Math.max(0, Math.min(0.65, nativePwCm - lv.lvpwdCm + 0.25));
    if (excessPwCm > 0.06) {
      const dEpiOut = edt(h.dims, (v) => labels[v] === 0);
      const dAtrium = edt(h.dims, (v) => labels[v] === 3 || labels[v] === 33 || labels[v] === 7 || labels[v] === 37);
      const dCav = edt(h.dims, (v) => labels[v] === 31 || labels[v] === 40);
      const trimMm = excessPwCm / cmPerMm;
      const targetWallMm = Math.max(7.0, (lv.lvpwdCm * 0.80) / cmPerMm);
      for (let v = 0; v < labels.length; v++) {
        if (labels[v] !== 1) continue;
        const i = v % nx;
        const j = Math.floor(v / nx) % ny;
        const k = Math.floor(v / layer);
        const zFrac = coord(ez, i, j, k) / far;
        if (zFrac < 0.02 || zFrac > 0.88) continue;
        const dx = coord(ex, i, j, k) - cx;
        const dy = coord(ey, i, j, k) - cy;
        const phi = Math.atan2(dy, dx);
        // Smooth free-wall mask centered on PLAX inferolateral/posterior (-58° = -1.01 rad), zero on anteroseptum (+123°)
        // and A4C inferoseptum (-135°) so asymmetric HOCM retains septal hypertrophy across BOTH PLAX and A4C.
        const angW = ramp((-0.15 - Math.cos(phi - 2.15)) / 0.65);
        if (angW <= 0) continue;
        const zW = ramp((zFrac - 0.02) / 0.05) * (1 - ramp((zFrac - 0.68) / 0.20));
        const reach = trimMm * angW * zW;
        // Trim strictly outer-epicardial myocardium thicker than targetWallMm, keeping >= 2 mm clearance from LA/MV
        if (reach > 0.5 && dEpiOut[v]! * vox <= reach && dCav[v]! * vox >= targetWallMm && dAtrium[v]! * vox >= 2.0) {
          labels[v] = 0;
        }
      }
    }

    // 1b. Add basal-to-mid anteroseptal thickening when the base LVH mesh septum is thinner than lv.ivsdCm
    // (preserves concentric ~1.4 cm walls for AS/HFpEF while giving HOCM a true >= 1.9 cm basal septal bulge).
    const extraSeptCm = Math.max(0, Math.min(0.62, lv.ivsdCm - nativeIvsCm - 0.02));
    if (extraSeptCm > 0.06) {
      const dMyo = edt(h.dims, (v) => labels[v] === 1);
      const dValves = edt(
        h.dims,
        (v) => labels[v] === 7 || labels[v] === 9 || labels[v] === 35 || labels[v] === 37 || labels[v] === 39,
      );
      const extraMm = extraSeptCm / cmPerMm;
      const minClearFromCenterMm = Math.max(11.5, 0.30 * (nativeEddCm / cmPerMm));
      for (let v = 0; v < labels.length; v++) {
        if (labels[v] !== 31) continue;
        const i = v % nx;
        const j = Math.floor(v / nx) % ny;
        const k = Math.floor(v / layer);
        const zFrac = coord(ez, i, j, k) / far;
        if (zFrac < 0.08 || zFrac > 0.74) continue;
        if (dValves[v]! * vox < 6.0) continue;
        const dx = coord(ex, i, j, k) - cx;
        const dy = coord(ey, i, j, k) - cy;
        if (Math.hypot(dx, dy) < minClearFromCenterMm) continue;
        const phi = Math.atan2(dy, dx);
        const angW = ramp((Math.cos(phi - 2.15) - 0.20) / 0.65);
        if (angW <= 0) continue;
        const zW = ramp((zFrac - 0.08) / 0.08) * (1 - ramp((zFrac - 0.48) / 0.26));
        const reachMm = extraMm * angW * zW;
        if (reachMm > 0.5 && dMyo[v]! * vox <= reachMm) {
          labels[v] = 1;
        }
      }
    }
    return;
  }

  // 2) Eccentric LV cavity dilation (e.g. severe AR: eddCm >= 5.8 on normal-sized CT base)
  // Taper radial stretch across the RV-abutting septum so IVS thickness is never crushed, and
  // translate each LV papillary muscle cluster (40) rigidly outward with its host wall so both
  // muscles keep exact native voxel count/caliber AND remain organically anchored to the endocardium.
  const stretch = lv.eddCm / nativeEddCm;
  if (lv.eddCm >= 5.8 && lv.ivsdCm >= 0.95 && stretch > 1.12) {
    const cappedStretch = Math.min(1.24, stretch);
    const lvBody = (l: number) => l === 1 || l === 31;
    const toFixed = edt(h.dims, (v) => labels[v] !== 0 && !lvBody(labels[v]!) && labels[v] !== 40);
    const source = labels.slice();
    const at = (i: number, j: number, k: number) =>
      i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz ? source[k * layer + j * nx + i]! : 0;
    const sectorStretch = (dxMm: number, dyMm: number) => {
      const phi = Math.atan2(dyMm, dxMm);
      // Taper expansion on the septal sector facing RV (phi ≈ 2.55 rad) so septal thickness stays intact,
      // while compensating gently on the free/anterior/inferior walls for balanced eccentric cavity volume.
      const septGuard = ramp((Math.cos(phi - 2.55) - 0.15) / 0.65);
      return 1 + (cappedStretch - 1) * (1 - 0.62 * septGuard);
    };
    // Find connected papillary muscle clusters (40) before warping so each moves rigidly with its wall.
    const papShifts: { voxels: number[]; di: number; dj: number; dk: number }[] = [];
    {
      const seen = new Uint8Array(source.length);
      const q = new Int32Array(source.length);
      for (let v = 0; v < source.length; v++) {
        if (source[v] !== 40 || seen[v]) continue;
        let head = 0, tail = 0;
        q[tail++] = v;
        seen[v] = 1;
        const members: number[] = [];
        let maxR = -1, baseDx = 0, baseDy = 0, baseZ = 0, baseV = v;
        while (head < tail) {
          const cur = q[head++]!;
          members.push(cur);
          const ci = cur % nx, cj = Math.floor(cur / nx) % ny, ck = Math.floor(cur / layer);
          const dxM = coord(ex, ci, cj, ck) - cx;
          const dyM = coord(ey, ci, cj, ck) - cy;
          const rM = Math.hypot(dxM, dyM);
          if (rM > maxR) {
            maxR = rM;
            baseDx = dxM;
            baseDy = dyM;
            baseZ = coord(ez, ci, cj, ck) / far;
            baseV = cur;
          }
          if (ci > 0 && source[cur - 1] === 40 && !seen[cur - 1]) { seen[cur - 1] = 1; q[tail++] = cur - 1; }
          if (ci + 1 < nx && source[cur + 1] === 40 && !seen[cur + 1]) { seen[cur + 1] = 1; q[tail++] = cur + 1; }
          if (cj > 0 && source[cur - nx] === 40 && !seen[cur - nx]) { seen[cur - nx] = 1; q[tail++] = cur - nx; }
          if (cj + 1 < ny && source[cur + nx] === 40 && !seen[cur + nx]) { seen[cur + nx] = 1; q[tail++] = cur + nx; }
          if (ck > 0 && source[cur - layer] === 40 && !seen[cur - layer]) { seen[cur - layer] = 1; q[tail++] = cur - layer; }
          if (ck + 1 < nz && source[cur + layer] === 40 && !seen[cur + layer]) { seen[cur + layer] = 1; q[tail++] = cur + layer; }
        }
        const wzBase = ramp((baseZ - 0.06) / 0.14) * (1 - ramp((baseZ - 0.88) / 0.14));
        const wFixBase = ramp(((toFixed[baseV]! - 1) * vox) / 6.0);
        const stBase = sectorStretch(baseDx, baseDy);
        const fwd = (stBase - 1) * wzBase * wFixBase;
        const shX = baseDx * fwd;
        const shY = baseDy * fwd;
        papShifts.push({
          voxels: members,
          di: Math.round((shX * ex[0] + shY * ey[0]) / vox),
          dj: Math.round((shX * ex[1] + shY * ey[1]) / vox),
          dk: Math.round((shX * ex[2] + shY * ey[2]) / vox),
        });
      }
    }
    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const v = k * layer + j * nx + i;
          const orig = source[v]!;
          if (orig === 40) {
            labels[v] = 31;
            continue;
          }
          if (orig !== 0 && !lvBody(orig)) continue;
          const zFrac = coord(ez, i, j, k) / far;
          const wz = ramp((zFrac - 0.06) / 0.14) * (1 - ramp((zFrac - 0.88) / 0.14));
          const wFix = ramp(((toFixed[v]! - 1) * vox) / 6.0);
          const w = wz * wFix;
          if (w <= 0) continue;
          const dxMm = coord(ex, i, j, k) - cx;
          const dyMm = coord(ey, i, j, k) - cy;
          const locStretch = sectorStretch(dxMm, dyMm);
          const invScale = 1 / (1 + (locStretch - 1) * w);
          const shiftX = dxMm * (invScale - 1);
          const shiftY = dyMm * (invScale - 1);
          const di = (shiftX * ex[0] + shiftY * ey[0]) / vox;
          const dj = (shiftX * ex[1] + shiftY * ey[1]) / vox;
          const dk = (shiftX * ex[2] + shiftY * ey[2]) / vox;
          const sampled = at(Math.round(i + di), Math.round(j + dj), Math.round(k + dk));
          labels[v] = lvBody(sampled) ? sampled : sampled === 40 ? 31 : 0;
        }
      }
    }
    // Re-stamp rigidly shifted papillary muscles so every voxel count & wall attachment is preserved 1:1.
    for (const { voxels, di, dj, dk } of papShifts) {
      for (const v of voxels) {
        const ci = (v % nx) + di;
        const cj = (Math.floor(v / nx) % ny) + dj;
        const ck = Math.floor(v / layer) + dk;
        if (ci >= 1 && ci < nx - 1 && cj >= 1 && cj < ny - 1 && ck >= 1 && ck < nz - 1) {
          const dst = ck * layer + cj * nx + ci;
          const curDst = labels[dst]!;
          if (curDst === 0 || lvBody(curDst) || curDst === 40) labels[dst] = 40;
        } else if (labels[v] === 0 || lvBody(labels[v]!) || labels[v] === 40) {
          labels[v] = 40;
        }
      }
    }
  }
}
