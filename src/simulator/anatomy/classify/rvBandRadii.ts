import { smoothstep } from '@/core/vec3';
import { lvRegionalMotion, WALL_MOTION_BORDER_DEG, WALL_MOTION_BORDER_LEVEL } from '../lvGeometry';
import { ellipseFactor, lvProfileDG, lvProfileG } from '../lvShape';
import { SCAR_WALL_THIN_FRAC, septalApicalShift, septalDChordGapCm, septalDChordRadialCm, septalDChordRadialGrad, septalShiftAt, septalShoulder, WALL_MODULATION_GAIN } from '../lvWall';
import {
  RV_BODY_RADIAL_CONTRACTION, RV_INFUNDIBULAR_RADIAL_CONTRACTION, rvAxialTaper,
  rvAzProfile, rvRadialContraction, rvRadialState,
} from '../rv';
import type { ClassifyCtx } from './context';

// Slope of the AHA smoothstep at the closest border of the mid or apical ring.
function ringSlope(amp: Float32Array, deg: number, n: number, first: number): number {
  const span = 360 / n;
  const b = Math.round(deg / span);
  const t = 0.5 + (deg - b * span) / (2 * WALL_MOTION_BORDER_DEG);
  if (t <= 0 || t >= 1) return 0;
  const a0 = Math.min(1, amp[first + (b + n - 2) % n]!);
  const a1 = Math.min(1, amp[first + (b + n - 1) % n]!);
  return (a1 - a0) * 6 * t * (1 - t) * 180 / (2 * WALL_MOTION_BORDER_DEG * Math.PI);
}

/** Scratch of `septalDChordRadialGrad`. */
const chordGrad = new Float64Array(4);

/**
 * Jacobian of the two radii returned by rvCrescent, in (azimuth, z) order.
 * Only for analytic band hits, between the tricuspid collar and apical cap.
 * The basal neck, crest and hinge are inactive here. Differentiate the actual
 * interpolants, including the noise weights, without probing nearby walls.
 */
export function rvBandRadiiGradient(c: ClassifyCtx, out: Float64Array): void {
  const { m, hp, A, az, z, rvSdf } = c;
  const { lv } = m, sh = lv.shape, L = lv.lengthCm, len = hp.lengthNow;
  const ri = rvSdf[1]!, level = (z - hp.zAnn) / len;
  const sn = Math.sin(az), cs = Math.cos(az), e = ellipseFactor(sh.ratio, az);
  const eLogA = sn * cs * (1 - 1 / (sh.ratio * sh.ratio)) * e * e;
  // g and dg are independent, piecewise-linear tables, so use each segment's slope.
  const bins = sh.gTab.length - 1, i = Math.floor((level - sh.zetaTop) / (1 - sh.zetaTop) * bins);
  const scale = bins / ((1 - sh.zetaTop) * len);
  const g = lvProfileG(sh, level), dg = lvProfileDG(sh, level);
  const gz = (sh.gTab[i + 1]! - sh.gTab[i]!) * scale;
  const dgz = (sh.dgTab[i + 1]! - sh.dgTab[i]!) * scale;
  const slope = hp.prof.rMax * dg * e / len;
  const radial = Math.sqrt(1 + Math.min(9, slope * slope));
  const k = Math.abs(slope) < 3 ? slope / (radial * radial) : 0;
  const radialA = k * slope * eLogA, radialZ = k * hp.prof.rMax * dgz * e / len;

  let motion = 1, motionA = 0, motionZ = 0;
  if (m.regionalMeanFrac > 0) {
    const deg = ((az < 0 ? az + 2 * Math.PI : az) - (A.rvAzA + A.rvAzP) * 0.5) * 180 / Math.PI + 180;
    const h = WALL_MOTION_BORDER_LEVEL, t = Math.min(1, Math.max(0, 0.5 + (level - 2 / 3) / (2 * h)));
    const mid = lvRegionalMotion(m.segAmp, az, 0.5), apical = lvRegionalMotion(m.segAmp, az, 0.8);
    const midA = ringSlope(m.segAmp, deg, 6, 7), apicalA = ringSlope(m.segAmp, deg + 45, 4, 13);
    motion = mid + (apical - mid) * t * t * (3 - 2 * t);
    motionA = midA + (apicalA - midA) * t * t * (3 - 2 * t);
    motionZ = (apical - mid) * 6 * t * (1 - t) / (2 * h * len);
  }
  const withheld = (lv.rMax - hp.prof.rMax) * radial;
  const amplitude = (hp.prof.rMax + (1 - motion) * withheld) * e;
  const cav = amplitude * g;
  const cavA = cav * eLogA + g * e * withheld * ((1 - motion) * radialA - motionA);
  const cavZ = amplitude * gz + g * e * withheld * ((1 - motion) * radialZ - motionZ);

  // Trilinear wall noise. All eight corners lie inside the first 128³ tile.
  const x = cs * 1.6 + 7.3, y = sn * 1.6 + 2.1, w = level * 2.4;
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(w);
  const fx = x - ix, fy = y - iy, fz = w - iz;
  const ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy), uz = fz * fz * (3 - 2 * fz);
  const dx = -1.6 * sn * 6 * fx * (1 - fx), dy = 1.6 * cs * 6 * fy * (1 - fy);
  const dz = 2.4 * 6 * fz * (1 - fz) / len;
  let noise = -0.5, noiseA = 0, noiseZ = 0;
  for (let j = 0; j < 8; j++) {
    const a = j & 1, b = (j >> 1) & 1, d = j >> 2;
    const v = m.wallNoise[((iz + d) * 128 + iy + b) * 128 + ix + a]! / 255;
    const wx = a ? ux : 1 - ux, wy = b ? uy : 1 - uy, wz = d ? uz : 1 - uz;
    noise += v * wx * wy * wz;
    noiseA += v * ((a ? dx : -dx) * wy + wx * (b ? dy : -dy)) * wz;
    noiseZ += v * wx * wy * (d ? dz : -dz);
  }
  const gain = WALL_MODULATION_GAIN * (1 - level * level);
  const mod = 1 + gain * noise;
  const stretch = 1 + (hp.thickK - 1) * motion;
  const scar = m.anatomy.lv.scarBackscatterDb > 0 ? (0.5 - motion) / 0.4 : 0;
  const motionLog = (stretch > 0.6 ? (hp.thickK - 1) / stretch : 0)
    + (scar > 0 && scar < 1 ? SCAR_WALL_THIN_FRAC / (0.4 * (1 - SCAR_WALL_THIN_FRAC * scar)) : 0);
  const azN = az < 0 ? az + 2 * Math.PI : az;
  const off = azN - (A.rvAzA + A.rvAzP) * 0.5;
  const border = Math.max(0, Math.min(1, ((A.rvAzP - A.rvAzA) * 0.5 + 0.2 - Math.abs(off)) / 0.4));
  const sep = border * border * (3 - 2 * border);
  const sepA = -6 * border * (1 - border) * Math.sign(off) / 0.4;
  const base = lv.lvpwd + (lv.ivsd - lv.lvpwd) * sep;
  const baseA = (lv.ivsd - lv.lvpwd) * sepA;
  const taper = 2 * level - 1, ed = base + (lv.apexT - base) * taper * taper;
  const apUpT = Math.max(0, Math.min(1, (level - 0.76) / 0.08));
  const apDnT = Math.max(0, Math.min(1, (level - 0.92) / 0.06));
  const apUp = apUpT * apUpT * (3 - 2 * apUpT), apDn = 1 - apDnT * apDnT * (3 - 2 * apDnT);
  const apEnv = apUp * apDn;
  const apScale = 1 - sep;
  const apThin = 1 - 0.24 * apScale * apEnv;
  const apThinA = 0.24 * sepA * apEnv;
  const apThinZ = -0.24 * apScale * ((6 * apUpT * (1 - apUpT) / (0.08 * len)) * apDn - apUp * (6 * apDnT * (1 - apDnT) / (0.06 * len)));
  const mUpT = Math.max(0, Math.min(1, (level - 0.51) / 0.13));
  const mDnT = Math.max(0, Math.min(1, (level - 0.74) / 0.14));
  const mUp = mUpT * mUpT * (3 - 2 * mUpT), mDn = 1 - mDnT * mDnT * (3 - 2 * mDnT);
  const mEnv = mUp * mDn;
  const mEnvZ = (6 * mUpT * (1 - mUpT) / (0.13 * len)) * mDn - mUp * (6 * mDnT * (1 - mDnT) / (0.14 * len));
  const mHarm = 0.025 * Math.sin(3 * az) + 0.015 * Math.sin(6 * az);
  const mHarmA = 0.075 * Math.cos(3 * az) + 0.090 * Math.cos(6 * az);
  const midOrg = 1 + mHarm * mEnv;
  const shift = septalShiftAt(hp.septalShiftCm, az, level);
  const apShift = septalApicalShift(hp.septalShiftCm, az, level);
  const dChord = septalDChordRadialCm(hp.septalShiftCm, az, level);
  const wall = ri - 0.05 - cav + shift + septalShoulder(shift, az) + apShift + dChord;
  let innerA = cavA + wall * (radialA + motionLog * motionA + gain * noiseA / mod + baseA * (1 - taper * taper) / ed + apThinA / apThin + mHarmA * mEnv / midOrg);
  let innerZ = cavZ + wall * (radialZ + motionLog * motionZ + (gain * noiseZ - 2 * WALL_MODULATION_GAIN * level * noise / len) / mod
    + 4 * taper * (lv.apexT - base) / (len * ed) + apThinZ / apThin + mHarm * mEnvZ / midOrg);
  if (shift > 0) {
    const blend = Math.min(1, Math.max(0, (hp.septalShiftCm - 0.44) / 0.30));
    const f = (level - 0.45) / 0.45, q = -cs;
    const uSep = Math.max(0, (Math.cos(az - 2.30) - 0.70) / 0.30);
    const u3 = uSep * uSep * uSep;
    const s = Math.max(0, Math.min(1, (shift - 0.55) / 0.39));
    const s2 = Math.max(0, Math.min(1, (shift - 0.36) / 0.22));
    const te = Math.max(0, Math.min(1, (shift - 0.68) / 0.26));
    const s1v = s * s * (3 - 2 * s), s2v = s2 * s2 * (3 - 2 * s2);
    const esTame = 1 - 0.62 * te * te * (3 - 2 * te);
    const dEsTame = -0.62 * 6 * te * (1 - te) / 0.26;
    const sh1 = 0.72 * (1 - q) - 0.036, sh2 = 0.48 * (1 - q);
    const ds = 1
      + 6 * s * (1 - s) * (q * q * sh1 + 0.38 * esTame * u3) / 0.39
      + 6 * s2 * (1 - s2) * (q * q * sh2 + 0.36 * esTame * u3) / 0.22
      + (0.38 * s1v + 0.36 * s2v) * dEsTame * u3;
    innerA -= ds * shift * sn * (2 / q - 1.28 * blend / (1 + 1.28 * blend * (1 - q)))
      + s1v * (sn * q * (2 * sh1 - 0.72 * q) - (1.14 / 0.30) * esTame * uSep * uSep * Math.sin(az - 2.30))
      + s2v * (sn * q * (2 * sh2 - 0.48 * q) - (1.08 / 0.30) * esTame * uSep * uSep * Math.sin(az - 2.30));
    innerZ += ds * shift * 2 * f / (0.45 * len * (1 - f * f));
  }
  if (apShift > 0) {
    const blend = Math.min(1, (hp.septalShiftCm - 0.44) / 0.30);
    const q = -cs, apT = (level - 0.58) / 0.38;
    innerA -= apShift * sn * (2 / q - 1.28 * blend / (1 + 1.28 * blend * (1 - q)));
    innerZ -= apShift * (2 - 3 * apT) / (apT * (1 - apT) * 0.38 * len);
  }
  septalDChordRadialGrad(hp.septalShiftCm, az, level, chordGrad);
  innerA -= chordGrad[0]!;
  innerZ -= chordGrad[1]! / len;
  out[0] = innerA;
  out[1] = innerZ;
  if (rvSdf[2]! <= ri) {
    out[2] = innerA;
    out[3] = innerZ;
    return;
  }

  // Free wall. Differentiate the angular profile, axial taper, systolic
  // area compensation and any early-diastolic anterior collapse.
  const span = A.rvAzP - A.rvAzA, u = (azN - A.rvAzA) / span;
  const sine = Math.sin(Math.PI * u), cosine = Math.cos(Math.PI * u);
  const delta = u - (Math.PI + 0.04 - A.rvAzA) / span;
  const inflow = 0.15 * Math.exp(-delta * delta / (2 * 0.18 * 0.18));
  const shapeA = ((sine < 0.75 ? 0.7 * Math.PI * cosine / sine : 0)
    - delta * inflow / (0.18 * 0.18 * (0.85 + inflow))) / span;
  const sRad = rvRadialState(hp.rvRadialTvZ ?? hp.tvZ, A.rvTapseCm, hp.state.contraction);
  const contraction = sRad * A.rvRadialScale;
  const plane = A.tvCenter.z + hp.tvZ, apex = A.rvApexFrac * L, height = Math.max(0.5, apex - plane);
  const apU = Math.min(1, Math.max(0, ((z - plane) / height - 0.73) / 0.20));
  const apRelax = 1 - 0.42 * apU * apU * (3 - 2 * apU);
  const dApRelaxZ = -0.42 * 6 * apU * (1 - apU) / (0.20 * height);
  const rcBase = rvRadialContraction(u);
  const radialScale = 1 - rcBase * apRelax * contraction;
  const r = Math.min(1, 2 * u);
  const scaleA = -12 * (RV_BODY_RADIAL_CONTRACTION - RV_INFUNDIBULAR_RADIAL_CONTRACTION) * r * (1 - r) * apRelax * contraction / span;
  const scaleZ = -rcBase * dApRelaxZ * contraction;
  const qAx = (z - plane) / height;
  const a = Math.max(0, (qAx - 0.25) / 0.75), a4 = a * a * a * a;
  let phGlob = 1, phGlobZ = 0;
  if (A.rvT >= 4.5) {
    const gUpT = Math.min(1, Math.max(0, (qAx - 0.38) / 0.24));
    const gDnT = Math.min(1, Math.max(0, (qAx - 0.70) / 0.18));
    const gUp = gUpT * gUpT * (3 - 2 * gUpT), gDn = 1 - gDnT * gDnT * (3 - 2 * gDnT);
    const gain = 0.25 + 0.10 * sRad;
    phGlob = 1 + gain * gUp * gDn;
    phGlobZ = gain * ((6 * gUpT * (1 - gUpT) / (0.24 * height)) * gDn - gUp * (6 * gDnT * (1 - gDnT) / (0.18 * height)));
  }
  const width = A.rvT * rvAzProfile(A.rvAzA, A.rvAzP, u) * rvAxialTaper(plane, apex, z) * phGlob * radialScale;
  const widthA = width * (shapeA + scaleA / radialScale);
  const widthZ = width * (-(0.55 / (1 - 0.55 * a) + 2.5 * a4 / (1 - a4 * a)) / (0.75 * height) + phGlobZ / phGlob + scaleZ / radialScale);
  // The free wall keeps its place while the D-chord moves the septum (rvRadii).
  const gapA = chordGrad[2]!, gapZ = chordGrad[3]! / len;
  const den = ri + septalDChordGapCm(hp.septalShiftCm, az, level) + width;
  const kArea = 0.5 * (1 - len / (L - hp.zAnn)) / den;
  const area = 1 - kArea * cav;
  let dA = area * widthA - width * kArea * (cavA - cav * (innerA + gapA + widthA) / den);
  let dZ = area * widthZ - width * kArea * (cavZ - cav * (innerZ + gapZ + widthZ) / den);
  const h = (z - plane - 0.22 * L) / (0.38 * L);
  if (hp.rvCollapse > 0 && Math.abs(h) < 1) {
    const factor = 0.74 * hp.rvCollapse, remaining = 1 - factor * sine * (1 - h * h);
    dA = dA * remaining - width * area * factor * Math.PI * cosine * (1 - h * h) / span;
    dZ = dZ * remaining + width * area * factor * sine * 2 * h / (0.38 * L);
  }
  out[2] = innerA + gapA + dA;
  out[3] = innerZ + gapZ + dZ;
}
