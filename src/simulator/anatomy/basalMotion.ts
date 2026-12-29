import type { HeartModel } from './heartModel';
import { lvActivationLag, lvRegionalMotion } from './lvGeometry';
import { RV_GROOVE_ANTERIOR_RAD, RV_GROOVE_INFERIOR_RAD } from './lvSegments';

/** Rigid translation before tapering to the fixed apex. The basal LV
 * extends about one mitral radius, longer than the thinner RV free wall. */
export const BASAL_ANNULAR_CUFF_CM = 0.85;
export const LV_CUFF_CM = 1.45;

/** Normalised longitudinal taper 0 (basal cuff) → 1 (apex) for LV or RV walls. */
export function longitudinalLevel(z: number, annulusZ: number, apexZ: number, cuff = BASAL_ANNULAR_CUFF_CM): number {
  return Math.min(
    1,
    Math.max(
      0,
      (z - annulusZ - cuff) / Math.max(1, apexZ - annulusZ - cuff),
    ),
  );
}

/** Septal (0) → lateral (1) gradient referenced to the mitral annulus centre. */
export function mvLateralness(x: number, y: number, mvCx: number, mvCy: number): number {
  const dx = x - mvCx;
  const dy = y - mvCy;
  const rho = Math.hypot(dx, dy);
  return rho > 1e-6 ? 0.5 * (1 + dx / rho) : 0.5;
}

/**
 * Share of the normal longitudinal excursion an LV wall makes: an akinetic segment is still carried by its neighbours
 * and by the annulus it inserts on, so it keeps a fifth of the excursion (the floor).
 */
export const LV_LONG_TETHER_SHARE = 0.2;
export function lvLongShare(heart: HeartModel, az: number, level: number): number {
  return (
    LV_LONG_TETHER_SHARE +
    (1 - LV_LONG_TETHER_SHARE) * Math.max(0, Math.min(1, lvRegionalMotion(heart.segAmp, az, level)))
  );
}

/**
 * Heart-frame azimuths where the four-chamber view measures the case's e′: the centres of the basal inferoseptal (AHA 3,
 * 210°) and anterolateral (AHA 6, 30°) segments (lvSegmentCode, septal centre at 180°). The automatic A4C gate lands in
 * the basal wall at AHA 218-219° and 19°, inside both and clear of their 15° borders; the ends of the mitral ring on its
 * own axis (mvCx ∓ mvR at mvCy) lie at AHA 243° and 0°, on the borders of the inferior infarction.
 */
const SEPTAL_CENTRE_AZ = (RV_GROOVE_ANTERIOR_RAD + RV_GROOVE_INFERIOR_RAD) / 2;
const E_PRIME_SEPTAL_AZ = SEPTAL_CENTRE_AZ + Math.PI / 6;
const E_PRIME_LATERAL_AZ = SEPTAL_CENTRE_AZ - (5 * Math.PI) / 6;

/** The shares of the walls where the case's septal and lateral e′ are measured (level 0, the basal ring). */
export function lvSiteShares(heart: HeartModel): [number, number] {
  if (!(heart.regionalMeanFrac > 0)) return [1, 1];
  return [lvLongShare(heart, E_PRIME_SEPTAL_AZ, 0), lvLongShare(heart, E_PRIME_LATERAL_AZ, 0)];
}

// Inverse of z(t) = z_ED + excursion(t) * (1 - materialLevel).
// The cuff moves rigidly. Beyond it the apex stays fixed.
export function myocardialZ(z: number, base: number, apex: number, excursion: number, cuff = BASAL_ANNULAR_CUFF_CM) {
  return z - excursion * (1 - longitudinalLevel(z, base + excursion, apex, cuff));
}

/** The lateral insertion has the same normalized timing as the septum, with a longer stroke. */
export function lateralMapseExtraCm({ mapseCm, ePrimeLateralCmps, ePrimeSeptalCmps }: HeartModel['physiology']) {
  return mapseCm * (ePrimeLateralCmps / ePrimeSeptalCmps - 1);
}

/** The same imposed displacement moves the acoustic scatterers and drives
 * the spectral/Color derivative. Keep it out of the CT registration path. */
export function basalDisplacement(m: HeartModel, k: import('@/simulator/cardiac-cycle/materialMotion').MaterialMotion) {
  const [septal, lateral] = lvSiteShares(m);
  const { mapseCm } = m.physiology;
  const lateralExtra = lateralMapseExtraCm(m.physiology);
  const lag = lvActivationLag(m, k);
  const active = lag ? (1 - LV_LONG_TETHER_SHARE) * k.stroke : 0;
  return {
    septal, lateral, lag,
    lagCm: active * mapseCm,
    lagDeltaCm: active * lateralExtra,
    lv: mapseCm * k.lv.position + k.iso.position,
    delta: lateralExtra * k.lv.position,
    lvRate: mapseCm * k.lv.rate + k.iso.rate,
    deltaRate: lateralExtra * k.lv.rate,
    rv: m.physiology.tapseCm * k.rv.position + k.rvIso.position,
  };
}

export function tetherShare(
  m: HeartModel, az: number, level: number, lat: number, septal: number, lateral: number,
): number {
  if (!(m.regionalMeanFrac > 0)) return 1;
  const reference = septal + (lateral - septal) * lat;
  return Math.min(1, lvLongShare(m, az, level) / reference);
}

/** Same correction in B-mode (position) and tissue Doppler (derivative). */
export function longitudinalLag(
  b: ReturnType<typeof basalDisplacement>, az: number, level: number, lat: number, velocity = false,
): number {
  if (!b.lag) return 0;
  const field = velocity ? b.lag.rate : b.lag.position;
  return (b.lagCm + b.lagDeltaCm * lat) * lvRegionalMotion(field, az, level) *
    (velocity ? b.lag.rateScale : 1);
}
