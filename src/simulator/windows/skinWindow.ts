import type { WindowId } from './viewDefinitions';

export function windowFromSkin(u: number, v: number): WindowId | 'none' {
  if (v > 8) return Math.abs(u) <= 2 && v >= 9.5 ? 'suprasternal' : 'none';
  if (v < -7.5) return 'subcostal';
  if (u >= 0 && u < 5.2 && v > -2.5) return 'parasternal';
  // Lower left sternal border, including the fifth interspace used for RV inflow.
  // Keep the lateral apical window and inferior subcostal approach distinct.
  if (u >= 1.6 && u < 4.2 && v >= -5.6) return 'parasternal';
  if (u >= 4.2 && v <= 0.5) return 'apical';
  return 'none';
}
