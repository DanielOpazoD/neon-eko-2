import { Structure } from '@/simulator/anatomy/tissue';
import type { PolarFrameSpec } from '@/simulator/renderer/types';

export const OBLIQUE_A2C = {
  reason: 'oblique-a2c',
  message: 'A2C oblicua: se ven el TSVI y la raíz aórtica. Centra el VI hasta que el tracto de salida desaparezca y adquiere otro latido.',
} as const;

/** Visibility limits in the acquired slice (cm²). A tangential root or a few tract samples are insufficient. */
const MIN_LVOT_AREA_CM2 = 0.20;
const MIN_ROOT_AREA_CM2 = 0.40;

/** A single connected outflow section, from LV blood through the LVOT to the root, including a closed leaflet. */
export function showsAorticOutflow(
  structure: Uint8Array,
  { lines, samples, sectorRad, depthCm }: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
): boolean {
  const first = structure.indexOf(Structure.Lvot);
  if (first < 0 || !structure.includes(Structure.AorticRoot) || structure.length !== lines * samples) return false;

  const dr = depthCm / samples;
  const areaFactor = dr * dr * sectorRad / lines;
  const seen = new Uint8Array(structure.length);
  for (let seed = first; seed >= 0; seed = structure.indexOf(Structure.Lvot, seed + 1)) {
    if (seen[seed]) continue;
    const cells = [seed];
    seen[seed] = 1;
    let tractArea = 0, rootArea = 0, touchesVentricle = false;
    const visit = (neighbour: number, fromTract: boolean) => {
      const id = structure[neighbour];
      if (fromTract && id === Structure.LvCavity) touchesVentricle = true;
      if (!seen[neighbour] && (id === Structure.Lvot || id === Structure.AorticValve || id === Structure.AorticRoot)) {
        seen[neighbour] = 1;
        cells.push(neighbour);
      }
    };
    for (const i of cells) {
      const sample = i % samples;
      const area = (sample + 0.5) * areaFactor;
      const tract = structure[i] === Structure.Lvot;
      if (tract) tractArea += area;
      if (structure[i] === Structure.AorticRoot) rootArea += area;
      if (sample > 0) visit(i - 1, tract);
      if (sample + 1 < samples) visit(i + 1, tract);
      if (i >= samples) visit(i - samples, tract);
      if (i + samples < structure.length) visit(i + samples, tract);
      if (touchesVentricle && tractArea >= MIN_LVOT_AREA_CM2 && rootArea >= MIN_ROOT_AREA_CM2) return true;
    }
  }
  return false;
}
