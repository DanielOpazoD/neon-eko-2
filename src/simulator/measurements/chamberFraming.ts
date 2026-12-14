import { Structure } from '@/simulator/anatomy/tissue';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import type { PolarFrameSpec } from '@/simulator/renderer/types';
import { cutBySectorDepth } from './simpson';

export type FramingReason = 'insufficient-depth' | 'sector-clipped' | 'display-clipped' | 'acoustic-shadow';
/** Maximum fraction of the non-base cavity perimeter that may directly border lung or rib/sternum shadow. */
export const MAX_CAVITY_SHADOW_FRACTION = 0.18;
type Chamber = 'la' | 'ra' | 'lv' | 'rv';
const CAVITY = { la: Structure.LaCavity, ra: Structure.RaCavity, lv: Structure.LvCavity, rv: Structure.RvCavity };
const ATRIAL_NEIGHBOURS = {
  la: {
    ventricle: Structure.LvCavity,
    valve: [Structure.MitralAnnulus, Structure.MitralAnterior, Structure.MitralPosterior],
  },
  ra: {
    ventricle: Structure.RvCavity,
    valve: [Structure.TricuspidAnnulus, Structure.TricuspidValve],
  },
};
const NAME = {
  la: 'la aurícula izquierda',
  ra: 'la aurícula derecha',
  lv: 'el ventrículo izquierdo',
  rv: 'el ventrículo derecho',
};

export function checkSectorFraming(frame: CineFrame, chamber: Chamber) {
  const { spec: polar, structure } = frame;
  const id = CAVITY[chamber];
  const atDepth = (ids: number[]) => cutBySectorDepth({ structure, polar }, ids);
  const atrium = chamber === 'la' || chamber === 'ra' ? ATRIAL_NEIGHBOURS[chamber] : null;
  const absentAtrium = atrium !== null && !structure.includes(id);
  // At very shallow apical depths the entire atrium can lie beyond even the distal samples.
  if (
    atDepth([id]) ||
    (absentAtrium && atDepth([atrium.ventricle, ...atrium.valve]))
  ) {
    return {
      reason: 'insufficient-depth' as const,
      message:
        'Aumenta la profundidad hasta ver ' +
        (atrium ? 'el techo y todo el borde de ' + NAME[chamber] : NAME[chamber] + ' completo') +
        ' y adquiere otro latido.',
    };
  }
  const samplesPerCm = polar.samples / polar.depthCm;
  const avJunctionAtRim = (rim: Uint8Array) => {
    if (!atrium || !absentAtrium) return false;
    let valveRun = 0;
    const minValve = Math.max(2, Math.ceil(0.15 * samplesPerCm));
    const previousVentricle = Math.ceil(1.2 * samplesPerCm);
    for (let sample = 0; sample < rim.length; sample++) {
      valveRun = atrium.valve.includes(rim[sample]!) ? valveRun + 1 : 0;
      if (valveRun < minValve) continue;
      const proximal = rim.subarray(Math.max(0, sample - valveRun - previousVentricle), sample - valveRun + 1);
      if (proximal.includes(atrium.ventricle)) return true;
    }
    return false;
  };
  const ventricularRim = (rim: Uint8Array) => {
    if (!atrium || !absentAtrium || polar.sectorRad > Math.PI / 3) return false;
    // With a narrow apical sector, the cut may reach the body of the ventricle and miss even the valve.
    const minRun = Math.ceil(0.65 * samplesPerCm);
    let run = 0;
    for (const sample of rim) {
      run = sample === atrium.ventricle ? run + 1 : 0;
      if (run >= minRun) return true;
    }
    return false;
  };
  for (const start of [0, (polar.lines - 1) * polar.samples]) {
    const rim = structure.subarray(start, start + polar.samples);
    const valveOnRim = avJunctionAtRim(rim);
    const ventricleOnRim = ventricularRim(rim);
    if (rim.includes(id) || valveOnRim || ventricleOnRim) {
      const subject = valveOnRim
        ? 'La unión auriculoventricular'
        : ventricleOnRim
          ? 'El ventrículo contiguo'
          : 'Un borde ' + (NAME[chamber].startsWith('el ') ? 'del ' + NAME[chamber].slice(3) : 'de ' + NAME[chamber]);
      return {
        reason: 'sector-clipped' as const,
        message: subject + ' llega al lateral del sector. Centra la cavidad o amplía el ángulo del sector y adquiere otro latido.',
      };
    }
  }
  return null;
}

export function checkDisplayFraming(
  points: readonly { x: number; y: number }[],
  sector: SectorMapping,
) {
  if (points.some((p) => p.x < 1 || p.y < 1 || p.x > sector.width - 1 || p.y > sector.height - 1)) {
    return {
      reason: 'display-clipped' as const,
      message: 'Reduce el zoom hasta ver todo el contorno y repite la medición.',
    };
  }
  return null;
}

/**
 * Fraction of a chamber component's non-base outer perimeter (by physical arc length in cm)
 * that directly borders lung air or rib/sternum acoustic shadow rather than myocardium.
 */
export function cavityShadowFraction(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  cells: readonly number[],
  baseSet: ReadonlySet<number>,
): number {
  const { lines, samples, sectorRad, depthCm } = spec;
  const total = lines * samples;
  if (cells.length === 0 || structure.length < total) return 0;
  const inComp = new Uint8Array(total);
  for (let k = 0; k < cells.length; k++) inComp[cells[k]!] = 1;
  const dr = depthCm / samples;
  const dth = sectorRad / lines;
  let wallArcCm = 0;
  let shadowArcCm = 0;
  for (let k = 0; k < cells.length; k++) {
    const idx = cells[k]!;
    const li = Math.floor(idx / samples);
    const si = idx - li * samples;
    const r = (si + 0.5) * dr;
    const radialArc = r * dth;
    // 4-connected outer neighbors: lateral (dl = ±1, edge length dr) and radial (ds = ±1, edge length r·dθ)
    if (li > 0) {
      const n = idx - samples;
      if (!inComp[n]) {
        const st = structure[n]!;
        if (!baseSet.has(st)) {
          wallArcCm += dr;
          if (st === Structure.Lung || st === Structure.Rib || st === Structure.Sternum) shadowArcCm += dr;
        }
      }
    }
    if (li + 1 < lines) {
      const n = idx + samples;
      if (!inComp[n]) {
        const st = structure[n]!;
        if (!baseSet.has(st)) {
          wallArcCm += dr;
          if (st === Structure.Lung || st === Structure.Rib || st === Structure.Sternum) shadowArcCm += dr;
        }
      }
    }
    if (si > 0) {
      const n = idx - 1;
      if (!inComp[n]) {
        const st = structure[n]!;
        if (!baseSet.has(st)) {
          wallArcCm += radialArc;
          if (st === Structure.Lung || st === Structure.Rib || st === Structure.Sternum) shadowArcCm += radialArc;
        }
      }
    }
    if (si + 1 < samples) {
      const n = idx + 1;
      if (!inComp[n]) {
        const st = structure[n]!;
        if (!baseSet.has(st)) {
          wallArcCm += radialArc;
          if (st === Structure.Lung || st === Structure.Rib || st === Structure.Sternum) shadowArcCm += radialArc;
        }
      }
    }
  }
  return wallArcCm > 0 ? shadowArcCm / wallArcCm : 0;
}

export function acousticShadowFailure(chamber: Chamber) {
  const ofChamber = NAME[chamber].startsWith('el ')
    ? 'del ' + NAME[chamber].slice(3)
    : 'de ' + NAME[chamber];
  return {
    reason: 'acoustic-shadow' as const,
    message:
      'La sombra pulmonar o costal oculta parte del endocardio ' +
      ofChamber +
      '. Adquiere en espiración o ajusta la ventana.',
  };
}
