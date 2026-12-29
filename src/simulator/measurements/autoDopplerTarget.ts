import type { ProbeControl } from '@/simulator/probe/pose';
import { Structure } from '@/simulator/anatomy/tissue';
import { MITRAL_INFLOW_GATE_CM, RVOT_GATE_CM, TR_CW_SETUP } from '@/simulator/doppler/spectral/spectrum';
import type { ImagingModality, PolarFrameSpec } from '@/simulator/renderer/types';
import { findLvotGateFromPolar, type AutoLvotGateSuccess } from './autoLvotGate';

export type DopplerTargetId =
  | 'lvot'
  | 'av-cw'
  | 'mitral-inflow'
  | 'mitral-cw'
  | 'tdi-septal'
  | 'tdi-lateral'
  | 'tapse'
  | 'rv-s-prime'
  | 'tr-cw'
  | 'rvot-pw';

export interface AutoDopplerTargetSuccess {
  ok: true;
  target: DopplerTargetId;
  modality: ImagingModality;
  /** Polar sample-volume depth from transducer apex (cm). */
  rCm: number;
  /** Polar cursor angle from sector centerline (rad). */
  thetaRad: number;
  /** Optional clinical baseline shift (m/s) for aliasing headroom (e.g. -0.25 for apical LVOT, +0.25 for mitral E/A). */
  recommendedBaselineShiftMps?: number;
  /** Apply together with the target so the very first column uses the intended sample volume. */
  gateLengthCm?: number;
  /** Intercostal alignment, only when targeting from an untouched live preset. */
  probe?: ProbeControl;
  /** Concise Spanish status summary for the operator. */
  summary: string;
  aorticEjection?: { angleDeg: number; signalMps: number; diastolicAr?: boolean };
}

export interface AutoDopplerTargetFailure {
  ok: false;
  target: DopplerTargetId;
  reason: 'no-frame' | 'structure-not-visible' | 'misaligned-view';
  message: string;
}

export type AutoDopplerTargetResult = AutoDopplerTargetSuccess | AutoDopplerTargetFailure;

interface PolarCell {
  li: number;
  si: number;
  r: number;
  th: number;
  x: number;
  y: number;
  area: number;
}

interface PolarLookup {
  lines: number;
  samples: number;
  sectorRad: number;
  depthCm: number;
  dr: number;
  dth: number;
  sinTable: Float64Array;
  cosTable: Float64Array;
}

/** The PW LVOT target for a located gate (`AutoLvotGateSuccess`), with headroom for apical ejection. */
export function lvotDopplerTarget(gate: AutoLvotGateSuccess): AutoDopplerTargetSuccess {
  return {
    ok: true,
    target: 'lvot',
    modality: 'pw',
    rCm: gate.rCm,
    thetaRad: gate.thetaRad,
    recommendedBaselineShiftMps: -0.25,
    summary: `Gate PW en TSVI (${gate.rCm.toFixed(1)} cm · ~${gate.distToAvCm.toFixed(1)} cm proximal a VAo).`,
  };
}

function makeLookup(
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
): PolarLookup {
  const { lines, samples, sectorRad, depthCm } = spec;
  const dr = depthCm / samples;
  const dth = sectorRad / lines;
  const sinTable = new Float64Array(lines);
  const cosTable = new Float64Array(lines);
  for (let li = 0; li < lines; li++) {
    const th = -0.5 * sectorRad + (li + 0.5) * dth;
    sinTable[li] = Math.sin(th);
    cosTable[li] = Math.cos(th);
  }
  return { lines, samples, sectorRad, depthCm, dr, dth, sinTable, cosTable };
}

function collectCells(
  structure: Uint8Array,
  lut: PolarLookup,
  match: (st: number) => boolean,
): PolarCell[] {
  const out: PolarCell[] = [];
  const { lines, samples, dr, dth, sectorRad, sinTable, cosTable } = lut;
  for (let li = 0; li < lines; li++) {
    const th = -0.5 * sectorRad + (li + 0.5) * dth;
    const sn = sinTable[li]!;
    const cs = cosTable[li]!;
    const base = li * samples;
    for (let si = 0; si < samples; si++) {
      if (!match(structure[base + si]!)) continue;
      const r = (si + 0.5) * dr;
      out.push({ li, si, r, th, x: r * sn, y: r * cs, area: r * dr * dth });
    }
  }
  return out;
}

function areaCentroid(cells: readonly PolarCell[]): { x: number; y: number; area: number } | null {
  if (!cells.length) return null;
  let sx = 0;
  let sy = 0;
  let sa = 0;
  for (const c of cells) {
    sx += c.x * c.area;
    sy += c.y * c.area;
    sa += c.area;
  }
  if (!(sa > 0)) return null;
  return { x: sx / sa, y: sy / sa, area: sa };
}

function hasNeighbor(
  structure: Uint8Array,
  lut: PolarLookup,
  li: number,
  si: number,
  radius: number,
  match: (st: number) => boolean,
): boolean {
  for (let dl = -radius; dl <= radius; dl++) {
    const nl = li + dl;
    if (nl < 0 || nl >= lut.lines) continue;
    const base = nl * lut.samples;
    for (let ds = -radius; ds <= radius; ds++) {
      const ns = si + ds;
      if (ns < 0 || ns >= lut.samples) continue;
      if (match(structure[base + ns]!)) return true;
    }
  }
  return false;
}

function hasNeighborCm(
  structure: Uint8Array,
  lut: PolarLookup,
  c: PolarCell,
  radiusCm: number,
  match: (st: number) => boolean,
): boolean {
  const dsMax = Math.max(1, Math.ceil(radiusCm / lut.dr));
  const arcCm = Math.max(0.02, c.r * lut.dth);
  const dlMax = Math.max(1, Math.ceil(radiusCm / arcCm));
  const r2 = radiusCm * radiusCm;
  for (let dl = -dlMax; dl <= dlMax; dl++) {
    const nl = c.li + dl;
    if (nl < 0 || nl >= lut.lines) continue;
    const base = nl * lut.samples;
    const dxArc = dl * arcCm;
    const dxArc2 = dxArc * dxArc;
    for (let ds = -dsMax; ds <= dsMax; ds++) {
      const ns = c.si + ds;
      if (ns < 0 || ns >= lut.samples) continue;
      const drStep = ds * lut.dr;
      if (
        dxArc2 + drStep * drStep > r2 &&
        (Math.abs(dl) > 1 || Math.abs(ds) > 1)
      ) {
        continue;
      }
      if (match(structure[base + ns]!)) return true;
    }
  }
  return false;
}

function sameStructClearance(
  structure: Uint8Array,
  lut: PolarLookup,
  li: number,
  si: number,
  target: number,
): number {
  let clear = 2;
  for (let dl = -2; dl <= 2; dl++) {
    for (let ds = -2; ds <= 2; ds++) {
      if (dl === 0 && ds === 0) continue;
      const step = Math.max(Math.abs(dl), Math.abs(ds));
      if (step >= clear) continue;
      const nl = li + dl;
      const ns = si + ds;
      if (nl < 0 || nl >= lut.lines || ns < 0 || ns >= lut.samples) {
        clear = step - 1;
      } else if (structure[nl * lut.samples + ns] !== target) {
        clear = step - 1;
      }
    }
  }
  return clear;
}

function clampPolar(lut: PolarLookup, x: number, y: number): { rCm: number; thetaRad: number } {
  const r = Math.hypot(x, y);
  const th = Math.atan2(x, y);
  return {
    rCm: Math.max(1.0, Math.min(lut.depthCm - 0.5, r)),
    thetaRad: Math.max(-lut.sectorRad / 2, Math.min(lut.sectorRad / 2, th)),
  };
}

/**
 * Pure 2D polar locator for the highest-frequency clinical Doppler & M-mode targets (LVOT PW,
 * mitral inflow PW, lateral tricuspid TAPSE M-mode, and TR CW). TDI needs the full beat (tdiAcquisition.ts).
 * Uses the acquired anatomy and, for mitral PW, the local simulated jet to avoid mixed spectra.
 */
export function findDopplerTargetFromPolar(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  target: Exclude<DopplerTargetId, 'tdi-septal' | 'tdi-lateral' | 'rv-s-prime'>,
  opts?: {
    systolicFrame?: boolean;
    gateLengthCm?: number;
    mitralCore?: { x: number; y: number };
    mitralGateInterference?: (x: number, y: number) => number;
    /** Return the observed TV insertion itself when tracking a cine. */
    tapseHinge?: boolean;
  },
): AutoDopplerTargetResult {
  const total = spec.lines * spec.samples;
  if (structure.length < total || spec.lines < 8 || spec.samples < 16) {
    return {
      ok: false,
      target,
      reason: 'no-frame',
      message: 'No hay un cuadro 2D disponible para posicionar el cursor.',
    };
  }

  if (target === 'lvot' || target === 'av-cw') {
    const res = findLvotGateFromPolar(structure, spec, {
      systolicFrame: opts?.systolicFrame,
      gateLengthCm: target === 'lvot' ? opts?.gateLengthCm : undefined,
    });
    if (!res.ok) {
      return {
        ok: false,
        target,
        reason: res.reason === 'misaligned-view' ? 'misaligned-view' : 'structure-not-visible',
        message: res.message,
      };
    }
    if (target === 'lvot') return lvotDopplerTarget(res);
    // target === 'av-cw': aim the CW ray squarely through the open aortic valve orifice along LVOT -> AorticValve
    const lutAv = makeLookup(spec);
    const gx = res.rCm * Math.sin(res.thetaRad);
    const gy = res.rCm * Math.cos(res.thetaRad);
    const avValve = collectCells(structure, lutAv, (s) => s === Structure.AorticValve).filter(
      (c) => Math.hypot(c.x - gx, c.y - gy) <= 3.0,
    );
    const avRoot =
      avValve.length >= 2
        ? avValve
        : collectCells(structure, lutAv, (s) => s === Structure.AorticRoot).filter(
            (c) => Math.hypot(c.x - gx, c.y - gy) <= 3.2,
          );
    const avC = areaCentroid(avRoot);
    // Center evenly between aortic valve orifice and LVOT centroid so the CW beam tracks
    // both systolic outflow and diastolic AR vena contracta as the aortic root recoils.
    const aimX = avC ? 0.5 * avC.x + 0.5 * gx : gx;
    const aimY = avC ? 0.5 * avC.y + 0.5 * gy : gy;
    const p = clampPolar(lutAv, aimX, aimY);
    return {
      ok: true,
      target,
      modality: 'cw',
      rCm: p.rCm,
      thetaRad: p.thetaRad,
      recommendedBaselineShiftMps: -1.5,
      summary: `Cursor CW alineado con la válvula aórtica (${Math.round((p.thetaRad * 180) / Math.PI)}°) para VTI/Vmáx VAo.`,
    };
  }

  const lut = makeLookup(spec);

  // --- PSAX-AV RVOT / Pulmonary valve PW target (for Pulmonary Acceleration Time & RVOT VTI) ---
  if (target === 'rvot-pw') {
    const pvCells = collectCells(structure, lut, (s) => s === Structure.PulmonaryValve);
    const rvotCells = collectCells(structure, lut, (s) => s === Structure.Rvot);
    const paCells = collectCells(structure, lut, (s) => s === Structure.PulmonaryArtery);
    const aoCells = collectCells(structure, lut, (s) => s === Structure.AorticRoot);
    // The open cusps extend into the PA. Identify their hinge by the
    // RVOT-to-root transition, not by averaging the distal leaflet tips.
    const rim = rvotCells.filter(c => hasNeighbor(structure, lut, c.li, c.si, 1,
      st => st === Structure.PulmonaryValve || st === Structure.PulmonaryArtery));
    const valve = areaCentroid(rim.length ? rim : pvCells);
    let targetCell: PolarCell | undefined;
    if (valve && aoCells.length >= 25 && (pvCells.length || paCells.length >= 20)) {
      // Search only on the ventricular side. Require the full 2 mm
      // sample and a lateral margin to remain in outflow blood.
      let best = Infinity;
      for (const c of rvotCells) {
        const d = Math.hypot(c.x - valve.x, c.y - valve.y);
        if (d < 0.2 || d > 0.6 || hasNeighborCm(structure, lut, c, RVOT_GATE_CM / 2,
          st => st !== Structure.Rvot)) continue;
        let edge = Infinity;
        for (const q of rim) edge = Math.min(edge, Math.hypot(c.x - q.x, c.y - q.y));
        const cost = Math.abs(d - 0.4) + (rim.length ? Math.abs(edge - 0.4) : 0);
        if (cost < best) { targetCell = c; best = cost; }
      }
    }
    if (!targetCell) {
      return {
        ok: false,
        target,
        reason: 'structure-not-visible',
        message: 'No se pudo localizar el plano valvular pulmonar en el TSVD.',
      };
    }
    const p = clampPolar(lut, targetCell.x, targetCell.y);
    return {
      ok: true,
      target,
      modality: 'pw',
      rCm: p.rCm,
      thetaRad: p.thetaRad,
      recommendedBaselineShiftMps: -0.25,
      gateLengthCm: RVOT_GATE_CM,
      summary: `Gate PW de 2 mm en TSVD antes de la válvula pulmonar (${p.rCm.toFixed(1)} cm) listo para TAc pulmonar.`,
    };
  }

  // --- Mitral inflow PW ---
  if (target === 'mitral-inflow') {
    const lvCells = collectCells(structure, lut, (s) => s === Structure.LvCavity);
    const laCells = collectCells(structure, lut, (s) => s === Structure.LaCavity);
    const lvC = areaCentroid(lvCells);
    const laC = areaCentroid(laCells);
    if (!lvC || !laC || lvC.area < 3.0 || laC.area < 1.5) {
      return {
        ok: false,
        target,
        reason: 'structure-not-visible',
        message: 'Se requieren VI y AI visibles en plano apical (A4C) para este posicionamiento.',
      };
    }
    const dx = lvC.x - laC.x;
    const dy = lvC.y - laC.y;
    const dist = Math.hypot(dx, dy);
    const midX = 0.5 * (lvC.x + laC.x);
    const midY = 0.5 * (lvC.y + laC.y);
    const midLen = Math.hypot(midX, midY) || 1;
    // Apical beam–inflow alignment guard: LA→LV inflow must align closely (<~32°) toward the
    // transducer apex (rejects PLAX where beamCos ≈ 0.70 while accepting A4C/A2C/A3C ≥ 0.98).
    const beamCos = dist > 0 ? -(dx * midX + dy * midY) / (dist * midLen) : 0;
    if (!(dist > 1.5) || -dy / dist < 0.8 || beamCos < 0.85) {
      return {
        ok: false,
        target,
        reason: 'misaligned-view',
        message: 'Usa una vista apical (A4C) alineada con el eje longitudinal del VI.',
      };
    }

    // Estimate the mitral annular plane from leaflet/annulus pixels + LV–LA junction
    const mvCells = collectCells(
      structure,
      lut,
      (s) =>
        s === Structure.MitralAnterior ||
        s === Structure.MitralPosterior ||
        s === Structure.MitralAnnulus,
    );
    const mvC = areaCentroid(mvCells);
    const annX = mvC ? mvC.x : 0.55 * lvC.x + 0.45 * laC.x;
    const annY = mvC ? mvC.y : 0.55 * lvC.y + 0.45 * laC.y;
    const uInX = dx / dist;
    const uInY = dy / dist;

    // Centre the sample between the open leaflet tips on this patient's slice.
    // A fixed offset from the leaflet centroid changes the sampling station as the valve remodels.
    const tip = (id: Structure) => {
      const leaflet = mvCells.filter(c => structure[c.li * lut.samples + c.si] === id);
      const along = (c: PolarCell) => (c.x - annX) * uInX + (c.y - annY) * uInY;
      const end = leaflet.reduce((v, c) => Math.max(v, along(c)), -Infinity);
      // Weight the free edge most and taper to zero at the base of the
      // cap so cells enter the tip centroid continuously as the leaflet moves.
      const span = Math.max(lut.dr, 0.12);
      return areaCentroid(
        leaflet
          .filter(c => along(c) > end - span)
          .map(c => ({ ...c, area: c.area * (1 - (end - along(c)) / span) })),
      );
    };
    const anterior = tip(Structure.MitralAnterior), posterior = tip(Structure.MitralPosterior);
    const tipX = anterior && posterior ? (anterior.x + posterior.x) / 2 : annX + uInX * 1.05;
    const tipY = anterior && posterior ? (anterior.y + posterior.y) / 2 : annY + uInY * 1.05;
    // Intersect the opening on E with the projected A-wave core. Reject a
    // projection far from the visible leaflets on a foreshortened view.
    const core = opts?.mitralCore;
    const station = core && Math.hypot(core.x - tipX, core.y - tipY) < 1.6
      ? core : { x: tipX, y: tipY };
    let best = lvCells[0]!;
    let bestScore = Infinity;
    for (const c of lvCells) {
      const d2 = (c.x - station.x) ** 2 + (c.y - station.y) ** 2;
      const clear = sameStructClearance(structure, lut, c.li, c.si, Structure.LvCavity);
      const wallPen = clear >= 2 ? 0 : clear === 1 ? 0.12 : 0.5;
      const score = d2 + wallPen;
      if (score < bestScore) {
        bestScore = score;
        best = c;
      }
    }
    const interference = opts?.mitralGateInterference;
    const centralJet = interference?.(best.x, best.y) ?? 0;
    let p = clampPolar(lut, best.x, best.y);
    if (anterior && posterior && interference && centralJet > 0.2) {
      // Search at a fixed physical pitch across the opening. A single
      // low-tier scan line can span most of the gap between a mixed gate
      // and a clean one. Avoid retreating to the slower annular station.
      const margin = Math.min(0.95, 0.4 * Math.hypot(anterior.x - posterior.x, anterior.y - posterior.y));
      const angle = Math.atan2(station.x, station.y);
      const cs = Math.cos(angle), sn = Math.sin(angle);
      const pitchCm = 0.05;
      let cleanScore = Infinity;
      for (let i = -8; i <= 8; i++) for (let j = -19; j <= 19; j++) {
        const along = i * pitchCm, across = j * pitchCm;
        if (Math.abs(across) > margin) continue;
        const x = station.x + cs * across + sn * along;
        const y = station.y - sn * across + cs * along;
        const li = Math.floor((Math.atan2(x, y) + lut.sectorRad / 2) / lut.dth);
        const si = Math.floor(Math.hypot(x, y) / lut.dr);
        if (li < 0 || li >= lut.lines || si < 0 || si >= lut.samples ||
            structure[li * lut.samples + si] !== Structure.LvCavity ||
            sameStructClearance(structure, lut, li, si, Structure.LvCavity) < 1) continue;
        const jetVelocity = interference(x, y);
        if (jetVelocity > 0.55 * centralJet) continue;
        // Allow one search step of clearance beyond the jet's travel
        // over the same 35 ms interval used by the PW contamination guard.
        const jetTravelCm = jetVelocity * 100 * 0.035 + pitchCm;
        const score = across ** 2 + along ** 2 + jetTravelCm ** 2;
        if (score < cleanScore) { cleanScore = score; p = clampPolar(lut, x, y); }
      }
    }
    return {
      ok: true,
      target,
      modality: 'pw',
      rCm: p.rCm,
      thetaRad: p.thetaRad,
      gateLengthCm: MITRAL_INFLOW_GATE_CM,
      recommendedBaselineShiftMps: 0.25,
      summary: `Gate PW en puntas mitrales (${p.rCm.toFixed(1)} cm) listo para E/A.`,
    };
  }

  // --- Right-heart targets (TAPSE M-mode, TR CW) ---
  if (target !== 'tapse' && target !== 'tr-cw') {
    return {
      ok: false,
      target,
      reason: 'structure-not-visible',
      message: 'Objetivo Doppler no reconocido.',
    };
  }
  const rvCells = collectCells(structure, lut, (s) => s === Structure.RvCavity);
  const raCells = collectCells(structure, lut, (s) => s === Structure.RaCavity);
  const rvC = areaCentroid(rvCells);
  const raC = areaCentroid(raCells);
  if (!rvC || !raC || rvC.area < 1.5 || raC.area < 1.0) {
    return {
      ok: false,
      target,
      reason: 'structure-not-visible',
      message: 'Se requieren VD y AD visibles (vista A4C o apical enfocada en VD).',
    };
  }
  const rx = raC.x - rvC.x;
  const ry = raC.y - rvC.y;
  const rDist = Math.hypot(rx, ry) || 1;
  // Beam alignment check along RV -> RA axis
  const midX = 0.5 * (rvC.x + raC.x);
  const midY = 0.5 * (rvC.y + raC.y);
  const midLen = Math.hypot(midX, midY) || 1;
  const align = Math.abs((rx * midX + ry * midY) / (rDist * midLen));

  if (target === 'tapse') {
    if (ry / rDist < 0.65) {
      return {
        ok: false,
        target,
        reason: 'misaligned-view',
        message: 'TAPSE requiere vista apical A4C o enfocada en VD alineada con la pared libre.',
      };
    }
    const rvWallCells = collectCells(structure, lut, (s) => s === Structure.RvWall);
    const tvAnnCells = collectCells(structure, lut, (s) => s === Structure.TricuspidAnnulus);
    if (rvWallCells.length < 10 && tvAnnCells.length === 0) {
      return {
        ok: false,
        target,
        reason: 'structure-not-visible',
        message: 'No se identifica el anillo tricuspídeo lateral en este corte. Usa A4C o vista enfocada en VD.',
      };
    }
    const ux = rx / rDist;
    const uy = ry / rDist;
    let lx = -uy;
    let ly = ux;
    const septC =
      areaCentroid(collectCells(structure, lut, (s) => s === Structure.LvWallSeptal)) ??
      areaCentroid(
        collectCells(
          structure,
          lut,
          (s) =>
            s === Structure.LvCavity ||
            s === Structure.LaCavity ||
            s === Structure.InteratrialSeptum,
        ),
      );
    const rvWallC = areaCentroid(rvWallCells);
    const latSign =
      (septC ? Math.sign((rvC.x - septC.x) * lx + (rvC.y - septC.y) * ly) : 0) ||
      (rvWallC ? Math.sign((rvWallC.x - rvC.x) * lx + (rvWallC.y - rvC.y) * ly) : 0);
    lx *= latSign;
    ly *= latSign;
    const isLateral = (c: { x: number; y: number }) =>
      (c.x - rvC.x) * lx + (c.y - rvC.y) * ly > 0.2;

    // Find the basal junction of the RV free wall meeting RA / Tricuspid valve / Tricuspid annulus
    const basalRvWall = rvWallCells.filter(
      (c) =>
        isLateral(c) &&
        hasNeighborCm(
          structure,
          lut,
          c,
          0.55,
          (s) =>
            s === Structure.RaCavity ||
            s === Structure.TricuspidAnnulus ||
            s === Structure.TricuspidValve ||
            s === Structure.RaWall,
        ),
    );
    // The fibrous annulus and the basal RV wall are distinct pixels. The wall junction
    // supplies a local anchor if the thin ring falls between two polar samples.
    const lateralTvAnn = tvAnnCells.filter(
      (c) =>
        isLateral(c) &&
        !hasNeighborCm(structure, lut, c, 0.4, (s) => s === Structure.LvWallSeptal) &&
        hasNeighborCm(
          structure,
          lut,
          c,
          0.45,
          (s) =>
            s === Structure.RvWall ||
            s === Structure.RvCavity ||
            s === Structure.RaCavity ||
            s === Structure.TricuspidValve,
        ),
    );
    const useBasalRvWall = basalRvWall.length > 0;
    const tapsePool = useBasalRvWall ? basalRvWall : lateralTvAnn;
    if (!tapsePool.length) {
      return {
        ok: false,
        target,
        reason: 'structure-not-visible',
        message: 'No se identifica el anillo tricuspídeo lateral en este corte. Usa A4C o vista enfocada en VD.',
      };
    }
    const latOffset = (c: { x: number; y: number }) =>
      (c.x - rvC.x) * lx + (c.y - rvC.y) * ly;
    let bestTapse = tapsePool[0]!;
    let bestTapseScore = -Infinity;
    for (const c of tapsePool) {
      const nearFat = hasNeighborCm(
        structure,
        lut,
        c,
        0.16,
        (s) => s === Structure.EpicardialFat || s === Structure.Pericardium,
      );
      if (useBasalRvWall) {
        const nearEndo = hasNeighborCm(
          structure,
          lut,
          c,
          0.16,
          (s) => s === Structure.RvCavity || s === Structure.TricuspidValve,
        );
        // Prefer the endocardial (blood-facing) inner edge of the basal RV free wall
        // so the M-mode beam drops cleanly through RV blood onto the lateral tricuspid hinge
        // instead of grazing the upper RV free wall / pericardium.
        const score =
          c.y +
          (nearEndo ? 0.55 : 0) -
          (nearFat ? 0.65 : 0) -
          0.25 * latOffset(c);
        if (score > bestTapseScore) {
          bestTapseScore = score;
          bestTapse = c;
        }
      } else {
        const score = c.y - (nearFat ? 0.45 : 0);
        if (score > bestTapseScore) {
          bestTapseScore = score;
          bestTapse = c;
        }
      }
    }
    // Centre the cursor on the basal lateral hinge across neighbouring scanlines.
    // When falling back to basalRvWall (no lateral TricuspidAnnulus cells), keep the 0.3 cm
    // neighborhood anchored on the endocardial (blood-facing) edge with a gentle medial weight
    // toward the inner tricuspid hinge (staying strictly on RvWall, never jumping onto the leaflet).
    const nearBest = tapsePool.filter(
      (c) => Math.hypot(c.x - bestTapse.x, c.y - bestTapse.y) <= 0.3,
    );
    let hinge: { x: number; y: number } = bestTapse;
    if (useBasalRvWall && nearBest.length > 0) {
      const endoNear = nearBest.filter(
        (c) =>
          hasNeighborCm(
            structure,
            lut,
            c,
            0.18,
            (s) => s === Structure.RvCavity || s === Structure.TricuspidValve,
          ) &&
          !hasNeighborCm(
            structure,
            lut,
            c,
            0.16,
            (s) => s === Structure.EpicardialFat || s === Structure.Pericardium,
          ),
      );
      const pool = endoNear.length > 0 ? endoNear : nearBest;
      let minLat = Infinity;
      for (const c of pool) {
        const lat = latOffset(c);
        if (lat < minLat) minLat = lat;
      }
      let sx = 0,
        sy = 0,
        sw = 0;
      for (const c of pool) {
        const w = c.area * Math.exp(-(latOffset(c) - minLat) / 0.15);
        sx += c.x * w;
        sy += c.y * w;
        sw += w;
      }
      if (sw > 0) hinge = { x: sx / sw, y: sy / sw };
    } else {
      hinge = areaCentroid(nearBest) ?? bestTapse;
    }
    const insertion = areaCentroid(
      lateralTvAnn.filter((c) => Math.hypot(c.x - hinge.x, c.y - hinge.y) <= 0.65),
    );
    // The insertion lies between the fibrous ring and the adjacent endocardial
    // edge. Average their projected depths to limit polar sampling error. For
    // single-frame aiming, also bisect their angles, keeping the cursor clear
    // of the more lateral free wall. Cine uses the observed ring direction.
    const p = clampPolar(lut, hinge.x, hinge.y);
    if (insertion) {
      const ring = clampPolar(lut, insertion.x, insertion.y);
      const angle = opts?.tapseHinge ? ring.thetaRad : (ring.thetaRad + p.thetaRad) / 2;
      p.rCm = (ring.rCm * Math.cos(ring.thetaRad - angle) + p.rCm * Math.cos(p.thetaRad - angle)) / 2;
      p.thetaRad = angle;
    }
    return {
      ok: true,
      target,
      modality: 'm-mode',
      rCm: p.rCm,
      thetaRad: p.thetaRad,
      summary: `Cursor Modo M alineado con anillo tricuspídeo lateral (${p.rCm.toFixed(1)} cm) para TAPSE.`,
    };
  }

  if (target === 'tr-cw') {
    if (align < 0.62) {
      return {
        ok: false,
        target,
        reason: 'misaligned-view',
        message: 'El eje VD–AD no está alineado con el haz. Usa A4C, apical enfocada en VD o PSAX aórtico.',
      };
    }
    const tvCells = collectCells(structure, lut, (s) => s === Structure.TricuspidValve);
    const tvC = areaCentroid(tvCells);
    const tx = tvC ? tvC.x : midX;
    const ty = tvC ? tvC.y : midY;
    const p = clampPolar(lut, tx, ty);
    return {
      ok: true,
      target,
      modality: 'cw',
      rCm: p.rCm,
      thetaRad: p.thetaRad,
      recommendedBaselineShiftMps: TR_CW_SETUP.baselineShiftMps,
      summary: `Cursor CW alineado a través de la válvula tricúspide (${Math.round((p.thetaRad * 180) / Math.PI)}°) para Vmax IT.`,
    };
  }

  return {
    ok: false,
    target,
    reason: 'structure-not-visible',
    message: 'Objetivo Doppler no reconocido.',
  };
}
