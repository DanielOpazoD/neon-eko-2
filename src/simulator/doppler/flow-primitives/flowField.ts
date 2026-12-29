import { rootBend } from '@/simulator/anatomy/classify/root';
import { aorticVelocityProfile, sampleAorticNetwork } from './aorticNetwork';
import {
  pulmonaryRegurgitationVelocityMps,
  samplePulmonaryRegurgitation,
  samplePulmonarySystolicFlow,
} from './pulmonaryFlow';
import {
  cavalVenousVelocityMps,
  coronarySinusVelocityMps,
  sampleIvcHepaticFlow,
  sampleSystemicVenousFlow,
} from './systemicVeins';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import {
  caseLvotObstruction,
  caseOutflow,
  lvotNarrowing,
  solveLvotObstruction,
} from '@/simulator/cardiac-cycle/outflow';
import {
  heartAnchors,
  ROOT_EXCURSION,
  type HeartModel,
  type HeartPose,
} from '@/simulator/anatomy/heartModel';
import { measureFlowPeaks, type FlowPeaks } from '@/simulator/cardiac-cycle/flowPeaks';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { PROLAPSE_SLIT_FRACTION, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import type { CaseDefinition } from '@/cases/schema';
import { normalize, smoothstep } from '@/core/vec3';
import { lvotRadiusAt } from '@/simulator/anatomy/aorticValve';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { classifyHeart } from '@/simulator/anatomy/classify';
import {
  convergenceWeight,
  conventionalPropagation,
  fadeOut,
  FAST_JET_SHEAR,
  flowPropagationCmps,
  freeJetCentreline,
  FUNNEL_FADE_TO_CM,
  inflowAxial,
  inflowJet,
  inflowTailFadeCapPhase,
  jetMomentumRadius,
  jetProfile,
  jetReach,
  LVOT_ENTRANCE_T,
  lvotApexBlend,
  openTractApexBlend,
  samAreaLossAt,
  LVOT_OBSTRUCTION_SIGMA_CM,
  LVOT_OBSTRUCTION_T,
  pulmonaryVeinPeaks,
  sampleLvDiastolicVortex,
  sampleRvDiastolicVortex,
  SLOW_SHEAR,
  solveInflowWave,
  type FlowSample,
  type DiastolicRay,
  INFLOW_CORE_CM,
  INFLOW_TAIL_FADE_MAX_S,
} from './jetProfiles';
import { samplePulmonaryVeins } from './pulmonaryVeinsFlow';
import {
  AR_NECK_SCALE,
  evalTrCoanda,
  inMitralPocket,
  jetRadiusEddy,
  jetVelocityEddy,
  mitralRegurgitantOrigin,
  mrJetInitialDirection,
  sampleRegurgitantJets,
  TR_COANDA_TMP,
} from './regurgitantJets';
import {
  prepareClutterContext,
  RA_VESTIBULE_CM,
  sampleClutterAxialVelocity,
  sampleLeafletVelocity,
  sampleTissueVelocity,
  type ClutterContext,
} from './tissueClutterVelocity';

export type { ClutterContext, FlowSample };
export {
  cavalVenousVelocityMps,
  conventionalPropagation,
  coronarySinusVelocityMps,
  flowPropagationCmps,
  inflowTailFadeCapPhase,
  lvotNarrowing,
  mrJetInitialDirection,
  prepareClutterContext,
  pulmonaryRegurgitationVelocityMps,
  pulmonaryVeinPeaks,
  RA_VESTIBULE_CM,
  sampleClutterAxialVelocity,
  sampleLeafletVelocity,
  samplePulmonaryVeins,
  sampleRegurgitantJets,
  sampleTissueVelocity,
  solveInflowWave,
  solveLvotObstruction,
};

/**
 * Parametric hemodynamic flow field (spec 0.5, 10.5, 63). Velocities in m/s, heart frame.
 * Every primitive is driven by the SAME beat tables that define volumes and ground truth, so
 * Color, PW, CW, TDI and measurements agree by construction. No CFD: jets are cores with
 * radial profiles, spreading and turbulence; regurgitant jets exist only when the case defines them.
 */
export interface FlowFieldParams {
  /** The blood boundary of the anatomy displayed at this phase, in unswung flow coordinates. */
  atrialBloodAt?: (pose: HeartPose) => (x: number, y: number, z: number) => boolean;
  /** LVOT/LV cavity blood boundary at this phase (unswung heart frame), for AR Coandă registration. */
  lvBloodAt?: (pose: HeartPose) => (x: number, y: number, z: number) => boolean;
  /** Right atrial blood boundary at this phase (unswung heart frame), for TR IAS/wall Coandă registration. */
  raBloodAt?: (pose: HeartPose) => (x: number, y: number, z: number) => boolean;
  /** Snapshot belonging to the same immutable beat as the other derived flow parameters. */
  flowPeaks: FlowPeaks;
  /**
   * Peaks of the nominal (expiration-hold) beat, set only when this beat's tables differ from it (free breathing, chained
   * AF beats). The pulmonary and caval venous D waves are read against them, so they carry the beat's own inflow: its
   * respiratory factor on mitral and tricuspid E (decision 108), which their own peaks cancelled.
   */
  venousReferencePeaks?: FlowPeaks;
  heart: HeartModel;
  thorax: ThoraxModel;
  lvotAreaCm2: number;
  /** Annulus radius (cm): the outflow tract widens to it over its last LVOT_TAPER_CM (decision 161). */
  avR: number;
  avAreaCm2: number;
  mvAreaCm2: number;
  tvAreaCm2: number;
  rvotAreaCm2: number;
  trVmaxMps: number | null;
  paspMmHg: number;
  rapMmHg: number;
  turbulence: Record<string, number>;
  enabled: Record<string, boolean>;
  avAxis: { x: number; y: number; z: number };
  avBend: { x: number; y: number; z: number };
  avCenter: { x: number; y: number; z: number };
  mvCenter: { x: number; y: number; z: number };
  mvR: number;
  tvCenter: { x: number; y: number; z: number };
  tvR: number;
  rvotA: { x: number; y: number; z: number };
  rvotB: { x: number; y: number; z: number };
  /** Maximum regurgitant areas (cm²) and the MR jet direction (rad, 0 = along the LV axis into the LA). */
  mrEroCm2: number;
  /** Reference slit area per unit annular radius of a billowing scallop (cm). */
  mrProlapseGapCm?: number;
  mrJetDirRad: number;
  arEroCm2: number;
  /** Optional AR jet eccentricity angle (rad; 0 = central/AML-curved, + = IVS-directed, − = AML-directed). */
  arJetDirRad?: number;
  arMomentumRadiusCm: number;
  trEroCm2: number | null;
  /** Optional TR jet eccentricity angle (rad; 0 = functional IAS-curved, + = IAS-eccentric, − = lateral-wall). */
  trJetDirRad?: number;
  /** Dynamic/subaortic LVOT obstruction: maximal area reduction fraction and its onset (fraction of ejection). */
  lvotObstruction: { fMax: number; dynamic: boolean } | null;
  /** Pulmonary venous flow: the four ostia (heart frame at ED) and the S/D/Ar peak velocities (m/s). */
  pulmonaryVeins: {
    laCenter: { x: number; y: number; z: number };
    laR: { x: number; y: number; z: number };
    /** Atrial reservoir scale (the veins ride on the atrial surface as it breathes). */
    laReservoir: number;
    sMps: number;
    dMps: number;
    arMps: number;
    arMinusAS: number;
    mrPeakMlps: number;
  };
  /** Colour M-mode flow propagation velocity (cm/s) the conventional slope reads, and the filling-wave speed that gives it. */
  inflowPropagationCmps: number;
  inflowWaveCmps: number;
  /** Adaptive phase-duration cap for late-cycle distal inflow dissipation (preserves the 4 cm Vp horizon). */
  inflowTailFadeCapPhase?: number;
}

export function buildFlowParams(
  c: CaseDefinition,
  heart: HeartModel,
  tables: BeatTables,
  thorax: ThoraxModel,
): FlowFieldParams {
  const A = heartAnchors(heart);
  const arEroCm2 = c.hemodynamics.regurgitation.ar?.eroaCm2 ?? 0;
  const turbulence: Record<string, number> = {};
  const enabled: Record<string, boolean> = {};
  for (const fp of c.flowPrimitives) {
    turbulence[fp.site] = fp.turbulence;
    enabled[fp.site] = fp.enabled;
  }
  const tr = c.hemodynamics.trPresent ? tables.regurgitation.trVmaxMps : null;
  const eccentric = Math.abs(c.hemodynamics.regurgitation.mr?.jetDirectionDeg ?? 0) > 10;
  const atrialBloodAt = eccentric ? (pose: HeartPose) => {
    const q = makeSample();
    return (x: number, y: number, z: number) => {
      const hit = classifyHeart(heart, pose, x + pose.swingX, y, z, q);
      return hit && q.structure === Structure.LaCavity;
    };
  } : undefined;
  const lvBloodAt = arEroCm2 > 0 ? (pose: HeartPose) => {
    const q = makeSample();
    return (x: number, y: number, z: number) => {
      const hit = classifyHeart(heart, pose, x + pose.swingX, y, z, q);
      // Treat the mobile mitral leaflets & chordae as interior LV cavity when locating the true
      // LVOT/IVS and posterior endocardial walls so an open AML never mimics the posterior wall.
      return hit && (
        q.structure === Structure.LvCavity ||
        q.structure === Structure.Lvot ||
        q.structure === Structure.MitralAnterior ||
        q.structure === Structure.MitralPosterior ||
        q.structure === Structure.Chordae
      );
    };
  } : undefined;
  const trEroCm2 = c.hemodynamics.regurgitation.tr?.eroaCm2 ?? null;
  const raBloodAt = (trEroCm2 ?? 0) > 0 ? (pose: HeartPose) => {
    const q = makeSample();
    return (x: number, y: number, z: number) => {
      const hit = classifyHeart(heart, pose, x + pose.swingX, y, z, q);
      return hit && q.structure === Structure.RaCavity;
    };
  } : undefined;
  const inflowPropagationCmps = flowPropagationCmps(c);
  const inflowWaveCmps = solveInflowWave(
    tables,
    c.physiology.mapseCm,
    heart.lv.lengthCm,
    tables.mvEffectiveAreaCm2,
    inflowPropagationCmps,
  );
  const inflowTailFadeCap = inflowTailFadeCapPhase(
    tables,
    c.physiology.mapseCm,
    heart.lv.lengthCm,
    tables.mvEffectiveAreaCm2,
    inflowWaveCmps,
  );
  // All timing patterns recruit at most the declared area. The instantaneous
  // neck and the proximal shell still use the beat's actual flow and speed.
  const mr = c.hemodynamics.regurgitation.mr;
  const mrEroCm2 = mr?.eroaCm2 ?? 0;
  // Approximate P2 by one third of the posterior annular semicircle.
  // Only the initial slit remains constrained over that leaflet arc.
  const p2ArcCm = Math.PI * A.mvR / 3;
  // In a patent, mobile root the emerging streamline turns slightly ahead
  // of the collar. Keep the annular centre and azimuth fixed. The correction
  // is <0.4°. A stenotic neck, regurgitant opening or SAM conduit fixes
  // the streamline to the anatomical axis instead.
  const lvotObstruction = caseLvotObstruction(c, tables);
  const patent = !lvotObstruction && c.hemodynamics.avEffectiveAreaCm2 >= 2 && arEroCm2 === 0;
  const lead = patent ? 0.02 * Math.hypot(A.avBend.x, A.avBend.y, A.avBend.z) : 0;
  return {
    atrialBloodAt,
    lvBloodAt,
    raBloodAt,
    flowPeaks: measureFlowPeaks(tables),
    heart,
    thorax,
    lvotAreaCm2: caseOutflow(c).lvotAreaCm2,
    avR: A.avR,
    avAreaCm2: c.hemodynamics.avEffectiveAreaCm2,
    mvAreaCm2: tables.mvEffectiveAreaCm2,
    tvAreaCm2: tables.tvEffectiveAreaCm2,
    rvotAreaCm2: Math.PI * A.rvotR * A.rvotR,
    trVmaxMps: tr,
    paspMmHg: c.hemodynamics.paspMmHg,
    rapMmHg: c.hemodynamics.rapMmHg,
    turbulence,
    enabled,
    avAxis: lead ? normalize({ ...A.avAxis, z: A.avAxis.z + lead }) : A.avAxis,
    avBend: A.avBend,
    avCenter: A.avCenter,
    mvCenter: A.mvCenter,
    mvR: A.mvR,
    tvCenter: A.tvCenter,
    tvR: A.tvR,
    rvotA: A.rvotA,
    rvotB: A.rvotB,
    mrEroCm2,
    mrProlapseGapCm: mr?.timing === 'late-systolic' ? PROLAPSE_SLIT_FRACTION * mrEroCm2 / p2ArcCm : undefined,
    mrJetDirRad: ((c.hemodynamics.regurgitation.mr?.jetDirectionDeg ?? 0) * Math.PI) / 180,
    arEroCm2,
    arJetDirRad: ((c.hemodynamics.regurgitation.ar?.jetDirectionDeg ?? 0) * Math.PI) / 180,
    arMomentumRadiusCm: jetMomentumRadius(AR_NECK_SCALE * Math.sqrt(arEroCm2 / Math.PI)),
    trEroCm2,
    trJetDirRad: ((c.hemodynamics.regurgitation.tr?.jetDirectionDeg ?? 0) * Math.PI) / 180,
    lvotObstruction,
    pulmonaryVeins: {
      laCenter: A.laCenter,
      laR: A.laR,
      laReservoir: A.laReservoir,
      mrPeakMlps: mrEroCm2 > 0 ? tables.mrFlowMlps.reduce((peak, q) => Math.max(peak, q), 0) : 0,
      ...pulmonaryVeinPeaks(c),
    },
    inflowPropagationCmps,
    inflowWaveCmps,
    inflowTailFadeCapPhase: inflowTailFadeCap,
  };
}

/** Bitmask flags governing which hemodynamic flow primitives may occupy each anatomical blood structure. */
export const FLOW_MASK_AORTA_NET = 1 << 0;
export const FLOW_MASK_LVOT_AV = 1 << 1;
export const FLOW_MASK_MITRAL_IN = 1 << 2;
export const FLOW_MASK_MR_JET = 1 << 3;
export const FLOW_MASK_MR_PISA = 1 << 4;
export const FLOW_MASK_AR_JET = 1 << 5;
export const FLOW_MASK_AR_PISA = 1 << 6;
export const FLOW_MASK_PV = 1 << 7;
export const FLOW_MASK_TRICUSPID_IN = 1 << 8;
export const FLOW_MASK_RVOT_PA = 1 << 9;
export const FLOW_MASK_TR_JET = 1 << 10;
export const FLOW_MASK_TR_PISA = 1 << 11;
export const FLOW_MASK_SYS_VEINS = 1 << 12;
export const FLOW_MASK_ALL = 0xffff;

const STRUCTURE_FLOW_MASK = new Uint16Array(64).fill(FLOW_MASK_ALL);
// Left ventricle & outflow
STRUCTURE_FLOW_MASK[Structure.LvCavity] =
  FLOW_MASK_MITRAL_IN | FLOW_MASK_LVOT_AV | FLOW_MASK_MR_PISA | FLOW_MASK_AR_JET;
STRUCTURE_FLOW_MASK[Structure.Lvot] =
  FLOW_MASK_MITRAL_IN | FLOW_MASK_LVOT_AV | FLOW_MASK_MR_PISA | FLOW_MASK_AR_JET;
// Aortic root & arterial tree
// The receiving side of the cusp tips includes sinus blood above the basal ring.
STRUCTURE_FLOW_MASK[Structure.AorticRoot] =
  FLOW_MASK_AORTA_NET | FLOW_MASK_LVOT_AV | FLOW_MASK_AR_PISA | FLOW_MASK_AR_JET;
STRUCTURE_FLOW_MASK[Structure.AscendingAorta] =
  FLOW_MASK_AORTA_NET | FLOW_MASK_LVOT_AV | FLOW_MASK_AR_PISA;
STRUCTURE_FLOW_MASK[Structure.AorticArch] = FLOW_MASK_AORTA_NET;
STRUCTURE_FLOW_MASK[Structure.BrachiocephalicArtery] = FLOW_MASK_AORTA_NET;
STRUCTURE_FLOW_MASK[Structure.LeftCommonCarotid] = FLOW_MASK_AORTA_NET;
STRUCTURE_FLOW_MASK[Structure.LeftSubclavian] = FLOW_MASK_AORTA_NET;
STRUCTURE_FLOW_MASK[Structure.DescendingAorta] = FLOW_MASK_AORTA_NET;
// Left atrium & pulmonary veins
STRUCTURE_FLOW_MASK[Structure.LaCavity] = FLOW_MASK_MITRAL_IN | FLOW_MASK_MR_JET | FLOW_MASK_PV;
STRUCTURE_FLOW_MASK[Structure.LaAppendage] = FLOW_MASK_MITRAL_IN | FLOW_MASK_MR_JET | FLOW_MASK_PV;
STRUCTURE_FLOW_MASK[Structure.PulmonaryVein] = FLOW_MASK_PV;
// Right ventricle, outflow & pulmonary artery
STRUCTURE_FLOW_MASK[Structure.RvCavity] =
  FLOW_MASK_TRICUSPID_IN | FLOW_MASK_RVOT_PA | FLOW_MASK_TR_PISA;
STRUCTURE_FLOW_MASK[Structure.Rvot] =
  FLOW_MASK_TRICUSPID_IN | FLOW_MASK_RVOT_PA | FLOW_MASK_TR_PISA;
STRUCTURE_FLOW_MASK[Structure.PulmonaryArtery] = FLOW_MASK_RVOT_PA;
// Right atrium & systemic veins
STRUCTURE_FLOW_MASK[Structure.RaCavity] =
  FLOW_MASK_TRICUSPID_IN | FLOW_MASK_TR_JET | FLOW_MASK_SYS_VEINS;
STRUCTURE_FLOW_MASK[Structure.RaAppendage] =
  FLOW_MASK_TRICUSPID_IN | FLOW_MASK_TR_JET | FLOW_MASK_SYS_VEINS;
STRUCTURE_FLOW_MASK[Structure.Svc] = FLOW_MASK_SYS_VEINS;
STRUCTURE_FLOW_MASK[Structure.Ivc] = FLOW_MASK_SYS_VEINS;
STRUCTURE_FLOW_MASK[Structure.HepaticVein] = FLOW_MASK_SYS_VEINS;
STRUCTURE_FLOW_MASK[Structure.CoronarySinus] = FLOW_MASK_SYS_VEINS;

/** Return the allowed flow-primitive mask for an anatomical structure (non-blood/unknown -> all). */
export function flowMaskForStructure(structure?: number): number {
  if (structure === undefined || structure < 0 || structure >= STRUCTURE_FLOW_MASK.length) {
    return FLOW_MASK_ALL;
  }
  return STRUCTURE_FLOW_MASK[structure]!;
}

/** Reusable scratch sample for aortic-network blending (zero per-sample allocation). */
const AORTA_TMP: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };

/**
 * Systolic TR regurgitant orifice x-coordinate (unswung heart frame): tracks the closed tricuspid
 * valve centre (`hp.valves.tv.cx`) when significant TR is present, falling back to `p.tvCenter.x`
 * when absent or for trace TR (preserving trace CW core alignment).
 */
export function trRegurgitantOriginX(p: FlowFieldParams, hp: HeartPose): number {
  const trEro = p.trEroCm2 ?? 0;
  return trEro > 0 && hp.valves?.tv ? hp.valves.tv.cx : p.tvCenter.x;
}

/**
 * Unswung heart-frame origin `(x, y, z)` and annular plane `annZ` of the systolic tricuspid regurgitant
 * orifice (and RV PISA hemisphere).
 */
export function trRegurgitantOrigin(
  p: FlowFieldParams,
  hp: HeartPose,
): { x: number; y: number; z: number; annZ: number } {
  const annZ = p.tvCenter.z + hp.tvZ;
  const tv = hp.valves?.tv;
  // Lock the systolic TR vena contracta and RV PISA hemisphere directly onto the 2D tricuspid
  // coaptation tip (`zones[0].prof[7]`, 0.30 cm normal -> ~0.84 cm in severe PH apical tenting).
  const tentZ =
    (p.trEroCm2 ?? 0) > 0 && tv && tv.closed > 0.5 && tv.zones.length > 0
      ? (tv.zones[0]!.prof[7] ?? 0.3)
      : 0.3;
  return {
    x: trRegurgitantOriginX(p, hp),
    y: p.tvCenter.y,
    z: annZ + tentZ,
    annZ,
  };
}

/**
 * Sample systolic TR jet (vena contracta neck + septal-curving RA jet) and 3D hemispheric RV PISA
 * at unswung heart-frame point (x, y, z). Shared by `sampleFlow` and `colorFieldDriver.ts`
 * (`integrateTrElevationSlice`) so on-plane and elevational-slice TR evaluation stay 1:1 identical.
 */
export function sampleTrFlow(
  p: FlowFieldParams,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  x: number,
  y: number,
  z: number,
  out: FlowSample,
  mask = FLOW_MASK_ALL,
  structure?: number,
  vmaxOverride?: number,
): void {
  let allowTrJet = (mask & FLOW_MASK_TR_JET) !== 0;
  let allowTrPisa = (mask & FLOW_MASK_TR_PISA) !== 0;
  if (!(allowTrJet || allowTrPisa) || p.enabled['tr-jet'] === false || !p.trVmaxMps) return;
  const vmax = vmaxOverride ?? sampleTable(tables.trVelocityMps, phase);
  if (!(vmax > 0.02 * p.trVmaxMps)) return;
  // A TR without a regurgitant EROA (undeclared, or declared at 0) is trivial at any PASP: pressure raises its
  // velocity, not its orifice. It stays compact right behind coaptation, so it never paints false mid-RA pathology
  // or a dense CW core, while keeping the full CW peak velocity across the beam slice (PASP still reads right). The
  // spectral sampler sizes the same trace core (0.16 cm).
  const trEro = p.trEroCm2 ?? 0;
  const isTraceTr = trEro <= 0;
  const { x: ox, y: oy, z: oz, annZ } = trRegurgitantOrigin(p, hp);
  const dx = x - ox;
  const dy = y - oy;
  const dz = z - oz;
  // Mirror MR coaptation pocket: closed TV leaflets tent apically into blood labeled RvCavity,
  // so allow both sides of the orifice inside the immediate TV tenting pocket for significant TR.
  if (
    !isTraceTr &&
    (structure === Structure.RvCavity || structure === Structure.RaCavity) &&
    Math.abs(dz) < 1.1 &&
    Math.hypot(dx, dy) < Math.max(0.75, p.tvR * 0.55)
  ) {
    allowTrJet = true;
    allowTrPisa = true;
  }
  const dzj = -dz; // + into RA, − into RV
  const rVc = isTraceTr ? 0.16 : Math.sqrt(trEro / Math.PI);
  const r0 = rVc * 1.1;
  // Functional TR in a dilated annulus entrains atrial blood preferentially
  // across the septal-to-lateral span. Keep trace jets and the neck compact.
  const dilated = smoothstep(0.15, 0.3, trEro) * smoothstep(1.6, 2.2, p.tvR);
  // In functional TR apical tenting moves the orifice into the ventricle.
  // Preserve the distal reach measured from the annulus in a dilated RA.
  const tent = dilated * Math.max(0, oz - annZ - 0.3);
  const maxReach = isTraceTr ? 1.6 : 5.0 + tent;
  const fadeStart = isTraceTr ? 0.7 : 3.8 + 0.6 * tent;

  if (dzj >= 0 && dzj < maxReach && allowTrJet) {
    // Proximal vena contracta (dzj <= 0.45 cm) stays straight along −z so VC & CW Vmax stay exact;
    // mid-to-distal RA jet curves smoothly toward the IAS (+x) and attaches tangentially to the
    // measured RA endocardial wall (or lateral wall when trJetDirRad < 0) without leaking out of RA.
    const spread = dilated * smoothstep(0.95, 2.65, dzj);
    const coanda = evalTrCoanda(p, hp, ox, oy, oz, dzj, trEro, TR_COANDA_TMP, tent);
    const centerX = coanda.centerX;
    const sheet = spread * (1 - 0.22 * smoothstep(3.2, maxReach, dzj));
    // Asymmetric wall-hugging cross-section: broader along the IAS-facing flank while keeping
    // the lateral RA free wall visibly more open than a symmetric cone.
    const onWallSide = coanda.wallSide !== 0 && (x - centerX) * coanda.wallSide >= 0;
    const lateral = 1 + (onWallSide ? 1.2 : 1.06) * sheet;
    const anterior = 1 + 0.25 * dilated * smoothstep(1.4, 2.8, dzj);
    const rhoJet = Math.hypot((x - centerX) / lateral, dy / anterior);
    const expandAlong = isTraceTr ? dzj : Math.max(0, dzj - 0.35);
    const spreadSlope = isTraceTr
      ? 0.16
      : 0.32 * (1 - 0.055 * Math.min(4, expandAlong));
    const Rj = (isTraceTr ? r0 : rVc) + expandAlong * spreadSlope;
    // Shear-layer eddy modulation on significant TR strictly past dzj > 0.50 cm so VC neck & CW peak stay exact
    const shearRamp = isTraceTr ? 0 : smoothstep(0.5, 1.4, dzj);
    const distalPinch = isTraceTr ? 1 : 1 - 0.07 * smoothstep(3.2, maxReach, dzj);
    let phi = 0;
    let rHalf = 0.84 * Rj * distalPinch;
    if (shearRamp > 0) {
      phi = rhoJet > 1e-5 ? Math.atan2(dy / anterior, (x - centerX) / lateral) : 0;
      // Shorter helical rolls on the flanks of the developed, flattened
      // jet. Both modes have zero circumferential mean and repeat each beat.
      const roll = 0.08 * Math.sin(8.4 * dzj - 6 * Math.PI * phase + 3 * phi)
        + 0.045 * Math.cos(13.6 * dzj - 10 * Math.PI * phase - 5 * phi);
      rHalf *= 1 + shearRamp * (0.16 * jetRadiusEddy(dzj, phase, phi) + sheet * roll);
    }
    const centreDecay = freeJetCentreline(dzj, 2 * rVc) / Math.sqrt(lateral * anterior);
    const centreSpeed = vmax * centreDecay * fadeOut(dzj, fadeStart, maxReach);
    let vBase = 0;
    let v = 0;
    let prof = 0;
    let slopeX = coanda.slopeX;

    if (rhoJet < jetReach(rHalf, expandAlong, FAST_JET_SHEAR)) {
      const rhoNorm = rhoJet / Math.max(0.08, rHalf);
      prof = jetProfile(rhoJet, rHalf, expandAlong, FAST_JET_SHEAR);
      // Parabolic rounded distal plume taper (eliminates flat horizontal cutoff on deep RA TR jets)
      const rPar = Math.min(1, rhoNorm);
      const alongEff = isTraceTr ? dzj : dzj + (0.5 + 0.18 * dilated) * shearRamp * rPar * rPar;
      const decay = centreDecay * fadeOut(alongEff, fadeStart, maxReach);
      vBase = vmax * prof * decay;
      v = vBase;
      if (vBase > 1e-4 && shearRamp > 0 && rhoNorm > 0.05) {
        const offCore = smoothstep(0.05, 0.35, rhoNorm);
        const shearLayer = smoothstep(0.92, 0.55, prof);
        if (shearLayer > 0) {
          const eddyV = jetVelocityEddy(dzj, phase, phi, rhoNorm);
          const mod =
            1 + 0.2 * shearRamp * offCore * shearLayer * (0.3 + 0.7 * Math.min(1, rhoNorm)) * eddyV;
          v = Math.min(centreSpeed, vBase * mod);
        }
      }
    }

    // Boundary-registered IAS / RA-wall Glauert Coandă sheet: as moderate-severe or eccentric TR
    // approaches the measured IAS (or lateral) endocardium in mid-to-distal RA, flow attaches smoothly
    // along the wall contour (strictly inside dWall >= 0 so color never bleeds outside RaCavity).
    if (!isTraceTr && coanda.hasWall && coanda.wallSide !== 0 && dzj > 1.75) {
      const dWall = coanda.wallSide > 0 ? coanda.wallX - x : x - coanda.wallX;
      if (dWall >= 0 && dWall < 1.55) {
        const approach = Math.max(
          coanda.wallAttach,
          smoothstep(2.15, 0.55, Math.abs(coanda.wallX - centerX)) * smoothstep(1.75, 2.65, dzj),
        );
        if (approach > 0.02) {
          const sWall = Math.max(0, dzj - 2.0);
          const dc = 0.28 + 0.025 * sWall;
          const deltaW = 0.60 + 0.09 * sWall;
          const bY = Math.max(0.70, Rj * anterior);
          const fn = Math.exp(-((dWall - dc) * (dWall - dc)) / (deltaW * deltaW));
          const fl = Math.exp(-(dy * dy) / (bY * bY));
          // Glauert wall confinement along the IAS delays distal dilution relative to a free jet
          const wallFade = fadeOut(dzj, fadeStart + 0.55, maxReach + 0.45);
          const vWall =
            vmax *
            freeJetCentreline(dzj, 2 * rVc) *
            approach *
            0.78 *
            Math.sqrt(1.6 / (sWall + 1.6)) *
            fn *
            fl *
            smoothstep(1.75, 2.45, dzj) *
            wallFade;
          if (vWall > 0.04) {
            const share = Math.max(
              smoothstep(0.5, 1.0, vWall / Math.max(0.04, v)),
              smoothstep(0.14, 0.78, fn * fl * approach),
            );
            slopeX = slopeX + share * (coanda.wallSlope - slopeX);
            if (vWall > v) {
              v = vWall;
              vBase = Math.max(vBase, vWall);
              prof = Math.max(prof, fn * fl);
            }
          }
        }
      }
    }

    if (vBase > 1e-4) {
      const tLen = Math.hypot(slopeX, 1) || 1;
      const tx = slopeX / tLen;
      const tz = -1 / tLen;
      out.vx += tx * v;
      out.vz += tz * v;
      const neckBlend = isTraceTr ? 1 : smoothstep(0.15, 0.7, dzj);
      const trTurb = isTraceTr ? 0.16 : (p.turbulence['tr-jet'] ?? 0.32);
      const baseTurb = trTurb * (0.4 + 0.6 * neckBlend);
      const rawDisp =
        baseTurb +
        (isTraceTr ? 0.08 : 0.24 * neckBlend) *
          Math.min(1, rhoJet / Math.max(0.08, Rj)) * smoothstep(0, 0.25, prof);
      // Keep the ventricular-side leaflet tenting pocket (RvCavity) laminar inside the vena contracta
      // before post-orifice turbulent mixing erupts in the RA receiving chamber.
      const disp = structure === Structure.RvCavity ? Math.min(rawDisp, 0.08) : rawDisp;
      out.dispersion = Math.max(out.dispersion, disp);
      // Developing shear-layer + 3D core turbulent spectral broadening in RA receiving chamber (breaks axial zebra banding)
      if (!isTraceTr && structure !== Structure.RvCavity) {
        const diameter = 2 * rVc;
        const shear = smoothstep(0, 2 * diameter, expandAlong);
        if (shear > 0 && trTurb > 0) {
          const variance = Math.min(1, 2 * trTurb) * shear * vBase * Math.max(0, centreSpeed - vBase);
          const correlatedShare = smoothstep(0, trTurb * centreSpeed, vBase);
          const coreTurb = 0.24 * trTurb * shear * vBase;
          out.mixingWidthMps = Math.max(
            out.mixingWidthMps ?? 0,
            Math.sqrt(variance * correlatedShare + coreTurb * coreTurb),
          );
        }
      }
      out.present = 1;
    }
  } else if (dz > 0 && allowTrPisa && !isTraceTr) {
    // True 3D hemispheric TR PISA on the RV side: v(d) = Q_TR / (2·π·d²·100), radial vectors toward orifice
    const d = Math.hypot(dx, dy, dz);
    const qTr = vmax * 100 * trEro;
    const rShell30 = Math.sqrt(qTr / (2 * Math.PI * 30));
    const rMax = Math.min(2.4, Math.max(1.6, rShell30 * 1.9));
    if (d < rMax) {
      const vHemisphere = qTr / (2 * Math.PI * d * d * 100);
      const rhoAnn = Math.hypot(dx, dy);
      const hemiWeight = convergenceWeight(rhoAnn, dz, r0, 0.12, 0.38);
      // The point sink must turn into an axial stream through the whole VC
      // disk, including its rim. Beyond the disk diagonal the unmodified
      // hemisphere obeys Q/(2πd²). The elevation sampler uses the same bound.
      const radial = 1 - fadeOut(dz, 0, rVc) * fadeOut(d, rVc, Math.SQRT2 * rVc);
      const neck = radial < 1 ? jetProfile(rhoAnn, 0.84 * rVc, 0, FAST_JET_SHEAR) : 0;
      const v = (radial * Math.min(vmax, vHemisphere) * hemiWeight + (1 - radial) * vmax * neck) *
        fadeOut(d, rMax * 0.78, rMax);
      if (v > 0.03) {
        const toward = dz * radial + d * (1 - radial);
        const speed = v / (radial === 1 ? d : Math.hypot(rhoAnn * radial, toward));
        out.vx -= dx * radial * speed;
        out.vy -= dy * radial * speed;
        out.vz -= toward * speed;
        out.dispersion = Math.max(out.dispersion, 0.06);
        out.present = 1;
      }
    }
  }
}

/** Sample the flow field at heart-frame point (x,y,z) for the given phase, gated to `structure` when known. */
export function sampleFlow(
  p: FlowFieldParams,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  x0: number,
  y: number,
  z: number,
  out: FlowSample,
  structure?: number,
  ray?: DiastolicRay,
): void {
  if (ray) {
    ray.mitral = 0;
    ray.aorticRegurgitation = 0;
    ray.arSpeed = 0;
  }
  out.vx = 0;
  out.vy = 0;
  out.vz = 0;
  out.dispersion = 0;
  out.mixingWidthMps = 0;
  out.present = 0;
  const mask = flowMaskForStructure(structure);
  const aortaEnabled = p.enabled['lvot'] !== false || p.enabled['aortic-valve'] !== false;
  const allowAortaNet = (mask & FLOW_MASK_AORTA_NET) !== 0;
  const allowLvotAv = (mask & FLOW_MASK_LVOT_AV) !== 0;
  // The vessel geometry is already in the moving heart frame, including swing.
  const inAorta = allowAortaNet && sampleAorticNetwork(
    p.heart, p.thorax, tables, hp, phase, x0, y, z, AORTA_TMP,
  );
  if (inAorta && !aortaEnabled) return;

  // All intracardiac chambers and valves live in the un-swung heart frame (`classifyChambers`: x = x0 - hp.swingX).
  const x = x0 - hp.swingX;
  const qao = sampleTable(tables.aorticFlowMlps, phase);
  const zAnn = hp.zAnn;

  // ---- LVOT → aortic valve → ascending aorta (unified with aortic network across the STJ) ----
  const ax = p.avAxis;
  const cz = p.avCenter.z + zAnn * ROOT_EXCURSION;
  const dxAv = x - p.avCenter.x,
    dyAv = y - p.avCenter.y,
    dzAv = z - cz;
  const tAv = dxAv * ax.x + dyAv * ax.y + dzAv * ax.z;
  const hasStenoticJet = p.avAreaCm2 < 2.0 || p.lvotObstruction !== null;

  // Far downstream in the arch / descending aorta / branches: pure mass-conserving aortic network.
  if (inAorta && (!allowLvotAv || tAv >= (hasStenoticJet ? 5.5 : 3.2) || qao <= 1)) {
    out.vx = AORTA_TMP.vx;
    out.vy = AORTA_TMP.vy;
    out.vz = AORTA_TMP.vz;
    out.dispersion = AORTA_TMP.dispersion;
    out.present = AORTA_TMP.present;
    // The network supplies bulk runoff. Resolve local regurgitant flow when the
    // sampled part of the root also contains the leaking valve.
    if (p.arEroCm2 > 0 && qao <= 1 && (mask & FLOW_MASK_AR_PISA) !== 0)
      sampleRegurgitantJets(p, tables, hp, phase, x, y, z, out, mask & (FLOW_MASK_AR_JET | FLOW_MASK_AR_PISA), ray);
    return;
  }

  // ---- Mitral inflow: from the LA through the annulus into the LV toward the apex ----
  const zrMv = z - zAnn; // distance beyond the annulus into the LV
  if (
    !inAorta &&
    (mask & FLOW_MASK_MITRAL_IN) !== 0 &&
    p.enabled['mitral-inflow'] !== false &&
    zrMv > -FUNNEL_FADE_TO_CM &&
    zrMv < hp.lengthNow - 0.2
  ) {
    // Centre atrial convergence and the receiving jet on the same anteriorly
    // displaced opening under the rheumatic dome, including across the annulus.
    const msDomeShiftY = p.mvAreaCm2 < 2.2 ? 0.38 * smoothstep(2.2, 1.3, p.mvAreaCm2) : 0;
    inflowJet(
      tables,
      ray ? tables.mitralSpectralMlps : tables.mitralFlowMlps,
      phase,
      p.inflowWaveCmps,
      x - p.mvCenter.x,
      y - (p.mvCenter.y + msDomeShiftY),
      zrMv,
      p.mvR * 1.05,
      p.mvAreaCm2,
      (zr) => inflowAxial(zr, hp.lengthNow, p.mvAreaCm2 < 2.2),
      p.turbulence['mitral-inflow'] ?? 0.04,
      out,
      p.inflowTailFadeCapPhase,
    );
    // Central leaflet-tip return, before adding the cavity vortex or regurgitation.
    // In this part of the inflow jet the vector is longitudinal in the heart frame.
    if (ray && zrMv >= 0.35 && zrMv <= INFLOW_CORE_CM && Math.abs(ray.dz) >= Math.cos(Math.PI / 9)) {
      const radialSq = (x - p.mvCenter.x) ** 2 + (y - p.mvCenter.y - msDomeShiftY) ** 2;
      if (radialSq <= 0.85 ** 2 * p.mvAreaCm2 / Math.PI) ray.mitral = -out.vz * ray.dz;
    }
    if (
      zrMv > 0.1 &&
      (structure === undefined || structure === Structure.LvCavity || structure === Structure.Lvot)
    ) {
      sampleLvDiastolicVortex(
        tables,
        phase,
        x,
        y,
        z,
        zAnn,
        hp.lengthNow,
        p.mvCenter,
        p.avCenter,
        p.avAxis,
        p.heart.physiology.ePeakMps,
        p.heart.physiology.ePrimeSeptalCmps,
        out,
        p.mvAreaCm2,
        p.heart.physiology.aPeakMps,
        p.lvotAreaCm2,
      );
    }
  }

  // ---- LVOT → aortic valve → proximal ascending aorta ----
  if (aortaEnabled && allowLvotAv && qao > 1) {
    const bend = rootBend(tAv);
    let qx = dxAv - ax.x * tAv - p.avBend.x * bend,
      qy = dyAv - ax.y * tAv - p.avBend.y * bend,
      qz = dzAv - ax.z * tAv - p.avBend.z * bend;
    const apexZ = cz - (p.heart.lv.lengthCm - 0.3);
    const entryLength = 3.8;
    const turnStart = p.lvotObstruction?.dynamic ? -1.6 : hasStenoticJet ? -0.8 : -1.25;
    if (tAv < turnStart && tAv > LVOT_ENTRANCE_T - entryLength) {
      // Follow the same bend in space as in velocity. Extending the straight
      // AV axis backwards would put the entrance through the mitral inflow.
      // In SAM preserve the calibrated proximal PW disk at -1.55 cm.
      const turn = smoothstep(turnStart, p.avAreaCm2 < 2 ? -2.4 : -2.85, tAv);
      const apexProjection = p.avCenter.x * ax.x + p.avCenter.y * ax.y + apexZ * ax.z;
      const apexStation = tAv / apexProjection;
      qx += turn * (ax.x * tAv - p.avCenter.x * apexStation);
      qy += turn * (ax.y * tAv - p.avCenter.y * apexStation);
      qz += turn * (ax.z * tAv - apexZ * apexStation);
    }
    const rho = Math.sqrt(qx * qx + qy * qy + qz * qz);
    const rLvot = Math.sqrt(p.lvotAreaCm2 / Math.PI);
    const tmE = tables.timings;
    const uEject =
      (phase * tables.rrS - tmE.ejectionStartS) / (tmE.ejectionEndS - tmE.ejectionStartS);
    const narrowPeak = p.lvotObstruction
      ? lvotNarrowing(p.lvotObstruction.fMax, p.lvotObstruction.dynamic, uEject)
      : 0;
    const narrowAt = (tt: number): number =>
      narrowPeak *
      Math.exp(-((tt - LVOT_OBSTRUCTION_T) ** 2) / (2 * LVOT_OBSTRUCTION_SIGMA_CM ** 2));

    // The incoming apical stream turns onto the aortic axis. A patent outflow
    // tract completes this bend gradually across the valve and proximal root.
    // A dynamic SAM obstruction keeps its own axial conduit (its flux and neck are calibrated on it).
    let fx = ax.x,
      fy = ax.y,
      fz = ax.z;
    const wApex = p.lvotObstruction?.dynamic
      ? 0
      : hasStenoticJet
        ? lvotApexBlend(tAv, rho / rLvot)
        : openTractApexBlend(tAv, rho / rLvot);
    if (wApex > 0) {
      const sl = Math.hypot(p.avCenter.x, p.avCenter.y, apexZ);
      fx += wApex * (p.avCenter.x / sl - ax.x);
      fy += wApex * (p.avCenter.y / sl - ax.y);
      fz += wApex * (apexZ / sl - ax.z);
      const fl = Math.hypot(fx, fy, fz);
      fx /= fl;
      fy /= fl;
      fz /= fl;
    }

    let rootVx = 0,
      rootVy = 0,
      rootVz = 0,
      rootDisp = 0,
      rootMixWidth = 0,
      rootSpeed = 0,
      rootPresent = 0;

    if (tAv < LVOT_ENTRANCE_T) {
      // Smooth anatomically tapered LV → LVOT laminar acceleration corridor: fades naturally into the
      // basal LV without a flat horizontal cutoff in A5C/A3C or a bright blue dome over the MV in A4C.
      const up = LVOT_ENTRANCE_T - tAv;
      if (up < entryLength) {
        // Before SAM contact the subaortic conduit carries forward stroke volume through its
        // own area. Entrance acceleration and post-contact turbulence are local to the neck.
        const dynamic = p.lvotObstruction?.dynamic;
        // Flat run to 1.25 cm below the valve: annular descent carries the valve toward a fixed
        // apical PW gate, which sits ~1.1 cm below it at peak ejection and must still read Q/A.
        const widening = hasStenoticJet ? 0.26 : 0.18;
        const taper = 1 + widening * Math.max(0, up - (dynamic ? 0.75 : 0.45));
        const rUp = rLvot * taper;
        const rHalfUp = 0.78 * rUp;
        if (rho < jetReach(rHalfUp, up * 0.4, SLOW_SHEAR)) {
          const localNarrowing = dynamic ? samAreaLossAt(narrowPeak, tAv) : narrowAt(LVOT_ENTRANCE_T);
          const vEntrance = qao / (p.lvotAreaCm2 * (1 - localNarrowing)) / 100;
          const rNorm = Math.min(1.4, rho / Math.max(0.25, rUp));
          const radialCore = 1 / (1 + 0.72 * rNorm * rNorm);
          const entranceProfile = radialCore * jetProfile(rho, rHalfUp, up * 0.4, SLOW_SHEAR);
          // Normalised blunt profile, with radial integral equal to Q/A and zero speed at the wall.
          const blend = dynamic ? smoothstep(0, 0.35, up) : 0;
          const radius = rUp * Math.sqrt(1 - localNarrowing);
          const proximalProfile = blend ? (7 / 6) * (1 - Math.min(1, rho / radius) ** 12) : 0;
          const fadeStart = 1.1;
          const v = (vEntrance / (taper * taper)) *
            (entranceProfile + blend * (proximalProfile - entranceProfile)) *
            fadeOut(up, fadeStart, entryLength);
          if (v > 0.01) {
            // Turn the convergent streamlines parallel as the lumen reaches its flat run.
            const convergence = hasStenoticJet ? 0.32 : widening * smoothstep(0, 0.65, up);
            const inward = rho > 1e-4 ? (convergence * Math.min(1, rho / rUp)) / taper : 0;
            const invRho = rho > 1e-4 ? 1 / rho : 0;
            const dirX = fx - qx * invRho * inward;
            const dirY = fy - qy * invRho * inward;
            const dirZ = fz - qz * invRho * inward;
            const dirL = Math.hypot(dirX, dirY, dirZ) || 1;
            rootVx = (dirX / dirL) * v;
            rootVy = (dirY / dirL) * v;
            rootVz = (dirZ / dirL) * v;
            rootSpeed = v;
            rootDisp = dynamic ? 0.05 : (p.turbulence['lvot'] ?? 0.04);
            rootPresent = 1;
          }
        }
      }
    } else if (tAv < 5.5) {
      const isStenotic = p.avAreaCm2 < 2.0;
      const areaAsc = Math.PI * (p.avR * 1.28) * (p.avR * 1.28);
      let area: number;
      let R: number;
      if (tAv < 0.2) {
        const widen = lvotRadiusAt(p.avR, rLvot, Math.min(0, tAv)) / rLvot;
        const narrow = narrowAt(tAv);
        const lvotRNow = rLvot * widen * Math.sqrt(1 - narrow);
        const lvotAreaNow = p.lvotAreaCm2 * widen * widen * (1 - narrow);
        const avOrifR = Math.sqrt(p.avAreaCm2 / Math.PI) * 1.15;
        // Exact lvotAreaCm2 at t <= -0.35 cm (PW LVOT VTI plane at -0.5..-1.1 cm) and exact
        // avAreaCm2 at t >= 0.2 cm (CW/PW AV peak), while smoothly accelerating proximal stenotic
        // LVOT convergence across [-0.35, +0.12] so PLAX Color bridges cleanly into the AV mosaic.
        const uValve = isStenotic
          ? smoothstep(-0.35, 0.12, tAv)
          : smoothstep(-0.35, 0.2, tAv);
        area = lvotAreaNow + (p.avAreaCm2 - lvotAreaNow) * uValve;
        R = lvotRNow + (avOrifR - lvotRNow) * uValve;
      } else if (!isStenotic) {
        // A patent valve retains its effective area through the open tips.
        const avOrifR = Math.sqrt(p.avAreaCm2 / Math.PI) * 1.15;
        const rAsc = p.avR * 1.28;
        // Momentum keeps the emerging stream narrower than the sinus.
        // Recover its cross section gradually through the STJ.
        const uRec = smoothstep(0.8, 2.6, tAv);
        area = p.avAreaCm2 + (areaAsc - p.avAreaCm2) * uRec;
        R = avOrifR + (rAsc - avOrifR) * uRec;
      } else {
        // Stenotic post-valvular turbulent jet: keeps exact vena-contracta avAreaCm2 at t = 0.2..0.95 cm
        // (preserving CW Vmax) while its entraining turbulent plume spreads additively across the sinuses so
        // both PLAX and slightly oblique A5C slices show a rich post-stenotic mosaic jet.
        const avOrifR = Math.sqrt(p.avAreaCm2 / Math.PI) * 1.15;
        const alongSpread = Math.max(0, tAv - 0.35);
        R = Math.min(p.avR * 1.22, avOrifR + alongSpread * 0.44);
        const alongDecay = Math.max(0, tAv - 0.95);
        area = p.avAreaCm2 * (1 + alongDecay * 0.22) * (1 + alongDecay * 0.22);
      }
      const rHalf = (isStenotic && tAv > 0 ? 0.88 : !p.lvotObstruction ? 0.8 : 0.86) * R;
      const sShear = Math.max(0, tAv - (isStenotic ? 0.35 : 0.7));
      const shear = isStenotic ? FAST_JET_SHEAR : SLOW_SHEAR;
      let vJet = 0;
      if (narrowPeak > 0 && tAv > LVOT_OBSTRUCTION_T) {
        const aEff = p.lvotAreaCm2 * (1 - narrowPeak);
        const rEff = Math.sqrt(aEff / Math.PI);
        const along = tAv - LVOT_OBSTRUCTION_T;
        const rHalfJet = 0.86 * rEff * (1 + along * 0.32);
        if (rho < jetReach(rHalfJet, along, FAST_JET_SHEAR))
          vJet =
            (qao / aEff / 100) *
            freeJetCentreline(along, 2 * rEff) *
            jetProfile(rho, rHalfJet, along, FAST_JET_SHEAR) *
            fadeOut(tAv, 3.8, 5.4);
      }
      const reach = rho < jetReach(rHalf, sShear, shear);
      const asSev = isStenotic ? smoothstep(2.0, 0.65, p.avAreaCm2) : 0;
      const samActive = p.lvotObstruction ? smoothstep(0.03, 0.28, narrowPeak) : 0;
      const rSinus = p.avR * 1.72;
      const rSamSinus = p.avR * 1.58;
      const inSinusPlume = isStenotic && tAv > 0.02 && tAv < 5.0 && rho < rSinus;
      const rSamMax = rLvot * 1.15 + (rSamSinus - rLvot * 1.15) * smoothstep(-0.15, 0.35, tAv);
      const inSamPlume =
        samActive > 0.04 && tAv > LVOT_OBSTRUCTION_T - 0.25 && tAv < 2.8 && rho < rSamMax;
      if (reach || vJet > 0 || inSinusPlume || inSamPlume) {
        const v = qao / area / 100;
        // Physiologic radial shear for laminar LVOT/AV (= 1.00 on centerline rho = 0, so PW/CW Vmax is exact)
        const rNorm = Math.min(1.4, rho / Math.max(0.25, R));
        const radialCore =
          isStenotic && tAv > 0
            ? 1
            : 1 / (1 + (p.lvotObstruction ? 0.45 : 0.78) * rNorm * rNorm);
        let profile = reach ? radialCore * jetProfile(rho, rHalf, sShear, shear) : 0;
        if (!hasStenoticJet && tAv < 0.2) {
          // Flatten the incoming profile in the unobstructed muscular
          // conduit. Leave centreline Q/A and the open orifice unchanged.
          const blunt = 1 - Math.min(1, rNorm) ** 8;
          profile += smoothstep(-0.8, -0.55, tAv) * fadeOut(tAv, -0.1, 0.2) * (blunt - profile);
        } else if (!hasStenoticJet && tAv > 0.8) {
          // By the STJ, use the same unit-mean profile as the vessel network.
          // Multiplying the emerging jet's shear by the recovered area loss
          // all the way to the junction underestimates the off-axis flux.
          profile += smoothstep(0.8, 2, tAv) * (aorticVelocityProfile(rNorm) - profile);
        }
        const vTract = v * profile * fadeOut(tAv, 3.8, 5.4);
        // Post-stenotic sinus shear-layer entrainment plume around the narrow vena contracta core
        // (fills both canonical and -4.25° anatomical A5C aortic sinuses with turbulent mosaic while
        // staying strictly slower than the centerline jet so CW Vmax/VTI at rho = 0 remains 100% invariant).
        let vEddy = 0;
        let eddyEnv = 0;
        if (inSinusPlume) {
          eddyEnv =
            smoothstep(0.02, 0.22, tAv) *
            fadeOut(tAv, 3.3, 5.0) *
            (1 - smoothstep(rSinus * 0.84, rSinus, rho));
          const vBaseAs = (qao / areaAsc / 100) * (0.55 + 0.65 * asSev);
          const vJetEntrain = 0.34 * asSev * (qao / p.avAreaCm2 / 100);
          vEddy = Math.max(vBaseAs, vJetEntrain) * eddyEnv;
        }
        // Post-SAM turbulent shear envelope carrying mosaic from the subaortic LVOT across the normal
        // aortic cusps into the proximal sinuses of Valsalva (strictly slower than centerline vJet so
        // CW Vmax/VTI at rho = 0 remains 100% invariant).
        let vSamEddy = 0;
        let samEnv = 0;
        if (inSamPlume) {
          const sinusBlend = smoothstep(-0.1, 0.25, tAv);
          const radialStart = rSamMax * (0.64 + 0.14 * sinusBlend);
          samEnv =
            smoothstep(LVOT_OBSTRUCTION_T - 0.25, LVOT_OBSTRUCTION_T + 0.15, tAv) *
            fadeOut(tAv, 1.5, 2.8) *
            (1 - smoothstep(radialStart, rSamMax, rho));
          const vBaseSam = (qao / p.lvotAreaCm2 / 100) * (0.55 + 0.65 * samActive);
          const vJetScale =
            narrowPeak > 0
              ? 0.34 * samActive * sinusBlend * (qao / (p.lvotAreaCm2 * (1 - narrowPeak)) / 100)
              : 0;
          vSamEddy = Math.max(vBaseSam * samActive, vJetScale) * samEnv;
        }
        const vOut = Math.max(vTract, vJet, vEddy, vSamEddy);
        // Distal LVOT laminar proximal flow convergence beneath a stenotic AV (tAv in [-0.38, 0.14]) or
        // immediately upstream of dynamic SAM-septal contact (tAv in [-1.05, -0.45]); strictly zero on rho = 0.
        let dirX = fx;
        let dirY = fy;
        let dirZ = fz;
        let inward = 0;
        if (asSev > 0 && tAv > -0.38 && tAv < 0.14 && rho > 1e-4) {
          inward = Math.max(
            inward,
            asSev *
              0.46 *
              smoothstep(-0.38, -0.04, tAv) *
              fadeOut(tAv, 0.02, 0.14) *
              Math.min(1, rho / Math.max(0.22, rLvot)),
          );
        }
        if (samActive > 0 && tAv > -1.05 && tAv < LVOT_OBSTRUCTION_T + 0.15 && rho > 1e-4) {
          inward = Math.max(
            inward,
            samActive *
              0.42 *
              smoothstep(-1.05, LVOT_OBSTRUCTION_T - 0.05, tAv) *
              fadeOut(tAv, LVOT_OBSTRUCTION_T, LVOT_OBSTRUCTION_T + 0.15) *
              Math.min(1, rho / Math.max(0.22, rLvot)),
          );
        }
        if (inward > 0) {
          const invRho = 1 / rho;
          const rawX = fx - qx * invRho * inward;
          const rawY = fy - qy * invRho * inward;
          const rawZ = fz - qz * invRho * inward;
          const rawL = Math.hypot(rawX, rawY, rawZ) || 1;
          dirX = rawX / rawL;
          dirY = rawY / rawL;
          dirZ = rawZ / rawL;
        }
        rootVx = dirX * vOut;
        rootVy = dirY * vOut;
        rootVz = dirZ * vOut;
        rootSpeed = vOut;
        // Dynamic SAM obstruction stays laminar in early systole before leaflet-septal contact, then
        // erupts into full subaortic mosaic turbulence right at LVOT_OBSTRUCTION_T (-0.6 cm) in mid-late systole.
        const rawLvotTurb = p.turbulence['lvot'] ?? 0.04;
        const baseLvotDisp = p.lvotObstruction?.dynamic
          ? 0.05 + (rawLvotTurb - 0.05) * samActive * smoothstep(LVOT_OBSTRUCTION_T - 0.2, LVOT_OBSTRUCTION_T + 0.1, tAv)
          : rawLvotTurb;
        const stenotic =
          isStenotic && tAv > 0
            ? Math.min(0.65, (2.0 - p.avAreaCm2) * 0.52)
            : p.lvotObstruction && tAv > LVOT_OBSTRUCTION_T - 0.12
              ? Math.max(
                  0.58 * samActive * smoothstep(LVOT_OBSTRUCTION_T - 0.12, LVOT_OBSTRUCTION_T + 0.18, tAv),
                  vJet > 1.3 ? Math.min(0.68, (vJet - 1.0) * 0.22) : 0,
                )
              : 0;
        const eddyTurb =
          vEddy > vTract && inSinusPlume
            ? (0.46 + 0.28 * asSev) * smoothstep(0.05, 0.3, eddyEnv)
            : vSamEddy > 0 && inSamPlume
              ? 0.74 * samActive * smoothstep(0.05, 0.35, samEnv)
              : 0;
        // Valvular AS turbulence erupts across the stenotic orifice (tAv >= -0.02 cm) while upstream
        // proximal LVOT convergence remains physically laminar; subaortic SAM erupts inside the LVOT (tAv >= -0.6 cm).
        const stenoticGain = isStenotic ? smoothstep(-0.04, 0.08, tAv) : 1;
        rootDisp = Math.max(
          baseLvotDisp +
            stenotic * stenoticGain +
            (isStenotic || samActive > 0.3 ? 0.12 : 0.04) *
              Math.pow(Math.min(1, rho / Math.max(0.25, R)), 4),
          tAv > 0 ? (p.turbulence['aortic-valve'] ?? 0) : 0,
          eddyTurb,
        );
        // Developed 3D turbulent velocity-fluctuation RMS width (m/s) downstream of dynamic SAM
        // subaortic narrowing (tAv > -0.75 cm) or calcific valvular AS (tAv > 0.04 cm): projects
        // isotropically onto cross-beam PLAX Color Doppler (`colorSpectralWidthMps`) so severe
        // subaortic/post-stenotic jets paint authentic turbulent mosaic rather than flat blue
        // laminar flow while leaving proximal LVOT PW (tAv <= -1.2 cm) and CW Vmax 100% invariant.
        if (samActive > 0.04 && tAv > LVOT_OBSTRUCTION_T - 0.18) {
          const samShear =
            smoothstep(LVOT_OBSTRUCTION_T - 0.18, LVOT_OBSTRUCTION_T + 0.22, tAv) *
            fadeOut(tAv, 2.2, 4.2);
          const vSamPeak =
            narrowPeak > 0 ? qao / (p.lvotAreaCm2 * (1 - narrowPeak)) / 100 : vOut;
          const vSamTaper = smoothstep(0.02, 0.25, vOut / Math.max(0.5, vSamPeak));
          rootMixWidth = Math.max(
            rootMixWidth,
            0.34 * samActive * samShear * vSamTaper * Math.max(vOut, 0.55 * vSamPeak),
          );
        }
        if (asSev > 0.05 && tAv > 0.02) {
          const asShear = smoothstep(0.02, 0.38, tAv) * fadeOut(tAv, 3.5, 5.2);
          const vAsPeak = qao / p.avAreaCm2 / 100;
          const vAsTaper = smoothstep(0.02, 0.25, vOut / Math.max(0.5, vAsPeak));
          rootMixWidth = Math.max(
            rootMixWidth,
            0.28 * asSev * asShear * vAsTaper * Math.max(vOut, 0.45 * vAsPeak),
          );
        }
        rootPresent = 1;
      }
    }

    // The moving leaflet sheds a wake before a substantial pressure
    // gradient develops. Bound this unresolved width by the incoming Q/A,
    // independent of the late high-speed core and the proximal PW disk.
    if (rootPresent && p.lvotObstruction?.dynamic && tAv > -1.2 && tAv < 3.5) {
      const incoming = qao / (100 * p.lvotAreaCm2);
      const wake = smoothstep(0.45, 0.75, hp.valves.mitral.samBlend) *
        smoothstep(-1.2, LVOT_ENTRANCE_T, tAv) * fadeOut(tAv, 2.2, 3.5) *
        smoothstep(0.05, 0.45, rootSpeed / incoming);
      rootMixWidth = Math.max(rootMixWidth, 0.62 * incoming * wake);
    }

    if (inAorta) {
      // Smooth cross-fade across the sinotubular junction (t = 1.5..2.8 cm); for stenotic / SAM
      // turbulent jets, take the continuous upper envelope with jetWeight so the plume rides over
      // the laminar ascending-aorta network without a branch cliff at t = 2.0 cm or knife-edge at STJ.
      const wArch = rootPresent ? smoothstep(1.5, 2.8, tAv) : 1;
      const jetWeight =
        hasStenoticJet && rootPresent
          ? Math.max(smoothstep(0.9, 1.8, rootSpeed), smoothstep(0.28, 0.5, rootDisp)) *
            fadeOut(tAv, 3.6, 5.2)
          : 0;
      const rootW = rootPresent ? Math.max(1 - wArch, jetWeight) : 0;
      const archW = 1 - rootW;
      out.vx = rootVx * rootW + AORTA_TMP.vx * archW;
      out.vy = rootVy * rootW + AORTA_TMP.vy * archW;
      out.vz = rootVz * rootW + AORTA_TMP.vz * archW;
      out.dispersion = Math.max(rootDisp * rootW, AORTA_TMP.dispersion);
      if (rootMixWidth > 0 && rootW > 0) {
        out.mixingWidthMps = Math.max(out.mixingWidthMps ?? 0, rootMixWidth * rootW);
      }
      out.present = 1;
      return;
    }

    if (rootPresent) {
      out.vx += rootVx;
      out.vy += rootVy;
      out.vz += rootVz;
      out.dispersion = Math.max(out.dispersion, rootDisp);
      if (rootMixWidth > 0) {
        out.mixingWidthMps = Math.max(out.mixingWidthMps ?? 0, rootMixWidth);
      }
      out.present = 1;
    }
  } else if (inAorta) {
    out.vx = AORTA_TMP.vx;
    out.vy = AORTA_TMP.vy;
    out.vz = AORTA_TMP.vz;
    out.dispersion = AORTA_TMP.dispersion;
    out.present = AORTA_TMP.present;
    return;
  }

  // ---- Tricuspid inflow ----
  const zrTv = z - (p.tvCenter.z + hp.tvZ);
  if (
    (mask & FLOW_MASK_TRICUSPID_IN) !== 0 &&
    p.enabled['tricuspid-inflow'] !== false &&
    zrTv > -FUNNEL_FADE_TO_CM &&
    zrTv < 5
  ) {
    // Tricuspid inflow has no 4 cm LV Vp measurement horizon; cap its late-cycle roll-off on RV diastole directly.
    const tvOpenS = tables.timings.tricuspidOpenS;
    const tvDiastoleS = Number.isFinite(tvOpenS) ? Math.max(0, tables.rrS - tvOpenS) : 0;
    const tvFadeCapPhase =
      tables.rrS > 0 && Number.isFinite(tables.rrS)
        ? Math.min(INFLOW_TAIL_FADE_MAX_S, 0.35 * tvDiastoleS) / tables.rrS
        : 0;
    // The annulus translates medially as it descends. Keep the atrial
    // funnel, filling core and vortex concentric with the moving opening.
    const dxTv = x - hp.valves.tv.cx;
    const dyTv = y - hp.valves.tv.cy;
    inflowJet(
      tables,
      tables.tricuspidFlowMlps,
      phase,
      p.inflowWaveCmps,
      dxTv,
      dyTv,
      zrTv,
      p.tvR * 1.05,
      p.tvAreaCm2,
      (zr) => (zr < 1.2 ? 1 : 1 / (1 + (zr - 1.2) / 2.2)) * fadeOut(zr, 4, 5),
      p.turbulence['tricuspid-inflow'] ?? 0.04,
      out,
      tvFadeCapPhase,
    );
    if (zrTv > 0.25 && (structure === undefined || structure === Structure.RvCavity)) {
      sampleRvDiastolicVortex(
        tables,
        phase,
        dxTv,
        dyTv,
        zrTv,
        Math.max(4.5, hp.lengthNow * 0.82),
        p.tvAreaCm2,
        out,
      );
    }
  }

  // ---- RVOT / pulmonary trunk & branches (systolic ejection + diastolic PR) ----
  if ((mask & FLOW_MASK_RVOT_PA) !== 0 && p.enabled['rvot'] !== false) {
    samplePulmonarySystolicFlow(p, tables, hp, phase, x, y, z, out);
    samplePulmonaryRegurgitation(p, tables, hp, phase, x, y, z, out, structure);
  }

  // ---- TR jet (systole: vena contracta neck + septal-curving RA jet + true 3D hemispheric RV PISA) ----
  if ((mask & (FLOW_MASK_TR_JET | FLOW_MASK_TR_PISA)) !== 0) {
    sampleTrFlow(p, tables, hp, phase, x, y, z, out, mask, structure);
  }
  if (
    (mask & (FLOW_MASK_MR_JET | FLOW_MASK_MR_PISA | FLOW_MASK_AR_JET | FLOW_MASK_AR_PISA)) !== 0
  ) {
    let localMask = mask;
    // The chamber labels meet near the annulus. A tethered, prolapsing, or SAM coaptation can lie
    // to either side of that plane. Only blood in the immediate orifice pocket can carry
    // both sides of the flow; the sampler splits convergence and jet at the moving tips.
    if (
      p.mrEroCm2 > 0 &&
      (structure === Structure.LvCavity || structure === Structure.LaCavity) &&
      (hp.state.mrEffectiveAreaCm2 ?? 0) > 0
    ) {
      const o = mitralRegurgitantOrigin(p, hp);
      if (inMitralPocket(hp, x - o.x, y - o.y, z - o.z)) {
        localMask |= FLOW_MASK_MR_JET | FLOW_MASK_MR_PISA;
      }
    }
    sampleRegurgitantJets(p, tables, hp, phase, x, y, z, out, localMask, ray);
  }
  if ((mask & FLOW_MASK_PV) !== 0) {
    samplePulmonaryVeins(p, tables, hp, phase, x, y, z, out);
  }
  if ((mask & FLOW_MASK_SYS_VEINS) !== 0) {
    sampleSystemicVenousFlow(p, tables, hp, phase, x, y, z, out, structure);
  }
}
