import type { CaseDefinition } from '@/cases/schema';
import { LOW_FLOW_SVI_ML_M2 } from '@/clinical/guidelines/valveGrading';
import {
  computeWmsi,
  type SegmentAssessment,
  type WallMotionScore,
} from '@/clinical/segmentation/wallMotion';
import type { WallMotionId } from '@/clinical/segmentation/catalog';
import { buildBeatTables, cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { CardiacClock } from '@/simulator/cardiac-cycle/clock';
import { BREATH_PERIOD_S } from '@/simulator/cardiac-cycle/respiration';
import { buildChainedBeatTables } from '@/simulator/core/beatChaining';
import {
  classifyHeart,
  computeHeartPose,
  createHeartModel,
  type HeartModel,
  type HeartPose,
} from '@/simulator/anatomy/heartModel';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import {
  AORTIC_ROOT_WALL_CM,
  aorticOrificeAreaCm2,
  aorticRootProfile,
  buildAorticValve,
} from '@/simulator/anatomy/aorticValve';
import { buildCaseModels, calibrateAorticOpenings, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { buildAorticNetwork, descendingAortaReversalMps } from '@/simulator/doppler/flow-primitives/aorticNetwork';
import {
  mitralFreeEdge,
  mitralHalfThickness,
  mitralTipFeatherScale,
  MV_BINS,
  type MitralValve,
} from '@/simulator/anatomy/mitralValve';
import { rvDimensions } from '@/simulator/anatomy/rvDimensions';
import { lateralMapseExtraCm } from '@/simulator/anatomy/basalMotion';
import { effectivePlaxLvpwdCm, PLAX_EDD_Z_CM } from '@/simulator/anatomy/lvWall';
export { PLAX_EDD_Z_CM };
import { caseLvotObstruction, caseOutflow } from '@/simulator/cardiac-cycle/outflow';
import { lvotNarrowing, pulmonaryVeinPeaks } from '@/simulator/doppler/flow-primitives/flowField';
import { flowPropagationCmps } from '@/simulator/doppler/flow-primitives/jetProfiles';
import {
  bsaMosteller,
  cardiacOutput,
  continuityAva,
  ejectionFraction,
  meanGradientFromEnvelope,
  pisaRadiusCm,
  rvspFromTr,
  simplifiedBernoulli,
  velocityRatio,
  venaContractaFromEroaCm,
} from '@/clinical/formulas';

/**
 * StructuredEchoTruth: the ground truth that scoring/report compare against. Every value derives
 * from the same beat tables + anatomy that drive rendering and Doppler (spec 15, 32, 67).
 */
export interface StructuredEchoTruth {
  /** The sex the reference ranges are read for (decision 175). */
  sex: 'male' | 'female';
  /** Optional for older saved reports; current synthetic cases always provide it. */
  ageYears?: number;
  bmiKgM2?: number;
  bsaM2: number;
  heartRateBpm: number;
  rhythm: string;
  lv: {
    eddCm: number;
    esdCm: number;
    ivsdCm: number;
    lvpwdCm: number;
    edvMl: number;
    esvMl: number;
    efPct: number;
    strokeVolumeMl: number;
    cardiacOutputLpm: number;
    /** Septal reference used by the LV long-axis model. */
    mapseCm: number;
    /** Excursion at the lateral mitral insertion, including the basal motion gradient. */
    mapseLateralCm: number;
    /** Anterior leaflet tip to septal endocardium at E, in the PLAX plane. */
    epssCm?: number;
  };
  lvot: {
    diameterCm: number;
    areaCm2: number;
    vtiCm: number;
    vmaxMps: number;
    strokeVolumeMl: number;
    peakGradientMmHg: number;
    dynamicObstruction: boolean;
  };
  regurgitation: {
    mr: {
      eroaCm2: number;
      regurgitantVolumeMl: number;
      regurgitantFractionPct: number;
      vmaxMps: number;
      vtiCm: number;
      jetDirectionDeg: number;
      secondary?: boolean;
      lowFlow?: boolean;
      /** Flow at beat-bin centres, in the same phase coordinates as the Color field. Absent in old studies. */
      pisaFlowMlps?: readonly number[];
      /** Effective orifice at peak MR velocity, for the default PISA and VC frame. */
      pisaEroaCm2?: number;
      /**
       * Expected vena contracta width (cm): the circular-equivalent width of the orifice open at peak velocity,
       * 2·√(pisaEroaCm2/π), which the jet neck is built from. A value to read a caliper against, never a grading
       * criterion: it is the EROA again.
       */
      expectedVenaContractaCm?: number;
      /** Expected hemispheric PISA radius (cm) at standard aliasing velocity v_a = 0.40 m/s, through `pisaEroaCm2`. */
      pisaRadius40Cm?: number;
    } | null;
    ar: {
      eroaCm2: number;
      vtiCm?: number;
      pisaFlowMlps?: readonly number[];
      regurgitantVolumeMl: number;
      regurgitantFractionPct: number;
      vmaxMps: number;
      phtMs: number;
      /** Suprasternal end-diastolic reversal just beyond the left subclavian. */
      descendingEdvMps?: number;
      /**
       * Expected vena contracta width (cm), 2·√(eroaCm2/π): the AR jet neck is built from the declared orifice
       * (regurgitantJets.ts). A value to read a caliper against, never a grading criterion. Optional for archived reports.
       */
      expectedVenaContractaCm?: number;
    } | null;
    tr: {
      eroaCm2: number;
      pisaFlowMlps?: readonly number[];
      /** Optional for compatibility with archived reports predating the right-heart ledger. */
      regurgitantVolumeMl?: number;
      vtiCm?: number;
      vmaxMps?: number;
    } | null;
  };
  wallMotion: {
    /** 16-segment ids the case scores 2 or worse (its declared scores, never the simulation amplitude). */
    abnormalSegments: number[];
    /** Declared score of segments 1–16 (index 0 = segment 1); a segment the case leaves alone is 1, or 2 under global hypokinesis. */
    scores: WallMotionScore[];
    /** Wall-motion score index of the synthetic ground truth, where every segment is scored. */
    wmsi: number;
    description: string;
  };
  pulmonaryVein: { sMps: number; dMps: number; arMps: number; arMinusAS?: number; sdRatio: number };
  rv: {
    basalDiameterCm: number;
    midDiameterCm?: number;
    lengthCm?: number;
    freeWallThicknessCm: number;
    septalFlattening: number;
  };
  aorticValve: {
    effectiveAreaCm2: number;
    /** Planimetry of the fully deployed cusps, distinct from the Doppler effective area. */
    geometricAreaCm2?: number;
    vmaxMps: number;
    vtiCm: number;
    peakGradientMmHg: number;
    meanGradientMmHg: number;
    continuityAvaCm2: number;
    velocityRatio: number;
  };
  mitral: {
    /** Mean E of the beats shown: in free breathing it averages inspiratory and expiratory beats. */
    ePeakMps: number;
    /**
     * E at end-expiration, where the ASE measures the inflow: the value without breathing, whatever the respiration mode.
     * The scored truth of `mitral-e`. Optional for archived reports predating it.
     */
    ePeakEndExpiratoryMps?: number;
    aPeakMps: number;
    /** From atrial contraction to the next mitral closure. Absent without organized atrial activity. */
    aDurationMs?: number;
    eOverA: number | null;
    decelerationTimeMs: number;
    ivrtMs: number;
    ePrimeSeptalCmps: number;
    ePrimeLateralCmps: number;
    eOverEPrimeAvg: number;
    effectiveAreaCm2: number;
    /** Short-axis blood lumen at maximal early leaflet opening. */
    planimetryCm2?: number;
    /** Colour M-mode flow propagation velocity (cm/s) the inflow wave is built with (`flowPropagationCmps`). */
    vpCmps: number;
    /**
     * The closed leaflet body billows beyond the annular plane into the LA (the case's `anatomy.mitral.prolapse`).
     * Optional for archived reports predating it.
     */
    prolapse?: boolean;
  };
  rightHeart: {
    preCapillaryPh?: boolean;
    tapseCm: number;
    sPrimeCmps: number;
    trVmaxMps: number | null;
    rvspMmHg: number | null;
    rapMmHg: number;
    ivcCm: number;
    ivcCollapsePct: number;
    rvotAccelerationTimeMs: number;
    /**
     * End-expiratory early diastolic tricuspid E-wave peak velocity (m/s) from the nominal beat table.
     * Optional for archived reports predating it.
     */
    tricuspidEPeakEndExpiratoryMps?: number;
  };
  la: { volumeMl: number; volumeIndexMlM2: number; apDiameterCm: number };
  /** Sinus diameter uses the leading edges of both walls, unlike the anatomical lumen input. */
  aorta: { annulusCm: number; sinusCm: number; ascendingCm: number };
  pericardium: { effusionCm: number; tamponade: number };
}

export interface GroundTruthOptions {
  /** True when the patient is breathing freely (`respiration === 'free-breathing'`). */
  breathing?: boolean;
  /** Optional already-built heart model (avoids rebuilding it when the caller has one). */
  heart?: HeartModel;
  thorax?: ThoraxModel;
}

function descendingEdvMps(c: CaseDefinition, tables: BeatTables, options: GroundTruthOptions): number {
  const { heart, thorax } = options.heart && options.thorax
    ? { heart: options.heart, thorax: options.thorax }
    : buildCaseModels(c, REST_PATIENT);
  const pose = computeHeartPose(heart, cycleStateAt(tables, 0));
  return descendingAortaReversalMps(buildAorticNetwork(heart, thorax, tables, pose, 0));
}

/** PLAX anteroseptal–inferolateral caliper direction (azimuth 120° / −60°, perpendicular to the LV long axis). */
const PLAX_DIR_X = -0.5;
const PLAX_DIR_Y = Math.sqrt(3) / 2;

/** For cases without a prescribed mitral area, the flow solver sizes its EOA by stroke volume
 * and velocity. The visible orifice can differ appreciably, particularly in a dilated annulus.
 * Integrate the projected free margins, inset to the blood edge by the tip half-thickness
 * (parallel-curve area approximation). Rheumatic fusion has its own calibrated case area. */
function projectedMitralLumenCm2(mv: MitralValve): number {
  const point = [0, 0, 0];
  mitralFreeEdge(mv, 0, -1, point);
  let x = point[0]!, y = point[1]!, twiceArea = 0, perimeter = 0;
  const append = (side: 0 | 1, q: number) => {
    mitralFreeEdge(mv, side, q, point);
    const u = point[0]!, v = point[1]!;
    twiceArea += x * v - y * u;
    perimeter += Math.hypot(u - x, v - y);
    x = u;
    y = v;
  };
  for (let i = 1; i <= MV_BINS; i++) append(0, 2 * i / MV_BINS - 1);
  for (let i = MV_BINS; i >= 0; i--) append(1, 2 * i / MV_BINS - 1);
  append(0, -1);
  const inset = mitralHalfThickness(mv.thickness, 1, 1) * mitralTipFeatherScale(mv.thickness, 1);
  return Math.max(0, Math.abs(twiceArea) / 2 - inset * perimeter + Math.PI * inset * inset);
}

/** Sample the same short-axis direction as the parasternal LV dimensions, through the A2
 * free margin at E. Measure blood gap only, from the last leaflet cell to the first septal
 * cell. A missing intersection cannot support a numerical EPSS reference. */
function geometricEpss(heart: HeartModel, pose: HeartPose): number | undefined {
  const tip = [0, 0, 0];
  mitralFreeEdge(pose.valves.mitral, 0, 0, tip);
  const sample = makeSample();
  const step = 0.005;
  let lastLeaflet = -1;
  for (let i = 0; i * step < 6; i++) {
    const x = tip[0]! + pose.swingX + i * step * PLAX_DIR_X;
    const y = tip[1]! + i * step * PLAX_DIR_Y;
    if (!classifyHeart(heart, pose, x, y, tip[2]!, sample)) break;
    if (sample.structure === Structure.MitralAnterior) lastLeaflet = i;
    if (sample.structure === Structure.LvWallSeptal && lastLeaflet >= 0)
      return (i - lastLeaflet - 1) * step;
  }
  return undefined;
}

/**
 * Measure the LV internal diameter (cm) along the PLAX anteroseptal–inferolateral axis at height `z`
 * on the actual 3D heart SDF (`classifyHeart`), matching the inner-edge-to-inner-edge PLAX caliper
 * (including elliptical cross-section, annular neck, septal flattening and regional wall motion).
 */
function measurePlaxLvDiameter(heart: HeartModel, pose: HeartPose, z: number): number {
  const s = makeSample();
  const inside = (u: number): boolean =>
    classifyHeart(heart, pose, PLAX_DIR_X * u, PLAX_DIR_Y * u, z, s) &&
    (s.structure === Structure.LvCavity ||
      s.structure === Structure.PapillaryMuscle ||
      s.structure === Structure.Chordae);
  if (!inside(0)) return 0;
  const step = 0.02;
  const span = 6;
  let pos = 0;
  while (pos < span && inside(pos + step)) pos += step;
  let loP = pos;
  let hiP = Math.min(span, pos + step);
  for (let i = 0; i < 6; i++) {
    const mid = 0.5 * (loP + hiP);
    if (inside(mid)) loP = mid;
    else hiP = mid;
  }
  let neg = 0;
  while (neg > -span && inside(neg - step)) neg -= step;
  let hiN = neg;
  let loN = Math.max(-span, neg - step);
  for (let i = 0; i < 6; i++) {
    const mid = 0.5 * (loN + hiN);
    if (inside(mid)) hiN = mid;
    else loN = mid;
  }
  return loP - hiN;
}

/**
 * LV internal diameter (cm) of the geometric model at end diastole along the PLAX anteroseptal–inferolateral
 * axis, 2 cm below the mitral annulus (what the PLAX image and M-mode caliper show).
 */
export function geometricEdd(
  c: CaseDefinition,
  edvMl: number,
  tables?: BeatTables,
  heart?: HeartModel,
): number {
  const h = heart ?? createHeartModel(c.anatomy, c.physiology, undefined, c.seed);
  const t =
    tables ??
    buildBeatTables(60 / c.rhythm.heartRateBpm, c.physiology, c.rhythm, c.hemodynamics, {
      outflow: caseOutflow(c),
    });
  const edState = { ...cycleStateAt(t, t.timings.mvcS / t.rrS), lvVolumeMl: edvMl };
  const edPose = computeHeartPose(h, edState);
  return measurePlaxLvDiameter(h, edPose, PLAX_EDD_Z_CM);
}

interface BeatMetrics {
  rrS: number;
  edvMl: number;
  esvMl: number;
  svTotalMl: number;
  forwardSvMl: number;
  lvotVtiCm: number;
  lvotPeakV: number;
  avVmaxMps: number;
  avVtiCm: number;
  avMeanGradientMmHg: number;
  mrVolumeMl: number;
  mrVmaxMps: number;
  mrVtiCm: number;
  arVolumeMl: number;
  arVmaxMps: number;
  arVtiCm: number;
  arPhtMs: number;
  trVolumeMl: number;
  trVtiCm: number;
  trVmaxMps: number;
  ePeakMps: number;
  aPeakMps: number;
  rvotAtMs: number;
  dynamicObstruction: boolean;
}

/**
 * The MR orifice open at the beat's peak regurgitant velocity (cm²): q/(100·v) of that sample, the area the flow field
 * builds the PISA shell and the jet neck from (regurgitantJets.ts). This default is only for
 * captures without a usable phase. SAM in particular peaks much later than mid ejection.
 */
function mrOrificeAtPeakVelocityCm2(t: BeatTables, declaredCm2: number): number {
  let iPeak = -1;
  let vPeak = 0;
  for (let i = 0; i < t.n; i++) {
    const v = t.mrVelocityMps[i] ?? 0;
    if (v > vPeak) {
      vPeak = v;
      iPeak = i;
    }
  }
  const area = iPeak >= 0 ? (t.mrFlowMlps[iPeak] ?? 0) / (100 * vPeak) : 0;
  return area > 0 ? Math.min(declaredCm2, area) : declaredCm2;
}

function summarizeBeat(c: CaseDefinition, t: BeatTables, lvotArea: number): BeatMetrics {
  const dt = t.rrS / t.n;
  const avEnv: number[] = [];
  let lvotVmax = 0;
  let avVmax = 0;
  let lvotVti = 0;
  let avVti = 0;
  for (let i = 0; i < t.n; i++) {
    const q = t.aorticFlowMlps[i] ?? 0;
    if (q <= 0) continue;
    const vL = q / lvotArea / 100; // m/s
    const vA = q / c.hemodynamics.avEffectiveAreaCm2 / 100;
    avEnv.push(vA);
    lvotVmax = Math.max(lvotVmax, vL);
    avVmax = Math.max(avVmax, vA);
    lvotVti += vL * 100 * dt;
    avVti += vA * 100 * dt;
  }
  const obs = caseLvotObstruction(c, t);
  let lvotPeakV = lvotVmax;
  if (obs) {
    lvotPeakV = 0;
    const et = Math.max(1e-3, t.timings.ejectionEndS - t.timings.ejectionStartS);
    for (let i = 0; i < t.n; i++) {
      const q = t.aorticFlowMlps[i] ?? 0;
      if (q <= 0) continue;
      const u = (((i + 0.5) / t.n) * t.rrS - t.timings.ejectionStartS) / et;
      lvotPeakV = Math.max(
        lvotPeakV,
        q / Math.max(0.05, lvotArea * (1 - lvotNarrowing(obs.fMax, obs.dynamic, u))) / 100,
      );
    }
  }
  // End-diastolic volume is the pre-ejection maximum (start of beat plus any pre-ejection AR filling);
  // taking the max over the whole beat would add an upward bias whenever endVolumeMl > startVolumeMl
  // in chained AF or free-breathing beats.
  let edv = t.lvVolumeMl[0] ?? t.edvMl;
  let esv = Infinity;
  for (let i = 0; i < t.n; i++) {
    const v = t.lvVolumeMl[i] ?? edv;
    const time = (i + 0.5) * dt;
    if (time <= t.timings.ejectionStartS && v > edv) edv = v;
    if (v < esv) esv = v;
  }
  if (!Number.isFinite(esv)) esv = t.esvMl;
  const svTotal = Math.max(0, edv - esv);
  const forwardSv = lvotArea * lvotVti;
  const rg = t.regurgitation;
  // Early diastolic E-wave peak velocity from the beat's actual transmitral velocity table,
  // sampled at the E-wave peak time so A-wave fusion or dominant A waves (E < A) do not contaminate E.
  let ePeakMps = c.physiology.ePeakMps;
  if (t.timings.mitralOpenS >= t.rrS) {
    ePeakMps = 0;
  } else if (t.mvEffectiveAreaCm2 > 0) {
    const tPeak = Math.min(t.rrS - 0.5 * dt, t.timings.mitralOpenS + t.timings.eAccelS);
    const idx = Math.min(t.n - 1, Math.max(0, Math.floor(tPeak / dt)));
    ePeakMps = (t.mitralFlowMlps[idx] ?? 0) / t.mvEffectiveAreaCm2 / 100;
  }
  let aPeakMps = 0;
  if (t.timings.hasAWave && t.mvEffectiveAreaCm2 > 0) {
    const aPeakTime = Math.min(t.rrS - 0.5 * dt, 0.5 * (t.timings.aStartS + t.timings.aEndS));
    const idx = Math.min(t.n - 1, Math.max(0, Math.floor(aPeakTime / dt)));
    aPeakMps = (t.mitralFlowMlps[idx] ?? 0) / (t.mvEffectiveAreaCm2 * 100);
  }
  return {
    rrS: t.rrS,
    edvMl: edv,
    esvMl: esv,
    svTotalMl: svTotal,
    forwardSvMl: forwardSv,
    lvotVtiCm: lvotVti,
    lvotPeakV,
    avVmaxMps: avVmax,
    avVtiCm: avVti,
    avMeanGradientMmHg: meanGradientFromEnvelope(avEnv),
    mrVolumeMl: rg.mrVolumeMl,
    mrVmaxMps: rg.mrVmaxMps,
    mrVtiCm: rg.mrVtiCm,
    arVolumeMl: rg.arVolumeMl,
    arVmaxMps: rg.arVmaxMps,
    arVtiCm: rg.arVtiCm,
    arPhtMs: rg.arPhtMs,
    trVolumeMl: rg.trVolumeMl,
    trVtiCm: rg.trVtiCm,
    trVmaxMps: rg.trVmaxMps,
    ePeakMps,
    aPeakMps,
    rvotAtMs: t.pulmonaryAccelerationS * 1000,
    dynamicObstruction: Boolean(obs?.dynamic),
  };
}

/**
 * Evaluate the stationary beat-averaged hemodynamic observables for chained beats (atrial fibrillation
 * and/or free breathing) using the exact same CardiacClock + buildChainedBeatTables pipeline as
 * SimulatorCore. For regular sinus rhythm at fixed respiration, returns the nominal beat directly.
 */
function ensembleMetrics(
  c: CaseDefinition,
  nominal: BeatTables,
  lvotArea: number,
  breathing: boolean,
): BeatMetrics {
  const isAf = c.rhythm.type === 'atrial-fibrillation';
  if (!isAf && !breathing) return summarizeBeat(c, nominal, lvotArea);

  const clock = new CardiacClock(c.rhythm, c.seed);
  let prev = nominal;
  let timeS = 0;
  const warmupBeats = 6;
  // Span enough beats for stable AF variance reduction and an integer number of full respiratory cycles.
  const minMeasuredBeats = isAf ? 80 : 24;
  const minMeasuredDurationS = breathing ? BREATH_PERIOD_S * (isAf ? 12 : 8) : 0;
  let count = 0;
  let measuredStartS = 0;
  let totalRr = 0;
  let edv = 0,
    esv = 0,
    svTotal = 0,
    forwardSv = 0,
    lvotVti = 0,
    lvotPeakV = 0,
    avVmax = 0,
    avVti = 0,
    avMeanGrad = 0,
    mrVol = 0,
    mrVmax = 0,
    mrVti = 0,
    arVol = 0,
    arVmax = 0,
    arVti = 0,
    arPht = 0,
    trVol = 0,
    trVti = 0,
    trVmax = 0,
    ePeak = 0,
    aPeak = 0,
    rvotAt = 0;
  let dynamicObstruction = false;

  for (let bi = 0; bi < 400; bi++) {
    const b = clock.current;
    const t = buildChainedBeatTables(c, b, timeS, breathing, prev, nominal);
    prev = t;
    if (bi === warmupBeats) measuredStartS = timeS;
    if (bi >= warmupBeats) {
      const m = summarizeBeat(c, t, lvotArea);
      count++;
      totalRr += m.rrS;
      edv += m.edvMl;
      esv += m.esvMl;
      svTotal += m.svTotalMl;
      forwardSv += m.forwardSvMl;
      lvotVti += m.lvotVtiCm;
      lvotPeakV += m.lvotPeakV;
      avVmax += m.avVmaxMps;
      avVti += m.avVtiCm;
      avMeanGrad += m.avMeanGradientMmHg;
      mrVol += m.mrVolumeMl;
      mrVmax += m.mrVmaxMps;
      mrVti += m.mrVtiCm;
      arVol += m.arVolumeMl;
      arVmax += m.arVmaxMps;
      arVti += m.arVtiCm;
      arPht += m.arPhtMs;
      trVol += m.trVolumeMl;
      trVti += m.trVtiCm;
      trVmax += m.trVmaxMps;
      ePeak += m.ePeakMps;
      aPeak += m.aPeakMps;
      rvotAt += m.rvotAtMs;
      if (m.dynamicObstruction) dynamicObstruction = true;
    }
    const stepRr = b.rrS;
    clock.advance(stepRr);
    timeS += stepRr;
    if (count >= minMeasuredBeats && timeS - measuredStartS >= minMeasuredDurationS) break;
  }

  const inv = 1 / Math.max(1, count);
  return {
    rrS: totalRr * inv,
    edvMl: edv * inv,
    esvMl: esv * inv,
    svTotalMl: svTotal * inv,
    forwardSvMl: forwardSv * inv,
    lvotVtiCm: lvotVti * inv,
    lvotPeakV: lvotPeakV * inv,
    avVmaxMps: avVmax * inv,
    avVtiCm: avVti * inv,
    avMeanGradientMmHg: avMeanGrad * inv,
    mrVolumeMl: mrVol * inv,
    mrVmaxMps: mrVmax * inv,
    mrVtiCm: mrVti * inv,
    arVolumeMl: arVol * inv,
    arVmaxMps: arVmax * inv,
    arVtiCm: arVti * inv,
    arPhtMs: arPht * inv,
    trVolumeMl: trVol * inv,
    trVtiCm: trVti * inv,
    trVmaxMps: trVmax * inv,
    ePeakMps: ePeak * inv,
    aPeakMps: aPeak * inv,
    rvotAtMs: rvotAt * inv,
    dynamicObstruction,
  };
}

function tricuspidEPeakFromTable(t: BeatTables): number {
  if (t.timings.tricuspidOpenS >= t.rrS || !(t.tvEffectiveAreaCm2 > 0)) return 0;
  const dt = t.rrS / t.n;
  const tStart = t.timings.tricuspidOpenS;
  const eWindowEnd = t.timings.tricuspidOpenS + t.timings.eAccelS + t.timings.eDecelS;
  const tEnd =
    t.timings.hasAWave && Number.isFinite(t.timings.aStartS)
      ? Math.min(t.timings.aStartS, eWindowEnd)
      : Math.min(t.rrS, eWindowEnd);
  let peakFlow = 0;
  for (let i = 0; i < t.n; i++) {
    const time = (i + 0.5) * dt;
    if (time >= tStart && time <= tEnd) {
      const q = t.tricuspidFlowMlps[i] ?? 0;
      if (q > peakFlow) peakFlow = q;
    }
  }
  return peakFlow / t.tvEffectiveAreaCm2 / 100;
}

const GROUND_TRUTH_CACHE = new Map<string, StructuredEchoTruth>();
const GROUND_TRUTH_CACHE_MAX = 64;

export function computeGroundTruth(
  c: CaseDefinition,
  tables?: BeatTables,
  options: GroundTruthOptions = {},
): StructuredEchoTruth {
  const breathing = options.breathing === true;
  const cacheKey =
    !tables && !options.heart && !options.thorax
      ? JSON.stringify([
          c.id,
          c.seed,
          c.demographics,
          c.bodyHabitus,
          c.acousticWindow,
          c.anatomy,
          c.physiology,
          c.rhythm,
          c.hemodynamics,
          breathing,
        ])
      : null;
  if (cacheKey !== null) {
    const cached = GROUND_TRUTH_CACHE.get(cacheKey);
    if (cached) {
      GROUND_TRUTH_CACHE.delete(cacheKey);
      GROUND_TRUTH_CACHE.set(cacheKey, cached);
      return cached;
    }
  }
  const rr = 60 / c.rhythm.heartRateBpm;
  const t =
    tables ??
    buildBeatTables(rr, c.physiology, c.rhythm, c.hemodynamics, { outflow: caseOutflow(c) });
  const bsa = bsaMosteller(c.demographics.heightCm, c.demographics.weightKg);
  const lvotArea = caseOutflow(c).lvotAreaCm2;
  const m = ensembleMetrics(c, t, lvotArea, breathing);
  // End-expiratory ensemble (preserving AF beat-chaining when isAf is true): structural LV volumes/diameters,
  // EF, regurgitation volume/fraction, and diastolic inflow stay anchored to end-expiration so free breathing
  // modulates live Doppler flow (`lvot.*`, `aorticValve.*`, mean `mitral.ePeakMps`) without drifting diagnoses.
  const exp = breathing ? ensembleMetrics(c, t, lvotArea, false) : m;
  const sv = exp.svTotalMl; // total (EDV − ESV)
  const ef = ejectionFraction(exp.edvMl, exp.esvMl);
  const mrCfg = c.hemodynamics.regurgitation.mr;
  const arCfg = c.hemodynamics.regurgitation.ar;
  // the case's declared scores (decision 152): the amplitude is the mechanics, the score the reading it intends. A ventricle
  // with no regional abnormality and an EF under 40 % contracts uniformly weakly: every segment reads hypokinetic (global
  // hypokinesis, WMSI 2.0), not normal as the HFrEF case did at EF 24 %, and none is a regional abnormality
  const globalHypokinesis = c.anatomy.wallMotion.length === 0 && ef < 40;
  const scores = Array.from({ length: 16 }, (_, i): WallMotionScore => {
    const w = c.anatomy.wallMotion.find((x) => x.segment === i + 1);
    return w?.score ?? (globalHypokinesis ? 2 : 1);
  });
  const abnormal = globalHypokinesis ? [] : scores.flatMap((s, i) => (s >= 2 ? [i + 1] : []));
  // every segment is scored in the synthetic ground truth: the index of the tested consolidation, never a sum of our own
  const assessments = scores.map((s, i): SegmentAssessment => ({
    model: 'LV_16',
    segmentId: (i + 1) as WallMotionId,
    source: 'synthetic_ground_truth',
    score: s,
    views: [],
    scores: [s],
    discrepant: false,
  }));
  const wmsi = computeWmsi(assessments).value ?? 1;
  const pvPeaks = pulmonaryVeinPeaks(c);
  // EDD and ESD measured directly on the 3D heart SDF along the PLAX anteroseptal–inferolateral axis
  // (azimuth 120° / −60°, perpendicular to the LV long axis), matching the PLAX 2D / M-mode caliper.
  const heart = options.heart ?? createHeartModel(c.anatomy, c.physiology, undefined, c.seed);
  if (!options.heart) {
    calibrateAorticOpenings(heart, c);
    heart.referenceBeat = t;
  }
  const edPose = computeHeartPose(heart, { ...cycleStateAt(t, t.timings.mvcS / t.rrS), lvVolumeMl: exp.edvMl });
  const esPose = computeHeartPose(heart, {
    ...cycleStateAt(t, t.endSystoleS / t.rrS),
    lvVolumeMl: exp.esvMl,
  });
  const edd = measurePlaxLvDiameter(heart, edPose, PLAX_EDD_Z_CM);
  const rvEdPose = computeHeartPose(heart, cycleStateAt(t, t.timings.tvcS / t.rrS));
  const rv = rvDimensions(heart, rvEdPose);
  const peakE = (t.timings.mitralOpenS + t.timings.eAccelS) / t.rrS;
  const ePose = peakE < 1 ? computeHeartPose(heart, cycleStateAt(t, peakE)) : null;
  const root = aorticRootProfile(c.anatomy);
  const thickness = c.anatomy.aorticValve.cuspThicknessCm;
  const zEs = esPose.zAnn + (PLAX_EDD_Z_CM / heart.lv.lengthCm) * esPose.lengthNow;
  const esd = measurePlaxLvDiameter(heart, esPose, zEs);
  const tr = c.hemodynamics.trPresent
    ? Math.sqrt(Math.max(0, (c.hemodynamics.paspMmHg - c.hemodynamics.rapMmHg) / 4))
    : null;
  // in free breathing the mean E sits 8 % (normal) to 18 % (tamponade) below the end-expiratory beat, so a correct
  // expiratory E failed the score and the score changed with the respiration mode
  const eEndExpiratory = exp.ePeakMps;
  const eOverA = t.timings.hasAWave && exp.aPeakMps > 0 ? exp.ePeakMps / exp.aPeakMps : null;
  const ePrimeAvg = (c.physiology.ePrimeSeptalCmps + c.physiology.ePrimeLateralCmps) / 2;
  const effectiveHrBpm = 60 / Math.max(0.2, m.rrS);
  const mrPisaEroa = mrCfg && mrCfg.eroaCm2 > 0 ? mrOrificeAtPeakVelocityCm2(t, mrCfg.eroaCm2) : 0;
  const truth: StructuredEchoTruth = {
    sex: c.demographics.sexForReference,
    ageYears: c.demographics.ageYears,
    bmiKgM2: c.demographics.weightKg / (c.demographics.heightCm / 100) ** 2,
    bsaM2: bsa,
    heartRateBpm: c.rhythm.heartRateBpm,
    rhythm: c.rhythm.type,
    lv: {
      eddCm: edd,
      esdCm: esd,
      ivsdCm: c.anatomy.lv.ivsdCm,
      lvpwdCm: effectivePlaxLvpwdCm(c.anatomy),
      edvMl: exp.edvMl,
      esvMl: exp.esvMl,
      efPct: ef,
      strokeVolumeMl: sv,
      // Net forward systemic output: subtract both mitral (already excluded from forwardSvMl) and aortic regurgitant
      // volumes, matching pulmonaryStrokeVolumeMl (`sv - rvolAr`), while `lvot.strokeVolumeMl` keeps total LVOT SV.
      cardiacOutputLpm: cardiacOutput(Math.max(0, m.forwardSvMl - m.arVolumeMl), effectiveHrBpm),
      mapseCm: c.physiology.mapseCm,
      mapseLateralCm: c.physiology.mapseCm + lateralMapseExtraCm(c.physiology),
      epssCm: ePose ? geometricEpss(heart, ePose) : undefined,
    },
    lvot: {
      diameterCm: c.anatomy.aorta.lvotDiameterCm,
      areaCm2: lvotArea,
      vtiCm: m.lvotVtiCm,
      vmaxMps: m.lvotPeakV,
      strokeVolumeMl: lvotArea * m.lvotVtiCm,
      peakGradientMmHg: simplifiedBernoulli(m.lvotPeakV),
      dynamicObstruction: m.dynamicObstruction,
    },
    regurgitation: {
      mr:
        mrCfg && mrCfg.eroaCm2 > 0
          ? {
              eroaCm2: mrCfg.eroaCm2,
              regurgitantVolumeMl: exp.mrVolumeMl,
              regurgitantFractionPct: (exp.mrVolumeMl / Math.max(sv, 1)) * 100,
              vmaxMps: m.mrVmaxMps,
              vtiCm: m.mrVtiCm,
              jetDirectionDeg: mrCfg.jetDirectionDeg,
              secondary: mrCfg.timing === 'functional' || mrCfg.timing === 'sam',
              lowFlow: exp.forwardSvMl / bsa < LOW_FLOW_SVI_ML_M2,
              pisaFlowMlps: Array.from(t.mrFlowMlps),
              // the declared orifice grades the MR; the one open at peak velocity is what a single frame shows
              pisaEroaCm2: mrPisaEroa,
              expectedVenaContractaCm: venaContractaFromEroaCm(mrPisaEroa),
              pisaRadius40Cm:
                m.mrVmaxMps > 0 ? pisaRadiusCm(mrPisaEroa, m.mrVmaxMps, 0.4) : undefined,
            }
          : null,
      ar:
        arCfg && arCfg.eroaCm2 > 0
          ? {
              eroaCm2: arCfg.eroaCm2,
              regurgitantVolumeMl: exp.arVolumeMl,
              regurgitantFractionPct: (exp.arVolumeMl / Math.max(sv, 1)) * 100,
              vmaxMps: m.arVmaxMps,
              vtiCm: m.arVtiCm,
              pisaFlowMlps: Array.from(t.arFlowMlps),
              phtMs: m.arPhtMs,
              descendingEdvMps: descendingEdvMps(c, t, options),
              expectedVenaContractaCm: venaContractaFromEroaCm(arCfg.eroaCm2),
            }
          : null,
      tr: c.hemodynamics.regurgitation.tr
        ? {
            eroaCm2: c.hemodynamics.regurgitation.tr.eroaCm2,
            regurgitantVolumeMl: m.trVolumeMl,
            vtiCm: m.trVtiCm,
            vmaxMps: m.trVmaxMps,
            pisaFlowMlps: Array.from(t.trFlowMlps),
          }
        : null,
    },
    pulmonaryVein: { ...pvPeaks, sdRatio: pvPeaks.dMps > 0 ? pvPeaks.sMps / pvPeaks.dMps : 0 },
    wallMotion: {
      abnormalSegments: abnormal,
      scores,
      wmsi,
      description: globalHypokinesis
        ? `Hipocinesia global; índice de motilidad ${wmsi.toFixed(2).replace('.', ',')}`
        : abnormal.length
          ? `Alteración segmentaria en ${abnormal.length} segmento(s) del modelo de 16: ${abnormal.join(', ')}; índice de motilidad ${wmsi.toFixed(2).replace('.', ',')}`
          : 'Motilidad segmentaria normal',
    },
    rv: {
      ...rv,
      freeWallThicknessCm: c.anatomy.rv.freeWallThicknessCm,
      septalFlattening: c.anatomy.rv.septalFlattening,
    },
    aorticValve: {
      effectiveAreaCm2: c.hemodynamics.avEffectiveAreaCm2,
      geometricAreaCm2: aorticOrificeAreaCm2(buildAorticValve(root.count, heart.aorticOpening, thickness), root),
      vmaxMps: m.avVmaxMps,
      vtiCm: m.avVtiCm,
      peakGradientMmHg: simplifiedBernoulli(m.avVmaxMps),
      meanGradientMmHg: m.avMeanGradientMmHg,
      continuityAvaCm2: continuityAva(c.anatomy.aorta.lvotDiameterCm, m.lvotVtiCm, m.avVtiCm),
      velocityRatio: velocityRatio(m.lvotVtiCm, m.avVtiCm),
    },
    mitral: {
      ePeakMps: m.ePeakMps,
      ePeakEndExpiratoryMps: eEndExpiratory,
      aPeakMps: m.aPeakMps,
      ...(t.timings.hasAWave ? { aDurationMs: 1000 * (t.timings.aEndS - t.timings.aStartS) } : {}),
      eOverA,
      decelerationTimeMs: c.physiology.decelerationTimeMs,
      ivrtMs: c.physiology.ivrtMs,
      ePrimeSeptalCmps: c.physiology.ePrimeSeptalCmps,
      ePrimeLateralCmps: c.physiology.ePrimeLateralCmps,
      // with the E the report shows beside it and scores (end-expiratory), not the free-breathing mean
      eOverEPrimeAvg: (eEndExpiratory * 100) / ePrimeAvg,
      effectiveAreaCm2: t.mvEffectiveAreaCm2,
      planimetryCm2: c.hemodynamics.mvEffectiveAreaCm2 ??
        (ePose ? projectedMitralLumenCm2(ePose.valves.mitral) : undefined),
      vpCmps: flowPropagationCmps(c),
      prolapse: c.anatomy.mitral.prolapse > 0,
    },
    rightHeart: {
      preCapillaryPh: c.hemodynamics.preCapillaryPh,
      tapseCm: c.physiology.tapseCm,
      sPrimeCmps: c.physiology.sPrimeTricuspidCmps,
      trVmaxMps: tr,
      rvspMmHg: tr !== null ? rvspFromTr(tr, c.hemodynamics.rapMmHg) : null,
      rapMmHg: c.hemodynamics.rapMmHg,
      ivcCm: c.anatomy.ivc.diameterCm,
      ivcCollapsePct: c.anatomy.ivc.collapsePct,
      rvotAccelerationTimeMs: m.rvotAtMs,
      tricuspidEPeakEndExpiratoryMps: tricuspidEPeakFromTable(t),
    },
    la: {
      volumeMl: c.anatomy.la.volumeMl,
      volumeIndexMlM2: c.anatomy.la.volumeMl / bsa,
      apDiameterCm: c.anatomy.la.apDiameterCm,
    },
    aorta: {
      annulusCm: c.anatomy.aorta.annulusCm,
      sinusCm: c.anatomy.aorta.sinusCm + AORTIC_ROOT_WALL_CM,
      ascendingCm: c.anatomy.aorta.ascendingCm,
    },
    pericardium: {
      effusionCm: c.anatomy.pericardium.effusionCm,
      tamponade: c.anatomy.pericardium.tamponade,
    },
  };
  if (cacheKey !== null) {
    if (GROUND_TRUTH_CACHE.size >= GROUND_TRUTH_CACHE_MAX) {
      const oldest = GROUND_TRUTH_CACHE.keys().next().value;
      if (oldest !== undefined) GROUND_TRUTH_CACHE.delete(oldest);
    }
    GROUND_TRUTH_CACHE.set(cacheKey, truth);
  }
  return truth;
}
