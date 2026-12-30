import { PISA, pisaTargetFor } from '@/clinical/pisa';
import { pisaProximalBlood } from '@/simulator/measurements/mitralPlacementMath';
import { viewLabel } from '@/simulator/windows/viewLabels';
import { modalityLabel } from '@/simulator/renderer/modality';
import type { MeasurementSpec } from '@/simulator/measurements/protocol';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { inWindow, phaseWindow, type PhaseMarks } from '@/simulator/measurements/phaseWindow';

/**
 * Technique evaluation (spec 16.6, 28): grades HOW a measurement was taken, independently of the
 * number. Each check yields a finding with a level; the technique score is the product of the
 * level factors (ok 1, warn 0.75, invalid 0.3). Deterministic and explainable: every finding
 * carries the causal message shown in the report.
 */
// the result types live with the measurement record they annotate (measurements/types.ts), so the
// measurements layer does not depend on education; re-exported here for the existing importers
export type {
  FindingLevel,
  TechniqueFinding,
  TechniqueResult,
} from '@/simulator/measurements/types';
import type {
  FindingLevel,
  TechniqueFinding,
  TechniqueResult,
} from '@/simulator/measurements/types';
// the phase windows live in the measurements layer too, where the automatic tools choose their frames
export type { PhaseMarks } from '@/simulator/measurements/phaseWindow';

export interface GateContext {
  abdominalAntegradeSign?: 1 | -1 | null;
  /** structure and tissue at the sample volume (PW/TDI) */
  structure: number;
  tissue: number;
  /** structure occupied by the PW sample volume at peak blood flow over the cycle */
  peakFlowStructure?: number;
  /** flow present at the gate and beam–flow angle (velocity measurements) */
  flowPresent: boolean;
  flowAngleDeg: number | null;
  /** structures crossed by the cursor line (CW, M-mode) */
  lineStructures: number[];
  /** CW: peak diastolic velocity (m/s) inside the mitral leaflet-tip inflow core along the cursor ray; absent on legacy saves */
  cwMitralCoreMps?: number;
  /** M-mode: angle (deg) between the cursor line and the LV minor axis; absent in earlier saves */
  lvAxisObliquityDeg?: number;
  /** M-mode: angle to the 3D excursion of the lateral tricuspid hinge. */
  annularMotionAngleDeg?: number;
}

export interface MeasurementContext {
  lvotPwSamSite?: 'proximal' | 'accelerating';
  mitralNeckPlacement?: 'ok' | 'unseen' | 'site' | 'angle';
  pisaPlacement?: 'ok' | 'unseen' | 'site' | 'side';
  /** Older mitral captures. */
  mitralPisaPlacement?: 'ok' | 'unseen' | 'site' | 'side';
  aorticNeckPlacement?: 'ok' | 'unseen' | 'site' | 'angle';
  verifiedTrEnvelope?: boolean;
  verifiedMitralEnvelope?: boolean;
  verifiedLvotEnvelope?: boolean;
  modality: string;
  viewId: string | null;
  viewScore: number | null;
  phase: number;
  phaseMarks: PhaseMarks | null;
  gate: GateContext | null;
  /** for caliper segments: structure ids sampled along the segment (inside → both ends), and just beyond each end */
  segmentStructures?: number[];
  segmentEndsOutside?: [number, number];
  /** for Simpson traces: the traced chamber reaches the bottom of the sector (decision 180) */
  cutByDepth?: boolean;
  /** for Simpson traces: traced long axis vs the model's LV length (foreshortening) */
  longAxisCm?: number;
  trueLongAxisCm?: number;
  /** user assisted (auto-trace) */
  userAssisted?: boolean;
  /** PW/TDI: a measured point (velocity click, VTI trace point) sits at the scale edge, where a pulsed spectrum wraps */
  atNyquistEdge?: boolean;
  spectralPoint?: { signedMps: number; supported: boolean; reversedS: boolean };
  atrialInterval?: { endPhase: number; support: 'ok' | 'signal' | 'polarity' };
  excursion?: { onTarget: boolean; sameBeat: boolean; endPhase: number };
  respiratoryPhase?: 'inspiration' | 'expiration' | 'intermediate';
  cavityCoverage?: number;
  valveRim?: boolean;
  epssEndpoints?: boolean;
  laApOblique?: boolean;
  rvLongEndpoints?: boolean;
}

/** Canonical clinical beam–flow angle thresholds (ASE): ≤20° green (≤6% cos θ error), 21–32° amber, >32° red. */
export const DOPPLER_ANGLE_OK_DEG = 20;
export const DOPPLER_ANGLE_WARN_MARGIN_DEG = 12;
export const DOPPLER_ANGLE_WARN_DEG = DOPPLER_ANGLE_OK_DEG + DOPPLER_ANGLE_WARN_MARGIN_DEG;

export type DopplerAngleQuality = 'ok' | 'warn' | 'invalid';

/** Classify a beam–flow angle (deg) against the acceptable threshold (default 20°). */
export function classifyDopplerAngle(
  angleDeg: number,
  okMaxDeg = DOPPLER_ANGLE_OK_DEG,
): DopplerAngleQuality {
  if (angleDeg <= okMaxDeg) return 'ok';
  if (angleDeg <= okMaxDeg + DOPPLER_ANGLE_WARN_MARGIN_DEG) return 'warn';
  return 'invalid';
}

export const LEVEL_FACTOR: Record<FindingLevel, number> = { ok: 1, warn: 0.75, invalid: 0.3 };

const BLOOD_STRUCTURES = new Set<number>([
  Structure.LvCavity,
  Structure.RvCavity,
  Structure.LaCavity,
  Structure.RaCavity,
  Structure.Lvot,
  Structure.AorticRoot,
  Structure.AscendingAorta,
  Structure.AorticArch,
  Structure.BrachiocephalicArtery,
  Structure.LeftCommonCarotid,
  Structure.LeftSubclavian,
  Structure.Rvot,
  Structure.LaAppendage,
  Structure.RaAppendage,
  Structure.PulmonaryVein,
  Structure.CoronarySinus,
  Structure.DescendingAorta,
  Structure.PulmonaryArtery,
  Structure.Svc,
  Structure.Ivc,
  Structure.HepaticVein,
]);

const STRIP_TOOLS: readonly MeasurementSpec['tool'][] = ['velocity', 'vti', 'auto-vti', 'slope', 'tapse', 'time'];
/** Strip tools whose value is the envelope's height, judged against the Nyquist edge of a PW/TDI strip. */
const NYQUIST_EDGE_TOOLS = new Set<MeasurementSpec['tool']>(['velocity', 'vti', 'auto-vti']);

/** LVOT PW sites: CW there records the aortic jet, so the aliasing remedy moves the sample instead. */
const LVOT_PW_IDS = new Set(['lvot-vti', 'lvot-peak-velocity']);

/**
 * The warn for a PW/TDI velocity or VTI point measured at the scale edge (aliasing), or null when the spec and modality
 * are not judged on it. CW is named only where it records the same flow (a PW/CW spec such as mitral E).
 */
export function nyquistEdgeFinding(spec: MeasurementSpec, modality: string): TechniqueFinding | null {
  if ((modality !== 'pw' && modality !== 'tdi') || !NYQUIST_EDGE_TOOLS.has(spec.tool)) return null;
  const remedy = LVOT_PW_IDS.has(spec.id)
    ? 'Coloca la muestra antes de la aceleración y ajusta la escala o la línea de base.'
    : modality === 'pw' && spec.modalities.includes('cw')
      ? 'Sube la escala o desplaza la línea de base; si no basta, usa CW.'
      : 'Sube la escala o desplaza la línea de base.';
  return { code: 'aliasing', level: 'warn', message: `Pico en el límite de Nyquist (aliasing). ${remedy}` };
}

/** Aortic CW jets, whose misalignment warning names the slide that aligns them. */
const AORTIC_CW_IDS = new Set(['av-vmax', 'av-vti', 'ar-vmax', 'ar-vti']);
/** Mitral CW specs whose placement must cross the diastolic mitral-orifice core, not just the LV cavity. */
const CW_MITRAL_CORE_IDS = new Set(['mitral-e', 'mitral-pht']);
export const CW_MITRAL_CORE_MIN_MPS = 0.25;
/** LV linear measurements an M-mode line must cut along the minor axis, and the obliquity (deg) beyond which it warns. */
const LV_MMODE_LINEAR = new Set(['lv-edd', 'lv-esd', 'ivsd', 'lvpwd']);
export const MMODE_LV_OBLIQUITY_WARN_DEG = 15;

/** Same guidance while placing the cursor and when reviewing a saved strip measurement. */
export function mModeTechniqueWarning(
  spec: MeasurementSpec,
  modality: string,
  viewId: string | null,
  gate: GateContext | null,
): TechniqueFinding | null {
  if (modality !== 'm-mode' && modality !== 'cmm') return null;
  if (spec.id === 'tapse') {
    const angle = gate?.annularMotionAngleDeg;
    if (angle === undefined || spec.maxAngleDeg === undefined || angle <= spec.maxAngleDeg) return null;
    const aim = viewId === 'rv-focused' ? 'Ajusta la sonda' : 'Usa la vista enfocada en el VD';
    return {
      code: 'alignment', level: 'warn',
      message: `El cursor se desvía ${Math.round(angle)}° del movimiento del anillo y puede subestimar el TAPSE. ${aim} y alinea el cursor con la excursión del anillo lateral.`,
    };
  }
  if (modality !== 'm-mode') return null;
  if (spec.id === 'ivc-diameter' || spec.id === 'ivc-diameter-inspiration')
    return {
      code: 'ivc-translation', level: 'warn',
      message: 'La traslación de la VCI con el diafragma puede causar pseudocolapso en modo M fijo. Confirma en 2D el diámetro perpendicular al eje de la VCI en el mismo sitio durante ambas fases respiratorias.',
    };
  const obl = gate?.lvAxisObliquityDeg;
  if (viewId !== 'plax' || !LV_MMODE_LINEAR.has(spec.id) || obl === undefined || obl <= MMODE_LV_OBLIQUITY_WARN_DEG)
    return null;
  // The 1/cos estimate ceases to describe a short-axis cut as the cursor approaches the long axis.
  const over = obl < 45 ? ` en ≈${Math.round((1 / Math.cos((obl * Math.PI) / 180) - 1) * 100)} %` : '';
  return {
    code: 'alignment', level: 'warn',
    message: `Cursor a ${Math.round(obl)}° del eje corto del VI. El corte oblicuo puede sobrestimar la medida${over}. Mide en 2D o usa el modo M anatómico (AMM) perpendicular al eje largo.`,
  };
}

/**
 * Whether the gate of a strip measurement is on its target: the PW/TDI sample volume in one of its structures, the
 * CW/M-mode cursor line across one. Null when the gate does not judge the spec (no placement, or a 2D tool).
 */
export function gateOnTarget(spec: MeasurementSpec, gate: GateContext, modality: string): boolean | null {
  const pl = spec.placement;
  if (!pl || !STRIP_TOOLS.includes(spec.tool)) return null;
  if (spec.id === 'ao-abd-edv' && gate.abdominalAntegradeSign === null) return false;
  return modality === 'pw' || modality === 'tdi'
    ? pl.structures.includes(gate.structure) ||
        (gate.peakFlowStructure !== undefined && pl.structures.includes(gate.peakFlowStructure))
    : gate.lineStructures.some((s) => pl.structures.includes(s));
}

/** Placement note of an LVOT PW sample taken before a dynamic (SAM) obstruction: the report reads the obstruction on it. */
export const LVOT_PW_BEFORE_SAM = 'Muestra en el TSVI antes de la aceleración subaórtica.';

export function evaluateTechnique(spec: MeasurementSpec, ctx: MeasurementContext): TechniqueResult {
  const findings: TechniqueFinding[] = [];
  const add = (code: string, level: FindingLevel, message: string) =>
    findings.push({ code, level, message });

  // modality: Color overlays 2D, so 2D specs accept Color, while Color-only specs (e.g. vena contracta) require Color
  const modalityAllowed =
    spec.modalities.includes(ctx.modality as MeasurementSpec['modalities'][number]) ||
    (ctx.modality === 'color' && spec.modalities.includes('2d') && spec.id !== 'ra-area' && spec.tool !== 'area');
  const modalityFamily = ctx.modality === 'color' ? '2d' : ctx.modality;
  if (!modalityAllowed)
    add(
      'modality',
      'invalid',
      `Modalidad ${modalityLabel(ctx.modality)} no válida para ${spec.label}: requiere ${spec.modalities.map(modalityLabel).join('/')}.`,
    );
  else add('modality', 'ok', `Modalidad ${modalityLabel(ctx.modality)} adecuada.`);

  // view
  const verifiedMitral = spec.id === 'mitral-vti' && ctx.verifiedMitralEnvelope && ctx.modality === 'cw';
  const verifiedTr = spec.id === 'tr-vmax' && ctx.verifiedTrEnvelope && ctx.modality === 'cw';
  const verifiedLvot = spec.id === 'lvot-peak-velocity' && ctx.verifiedLvotEnvelope && ctx.modality === 'cw';
  // A correct subdiaphragmatic plane intentionally leaves the heart, so the
  // cardiac view score is not a measure of abdominal Doppler acquisition.
  const verifiedAbdominal = spec.id === 'ao-abd-edv' && ctx.modality === 'pw' && ctx.gate?.abdominalAntegradeSign != null;
  const verifiedHepatic = spec.id.startsWith('hv-') && ctx.modality === 'pw' &&
    ctx.gate?.structure === Structure.HepaticVein && ctx.gate.flowPresent && ctx.viewId && spec.views.includes(ctx.viewId);
  if (verifiedAbdominal) add('view', 'ok', 'Ventana subcostal con la aorta bajo el diafragma.');
  else if (verifiedHepatic) add('view', 'ok', 'Ventana subcostal con flujo en la vena hepática.');
  else if (verifiedLvot && (ctx.viewId === 'a5c' || ctx.viewId === 'a3c')) add('view', 'ok', 'Ventana apical con cresta CW de origen subaórtico.');
  else if (verifiedTr) add('view', 'ok', 'La ventana muestra una envolvente CW de origen tricuspídeo.');
  else if (!ctx.viewId || !spec.views.includes(ctx.viewId))
    add(
      'view',
      'invalid',
      `Vista ${ctx.viewId ? viewLabel(ctx.viewId) : 'no reconocida'}: ${spec.label} se mide en ${spec.views.map(viewLabel).join('/')}.`,
    );
  else if ((ctx.viewScore ?? 0) < 35)
    add(
      'view-quality',
      'invalid',
      `Vista ${viewLabel(ctx.viewId)} con calidad ${ctx.viewScore ?? 0}/100: plano oblicuo o incompleto; la medida no es válida aunque el número coincida.`,
    );
  else if ((ctx.viewScore ?? 0) < 55)
    add(
      'view-quality',
      'warn',
      `Vista ${viewLabel(ctx.viewId)} con calidad ${ctx.viewScore}/100: optimiza el plano antes de medir.`,
    );
  else if (ctx.viewId === 'a4c' && ['rv-basal', 'rv-mid', 'rv-long'].includes(spec.id))
    add('view', 'warn', 'Para medir el VD sin acortarlo usa la apical enfocada en el VD.');
  else add('view', 'ok', `Vista ${viewLabel(ctx.viewId)} con calidad ${ctx.viewScore}/100.`);

  if (ctx.respiratoryPhase && (spec.id === 'ivc-diameter' || spec.id === 'ivc-diameter-inspiration')) {
    const inspiration = spec.id === 'ivc-diameter-inspiration';
    const matches = ctx.respiratoryPhase === (inspiration ? 'inspiration' : 'expiration');
    if (!matches) add('respiration', ctx.respiratoryPhase === 'intermediate' ? 'warn' : 'invalid',
      inspiration ? 'Mide la VCI durante la inspiración.' : 'Mide la VCI al final de la espiración.');
  }

  if (ctx.spectralPoint && spec.direction) {
    const { signedMps, supported, reversedS } = ctx.spectralPoint;
    const direction = reversedS ? -1 : spec.direction;
    if (!(direction === 'either' ? Math.abs(signedMps) > 0 : signedMps * direction > 0))
      add('polarity', 'invalid', 'La dirección del flujo o del movimiento no corresponde a la onda seleccionada. Revisa la inversión del espectro.');
    if (!supported) add('signal', 'invalid', 'Marca el pico sobre la banda espectral de la columna adquirida.');
    // The last PW column before QRS is valid for descending-aortic EDV.
    // Chamber ED calipers instead wait until the mitral A wave has ended.
    const w = ctx.phaseMarks && (spec.id === 'ao-desc-edv' || spec.id === 'ao-abd-edv'
      ? { lo: -0.03, hi: Math.min(0.05, ctx.phaseMarks.ejectionStart / 2), label: 'telediástole al inicio del QRS' }
      : phaseWindow(spec.phase, ctx.phaseMarks));
    if (w && spec.id === 'hv-d' && ctx.phaseMarks?.tricuspidOpen !== undefined) {
      w.lo = ctx.phaseMarks.tricuspidOpen - 0.02;
      w.label = 'diástole precoz (onda D hepática)';
    }
    const valid = w && inWindow(ctx.phase, w.lo, w.hi);
    add('phase', valid ? 'ok' : 'invalid', valid ? `Columna en ${w.label}.`
      : w ? `El pico debe estar en ${w.label}.` : 'No se identifica esa onda en este latido.');
  }

  if (ctx.atrialInterval) {
    const m = ctx.phaseMarks;
    const { endPhase, support } = ctx.atrialInterval;
    // Allow the longer venous reversal to extend beyond mitral closure.
    const valid = m?.hasAWave && Math.abs(ctx.phase - m.aStart) <= 0.08 &&
      endPhase > ctx.phase && endPhase >= m.aEnd - 0.08 &&
      endPhase <= m.aEnd + (spec.id === 'pv-ar-duration' ? 0.12 : 0.08);
    if (!valid) add('phase', 'invalid', 'Marca el inicio y el final de una misma onda de contracción auricular.');
    if (support === 'signal') add('signal', 'invalid', 'El intervalo debe contener una onda visible en la muestra PW actual.');
    if (support === 'polarity') add('polarity', 'invalid', 'Comprueba la dirección de la onda entre los dos extremos.');
  }

  if (ctx.excursion) {
    const { sameBeat, endPhase } = ctx.excursion;
    const ed = ctx.phaseMarks && phaseWindow('ed', ctx.phaseMarks);
    const es = ctx.phaseMarks && phaseWindow('es', ctx.phaseMarks);
    // The two columns refer to the same ventricular contraction, including a sweep wrap.
    if (!sameBeat || !ed || !es || !inWindow(ctx.phase, ed.lo, ed.hi) || !inWindow(endPhase, es.lo, es.hi))
      add('phase', 'invalid', 'Marca primero la telediástole y después la telesístole del mismo latido.');
  }

  // Frame or the selected vertical M-mode column.
  if (
    ctx.phaseMarks &&
    spec.phase !== 'any' &&
    (spec.tool === 'caliper' || spec.tool === 'simpson' || spec.tool === 'area')
  ) {
    const opening = spec.id === 'la-volume' || spec.id === 'la-ap' ? ctx.phaseMarks.mitralOpen
      : spec.id === 'ra-area' ? ctx.phaseMarks.tricuspidOpen : undefined;
    const valve = spec.id === 'la-volume' || spec.id === 'la-ap' ? 'mitral' : 'tricuspídea';
    const w = opening !== undefined
      ? { lo: opening - 0.10, hi: opening, label: `telesístole previa a la apertura ${valve}` }
      : phaseWindow(spec.phase, ctx.phaseMarks);
    if (w) {
      if (inWindow(ctx.phase, w.lo, w.hi)) add('phase', 'ok', `Cuadro en ${w.label}.`);
      else {
        // how far from the window (fraction of RR)
        const p = ((ctx.phase % 1) + 1) % 1;
        const dist = Math.min(
          Math.abs(p - w.lo),
          Math.abs(p - w.hi),
          Math.abs(p - 1 - w.lo),
          Math.abs(p + 1 - w.hi),
        );
        add(
          'phase',
          spec.phase === 'ed' || spec.tool === 'area' || spec.id === 'epss' || dist > 0.12 ? 'invalid' : 'warn',
          ctx.modality === 'm-mode'
            ? `Columna fuera de ${w.label} (fase ${(p * 100).toFixed(0)} % del ciclo): mide en la columna de ese instante del modo M.`
            : `Cuadro fuera de ${w.label} (fase ${(p * 100).toFixed(0)} % del ciclo): usa el cine para elegir el cuadro correcto.`,
        );
      }
    }
  }

  // placement
  if (spec.id === 'lvot-vti' && ctx.lvotPwSamSite === 'accelerating')
    add('placement', 'invalid', 'La muestra alcanza el chorro obstructivo. Retírala hacia el VI hasta obtener flujo laminar.');
  else if (spec.id === 'lvot-vti' && ctx.lvotPwSamSite === 'proximal')
    add('placement', 'ok', LVOT_PW_BEFORE_SAM);
  else if (verifiedMitral) add('placement', 'ok', 'La envolvente diastólica procede de las puntas mitrales.');
  else if (verifiedLvot) add('placement', 'ok', 'La cresta de eyección procede del TSVI subaórtico.');
  else if (verifiedTr) add('placement', 'ok', 'La cresta sistólica procede del chorro que entra en la aurícula derecha.');
  else if (ctx.epssEndpoints !== undefined)
    add('placement', ctx.epssEndpoints ? 'ok' : 'invalid', ctx.epssEndpoints
      ? 'Punto E y borde endocárdico del septo identificados.'
      : 'Mide desde la punta de la valva mitral anterior hasta la cara del septo que mira al VI.');
  else if (ctx.excursion && !ctx.excursion.onTarget)
    add('placement', 'invalid', 'Ambos extremos deben seguir el anillo lateral o la pared libre adyacente.');
  else if (spec.placement) {
    const pl = spec.placement;
    // a caliper on the M-mode trace has no 2D segment: like the strip tools, it is placed by its cursor line
    const onTrace = spec.tool === 'caliper' && modalityFamily === 'm-mode' && !ctx.segmentStructures;
    if (STRIP_TOOLS.includes(spec.tool) || onTrace) {
      const g = ctx.gate;
      if (!g) add('placement', 'warn', 'Sin información del volumen de muestra.');
      else if (modalityFamily === 'pw' || modalityFamily === 'tdi') {
        if (gateOnTarget(spec, g, modalityFamily))
          add('placement', 'ok', `Volumen de muestra en ${pl.label}.`);
        else
          add(
            'placement',
            'invalid',
            `Volumen de muestra fuera de posición (${structureName(g.structure)}): debe estar en ${pl.label}.`,
          );
      } else {
        // CW / M-mode: the cursor line must cross the target
        const hit = g.lineStructures.some((s) => pl.structures.includes(s));
        const missedMitralCore =
          modalityFamily === 'cw' &&
          CW_MITRAL_CORE_IDS.has(spec.id) &&
          g.cwMitralCoreMps !== undefined &&
          g.cwMitralCoreMps < CW_MITRAL_CORE_MIN_MPS;
        if (!hit) add('placement', 'invalid', `La línea del cursor no atraviesa ${pl.label}.`);
        else if (missedMitralCore)
          add(
            'placement',
            'invalid',
            'La línea CW no cruza el núcleo del llenado mitral: alinéala con el color sobre las puntas mitrales.',
          );
        else add('placement', 'ok', `La línea del cursor atraviesa ${pl.label}.`);
      }
    } else if (
      spec.tool === 'caliper' &&
      ctx.segmentStructures &&
      ctx.segmentStructures.length > 2
    ) {
      const seg = ctx.segmentStructures;
      const n = seg.length;
      const inTarget = seg.filter((s) => pl.structures.includes(s)).length / n;
      if (spec.id === 'rv-long') {
        if (ctx.rvLongEndpoints === undefined)
          add('placement', 'warn', 'Incluye en la imagen el anillo tricuspídeo y el ápex del VD para comprobar la longitud.');
        else if (!ctx.rvLongEndpoints)
          add('placement', 'invalid', 'Une el centro del anillo tricuspídeo con el extremo endocárdico del ápex del VD.');
        else add('placement', 'ok', 'Eje largo desde el anillo tricuspídeo hasta el ápex del VD.');
      } else if (pl.segment === 'cavity') {
        const blood = seg.filter((s) => BLOOD_STRUCTURES.has(s)).length / n;
        if (inTarget < 0.5)
          add(
            'placement',
            'invalid',
            `El caliper no está sobre ${pl.label} (${(inTarget * 100).toFixed(0)} % del segmento en la estructura esperada).`,
          );
        else if (blood < 0.8)
          add(
            'placement',
            'warn',
            `El caliper incluye pared (${((1 - blood) * 100).toFixed(0)} % del segmento fuera de la cavidad): mide de borde interno a borde interno.`,
          );
        else add('placement', 'ok', `Caliper sobre ${pl.label}.`);
        const ends = ctx.segmentEndsOutside;
        // The aortic root's wall carries its lumen label and the root is measured leading edge to leading edge, so
        // one end of a correct caliper always reads «lumen» beyond it: the check cannot judge it.
        if (ends && blood >= 0.8 && spec.id !== 'aortic-root') {
          // An end is on a border when, 3 px past it, the map shows tissue or a blood space other than the one the
          // caliper ends in: the LVOT's posterior end and the LA AP's anterior end sit on thin walls (aortomitral
          // curtain, posterior aortic wall) with the aortic root or the LA right behind. Tissue only flagged 10/10
          // correct auto-PLAX LVOT and LA AP calipers; this rule flags 0/10, and still 10/10 at 0.4 cm short per end.
          const inside = [seg[0], seg[n - 1]];
          const endsOnBorder = ends.filter(
            (s, i) => s !== Structure.None && (!BLOOD_STRUCTURES.has(s) || s !== inside[i]),
          ).length;
          if (endsOnBorder < 2)
            add(
              'edges',
              'warn',
              'Un extremo del caliper queda dentro de la cavidad, no sobre el borde endocárdico: la medida subestima el diámetro.',
            );
          else add('edges', 'ok', 'Extremos sobre los bordes endocárdicos.');
        }
      } else if (pl.segment === 'jet' || pl.segment === 'space') {
        const aortic = spec.id === 'ar-vena-contracta';
        const pisa = pisaTargetFor(spec.id);
        const side = pisa === 'ar' ? 'Mide el radio PISA hacia la raíz aórtica, por encima de las cúspides.'
          : pisa === 'tr' ? 'Mide el radio PISA desde el orificio tricuspídeo hacia el VD.'
          : 'Mide el radio PISA hacia el lado ventricular (VI) del orificio mitral, no hacia la aurícula izquierda.';
        const neck = aortic
          ? ctx.aorticNeckPlacement
          : pisa
            ? ctx.pisaPlacement ?? (pisa === 'mr' ? ctx.mitralPisaPlacement : undefined)
            : spec.id === 'mr-vena-contracta'
              ? ctx.mitralNeckPlacement
              : 'ok';
        if (neck !== 'ok') {
          const msg = pisa
            ? neck === 'side'
              ? side
              : neck === 'site'
                ? `Sitúa un extremo del cáliper en el orificio de la válvula ${PISA[pisa].valve} y el otro en el borde de aliasing.`
                : `Congela un cuadro ${pisa === 'ar' ? 'diastólico' : 'sistólico'} con color visible en la insuficiencia ${PISA[pisa].valve} para medir el radio PISA.`
            : neck === 'angle'
              ? 'Orienta el cáliper perpendicular al chorro en su cuello.'
              : neck === 'site'
                ? aortic
                  ? 'Sitúa el cáliper justo bajo la válvula aórtica, en el cuello del chorro.'
                  : 'Sitúa el cáliper inmediatamente después de la coaptación, en el cuello del chorro.'
                : aortic
                  ? 'Congela un cuadro diastólico con color visible en el cuello de la insuficiencia aórtica.'
                  : 'Congela un cuadro sistólico con color visible en el cuello de la insuficiencia mitral.';
          add('placement', 'invalid', msg);
        } else if (pisa && !seg.some(st => pisaProximalBlood(pisa, st))) {
          add('placement', 'invalid', side);
        } else if (inTarget < (pl.segment === 'space' ? 0.8 : 0.5))
          add(
            'placement',
            'invalid',
            `El caliper no está sobre ${pl.label} (${(inTarget * 100).toFixed(0)} % del segmento en la zona esperada).`,
          );
        else {
          add('placement', 'ok', `Caliper sobre ${pl.label}.`);
          // a space is measured layer to layer: just beyond an end that stops inside it the effusion continues
          const short = pl.segment === 'space' && ctx.segmentEndsOutside?.some((s) => pl.structures.includes(s));
          if (short)
            add('edges', 'warn', 'Un extremo del caliper queda dentro del derrame: llévalo de la hoja visceral a la parietal.');
        }
      } else {
        if (inTarget < 0.6)
          add(
            'placement',
            'invalid',
            `El caliper no atraviesa ${pl.label} (${(inTarget * 100).toFixed(0)} % del segmento en la pared).`,
          );
        else if (inTarget < 0.85)
          add(
            'placement',
            'warn',
            `El caliper se sale de la pared (${(inTarget * 100).toFixed(0)} % del segmento en la pared): ajusta los extremos a los bordes.`,
          );
        else add('placement', 'ok', `Caliper a través de ${pl.label}.`);
      }
    } else if (ctx.valveRim !== undefined) {
      const interior = ctx.segmentStructures ?? [];
      const inOrifice = interior.filter(s => pl.structures.includes(s)).length;
      const valid = ctx.valveRim && inOrifice > 0.6 * interior.length;
      add('placement', valid ? 'ok' : 'invalid', valid ? `Trazado sobre ${pl.label}.`
        : `Sigue el borde interno de las valvas para delimitar ${pl.label}.`);
    } else if ((spec.tool === 'simpson' || spec.tool === 'area') && ctx.segmentStructures?.length) {
      const inside =
        ctx.segmentStructures.filter(
          (s) => pl.structures.includes(s) || (pl.structures.includes(Structure.LvCavity) &&
            (s === Structure.PapillaryMuscle || s === Structure.Chordae ||
              (spec.phase === 'ed' && (s === Structure.MitralAnterior || s === Structure.MitralPosterior)))),
        ).length / ctx.segmentStructures.length;
      const chamber = pl.structures.includes(Structure.LaCavity)
        ? 'de la AI'
        : pl.structures.includes(Structure.RaCavity) ? 'de la AD' : pl.structures.includes(Structure.RvCavity)
          ? 'del VD'
          : 'del VI';
      if (inside < 0.7)
        add(
          'placement',
          'invalid',
          `El trazado no sigue el borde ${chamber} (${(inside * 100).toFixed(0)} % del área dentro de la cavidad).`,
        );
      else if (inside < 0.85)
        add('placement', 'warn', `El trazado se aleja del borde ${chamber} en parte del contorno.`);
      else add('placement', 'ok', `Trazado sobre el borde ${chamber}.`);
    }
  }

  if (ctx.cavityCoverage !== undefined && ctx.cavityCoverage < 0.25)
    add('coverage', 'invalid', `El trazado cubre solo el ${(100 * ctx.cavityCoverage).toFixed(0)} % de la cavidad visible. Sigue todo el endocardio.`);

  // alignment
  // a verified envelope is graded on its shape, not on a measured angle: no «dentro de 20°» it was never checked against
  if (modalityFamily === 'm-mode' || modalityFamily === 'cmm') {
    // A caliper drawn in the accompanying 2D sector does not use the fixed M-line.
    const warning = !ctx.segmentStructures && mModeTechniqueWarning(spec, modalityFamily, ctx.viewId, ctx.gate);
    if (warning) findings.push(warning);
  } else if (verifiedMitral) add('alignment', 'ok', 'La línea CW recoge el núcleo del llenado mitral.');
  else if (verifiedTr || verifiedLvot) add('alignment', 'ok', 'El haz recoge la cresta del chorro.');
  else if (spec.id === 'ao-abd-edv' && ctx.gate && (ctx.gate.flowAngleDeg ?? 90) > DOPPLER_ANGLE_WARN_DEG) {
    const angle = ctx.gate.flowAngleDeg ?? 90;
    add('alignment', angle >= 89 ? 'invalid' : 'warn',
      'Haz oblicuo sobre la aorta abdominal. Comprueba la inversión respecto a la eyección. La velocidad proyectada subestima la real.');
  } else if (spec.maxAngleDeg !== undefined && ctx.gate) {
    const a = ctx.gate.flowAngleDeg;
    if (a === null || !ctx.gate.flowPresent)
      add(
        'alignment',
        'warn',
        'Sin flujo en el volumen de muestra en el instante de la medida: no se puede juzgar la alineación.',
      );
    else {
      const q = classifyDopplerAngle(a, spec.maxAngleDeg);
      const rounded = Number(a.toFixed(1));
      const limit = q === 'invalid' ? spec.maxAngleDeg + DOPPLER_ANGLE_WARN_MARGIN_DEG : spec.maxAngleDeg;
      const angle = a > limit && rounded === limit ? '>' + limit : rounded.toLocaleString('es');
      if (q === 'ok')
        add('alignment', 'ok', `Ángulo haz–flujo ${angle}° (≤ ${spec.maxAngleDeg}°).`);
      else if (q === 'warn')
        add(
          'alignment',
          'warn',
          `Ángulo haz–flujo ${angle}°: la velocidad se subestima un ${((1 - Math.cos((a * Math.PI) / 180)) * 100).toFixed(0)} % (cos θ).` +
            // the aortic jet leaves the chest below the apex: sliding down within the apical plane brings it under 20°
            (AORTIC_CW_IDS.has(spec.id) ? ' Desliza la sonda hacia abajo sin perder el plano apical.' : ''),
        );
      else
        add(
          'alignment',
          'invalid',
          `Ángulo haz–flujo ${angle}°: subestimación del ${((1 - Math.cos((a * Math.PI) / 180)) * 100).toFixed(0)} %; realinea la sonda con el chorro.`,
        );
    }
  }

  // a pulsed spectrum wraps at Nyquist and never clips: a peak measured at the scale edge may be cut by aliasing
  const edge = ctx.atNyquistEdge ? nyquistEdgeFinding(spec, ctx.modality) : null;
  if (edge) findings.push(edge);

  // the chamber cut by the depth of the sector (Simpson, decision 180)
  if ((spec.tool === 'simpson' || spec.tool === 'area') && ctx.cutByDepth) {
    const chamber = spec.placement?.structures.includes(Structure.LaCavity)
      ? 'La AI'
      : spec.placement?.structures.includes(Structure.RaCavity) ? 'La AD'
      : spec.placement?.structures.includes(Structure.RvCavity)
        ? 'El VD'
        : 'El VI';
    add(
      'depth',
      'invalid',
      `${chamber} se sale del sector por abajo: aumenta la profundidad hasta ver entero su borde profundo; la medida se subestima.`,
    );
  }

  if (ctx.laApOblique)
    add('alignment', 'warn', 'Mide la AI perpendicular al eje de la raíz aórtica.');

  // foreshortening (Simpson)
  if (
    spec.tool === 'simpson' &&
    ctx.longAxisCm !== undefined &&
    ctx.trueLongAxisCm !== undefined &&
    ctx.trueLongAxisCm > 0
  ) {
    const ratio = ctx.longAxisCm / ctx.trueLongAxisCm;
    if (ratio < 0.82)
      add(
        'foreshortening',
        'invalid',
        `Ápex acortado: longitud trazada ${ctx.longAxisCm.toFixed(1)} cm frente a ${ctx.trueLongAxisCm.toFixed(1)} cm del modelo (${((1 - ratio) * 100).toFixed(0)} % menos); el volumen se subestima.`,
      );
    else if (ratio < 0.92)
      add(
        'foreshortening',
        'warn',
        `Ligero acortamiento apical (longitud ${ctx.longAxisCm.toFixed(1)} vs ${ctx.trueLongAxisCm.toFixed(1)} cm).`,
      );
    else add('foreshortening', 'ok', 'Eje largo completo (sin acortamiento).');
  }
  if (ctx.userAssisted)
    add(
      'assisted',
      'ok',
      spec.tool === 'simpson'
        ? 'Contorno endocárdico trazado automáticamente; revisa que siga el borde interno.'
        : 'Envolvente trazada automáticamente; revisa que siga la señal más densa.',
    );

  let score = 1;
  for (const f of findings) score *= LEVEL_FACTOR[f.level];
  return { score, findings };
}

export function structureName(id: number): string {
  const names: Partial<Record<number, string>> = {
    [Structure.None]: 'fuera del corazón',
    [Structure.LvCavity]: 'cavidad del VI',
    [Structure.LvWallSeptal]: 'septo',
    [Structure.LvWallLateral]: 'pared lateral del VI',
    [Structure.LvWallAnterior]: 'pared anterior del VI',
    [Structure.LvWallInferior]: 'pared inferior o inferolateral del VI',
    [Structure.LvApex]: 'ápex del VI',
    [Structure.PapillaryMuscle]: 'músculo papilar',
    [Structure.RvCavity]: 'cavidad del VD',
    [Structure.RvWall]: 'pared libre del VD',
    [Structure.Rvot]: 'TSVD',
    [Structure.PulmonaryArtery]: 'arteria pulmonar',
    [Structure.Svc]: 'vena cava superior',
    [Structure.Ivc]: 'vena cava inferior',
    [Structure.HepaticVein]: 'vena hepática',
    [Structure.Diaphragm]: 'diafragma',
    [Structure.EpicardialFat]: 'grasa epicárdica',
    [Structure.RvPapillary]: 'músculo papilar del VD',
    [Structure.LaCavity]: 'aurícula izquierda',
    [Structure.LaWall]: 'pared de la AI',
    [Structure.RaCavity]: 'aurícula derecha',
    [Structure.RaWall]: 'pared de la AD',
    [Structure.MitralAnterior]: 'valva mitral anterior',
    [Structure.MitralPosterior]: 'valva mitral posterior',
    [Structure.TricuspidValve]: 'válvula tricúspide',
    [Structure.AorticValve]: 'válvula aórtica',
    [Structure.AorticRoot]: 'raíz aórtica',
    [Structure.AscendingAorta]: 'aorta ascendente',
    [Structure.AorticArch]: 'arco aórtico',
    [Structure.BrachiocephalicArtery]: 'tronco braquiocefálico',
    [Structure.LeftCommonCarotid]: 'arteria carótida común izquierda',
    [Structure.LeftSubclavian]: 'arteria subclavia izquierda',
    [Structure.Lvot]: 'TSVI',
    [Structure.PulmonaryValve]: 'válvula pulmonar',
    [Structure.InteratrialSeptum]: 'septo interauricular',
    [Structure.MitralAnnulus]: 'anillo mitral',
    [Structure.TricuspidAnnulus]: 'anillo tricuspídeo',
    [Structure.Chordae]: 'cuerdas tendinosas',
    [Structure.Pericardium]: 'pericardio',
    [Structure.PericardialEffusion]: 'derrame pericárdico',
    [Structure.ModeratorBand]: 'banda moderadora',
    [Structure.LaAppendage]: 'orejuela izquierda',
    [Structure.RaAppendage]: 'orejuela derecha',
    [Structure.AortomitralCurtain]: 'cortina aortomitral',
    [Structure.Esophagus]: 'esófago',
    [Structure.PosteriorMediastinum]: 'mediastino posterior',
    [Structure.SuperiorMediastinum]: 'mediastino superior',
    [Structure.PericardialFat]: 'grasa pericárdica',
    [Structure.PulmonaryVein]: 'vena pulmonar',
    [Structure.CoronarySinus]: 'seno coronario',
    [Structure.Lung]: 'pulmón',
    [Structure.Rib]: 'costilla',
    [Structure.Sternum]: 'esternón',
    [Structure.Liver]: 'hígado',
    [Structure.Spine]: 'columna vertebral',
    [Structure.Stomach]: 'estómago',
    [Structure.ChestWall]: 'pared torácica',
    [Structure.DescendingAorta]: 'aorta descendente',
  };
  return names[id] ?? `estructura ${id}`;
}

/** Tissue helper for callers building contexts from polar maps. */
export const isBloodTissue = (t: number): boolean => t === Tissue.Blood;
