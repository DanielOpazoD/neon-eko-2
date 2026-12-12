import { viewLabel } from '@/simulator/windows/viewLabels';
import { modalityLabel } from '@/simulator/renderer/modality';
import type { MeasurementSpec, PhaseRequirement } from '@/simulator/measurements/protocol';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';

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

/** Cardiac phase landmarks as fractions of the RR interval (from the beat tables). */
export interface PhaseMarks {
  ejectionStart: number;
  ejectionEnd: number;
  /** The smallest cavity (decision 245); aortic closure when omitted. */
  endSystole?: number;
  tricuspidOpen?: number;
  mitralOpen: number;
  eEnd: number;
  aStart: number;
  aEnd: number;
  hasAWave: boolean;
}

export interface GateContext {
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
}

export interface MeasurementContext {
  lvotPwSamSite?: 'proximal' | 'accelerating';
  mitralNeckPlacement?: 'ok' | 'unseen' | 'site' | 'angle';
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

const LEVEL_FACTOR: Record<FindingLevel, number> = { ok: 1, warn: 0.75, invalid: 0.3 };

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

function phaseWindow(
  req: PhaseRequirement,
  m: PhaseMarks,
): { lo: number; hi: number; label: string } | null {
  switch (req) {
    case 'ed':
      return { lo: -0.06, hi: 0.04, label: 'telediástole (inicio del QRS)' };
    case 'es':
      // from aortic closure to the smallest cavity, which a regurgitant mitral valve delays to its opening (decision 245)
      return {
        lo: m.ejectionEnd - 0.05,
        hi: Math.max(m.ejectionEnd, m.endSystole ?? m.ejectionEnd) + 0.05,
        label: 'telesístole (cierre aórtico a cavidad mínima)',
      };
    case 'mid-systole':
      return {
        lo: m.ejectionStart + 0.15 * (m.ejectionEnd - m.ejectionStart),
        hi: m.ejectionStart + 0.7 * (m.ejectionEnd - m.ejectionStart),
        label: 'mesosístole (válvula aórtica abierta)',
      };
    case 'systole':
      return { lo: m.ejectionStart - 0.02, hi: m.ejectionEnd + 0.02, label: 'sístole' };
    case 'early-diastole':
      return { lo: m.mitralOpen - 0.02, hi: m.eEnd + 0.05, label: 'diástole precoz (onda E)' };
    case 'late-diastole':
      return m.hasAWave
        ? { lo: m.aStart - 0.02, hi: m.aEnd + 0.03, label: 'diástole tardía (onda A)' }
        : null;
    default:
      return null;
  }
}

function inWindow(phase: number, lo: number, hi: number): boolean {
  const p = ((phase % 1) + 1) % 1;
  // windows may wrap around 0
  const test = (x: number) => x >= lo && x <= hi;
  return test(p) || test(p - 1) || test(p + 1);
}

const STRIP_TOOLS: readonly MeasurementSpec['tool'][] = ['velocity', 'vti', 'auto-vti', 'slope', 'tapse', 'time'];

/**
 * Whether the gate of a strip measurement is on its target: the PW/TDI sample volume in one of its structures, the
 * CW/M-mode cursor line across one. Null when the gate does not judge the spec (no placement, or a 2D tool).
 */
export function gateOnTarget(spec: MeasurementSpec, gate: GateContext, modality: string): boolean | null {
  const pl = spec.placement;
  if (!pl || !STRIP_TOOLS.includes(spec.tool)) return null;
  return modality === 'pw' || modality === 'tdi'
    ? pl.structures.includes(gate.structure) ||
        (gate.peakFlowStructure !== undefined && pl.structures.includes(gate.peakFlowStructure))
    : gate.lineStructures.some((s) => pl.structures.includes(s));
}

export function evaluateTechnique(spec: MeasurementSpec, ctx: MeasurementContext): TechniqueResult {
  const findings: TechniqueFinding[] = [];
  const add = (code: string, level: FindingLevel, message: string) =>
    findings.push({ code, level, message });

  // modality: Color overlays 2D, so 2D specs accept Color, while Color-only specs (e.g. vena contracta) require Color
  const modalityAllowed =
    spec.modalities.includes(ctx.modality as MeasurementSpec['modalities'][number]) ||
    (ctx.modality === 'color' && spec.modalities.includes('2d'));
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
  if (verifiedLvot && (ctx.viewId === 'a5c' || ctx.viewId === 'a3c')) add('view', 'ok', 'Ventana apical con cresta CW de origen subaórtico.');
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
  else add('view', 'ok', `Vista ${viewLabel(ctx.viewId)} con calidad ${ctx.viewScore}/100.`);

  // phase (only for frame-based measurements; spectral tools pick their own instant)
  if (
    ctx.phaseMarks &&
    spec.phase !== 'any' &&
    (spec.tool === 'caliper' || spec.tool === 'simpson')
  ) {
    const opening = spec.id === 'la-volume' ? ctx.phaseMarks.mitralOpen
      : spec.id === 'ra-area' ? ctx.phaseMarks.tricuspidOpen : undefined;
    const valve = spec.id === 'la-volume' ? 'mitral' : 'tricuspídea';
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
          dist > 0.12 ? 'invalid' : 'warn',
          `Cuadro fuera de ${w.label} (fase ${(p * 100).toFixed(0)} % del ciclo): usa el cine para elegir el cuadro correcto.`,
        );
      }
    }
  }

  // placement
  if (spec.id === 'lvot-vti' && ctx.lvotPwSamSite === 'accelerating')
    add('placement', 'invalid', 'La muestra alcanza el chorro obstructivo. Retírala hacia el VI hasta obtener flujo laminar.');
  else if (spec.id === 'lvot-vti' && ctx.lvotPwSamSite === 'proximal')
    add('placement', 'ok', 'Muestra en el TSVI antes de la aceleración subaórtica.');
  else if (verifiedMitral) add('placement', 'ok', 'La envolvente diastólica procede de las puntas mitrales.');
  else if (verifiedLvot) add('placement', 'ok', 'La cresta de eyección procede del TSVI subaórtico.');
  else if (verifiedTr) add('placement', 'ok', 'La cresta sistólica procede del chorro que entra en la aurícula derecha.');
  else if (spec.placement) {
    const pl = spec.placement;
    if (STRIP_TOOLS.includes(spec.tool)) {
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
        const hit = gateOnTarget(spec, g, modalityFamily);
        if (hit) add('placement', 'ok', `La línea del cursor atraviesa ${pl.label}.`);
        else add('placement', 'invalid', `La línea del cursor no atraviesa ${pl.label}.`);
      }
    } else if (
      spec.tool === 'caliper' &&
      ctx.segmentStructures &&
      ctx.segmentStructures.length > 2
    ) {
      const seg = ctx.segmentStructures;
      const n = seg.length;
      const inTarget = seg.filter((s) => pl.structures.includes(s)).length / n;
      if (pl.segment === 'cavity') {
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
      } else if (pl.segment === 'jet') {
        if (spec.id === 'mr-vena-contracta' && ctx.mitralNeckPlacement !== 'ok') {
          const msg =
            ctx.mitralNeckPlacement === 'angle'
              ? 'Orienta el cáliper perpendicular al chorro en su cuello.'
              : ctx.mitralNeckPlacement === 'site'
                ? 'Sitúa el cáliper inmediatamente después de la coaptación, en el cuello del chorro.'
                : 'Congela un cuadro sistólico con color visible en el cuello de la insuficiencia mitral.';
          add('placement', 'invalid', msg);
        } else if (inTarget < 0.5)
          add(
            'placement',
            'invalid',
            `El caliper no está sobre ${pl.label} (${(inTarget * 100).toFixed(0)} % del segmento en la zona esperada).`,
          );
        else add('placement', 'ok', `Caliper sobre ${pl.label}.`);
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
    } else if (spec.tool === 'simpson' && ctx.segmentStructures && ctx.segmentStructures.length) {
      const inside =
        ctx.segmentStructures.filter(
          (s) => pl.structures.includes(s) || (pl.structures.includes(Structure.LvCavity) && s === Structure.PapillaryMuscle),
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

  // alignment
  // a verified envelope is graded on its shape, not on a measured angle: no «dentro de 20°» it was never checked against
  if (verifiedMitral) add('alignment', 'ok', 'La línea CW recoge el núcleo del llenado mitral.');
  else if (verifiedTr || verifiedLvot) add('alignment', 'ok', 'El haz recoge la cresta del chorro.');
  else if (spec.maxAngleDeg !== undefined && ctx.gate) {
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
          `Ángulo haz–flujo ${angle}°: la velocidad se subestima un ${((1 - Math.cos((a * Math.PI) / 180)) * 100).toFixed(0)} % (cos θ).`,
        );
      else
        add(
          'alignment',
          'invalid',
          `Ángulo haz–flujo ${angle}°: subestimación del ${((1 - Math.cos((a * Math.PI) / 180)) * 100).toFixed(0)} %; realinea la sonda con el chorro.`,
        );
    }
  }

  // the chamber cut by the depth of the sector (Simpson, decision 180)
  if (spec.tool === 'simpson' && ctx.cutByDepth) {
    const chamber = spec.placement?.structures.includes(Structure.LaCavity)
      ? 'La AI'
      : spec.placement?.structures.includes(Structure.RvCavity)
        ? 'El VD'
        : 'El VI';
    add(
      'depth',
      'invalid',
      `${chamber} se sale del sector por abajo: aumenta la profundidad hasta ver entero su borde profundo; el volumen trazado se subestima.`,
    );
  }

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
