import type { Measurement } from '@/simulator/measurements/types';
import type { BeatStrainResult, TriplaneStrainView } from './echoStrainFlow';

/** Pixel-only Auto-Strain GLS snapshot eligible for the assisted AI report block (A5C & foreshortened excluded). */
export interface AiStrainSnapshot {
  kind: 'strain';
  studyKey: string;
  sessionEpoch: number;
  glsPct: number;
  /** Number of canonical apical planes fused (1 = parcial, 2 = 2P, 3 = 3P). */
  viewCount: 1 | 2 | 3;
  viewsAcquired: TriplaneStrainView[];
  primaryView: TriplaneStrainView;
  /** Present on beats tracked at AVC. Older snapshots used a peak search. */
  layer?: BeatStrainResult['layer'];
  /** Longitudinal strain at AVC for AHA segments 1..16. The apical cap is anatomical only. */
  segments: Record<number, number>;
  modelVersion: string;
  capturedAt: string;
}

/** Pixel-only PLAX end-diastolic (TD) + mid-systolic (MS) LVOT snapshot. */
export interface AiPlaxSnapshot {
  kind: 'plax';
  studyKey: string;
  sessionEpoch: number;
  phaseTag: 'TD' | 'live';
  ivsdMm: number | null;
  lveddMm: number | null;
  lvpwdMm: number | null;
  aoRootMm: number | null;
  lvotMm: number | null;
  lvotPhaseTag: 'MS' | 'live' | null;
  viewConfidence: number;
  modelVersion: string;
  capturedAt: string;
}

/** Pixel-only multi-chamber apical/RV/PSAX quantitative snapshot. */
export interface AiChamberSnapshot {
  kind: 'chambers';
  studyKey: string;
  sessionEpoch: number;
  viewLabel: string;
  efPct: number | null;
  efKind: 'biplane' | 'single' | null;
  edvMl: number | null;
  esvMl: number | null;
  laviMlM2: number | null;
  laviKind: 'biplane' | 'single' | null;
  laAreaCm2: number | null;
  rvAreaCm2: number | null;
  facPct: number | null;
  raAreaCm2: number | null;
  confidence: number;
  modelVersion: string;
  capturedAt: string;
}

export type AiReportSnapshot = AiStrainSnapshot | AiPlaxSnapshot | AiChamberSnapshot;
export type AiReportBlockKind = AiReportSnapshot['kind'];

/** Independent study-scoped assisted AI summary kept strictly outside `measurements[]`. */
export interface AiStudyReport {
  studyKey: string;
  strain?: AiStrainSnapshot;
  plax?: AiPlaxSnapshot;
  chambers?: AiChamberSnapshot;
}

export function aiReportBlockCount(report: AiStudyReport | null | undefined): number {
  if (!report) return 0;
  return (report.strain ? 1 : 0) + (report.plax ? 1 : 0) + (report.chambers ? 1 : 0);
}

/** Filtered render-time view of `AiStudyReport` respecting manual-measurement precedence. */
export interface FilteredAiStudyReport {
  strain: AiStrainSnapshot | null;
  plax: {
    phaseTag: 'TD' | 'live';
    ivsdMm: number | null;
    lveddMm: number | null;
    lvpwdMm: number | null;
    aoRootMm: number | null;
    lvotMm: number | null;
    lvotPhaseTag: 'MS' | 'live' | null;
    suppressedCount: number;
  } | null;
  chambers: {
    viewLabel: string;
    efPct: number | null;
    efKind: 'biplane' | 'single' | null;
    laviMlM2: number | null;
    laviKind: 'biplane' | 'single' | null;
    rvAreaCm2: number | null;
    facPct: number | null;
    raAreaCm2: number | null;
    suppressedCount: number;
  } | null;
  hasAnyVisible: boolean;
}

const MANUAL_EF_IDS = new Set(['ef-biplane', 'ef-simpson', 'lv-edv-simpson', 'lv-esv-simpson']);

const MANUAL_LAVI_IDS = new Set(['la-volume', 'lavi']);

/**
 * Filter AI assisted metrics against manual learner measurements at render time so manual
 * clinical measurements ALWAYS take precedence (even if acquired after the AI block was saved).
 */
export function filterAiReportByManualMeasurements(
  aiReport: AiStudyReport | null | undefined,
  measurements: readonly Measurement[],
): FilteredAiStudyReport {
  if (!aiReport) {
    return { strain: null, plax: null, chambers: null, hasAnyVisible: false };
  }
  const manualIds = new Set<string>();
  for (const m of measurements) {
    if (m.measurementId) manualIds.add(m.measurementId);
  }
  const hasManualEf =
    (manualIds.has('lv-edv-simpson') && manualIds.has('lv-esv-simpson')) ||
    manualIds.has('ef-biplane') ||
    manualIds.has('ef-simpson');
  const hasManualLavi = [...MANUAL_LAVI_IDS].some((id) => manualIds.has(id));
  const hasManualFac = manualIds.has('rv-edv') && manualIds.has('rv-esv');
  const hasManualRa = manualIds.has('ra-area');
  const hasManualRv = manualIds.has('rv-edv') || manualIds.has('rv-eda');

  const strain = aiReport.strain ?? null;

  let plax: FilteredAiStudyReport['plax'] = null;
  if (aiReport.plax) {
    const p = aiReport.plax;
    let suppressedCount = 0;
    const ivsdMm = p.ivsdMm !== null && manualIds.has('ivsd') ? (suppressedCount++, null) : p.ivsdMm;
    const lveddMm = p.lveddMm !== null && manualIds.has('lv-edd') ? (suppressedCount++, null) : p.lveddMm;
    const lvpwdMm = p.lvpwdMm !== null && manualIds.has('lvpwd') ? (suppressedCount++, null) : p.lvpwdMm;
    const aoRootMm = p.aoRootMm !== null && manualIds.has('aortic-root') ? (suppressedCount++, null) : p.aoRootMm;
    const lvotMm = p.lvotMm !== null && manualIds.has('lvot-diameter') ? (suppressedCount++, null) : p.lvotMm;
    const hasAnyPlax =
      ivsdMm !== null || lveddMm !== null || lvpwdMm !== null || aoRootMm !== null || lvotMm !== null;
    if (hasAnyPlax) {
      plax = {
        phaseTag: p.phaseTag,
        ivsdMm,
        lveddMm,
        lvpwdMm,
        aoRootMm,
        lvotMm,
        lvotPhaseTag: lvotMm !== null ? p.lvotPhaseTag : null,
        suppressedCount,
      };
    }
  }

  let chambers: FilteredAiStudyReport['chambers'] = null;
  if (aiReport.chambers) {
    const c = aiReport.chambers;
    let suppressedCount = 0;
    const efPct = c.efPct !== null && hasManualEf ? (suppressedCount++, null) : c.efPct;
    const laviMlM2 = c.laviMlM2 !== null && hasManualLavi ? (suppressedCount++, null) : c.laviMlM2;
    const facPct = c.facPct !== null && hasManualFac ? (suppressedCount++, null) : c.facPct;
    const raAreaCm2 = c.raAreaCm2 !== null && hasManualRa ? (suppressedCount++, null) : c.raAreaCm2;
    const rvAreaCm2 = c.rvAreaCm2 !== null && hasManualRv ? (suppressedCount++, null) : c.rvAreaCm2;
    const hasAnyChamber =
      efPct !== null || laviMlM2 !== null || facPct !== null || raAreaCm2 !== null || rvAreaCm2 !== null;
    if (hasAnyChamber) {
      chambers = {
        viewLabel: c.viewLabel,
        efPct,
        efKind: efPct !== null ? c.efKind : null,
        laviMlM2,
        laviKind: laviMlM2 !== null ? c.laviKind : null,
        rvAreaCm2,
        facPct,
        raAreaCm2,
        suppressedCount,
      };
    }
  }

  // Keep reference to MANUAL_EF_IDS so tree-shaking / audits see explicit contract coverage
  void MANUAL_EF_IDS;

  return {
    strain,
    plax,
    chambers,
    hasAnyVisible: Boolean(strain || plax || chambers),
  };
}

/** Clinical GLS severity category per ASE/EACVI adult 2D speckle-tracking consensus (2015/2025). */
export type GlsCategory = 'normal' | 'borderline' | 'mild' | 'moderate' | 'severe';
export type GlsTone = 'normal' | 'borderline' | 'reduced';

export interface GlsClassification {
  category: GlsCategory;
  /** Full Spanish clinical interpretation label (e.g. "Normal", "Limítrofe", "Reducido moderado"). */
  label: string;
  /** Compact 1-word label for live 2D overlay badges. */
  shortLabel: string;
  tone: GlsTone;
}

/** Concise ASE/EACVI adult 2D GLS reference line for screen, clipboard, and print reports. */
export const GLS_ASE_REFERENCE_LINE =
  'Normal ≤ −18 % · Limítrofe −16 a −18 % · Reducido > −16 %';

/** Clinical sign reminder helping learners read negative longitudinal shortening intuitively. */
export const GLS_ASE_SIGN_NOTE =
  'Valores más negativos indican mayor acortamiento sistólico longitudinal (ASE/EACVI).';

/** Classify global longitudinal strain (%) using standard ASE/EACVI adult cutoffs. */
export function classifyGlsStrain(glsPct: number): GlsClassification {
  if (glsPct <= -18.0) {
    return { category: 'normal', label: 'Normal', shortLabel: 'Normal', tone: 'normal' };
  }
  if (glsPct <= -16.0) {
    return { category: 'borderline', label: 'Limítrofe', shortLabel: 'Limít.', tone: 'borderline' };
  }
  if (glsPct <= -12.0) {
    return { category: 'mild', label: 'Reducido leve', shortLabel: 'Reduc.', tone: 'reduced' };
  }
  if (glsPct <= -8.0) {
    return { category: 'moderate', label: 'Reducido moderado', shortLabel: 'Reduc.', tone: 'reduced' };
  }
  return { category: 'severe', label: 'Reducido severo', shortLabel: 'Reduc.', tone: 'reduced' };
}

/** Short Spanish names for regional AHA segments 1..16 (segment 17 apical cap excluded per ASE/EACVI). */
export const AHA_SEGMENT_SHORT_ES: Readonly<Record<number, string>> = {
  1: 'Ant. basal',
  2: 'Ant-sept. basal',
  3: 'Inf-sept. basal',
  4: 'Inf. basal',
  5: 'Inf-lat. basal',
  6: 'Ant-lat. basal',
  7: 'Ant. medio',
  8: 'Ant-sept. medio',
  9: 'Inf-sept. medio',
  10: 'Inf. medio',
  11: 'Inf-lat. medio',
  12: 'Ant-lat. medio',
  13: 'Ant. apical',
  14: 'Sept. apical',
  15: 'Inf. apical',
  16: 'Lat. apical',
};

export interface AiStrainSegmentItem {
  id: number;
  name: string;
  valuePct: number;
}

export interface AiStrainSummary {
  classification: GlsClassification;
  acquiredCount: number;
  levels: {
    basal: number | null;
    mid: number | null;
    apical: number | null;
  };
  /** Segments with clearly impaired regional end-systolic strain (> −10 %), sorted worst-first. */
  reducedSegments: AiStrainSegmentItem[];
  /** True when >= 75 % of acquired segments are impaired (diffuse global hypokinesis). */
  diffuseImpairment: boolean;
}

/** Threshold (%) above which an individual AHA segment is flagged as regionally hypokinetic/akinetic. */
export const REGIONAL_IMPAIRMENT_THRESHOLD_PCT = -10.0;

/** Format a signed strain percentage in Spanish notation (e.g. "−18,4 %", "0,0 %", "+2,1 %"). */
export function formatStrainPctEs(pct: number): string {
  const rounded = Math.round(pct * 10) / 10;
  const abs = Math.abs(rounded).toFixed(1).replace('.', ',');
  if (rounded < -0.05) return `−${abs} %`;
  if (rounded > 0.05) return `+${abs} %`;
  return '0,0 %';
}

function meanOfSegmentIds(segments: Readonly<Record<number, number>>, ids: readonly number[]): number | null {
  let sum = 0;
  let n = 0;
  for (const id of ids) {
    const v = segments[id];
    if (v !== undefined && Number.isFinite(v)) {
      sum += v;
      n++;
    }
  }
  return n > 0 ? Math.round((sum / n) * 10) / 10 : null;
}

/** Build a clear clinical summary (ASE/EACVI class, Basal/Mid/Apical means, and impaired segments) from an AI strain snapshot. */
export function summarizeAiStrain(strain: AiStrainSnapshot): AiStrainSummary {
  const classification = classifyGlsStrain(strain.glsPct);
  const reducedSegments: AiStrainSegmentItem[] = [];
  let acquiredCount = 0;
  for (let id = 1; id <= 16; id++) {
    const v = strain.segments[id];
    if (v === undefined || !Number.isFinite(v)) continue;
    acquiredCount++;
    if (v > REGIONAL_IMPAIRMENT_THRESHOLD_PCT) {
      reducedSegments.push({
        id,
        name: AHA_SEGMENT_SHORT_ES[id] ?? `Seg. ${id}`,
        valuePct: Math.round(v * 10) / 10,
      });
    }
  }
  reducedSegments.sort((a, b) => b.valuePct - a.valuePct || a.id - b.id);
  const diffuseImpairment = acquiredCount >= 4 && reducedSegments.length / acquiredCount >= 0.75;
  return {
    classification,
    acquiredCount,
    levels: {
      basal: meanOfSegmentIds(strain.segments, [1, 2, 3, 4, 5, 6]),
      mid: meanOfSegmentIds(strain.segments, [7, 8, 9, 10, 11, 12]),
      apical: meanOfSegmentIds(strain.segments, [13, 14, 15, 16]),
    },
    reducedSegments,
    diffuseImpairment,
  };
}

export function strainViewLabel(count: number): string {
  return count === 3 ? 'GLS triplanar' : count === 2 ? '2 vistas' : '1 vista';
}

export function formatAiStrainLabel(s: AiStrainSnapshot): string {
  if (s.layer) {
    const views = strainViewLabel(s.viewCount);
    return s.viewCount === 3 ? views : `GLS parcial · ${views}`;
  }
  if (s.viewCount >= 3) return 'GLS 3P';
  if (s.viewCount === 2) return `GLS 2P (${s.viewsAcquired.map((v) => v.toUpperCase()).join('+')})`;
  return `GLS parcial (${s.primaryView.toUpperCase()})`;
}

export function formatAiReportLines(filtered: FilteredAiStudyReport): string[] {
  if (!filtered.hasAnyVisible) return [];
  const lines: string[] = ['Análisis asistido por IA (estimaciones automáticas · sin puntuación docente)'];
  if (filtered.strain) {
    const s = filtered.strain;
    const sum = summarizeAiStrain(s);
    lines.push(
      `- ${formatAiStrainLabel(s)}: ${formatStrainPctEs(s.glsPct)} — ${sum.classification.label} (ref. ASE/EACVI: ${GLS_ASE_REFERENCE_LINE})`,
    );
    if (s.layer) {
      const views = s.viewsAcquired.map(v => v.toUpperCase()).join(' + ');
      lines.push(`- ${views} · Strain ${s.layer} al cierre aórtico (AVC)`);
    }
    const levelParts: string[] = [];
    if (sum.levels.basal !== null) levelParts.push(`Basal ${formatStrainPctEs(sum.levels.basal)}`);
    if (sum.levels.mid !== null) levelParts.push(`Medio ${formatStrainPctEs(sum.levels.mid)}`);
    if (sum.levels.apical !== null) levelParts.push(`Apical ${formatStrainPctEs(sum.levels.apical)}`);
    if (levelParts.length > 0) {
      lines.push(`- Niveles VI (${sum.acquiredCount}/16 seg.): ${levelParts.join(' · ')}`);
    }
    if (sum.diffuseImpairment) {
      lines.push(
        `- Distribución regional: compromiso difuso (${sum.reducedSegments.length}/${sum.acquiredCount} seg. > −10 %)`,
      );
    } else if (sum.reducedSegments.length > 0) {
      const top = sum.reducedSegments
        .slice(0, 4)
        .map((seg) => `${seg.name} (${formatStrainPctEs(seg.valuePct)})`)
        .join(', ');
      const extra = sum.reducedSegments.length > 4 ? ` (+${sum.reducedSegments.length - 4})` : '';
      lines.push(`- Segmentos con hipocinesia (> −10 %): ${top}${extra}`);
    }
  }
  if (filtered.plax) {
    const p = filtered.plax;
    const tdParts: string[] = [];
    if (p.ivsdMm !== null) tdParts.push(`SIV ${Math.round(p.ivsdMm)}`);
    if (p.lveddMm !== null) tdParts.push(`VI ${Math.round(p.lveddMm)}`);
    if (p.lvpwdMm !== null) tdParts.push(`PP ${Math.round(p.lvpwdMm)}`);
    if (p.aoRootMm !== null) tdParts.push(`Ao ${Math.round(p.aoRootMm)}`);
    if (tdParts.length > 0) {
      lines.push(`- PLAX (${p.phaseTag}): ${tdParts.join(' · ')} mm`);
    }
    if (p.lvotMm !== null) {
      lines.push(`- TSVI (${p.lvotPhaseTag ?? 'MS'}): ${Math.round(p.lvotMm)} mm`);
    }
  }
  if (filtered.chambers) {
    const c = filtered.chambers;
    const parts: string[] = [];
    if (c.efPct !== null) {
      parts.push(`${c.efKind === 'biplane' ? 'FEVI bi' : 'FEVI'} ${Math.round(c.efPct)} %`);
    }
    if (c.laviMlM2 !== null) {
      parts.push(`${c.laviKind === 'biplane' ? 'LAVI bi' : 'LAVI'} ${Math.round(c.laviMlM2)} mL/m²`);
    }
    if (c.facPct !== null) {
      parts.push(`FAC ${Math.round(c.facPct)} %`);
    }
    if (c.rvAreaCm2 !== null) {
      parts.push(`VD ${c.rvAreaCm2.toFixed(1).replace('.', ',')} cm²`);
    }
    if (c.raAreaCm2 !== null) {
      parts.push(`AD ${c.raAreaCm2.toFixed(1).replace('.', ',')} cm²`);
    }
    if (parts.length > 0) {
      lines.push(`- Cámaras (${c.viewLabel}): ${parts.join(' · ')}`);
    }
  }
  return lines;
}
