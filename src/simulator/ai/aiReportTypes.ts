import type { Measurement } from '@/simulator/measurements/types';
import type { TriplaneStrainView } from './echoStrainFlow';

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
  /** AHA-17 regional peak systolic strain (%) keyed by segment 1..16 (seg 17 excluded per ASE/EACVI 2015). */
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

export function formatAiStrainLabel(s: AiStrainSnapshot): string {
  if (s.viewCount >= 3) return 'GLS 3P';
  if (s.viewCount === 2) return `GLS 2P (${s.viewsAcquired.map((v) => v.toUpperCase()).join('+')})`;
  return `GLS parcial (${s.primaryView.toUpperCase()})`;
}

export function formatAiReportLines(filtered: FilteredAiStudyReport): string[] {
  if (!filtered.hasAnyVisible) return [];
  const lines: string[] = ['Análisis asistido por IA (estimaciones automáticas · sin puntuación docente)'];
  if (filtered.strain) {
    const abs = Math.abs(Math.round(filtered.strain.glsPct * 10) / 10).toFixed(1).replace('.', ',');
    const val = filtered.strain.glsPct < -0.05 ? `−${abs} %` : filtered.strain.glsPct > 0.05 ? `+${abs} %` : '0,0 %';
    lines.push(`- ${formatAiStrainLabel(filtered.strain)}: ${val}`);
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
