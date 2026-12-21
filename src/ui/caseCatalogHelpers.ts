import type { ProductMode } from '@/app/modePolicy';

export type CaseCategory = 'all' | 'valves' | 'lv' | 'right-peri';

export interface CaseCatalogEntry {
  id: string;
  title: string;
  difficulty: number;
}

const CASE_CATEGORY_BY_ID: Record<string, Exclude<CaseCategory, 'all'>> = {
  'aortic-stenosis-severe': 'valves',
  'aortic-regurgitation-severe': 'valves',
  'mitral-stenosis-severe': 'valves',
  'mvp-primary-mr': 'valves',
  'hfref-severe-mr': 'lv',
  'inferior-rwma': 'lv',
  'hocm-sam': 'lv',
  'hfpef-concentric-lvh': 'lv',
  'pulmonary-hypertension-rv': 'right-peri',
  'pericardial-effusion-tamponade': 'right-peri',
};

const CASE_KEYWORDS_BY_ID: Record<string, string> = {
  'normal-excellent-window': 'normal sano basal referencia',
  'hfref-severe-mr': 'icfer fevi dilatada insuficiencia mitral miocardiopatia',
  'inferior-rwma': 'infarto inferior motilidad rwma coronaria isquemica',
  'aortic-stenosis-severe': 'estenosis aortica ea valvulopatia ava gradiente',
  'hocm-sam': 'mhco hipertrofica sam obstruccion dinamica tsvi miocardiopatia',
  'mvp-primary-mr': 'prolapso mitral pvm insuficiencia primaria valvulopatia',
  'pulmonary-hypertension-rv': 'hipertension pulmonar hp vd derecho psvd',
  'pericardial-effusion-tamponade': 'derrame pericardico taponamiento pericardio colapso',
  'aortic-regurgitation-severe': 'insuficiencia aortica ia regurgitacion pht valvulopatia',
  'mitral-stenosis-severe': 'estenosis mitral em reumatica fa valvulopatia',
  'hfpef-concentric-lvh':
    'icfep hfpef ic-fep hvi hipertrofia concentrica hipertensiva hta disfuncion diastolica llenado pseudonormal fevi conservada',
};

export function normalizeSearchText(text: string): string {
  return text
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .trim();
}

export function caseCategoryOf(caseId: string): Exclude<CaseCategory, 'all'> | 'normal' {
  if (caseId === 'normal-excellent-window') return 'normal';
  return CASE_CATEGORY_BY_ID[caseId] ?? 'lv';
}

export function filterCaseList<T extends CaseCatalogEntry>(
  cases: readonly T[],
  query: string,
  category: CaseCategory = 'all',
): T[] {
  const tokens = normalizeSearchText(query).split(/\s+/).filter(Boolean);
  return cases.filter((c) => {
    if (category !== 'all') {
      const cat = caseCategoryOf(c.id);
      if (cat !== category) return false;
    }
    if (tokens.length === 0) return true;
    const haystack = normalizeSearchText(
      `${c.title} ${c.id} ${CASE_KEYWORDS_BY_ID[c.id] ?? ''}`,
    );
    return tokens.every((tok) => haystack.includes(tok));
  });
}

/**
 * Human-readable summary of unsaved study items that would be cleared on case switch/reset,
 * or null when the active study is empty.
 */
export function studyLossSummary(counts: {
  measurements: number;
  captures: number;
  wallMotion: number;
  aiBlocks?: number;
}): string | null {
  const parts: string[] = [];
  if (counts.measurements > 0) {
    parts.push(
      `${counts.measurements} ${counts.measurements === 1 ? 'medición' : 'mediciones'}`,
    );
  }
  if (counts.captures > 0) {
    parts.push(`${counts.captures} ${counts.captures === 1 ? 'imagen' : 'imágenes'}`);
  }
  if (counts.wallMotion > 0) {
    parts.push(
      `${counts.wallMotion} ${counts.wallMotion === 1 ? 'lectura de motilidad' : 'lecturas de motilidad'}`,
    );
  }
  const aiCount = counts.aiBlocks ?? 0;
  if (aiCount > 0) {
    parts.push(`${aiCount} ${aiCount === 1 ? 'bloque IA' : 'bloques IA'}`);
  }
  if (parts.length === 0) return null;
  if (parts.length === 1) return parts[0]!;
  if (parts.length === 2) return `${parts[0]} y ${parts[1]}`;
  return `${parts.slice(0, -1).join(', ')} y ${parts[parts.length - 1]}`;
}

type StudyCounts = Parameters<typeof studyLossSummary>[0];

/** «Se borrarán … del estudio actual.», the line every switch that clears the study asks with, or null when it is empty. */
export function studyLossNotice(counts: StudyCounts): string | null {
  const summary = studyLossSummary(counts);
  if (!summary) return null;
  const one =
    counts.measurements + counts.captures + counts.wallMotion + (counts.aiBlocks ?? 0) === 1;
  return `${one ? 'Se borrará' : 'Se borrarán'} ${summary} del estudio actual.`;
}

/**
 * What the «Modo» select asks before a switch that loses work, or null to switch at once. Starting an exam clears the
 * study and draws a case, as a case change clears it; leaving an exam before «Finalizar» discards the in-progress exam
 * and reveals the case drawn. Libre and Guiado share the study, and a finished exam allows leaving deliberately, so
 * neither asks.
 */
export function modeSwitchPrompt(
  s: StudyCounts & { mode: ProductMode; examFinished: boolean },
  target: ProductMode,
): { title: string; body: string } | null {
  if (target === s.mode) return null;
  if (s.mode === 'exam' && !s.examFinished) {
    return {
      title: '¿Abandonar el examen?',
      body: 'Se perderá el examen en curso y se revelará el caso.',
    };
  }
  const loss = target === 'exam' ? studyLossNotice(s) : null;
  return loss ? { title: '¿Empezar un examen?', body: loss } : null;
}

/**
 * Whether a reload or a closed tab would lose work: the study lives only in memory (localStorage keeps only UI
 * preferences, not measurements, images, readings, or an exam report/grade). A study with something in it or any
 * exam — in progress or finished with an unexported report/grade — is protected before reload/tab-close.
 */
export function studyAtRisk(s: StudyCounts & { mode: ProductMode; examFinished: boolean }): boolean {
  if (s.mode === 'exam') return true;
  return studyLossSummary(s) !== null;
}

/** Returns the next case in catalog order (wrapping around), or null when <= 1 case exists. */
export function nextCatalogCase<T extends CaseCatalogEntry>(
  cases: readonly T[],
  currentCaseId: string,
): T | null {
  if (cases.length <= 1) return null;
  const idx = cases.findIndex((c) => c.id === currentCaseId);
  if (idx < 0) return cases[0] ?? null;
  return cases[(idx + 1) % cases.length] ?? null;
}
