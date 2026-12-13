import { EXAM_CASE_NAME, modePolicy, showsCaseIdentity } from '@/app/modePolicy';
import { useSimStore } from '@/app/store';
import { listCases } from '@/cases';
import { useEffect, useMemo, useState } from 'react';
import { useShallow } from 'zustand/shallow';
import {
  completedCaseScores,
  filterCaseList,
  studyLossNotice,
  type CaseCategory,
} from './caseCatalogHelpers';
import { useQuickPicker } from './useQuickPicker';

const CATEGORY_TABS: { id: CaseCategory; label: string }[] = [
  { id: 'all', label: 'Todos' },
  { id: 'valves', label: 'Válvulas' },
  { id: 'lv', label: 'VI' },
  { id: 'right-peri', label: 'VD / Peric.' },
];

/**
 * Clean 1-click clinical case switcher for TopBar (light surface) or dark overlays.
 * Strictly non-interactive and anonymous (`EXAM_CASE_NAME`) in exam mode.
 * Prompts inline before discarding active measurements, captures, or wall-motion readings.
 */
export function CaseQuickMenu(props: {
  children?: React.ReactNode;
  titleAttr?: string;
  surface?: 'dark' | 'light';
}) {
  const s = useSimStore(
    useShallow((st) => ({
      mode: st.mode,
      caseId: st.caseId,
      examFinished: st.examFinished,
      loadCase: st.loadCase,
      progress: st.progress,
      measurementCount: st.measurements.length,
      captureCount: st.captures.length,
      wallMotionCount: st.wallMotionReadings.length,
    })),
  );
  const { open, wrap, trigger, toggle, close, onKeyDown } = useQuickPicker();
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState<CaseCategory>('all');
  const [pendingCaseId, setPendingCaseId] = useState<string | null>(null);

  useEffect(() => {
    if (!open) {
      setQuery('');
      setCategory('all');
      setPendingCaseId(null);
    }
  }, [open]);

  const cases = useMemo(() => listCases(), []);
  const completedScores = useMemo(() => completedCaseScores(s.progress), [s.progress]);
  const filteredCases = useMemo(
    () => filterCaseList(cases, query, category),
    [cases, query, category],
  );
  const lossNotice = studyLossNotice({
    measurements: s.measurementCount,
    captures: s.captureCount,
    wallMotion: s.wallMotionCount,
  });

  const identity = showsCaseIdentity(s.mode, s.examFinished);
  const allowed = s.mode !== 'exam' && !modePolicy(s.mode).assignsCase && identity;
  const activeTitle = identity
    ? (cases.find((c) => c.id === s.caseId)?.title ?? s.caseId)
    : EXAM_CASE_NAME;
  const surface = props.surface ?? 'light';
  const pendingCase = pendingCaseId ? cases.find((c) => c.id === pendingCaseId) : null;

  if (!allowed) {
    return (
      <span className={`view-picker-static${surface === 'light' ? ' topbar-case-static' : ''}`}>
        {props.children ?? activeTitle}
      </span>
    );
  }

  const pickCase = (targetId: string) => {
    if (targetId === s.caseId) {
      close();
      return;
    }
    if (lossNotice) {
      setPendingCaseId(targetId);
      return;
    }
    s.loadCase(targetId);
    close();
  };

  return (
    <div
      className={`view-picker case-picker ${surface === 'dark' ? 'dark' : 'light'}`}
      ref={wrap}
      onKeyDown={(e) => {
        if (pendingCase) {
          if (e.key === 'Escape') {
            e.preventDefault();
            e.stopPropagation();
            close();
          }
          return;
        }
        if (e.target instanceof HTMLInputElement) {
          if (e.key === 'Escape') {
            e.preventDefault();
            e.stopPropagation();
            if (query) setQuery('');
            else close();
          }
          return;
        }
        onKeyDown(e);
      }}
    >
      <button
        type="button"
        className={`view-picker-trigger case-picker-trigger${surface === 'light' ? ' topbar-case-btn' : ''}${open ? ' open' : ''}`}
        ref={trigger}
        aria-haspopup="menu"
        aria-expanded={open}
        title={props.titleAttr ?? activeTitle}
        data-tip="Cambiar de caso clínico"
        onClick={toggle}
      >
        {props.children ?? <span className="topbar-case-label">{activeTitle}</span>}
        <span className="view-picker-caret" aria-hidden="true">
          ▾
        </span>
      </button>
      {open && (
        <div
          className={`view-picker-pop case-picker-pop${surface === 'light' ? ' light' : ''}`}
          role="menu"
          aria-label="Cambiar caso clínico"
        >
          <div className="view-picker-cap">
            Casos clínicos ({filteredCases.length}/{cases.length})
          </div>
          {pendingCase ? (
            <div className="case-picker-confirm" role="alertdialog" aria-labelledby="case-switch-title">
              <p id="case-switch-title" className="case-picker-confirm-title">
                ¿Cambiar a «{pendingCase.title}»?
              </p>
              <p className="case-picker-confirm-body">{lossNotice}</p>
              <div className="case-picker-confirm-actions">
                <button
                  type="button"
                  className="btn-primary-soft"
                  onClick={() => {
                    s.loadCase(pendingCase.id);
                    close();
                  }}
                >
                  Sí, cambiar
                </button>
                <button
                  type="button"
                  className="ghost"
                  autoFocus
                  onClick={() => setPendingCaseId(null)}
                >
                  Cancelar
                </button>
              </div>
            </div>
          ) : (
            <>
              <div className="case-picker-filter">
                <input
                  type="search"
                  className="case-picker-search"
                  aria-label="Buscar caso clínico"
                  placeholder="Buscar caso o patología…"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
                <div className="case-picker-cats" role="group" aria-label="Filtrar por grupo">
                  {CATEGORY_TABS.map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      className={`case-picker-cat${category === tab.id ? ' active' : ''}`}
                      aria-pressed={category === tab.id}
                      onClick={() => setCategory(tab.id)}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="case-picker-list">
                {filteredCases.length === 0 ? (
                  <p className="case-picker-empty" role="status">
                    Ningún caso coincide con el filtro.
                  </p>
                ) : (
                  filteredCases.map((c) => {
                    const active = c.id === s.caseId;
                    const score = completedScores[c.id];
                    return (
                      <button
                        key={c.id}
                        type="button"
                        role="menuitemradio"
                        tabIndex={-1}
                        aria-checked={active}
                        className={active ? 'active' : ''}
                        onClick={() => pickCase(c.id)}
                      >
                        <span className="case-picker-name">
                          {score !== undefined && (
                            <span
                              className="case-picker-done"
                              title={`Evaluado · mejor puntuación ${score}/100`}
                              aria-label={`Evaluado ${score} de 100`}
                            >
                              ✓
                            </span>
                          )}
                          {c.title}
                        </span>
                        <span
                          className="case-picker-diff"
                          aria-label={`Dificultad ${c.difficulty} de 5`}
                        >
                          {'●'.repeat(Math.max(1, Math.min(5, c.difficulty)))}
                        </span>
                      </button>
                    );
                  })
                )}
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}

