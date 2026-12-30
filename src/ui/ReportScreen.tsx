import { useEffect, useMemo, useRef, useState } from 'react';
import { useShallow } from 'zustand/shallow';
import {
  examSummaryOf,
  impressionCorrected,
  modelComparisonRows,
  scoreRowCells,
  showsScoredTruth,
} from '@/app/examSummary';
import { EXAM_CASE_NAME, examClosed, showsCaseIdentity } from '@/app/modePolicy';
import { useSimStore } from '@/app/store';
import { formatCaptureCaption } from '@/app/studyCapture';
import { listCases, loadCaseById } from '@/cases';
import {
  correctionBasis,
  expectedFindings,
  FINDINGS,
  scoreImpression,
  type FindingDomain,
} from '@/education/impression';
import { blindReportMeasurement, buildEducationalReport } from '@/education/report';
import { conclusionLine, reportHeadline, reportSections, sectionsText } from '@/education/reportSections';
import { beatLabel, motionLabel, wallMotionStudy } from '@/education/wallMotionStudy';
import { scoreAcquisition } from '@/education/scoring/scoring';
import { modalityLabel } from '@/simulator/renderer/modality';
import { viewLabel } from '@/simulator/windows/viewLabels';
import {
  aiReportBlockCount,
  filterAiReportByManualMeasurements,
  formatAiReportLines,
  formatAiStrainLabel,
  formatStrainPctEs,
  GLS_ASE_REFERENCE_LINE,
  GLS_ASE_SIGN_NOTE,
  summarizeAiStrain,
} from '@/simulator/ai/aiReportTypes';
import { AiBullseyeSvg } from './AiBullseyeSvg';
import { CaptureLightbox } from './CaptureLightbox';
import { nextCatalogCase, studyLossNotice } from './caseCatalogHelpers';
import { MeasurementReview } from './console/MeasurementReview';
import { IconPrinter } from './icons';

const DOMAINS: { id: FindingDomain; label: string }[] = [
  { id: 'global', label: 'Global' },
  { id: 'lv', label: 'Ventrículo izquierdo' },
  { id: 'valves', label: 'Válvulas y TSVI' },
  { id: 'right', label: 'Corazón derecho' },
  { id: 'atria', label: 'Aurículas' },
  { id: 'pericardium', label: 'Pericardio' },
  { id: 'rhythm-diastole', label: 'Ritmo y diástole' },
];

/** The page's own title, restored after a print renamed it for the PDF (kept once, so a missed afterprint cannot stick). */
let appTitle: string | null = null;

function FinishExam({ onFinish }: { onFinish: () => void }) {
  const [asking, setAsking] = useState(false);
  const blankImpression = useSimStore((s) => s.impressionSelection.length === 0);
  if (!asking) {
    return (
      <button type="button" className="btn-primary-soft" onClick={() => setAsking(true)}>
        Finalizar examen y ver puntuación
      </button>
    );
  }
  return (
    <div className="finish-exam-confirm" role="alertdialog" aria-labelledby="finish-exam-q">
      <p id="finish-exam-q">
        ¿Finalizar el examen? No podrás adquirir, medir ni cambiar la impresión.
        {blankImpression && ' Sin impresión marcada (0/20 %).'}
      </p>
      <button type="button" className="btn-primary-soft" onClick={onFinish}>
        Sí, finalizar
      </button>{' '}
      <button type="button" className="ghost" onClick={() => setAsking(false)} autoFocus>
        Seguir
      </button>
    </div>
  );
}

/**
 * Concise, scannable clinical report:
 * - Top: 1-line patient header + Copy text / Print PDF actions.
 * - Body: one headline line, the measurements by report section (one value per parameter), saved stills, and the
 *   conclusion (when present).
 * - Bottom: collapsible «Evaluación docente e impresión» (open in exam mode, and while a study waits for its conclusion).
 */
export function ReportScreen() {
  const s = useSimStore(
    useShallow((st) => ({
      aiReport: st.aiReport,
      captures: st.captures,
      caseId: st.caseId,
      closed: examClosed(st),
      examFinished: st.examFinished,
      examResult: st.examResult,
      finishExam: st.finishExam,
      checkImpression: st.checkImpression,
      impressionChecked: st.impressionChecked,
      impressionSelection: st.impressionSelection,
      measurements: st.measurements,
      measureSection: st.ui.measureSection,
      wallMotionReadings: st.wallMotionReadings,
      mode: st.mode,
      loadCase: st.loadCase,
      setMode: st.setMode,
      redoImpression: st.redoImpression,
      removeAiResult: st.removeAiResult,
      removeCapture: st.removeCapture,
      setUi: st.setUi,
      toggleFinding: st.toggleFinding,
      truth: st.truth,
      viewProgress: st.viewProgress,
    })),
  );
  const [copied, setCopied] = useState<string | null>(null);
  const [reviewId, setReviewId] = useState<string | null>(null);
  const [lightboxId, setLightboxId] = useState<string | null>(null);
  // what a confirm waits on before clearing the study; the case is resolved on «Sí», and a case or mode change drops it
  const [pending, setPending] = useState<'restart' | 'next' | null>(null);
  const restartBtn = useRef<HTMLButtonElement>(null);
  const nextBtn = useRef<HTMLButtonElement>(null);
  const refocus = useRef<'restart' | 'next' | null>(null);
  const copyTimer = useRef<number | null>(null);
  useEffect(() => () => window.clearTimeout(copyTimer.current ?? undefined), []);
  const cases = useMemo(() => listCases(), []);
  const nextCase = useMemo(() => nextCatalogCase(cases, s.caseId), [cases, s.caseId]);
  useEffect(() => setPending(null), [s.caseId, s.mode]);
  useEffect(() => {
    if (pending || !refocus.current) return;
    (refocus.current === 'next' ? nextBtn : restartBtn).current?.focus();
    refocus.current = null;
  }, [pending]);
  const reviewMeasurement = reviewId
    ? s.measurements.find((m) => m.id === reviewId && Boolean(m.evidence))
    : undefined;

  const revealed = showsCaseIdentity(s.mode, s.examFinished);
  const conclusionMeasurements = revealed ? s.measurements : s.measurements.map(blindReportMeasurement);
  const conclusionTruth = revealed
    ? s.truth
    : s.truth
      ? { sex: s.truth.sex, ageYears: s.truth.ageYears }
      : null;
  const report = buildEducationalReport(s.measurements, s.truth, !revealed);
  const caseDef = loadCaseById(s.caseId);
  const expected = s.truth ? expectedFindings(s.truth) : [];
  const corrected = impressionCorrected(s);
  const impression =
    s.truth && (s.impressionSelection.length || corrected)
      ? scoreImpression(s.impressionSelection, expected)
      : null;
  const summary = s.mode === 'exam' ? s.examResult : examSummaryOf(s);
  const acquisition = summary?.acquisition ?? scoreAcquisition(caseDef, s.viewProgress);
  // the learner's FEVI, VS, AVA… beside the model's, once corrected (decision 257): in the exam once it is finished
  const modelRows = corrected && s.truth ? modelComparisonRows(report.derived, s.truth) : [];
  const isExam = s.mode === 'exam';
  const motion = wallMotionStudy(s.wallMotionReadings);
  // Layer 5 exam lockdown: exclude AI assisted block from screen, copy text & PDF throughout exam (even finished)
  const filteredAi = isExam
    ? { strain: null, plax: null, chambers: null, hasAnyVisible: false }
    : filterAiReportByManualMeasurements(s.aiReport, s.measurements);
  const aiBlocks = isExam ? 0 : aiReportBlockCount(s.aiReport);
  const aiStrainSummary = filteredAi.strain ? summarizeAiStrain(filteredAi.strain) : null;
  const hasStudyData =
    report.rows.length > 0 ||
    s.captures.length > 0 ||
    motion.rows.length > 0 ||
    filteredAi.hasAnyVisible;
  // the same counts and wording as the case picker
  const loss = studyLossNotice({
    measurements: s.measurements.length,
    captures: s.captures.length,
    wallMotion: s.wallMotionReadings.length,
    aiBlocks,
  });
  const cancelPending = () => {
    refocus.current = pending;
    setPending(null);
  };
  const load = (caseId: string) => {
    setPending(null);
    s.loadCase(caseId);
    s.setUi({ screen: 'simulator', consoleTab: 'adquirir' });
  };
  const sections = reportSections(s.measurements, report.derived, s.truth, !revealed);
  const headline = reportHeadline(report.derived);
  // a study without a conclusion opens the impression form; read once, so ticking the first finding keeps it open
  const [awaitsConclusion] = useState(hasStudyData && s.impressionSelection.length === 0);

  // the rhythm is a finding: named only once the case is revealed
  const demoLine = [
    `${caseDef.demographics.ageYears} años`,
    caseDef.demographics.sexForReference === 'female' ? 'M' : 'H',
    s.truth ? `SC ${s.truth.bsaM2.toFixed(2).replace('.', ',')} m²` : null,
    revealed ? (caseDef.rhythm.type === 'atrial-fibrillation' ? 'FA' : 'Ritmo sinusal') : null,
    `FC ${caseDef.rhythm.heartRateBpm} lpm`,
  ]
    .filter(Boolean)
    .join(' · ');

  const copyText = async () => {
    const lines: string[] = [
      `Informe ETT — ${revealed ? caseDef.title : EXAM_CASE_NAME}`,
      demoLine,
      ...(headline ? [headline] : []),
      '',
      ...sectionsText(sections),
    ];
    if (motion.rows.length) {
      lines.push('Motilidad regional del VI · lectura del alumno', motion.heading);
      for (const r of motion.rows) {
        lines.push(`- ${r.name} · ${r.result}`);
        for (const entry of r.entries) lines.push(`  ${viewLabel(entry.viewId)} · ${motionLabel(entry.score)} · ${beatLabel(entry.beat)}`);
      }
    }
    const aiLines = formatAiReportLines(filteredAi);
    if (aiLines.length) {
      lines.push('', ...aiLines);
    }
    if (s.impressionSelection.length) {
      lines.push('', 'Conclusión:');
      for (const id of s.impressionSelection)
        lines.push(`- ${conclusionLine(id, report.derived, conclusionMeasurements, conclusionTruth)}`);
    }
    try {
      await navigator.clipboard.writeText(lines.join('\n').replace(/\n{3,}/g, '\n\n').trimEnd());
      setCopied('Copiado');
    } catch {
      setCopied('No se pudo copiar');
    }
    window.clearTimeout(copyTimer.current ?? undefined);
    copyTimer.current = window.setTimeout(() => setCopied(null), 2200);
  };

  // the browser names the saved PDF after the page title: the case (anonymous in the exam) and the local date
  const printReport = () => {
    appTitle ??= document.title;
    const d = new Date();
    const ymd = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
    document.title = `Informe ETT · ${revealed ? caseDef.title : EXAM_CASE_NAME} · ${ymd}`;
    window.addEventListener('afterprint', () => { document.title = appTitle ?? document.title; }, { once: true });
    window.print();
  };

  return (
    <div className="screen report-clean">
      <div className="cr-top-row no-print">
        <div className="cr-top-actions" role="toolbar" aria-label="Acciones del informe">
          <button
            type="button"
            className="ghost"
            onClick={() => s.setUi({ screen: 'simulator', consoleTab: 'medir' })}
          >
            {s.measureSection === 'capturas' ? '← Volver al estudio' : '← Simulador'}
          </button>
          <button
            type="button"
            className="ghost"
            disabled={!hasStudyData && !s.impressionSelection.length}
            onClick={() => void copyText()}
          >
            {copied ?? 'Copiar texto'}
          </button>
          <button
            type="button"
            className="btn-primary-soft cr-print-btn"
            onClick={printReport}
            data-tip="Imprimir o guardar como PDF limpio"
          >
            <IconPrinter size={14} />
            PDF
          </button>
        </div>
        {isExam && !s.examFinished && <FinishExam onFinish={() => s.finishExam()} />}
      </div>

      <article className="clinical-report" aria-label="Informe ecocardiográfico">
        <header className="cr-head cr-head-compact">
          <div className="cr-title-row">
            <h2>{revealed ? caseDef.title : EXAM_CASE_NAME}</h2>
            <span className="small">{new Date().toLocaleDateString('es')}</span>
          </div>
          <p className="cr-demo-line">{demoLine}</p>
        </header>

        {!hasStudyData ? (
          <section className="cr-section cr-empty-box">
            <p className="small">El estudio aún está vacío.</p>
            <button
              type="button"
              className="btn-primary-soft no-print"
              onClick={() => s.setUi({ screen: 'simulator', consoleTab: 'medir', measureSection: 'medir' })}
            >
              Ir a medir
            </button>
          </section>
        ) : (
          <>
            {headline && (
              <section className="cr-section">
                <p className="cr-headline">{headline}</p>
              </section>
            )}

            {sections.length > 0 && (
              <section className="cr-section" aria-label="Mediciones">
                <table>
                  <thead>
                    <tr>
                      <th>Parámetro</th>
                      <th>Valor</th>
                      <th>Referencia</th>
                      <th>{revealed ? 'Origen' : 'Modo'}</th>
                    </tr>
                  </thead>
                  {sections.map((sec) => (
                    <tbody key={sec.id} data-section={sec.id}>
                      <tr className="cr-subhead">
                        <th colSpan={4} scope="rowgroup">
                          {sec.title}
                        </th>
                      </tr>
                      {sec.lines.map((l) => (
                        <tr
                          key={l.id}
                          data-measurement={l.source === 'measurement' ? l.id : undefined}
                          data-derived={l.source === 'derived' ? l.id : undefined}
                          data-technique={l.source === 'measurement' ? (l.technique ?? 'free') : undefined}
                          data-tip={l.tip ?? undefined}
                        >
                          <td>
                            <span className="cr-param">{l.label}</span>
                            {l.note && (
                              <p className="small cr-note" id={`informe-nota-${l.id}`}>
                                {l.note}
                              </p>
                            )}
                          </td>
                          <td className="cr-val-cell">{l.value}</td>
                          <td data-range-flag={l.flag ?? 'none'}>
                            {l.range ?? '—'}
                            {l.flag && (
                              <>
                                {' '}
                                <span className="pill warn">{l.flag}</span>
                              </>
                            )}
                          </td>
                          <td className="small cr-origin-cell">
                            <span>
                              {l.source === 'derived'
                                ? l.id === 'mitral-mean-gradient'
                                  ? l.inputs
                                  : 'Cálculo'
                                : `${modalityLabel(l.modality ?? '')}${l.view ? ` · ${viewLabel(l.view)}` : ''}`}
                            </span>
                            {l.traceId && (
                              <button
                                type="button"
                                className="ghost cr-trace-btn no-print"
                                onClick={() => setReviewId(l.traceId)}
                              >
                                Ver trazado
                              </button>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  ))}
                </table>
              </section>
            )}

            {motion.rows.length > 0 && (
              <section className="cr-section" aria-label="Motilidad regional del VI">
                <h3>Motilidad regional del VI · lectura del alumno</h3>
                <p><strong data-motion-index>{motion.heading}</strong></p>
                <table>
                  <thead><tr><th>Segmento</th><th>Valoración</th><th>Vistas declaradas y cine</th></tr></thead>
                  <tbody>{motion.rows.map(r => <tr key={r.id}>
                    <th scope="row">{r.name}</th><td>{r.result}</td>
                    <td>{r.entries.map(entry => <div key={entry.viewId}>
                      {viewLabel(entry.viewId)} · {motionLabel(entry.score)}<br />
                      <small>{beatLabel(entry.beat)}</small>
                    </div>)}</td>
                  </tr>)}</tbody>
                </table>
              </section>
            )}
            {filteredAi.hasAnyVisible && (
              <section className="cr-section cr-ai-assisted" aria-label="Análisis asistido por IA">
                <div className="cr-ai-head">
                  <h3>Análisis asistido por IA</h3>
                  <button
                    type="button"
                    className="ghost cr-ai-del no-print"
                    onClick={() => s.removeAiResult()}
                  >
                    Eliminar
                  </button>
                </div>
                <div className="cr-ai-body">
                  <div className="cr-ai-rows">
                    {filteredAi.strain && aiStrainSummary && (
                      <div className="cr-ai-strain-card" data-strain-tone={aiStrainSummary.classification.tone}>
                        <div className="cr-ai-strain-hero">
                          <div>
                            <div className="cr-ai-strain-title">
                              {formatAiStrainLabel(filteredAi.strain)}
                            </div>
                            <div className="cr-ai-strain-meta">
                              {filteredAi.strain.viewsAcquired.map((v) => v.toUpperCase()).join(' · ')}
                              {aiStrainSummary.acquiredCount > 0 && ` · ${aiStrainSummary.acquiredCount}/16 seg.`}
                            </div>
                            {filteredAi.strain.layer && (
                              <div className="cr-ai-strain-meta">
                                Strain {filteredAi.strain.layer} al cierre aórtico (AVC)
                              </div>
                            )}
                          </div>
                          <div className="cr-ai-strain-val-group">
                            <strong className="cr-ai-strain-val">
                              {formatStrainPctEs(filteredAi.strain.glsPct)}
                            </strong>
                            <span
                              className={`cr-ai-strain-badge tone-${aiStrainSummary.classification.tone}`}
                              data-strain-class={aiStrainSummary.classification.category}
                            >
                              {aiStrainSummary.classification.label}
                            </span>
                          </div>
                        </div>

                        <div className="cr-ai-strain-ref">
                          <span className="cr-ai-strain-ref-title">Referencia ASE/EACVI</span>
                          <span>{GLS_ASE_REFERENCE_LINE}</span>
                          <small>{GLS_ASE_SIGN_NOTE}</small>
                        </div>

                        {(aiStrainSummary.levels.basal !== null ||
                          aiStrainSummary.levels.mid !== null ||
                          aiStrainSummary.levels.apical !== null) && (
                          <div className="cr-ai-strain-levels" aria-label="Promedio de strain por nivel ventricular">
                            {aiStrainSummary.levels.basal !== null && (
                              <div className="cr-ai-level-chip">
                                <span>Basal</span>
                                <strong>{formatStrainPctEs(aiStrainSummary.levels.basal)}</strong>
                              </div>
                            )}
                            {aiStrainSummary.levels.mid !== null && (
                              <div className="cr-ai-level-chip">
                                <span>Medio</span>
                                <strong>{formatStrainPctEs(aiStrainSummary.levels.mid)}</strong>
                              </div>
                            )}
                            {aiStrainSummary.levels.apical !== null && (
                              <div className="cr-ai-level-chip">
                                <span>Apical</span>
                                <strong>{formatStrainPctEs(aiStrainSummary.levels.apical)}</strong>
                              </div>
                            )}
                          </div>
                        )}

                        {aiStrainSummary.diffuseImpairment ? (
                          <p className="cr-ai-strain-finding">
                            <strong>Compromiso difuso:</strong> {aiStrainSummary.reducedSegments.length}/
                            {aiStrainSummary.acquiredCount} segmentos con hipocinesia marcada (&gt; −10 %).
                          </p>
                        ) : aiStrainSummary.reducedSegments.length > 0 ? (
                          <p className="cr-ai-strain-finding">
                            <strong>Segmentos con hipocinesia (&gt; −10 %):</strong>{' '}
                            {aiStrainSummary.reducedSegments
                              .slice(0, 4)
                              .map((seg) => `${seg.name} (${formatStrainPctEs(seg.valuePct)})`)
                              .join(', ')}
                            {aiStrainSummary.reducedSegments.length > 4
                              ? ` (+${aiStrainSummary.reducedSegments.length - 4})`
                              : ''}
                          </p>
                        ) : null}
                      </div>
                    )}
                    {filteredAi.plax && (
                      <>
                        {(filteredAi.plax.ivsdMm !== null ||
                          filteredAi.plax.lveddMm !== null ||
                          filteredAi.plax.lvpwdMm !== null ||
                          filteredAi.plax.aoRootMm !== null) && (
                          <div className="cr-ai-row">
                            <span className="cr-ai-k">PLAX {filteredAi.plax.phaseTag}</span>
                            <span className="cr-ai-v">
                              {[
                                filteredAi.plax.ivsdMm !== null ? `SIV ${filteredAi.plax.ivsdMm}` : null,
                                filteredAi.plax.lveddMm !== null ? `VI ${filteredAi.plax.lveddMm}` : null,
                                filteredAi.plax.lvpwdMm !== null ? `PP ${filteredAi.plax.lvpwdMm}` : null,
                                filteredAi.plax.aoRootMm !== null ? `Ao ${filteredAi.plax.aoRootMm}` : null,
                              ]
                                .filter(Boolean)
                                .join(' · ')}{' '}
                              mm
                            </span>
                          </div>
                        )}
                        {filteredAi.plax.lvotMm !== null && (
                          <div className="cr-ai-row">
                            <span className="cr-ai-k">
                              TSVI {filteredAi.plax.lvotPhaseTag ?? 'MS'}
                            </span>
                            <span className="cr-ai-v">{filteredAi.plax.lvotMm} mm</span>
                          </div>
                        )}
                      </>
                    )}
                    {filteredAi.chambers && (
                      <div className="cr-ai-row">
                        <span className="cr-ai-k">Cámaras ({filteredAi.chambers.viewLabel})</span>
                        <span className="cr-ai-v">
                          {[
                            filteredAi.chambers.efPct !== null
                              ? `${filteredAi.chambers.efKind === 'biplane' ? 'FEVI bi' : 'FEVI'} ${filteredAi.chambers.efPct} %`
                              : null,
                            filteredAi.chambers.laviMlM2 !== null
                              ? `${filteredAi.chambers.laviKind === 'biplane' ? 'LAVI bi' : 'LAVI'} ${filteredAi.chambers.laviMlM2} mL/m²`
                              : null,
                            filteredAi.chambers.facPct !== null
                              ? `FAC ${filteredAi.chambers.facPct} %`
                              : null,
                            filteredAi.chambers.rvAreaCm2 !== null
                              ? `VD ${filteredAi.chambers.rvAreaCm2.toFixed(1).replace('.', ',')} cm²`
                              : null,
                            filteredAi.chambers.raAreaCm2 !== null
                              ? `AD ${filteredAi.chambers.raAreaCm2.toFixed(1).replace('.', ',')} cm²`
                              : null,
                          ]
                            .filter(Boolean)
                            .join(' · ')}
                        </span>
                      </div>
                    )}
                  </div>
                  {filteredAi.strain && Object.keys(filteredAi.strain.segments).length > 0 && (
                    <div className="cr-ai-polar-wrap">
                      <AiBullseyeSvg segments={filteredAi.strain.segments} size={224} />
                    </div>
                  )}
                </div>
                <p className="small cr-ai-disclaimer">
                  Estimaciones automáticas · Sin puntuación docente
                </p>
              </section>
            )}
            {s.captures.length > 0 && (
              <section className="cr-section cr-captures" aria-label="Imágenes guardadas">
                <h3>Imágenes ({s.captures.length})</h3>
                <div className="cr-capture-grid">
                  {s.captures.map((cap, idx) => (
                    <figure key={cap.id} className="cr-capture-fig">
                      <button
                        type="button"
                        className="capture-thumb-btn"
                        aria-label={`Ampliar imagen ${idx + 1}: ${formatCaptureCaption(cap, revealed)}`}
                        data-tip="Clic para ampliar imagen"
                        onClick={() => setLightboxId(cap.id)}
                      >
                        <img
                          src={cap.dataUrl}
                          alt={`Imagen ${idx + 1}: ${formatCaptureCaption(cap, revealed)}`}
                        />
                      </button>
                      <figcaption>
                        <span>
                          #{idx + 1} · {formatCaptureCaption(cap, revealed)}
                        </span>
                        {!s.closed && (
                          <button
                            type="button"
                            className="capture-del no-print"
                            aria-label={`Eliminar imagen ${idx + 1}`}
                            onClick={() => s.removeCapture(cap.id)}
                          >
                            ×
                          </button>
                        )}
                      </figcaption>
                    </figure>
                  ))}
                </div>
              </section>
            )}
          </>
        )}

        {s.impressionSelection.length > 0 && (
          <section className="cr-section cr-conclusion">
            <h3>Conclusión</h3>
            <ol>
              {s.impressionSelection.map((id) => (
                <li key={id}>{conclusionLine(id, report.derived, conclusionMeasurements, conclusionTruth)}</li>
              ))}
            </ol>
          </section>
        )}
      </article>

      <details className="cr-eval-details no-print" open={isExam || awaitsConclusion || undefined}>
        <summary className="cr-eval-summary">
          <span>{isExam ? 'Impresión y evaluación del examen' : 'Evaluación docente e impresión'}</span>
          <span className="cr-eval-badges">
            {s.impressionSelection.length > 0 && (
              <span className="cr-eval-findings-count">
                {s.impressionSelection.length}{' '}
                {s.impressionSelection.length === 1 ? 'hallazgo' : 'hallazgos'}
              </span>
            )}
            {summary && <span className="cr-eval-badge">{summary.total}/100</span>}
          </span>
        </summary>
        <section className="cr-eval hide-in-print" aria-label="Evaluación docente">
          <h3>Impresión estructurada</h3>
          <div
            className="impression-form"
            data-impression-score={corrected ? (impression?.score ?? '') : ''}
          >
            {DOMAINS.map((d) => (
              <fieldset key={d.id}>
                <legend className="small">{d.label}</legend>
                {FINDINGS.filter((f) => f.domain === d.id).map((f) => {
                  const checked = s.impressionSelection.includes(f.id);
                  const isExpected = expected.includes(f.id);
                  const cls = corrected && s.truth
                    ? checked && isExpected
                      ? 'ok'
                      : checked && !isExpected
                        ? 'bad'
                        : !checked && isExpected
                          ? 'missed'
                          : ''
                    : '';
                  // why, once corrected (in the exam once finished): one grey line, never printed or copied
                  const why =
                    cls && s.truth
                      ? correctionBasis(f.id, s.impressionSelection, expected, s.truth)
                      : null;
                  return (
                    <label key={f.id} className={`finding ${cls}`} data-finding={f.id}>
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={s.closed}
                        onChange={() => s.toggleFinding(f.id)}
                      />
                      {f.label}{f.id === 'lvh' && ' sin patrón septal asimétrico'}
                      {why && (
                        <small className="finding-why" data-finding-why={f.id}>
                          {why}
                        </small>
                      )}
                    </label>
                  );
                })}
              </fieldset>
            ))}
          </div>

          {!isExam && (
            <p className="impression-actions">
              {corrected ? (
                <button type="button" className="ghost" onClick={() => s.redoImpression()}>
                  Rehacer
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-primary-soft"
                  onClick={() => s.checkImpression()}
                  disabled={!s.impressionSelection.length}
                >
                  Corregir
                </button>
              )}
            </p>
          )}

          {impression && corrected && (
            <p data-impression-result="1">
              Impresión: <b>{impression.score}/100</b> · correctos {impression.correct.length} ·
              omitidos {impression.missed.length} · sobrantes {impression.wrong.length}
            </p>
          )}
          {s.impressionSelection.length > 0 && !revealed && (
            <p className="small">
              {s.impressionSelection.length} hallazgos registrados; se evalúan al finalizar el
              examen.
            </p>
          )}

          <h3>Vistas requeridas</h3>
          {!revealed ? (
            <p className="small" data-exam-views="hidden">
              Se muestran y puntúan al finalizar el examen.
            </p>
          ) : (
            <div className="cr-view-pills">
              {acquisition.perView.map((v) => (
                <span key={v.viewId} className={`pill ${v.ok ? 'ok' : 'warn'}`}>
                  {v.ok ? '✓ ' : ''}
                  {viewLabel(v.viewId)} {v.achieved}/{v.required}
                </span>
              ))}
            </div>
          )}

          {summary && (
            <>
              <h3>
                Puntuación: {summary.total}/100{' '}
                <span className="small">
                  (Adq. {summary.acquisition.total} · Med. {summary.measurements.total}
                  {summary.impression !== null ? ` · Imp. ${summary.impression}` : ''})
                </span>
              </h3>
              <table>
                <thead>
                  <tr>
                    <th>Parámetro</th>
                    <th>Medido</th>
                    <th>Modelo</th>
                    <th>Δ</th>
                    <th>Pts</th>
                  </tr>
                </thead>
                <tbody>
                  {summary.measurements.rows.map((r) => {
                    const c = scoreRowCells(r);
                    // the trace the row scored, once its model value shows: the one that lost the points (θ, view)
                    const traceId =
                      showsScoredTruth(r, corrected) && r.sourceId && s.measurements.some((m) => m.id === r.sourceId && m.evidence)
                        ? r.sourceId
                        : null;
                    return (
                      <tr key={r.measurementId} data-score-row={r.measurementId}>
                        <td>
                          {r.label}
                          {traceId && (
                            <>
                              {' '}
                              <button type="button" className="ghost cr-trace-btn no-print" onClick={() => setReviewId(traceId)}>
                                Ver trazado
                              </button>
                            </>
                          )}
                          {c.note && <p className="small cr-note">{c.note}</p>}
                        </td>
                        <td>{c.measured}</td>
                        <td>{showsScoredTruth(r, corrected) ? c.model : '—'}</td>
                        <td>{c.delta}</td>
                        <td>{r.points}</td>
                      </tr>
                    );
                  })}
                </tbody>
                {modelRows.length > 0 && (
                  <tbody>
                    <tr className="cr-subhead">
                      <th colSpan={5} scope="rowgroup">
                        Otras medidas
                      </th>
                    </tr>
                    {modelRows.map((r) => {
                      const c = scoreRowCells(r);
                      return (
                        <tr key={r.measurementId} data-model-row={r.measurementId}>
                          <td>{r.label}</td>
                          <td>{c.measured}</td>
                          <td>{c.model}</td>
                          <td>{c.delta}</td>
                          <td>—</td>
                        </tr>
                      );
                    })}
                  </tbody>
                )}
              </table>
            </>
          )}

          {corrected && caseDef.impressionTruth.length > 0 && (
            <>
              <h3>Conclusión del caso</h3>
              <ul data-case-conclusion>
                {caseDef.impressionTruth.map((l) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
            </>
          )}
        </section>
      </details>

      <div className="cr-next-bar no-print" role="group" aria-label="Continuar práctica">
        {isExam ? (
          s.examFinished && (
            <button
              type="button"
              className="btn-primary-soft"
              onClick={() => {
                s.setMode('exam');
                s.setUi({ screen: 'simulator', consoleTab: 'adquirir' });
              }}
            >
              Iniciar nuevo examen →
            </button>
          )
        ) : (
          <>
            {pending ? (
              <div
                className="cr-restart-confirm"
                role="alertdialog"
                aria-label={pending === 'restart' ? 'Confirmar reinicio' : 'Confirmar cambio de caso'}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') cancelPending();
                }}
              >
                <span className="small">
                  {pending === 'restart'
                    ? '¿Borrar estudio actual y reiniciar este caso?'
                    : `¿Cambiar a «${nextCase?.title ?? ''}»? ${loss ?? ''}`}
                </span>
                <button
                  type="button"
                  className="btn-primary-soft"
                  onClick={(e) => {
                    // the second click of a double click on the opener lands here: it is not a confirmation
                    if (e.detail > 1) return;
                    const target = pending === 'restart' ? s.caseId : nextCase?.id;
                    if (target) load(target);
                  }}
                >
                  {pending === 'restart' ? 'Sí, reiniciar' : 'Sí, cambiar'}
                </button>
                <button type="button" className="ghost" onClick={cancelPending} autoFocus>
                  Cancelar
                </button>
              </div>
            ) : (
              <>
                <button
                  type="button"
                  className="ghost"
                  ref={restartBtn}
                  onClick={() => (loss ? setPending('restart') : load(s.caseId))}
                >
                  Reiniciar caso
                </button>
                {nextCase && (
                  <button
                    type="button"
                    className="btn-primary-soft"
                    ref={nextBtn}
                    // a corrected study is graded and logged, so moving on stays one click; an uncorrected one asks
                    onClick={() => (loss && !corrected ? setPending('next') : load(nextCase.id))}
                  >
                    Siguiente caso: {nextCase.title} →
                  </button>
                )}
              </>
            )}
          </>
        )}
      </div>

      <p className="small cr-disclaimer">
        Simulador docente con casos sintéticos · no usar para diagnóstico clínico real.
      </p>

      {reviewMeasurement?.evidence && (
        <MeasurementReview
          measurement={reviewMeasurement}
          onSelect={setReviewId}
          onClose={() => setReviewId(null)}
        />
      )}
      {lightboxId && s.captures.length > 0 && (
        <CaptureLightbox
          captures={s.captures}
          initialId={lightboxId}
          showIdentity={revealed}
          closed={s.closed}
          onRemove={s.removeCapture}
          onClose={() => setLightboxId(null)}
        />
      )}
    </div>
  );
}
