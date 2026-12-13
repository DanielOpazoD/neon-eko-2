import { useState } from 'react';
import { useHudStore, useSimStore } from '@/app/store';
import { modePolicy } from '@/app/modePolicy';
import { apexForeshortened, getViewTarget } from '@/simulator/windows/viewDefinitions';
import { explainAnalysis, landmarkName, subcostalPostureHint } from '@/education/causes';
import { openedTaskLine, type Task } from '@/education/curriculum';
import { studyLossNotice } from './caseCatalogHelpers';
import { ReferenceEchoLightbox } from './ReferenceEchoLightbox';
import { resolveViewReference, type ReferenceEchoId } from './viewReferenceAtlas';

/**
 * What replaces the guidance in exam mode. Rendered by the app over the image while the exam runs, rail or no rail:
 * one line, no view aids and no true values, the grade at the end.
 */
export function ExamNotice() {
  return (
    <div className="guidance exam-notice">
      <div className="small">Examen: sin ayudas. La nota, al final.</div>
    </div>
  );
}

/**
 * «Siguiente →»: the next task opens at once when it keeps the case or the study is empty; a case change that would clear
 * the study goes to the curriculum, whose «Abrir tarea» asks first.
 */
function openNextTask(next: Task) {
  const st = useSimStore.getState();
  const loss = studyLossNotice({
    measurements: st.measurements.length,
    captures: st.captures.length,
    wallMotion: st.wallMotionReadings.length,
  });
  if (next.caseId && next.caseId !== st.caseId && loss) st.setUi({ screen: 'curriculum' });
  else st.openTask(next);
}

/**
 * Left-bottom guidance (spec 27.2, 52), layered by how actionable each part is: the score, the
 * recognised view and the hints stay visible; the component breakdown and landmark lists collapse
 * under «Detalles», the causal explanations under «Por qué».
 */
export function GuidancePanel() {
  // the tutor's analysis: at a still probe it changes once per beat, not with the phase
  const v = useHudStore((h) => h.hud?.tutorView ?? h.hud?.view ?? null);
  const frozenSettings = useHudStore((h) =>
    h.hud?.frozen ? (h.hud.acquisition?.settings ?? null) : null,
  );
  const frozenModality = useHudStore((h) =>
    h.hud?.frozen ? (h.hud.acquisition?.modality ?? null) : null,
  );
  const frozenPatient = useHudStore((h) =>
    h.hud?.frozen ? (h.hud.acquisition?.patient ?? null) : null,
  );
  const showHints = useSimStore((s) => s.ui.showHints);
  const mode = useSimStore((s) => s.mode);
  const targetId = useSimStore((s) => s.targetViewId);
  const liveSettings = useSimStore((s) => s.settings);
  const liveModality = useSimStore((s) => s.modality);
  const livePatient = useSimStore((s) => s.patient);
  const patientPosition = livePatient.position;
  const openedTaskId = useSimStore((s) => s.openedTaskId);
  const openedTaskAt = useSimStore((s) => s.openedTaskAt);
  // a new object only when a task completes: events (measurements, case loads) keep it
  const completedTasks = useSimStore((s) => s.progress.completedTasks);
  const [lightboxId, setLightboxId] = useState<ReferenceEchoId | null>(null);
  // the console of the image the analysis read: the frozen frame's while frozen
  const settings = frozenSettings ?? liveSettings;
  const modality = frozenModality ?? liveModality;
  const patient = frozenPatient ?? livePatient;
  if (!modePolicy(mode).hintsEnabled) return <ExamNotice />;
  if (!v) return <div className="guidance small">Analizando vista…</div>;
  const targetScore = targetId ? v.perView.find((p) => p.id === targetId)?.score : undefined;
  const comps = v.components;
  const bars: [string, number][] = [
    ['Plano', comps.plane],
    ['Referencias', comps.landmarks],
    ['Geometría', comps.geometry],
    ['Centrado', comps.centering],
    ['Profundidad', comps.depth],
    ['Ganancia', comps.gain],
    ['Artefactos', comps.artifacts],
  ];
  const color = v.score >= 75 ? 'var(--ok)' : v.score >= 50 ? 'var(--warn)' : 'var(--bad)';
  const causes = showHints ? explainAnalysis(v, settings, modality, patient) : [];
  const targetHints = targetId === 'psax-pm' && v.bestViewId === 'plax'
    ? ['Desde PLAX en el 3.º–4.º espacio gira 90° en sentido horario, sin cambiar la inclinación. Busca un VI circular con músculos papilares.']
    : targetId ? getViewTarget(targetId).hints : [];
  const postureHint = showHints
    ? subcostalPostureHint(targetId, v.bestViewId, patientPosition)
    : null;
  const viewRef = resolveViewReference(targetId, v.bestViewId);
  const taskLine = openedTaskLine(openedTaskId, completedTasks, { openedAt: openedTaskAt, targetViewId: targetId });
  const next = taskLine?.next ?? null;

  return (
    <div className="guidance" aria-live="polite">
      <div className="score">
        <span className="score-ring" style={{ color }} aria-hidden="true">
          <svg viewBox="0 0 46 46" width="46" height="46">
            <circle className="track" cx="23" cy="23" r="19" />
            <circle
              className="fill"
              cx="23"
              cy="23"
              r="19"
              strokeDasharray={2 * Math.PI * 19}
              strokeDashoffset={2 * Math.PI * 19 * (1 - Math.max(0, Math.min(100, v.score)) / 100)}
            />
          </svg>
          <b style={{ color }}>{v.score}</b>
        </span>
        <span>
          {v.bestViewName}
          <br />
          <span className="small">
            ventana: {v.window}
            {apexForeshortened(v.window, v.foreshorteningDeg) ? ` · acort. ${v.foreshorteningDeg.toFixed(0)}°` : ''}
          </span>
        </span>
      </div>
      {/* the ring already draws the score; the target line only when it names another view (decision 189). Once the task
          opened from the curriculum is done, its slot says so and opens the next one */}
      {taskLine ? (
        <div className="small target task-done">
          <span>✓ Tarea hecha</span>
          {next && (
            <button type="button" className="ghost" data-tip={next.title} onClick={() => openNextTask(next)}>
              Siguiente →
            </button>
          )}
        </div>
      ) : (
        targetId && targetId !== v.bestViewId && (
          <div className="small target">
            Objetivo: {getViewTarget(targetId).name} · {targetScore ?? '—'}/100
          </div>
        )
      )}
      {viewRef && (
        <div className="ref-echo-card">
          <div className="ref-echo-card-head">
            <span className="ref-echo-card-label">
              Eco real de referencia · {viewRef.item.shortLabel}
            </span>
            <button
              type="button"
              className="ref-echo-atlas-btn"
              onClick={() => setLightboxId(viewRef.item.id)}
            >
              Atlas (6)
            </button>
          </div>
          <button
            type="button"
            className="ref-echo-thumb-btn"
            onClick={() => setLightboxId(viewRef.item.id)}
            aria-label={`Ampliar referencia clínica de ${viewRef.item.title}`}
          >
            <img
              src={viewRef.item.src}
              alt={`Referencia clínica ${viewRef.item.shortLabel}`}
              referrerPolicy="no-referrer"
            />
            <span className="ref-echo-zoom-pill">Ampliar</span>
          </button>
          <p className="ref-echo-card-caption">{viewRef.item.caption}</p>
        </div>
      )}
      {showHints && (
        <>
          {v.hints.length + targetHints.length + (postureHint ? 1 : 0) > 0 && (
            <ul className="hints">
              {postureHint && <li key="posture">{postureHint}</li>}
              {v.hints.map((h, i) => (
                <li key={i}>{h}</li>
              ))}
              {targetHints.map((h, i) => (
                <li key={'t' + i}>{h}</li>
              ))}
            </ul>
          )}
          <details className="adv">
            <summary>Detalles</summary>
            <div className="comp">
              {bars.map(([label, val]) => (
                <div key={label} style={{ gridColumn: '1 / -1' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span>{label}</span>
                    <span>{Math.round(val * 100)}</span>
                  </div>
                  <div className="bar">
                    <i style={{ width: `${Math.round(val * 100)}%` }} />
                  </div>
                </div>
              ))}
            </div>
            <div className="small">
              Visibles: {v.visibleLandmarks.length ? v.visibleLandmarks.map((id) => landmarkName(v, id)).join(', ') : '—'}
              {v.missingLandmarks.length ? ` · faltan: ${v.missingLandmarks.map((id) => landmarkName(v, id)).join(', ')}` : ''}
            </div>
          </details>
          {causes.length > 0 && (
            <details className="adv causes">
              <summary>Por qué ({causes.length})</summary>
              {causes.map((c) => (
                <div key={c.code} className="small cause" data-cause={c.code}>
                  <b>Causa:</b> {c.cause} <b>Efecto:</b> {c.effect} <b>Remedio:</b> {c.remedy}
                </div>
              ))}
            </details>
          )}
        </>
      )}
      {lightboxId && (
        <ReferenceEchoLightbox initialId={lightboxId} onClose={() => setLightboxId(null)} />
      )}
    </div>
  );
}
