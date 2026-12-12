import { useState } from 'react';
import { useSimStore } from '@/app/store';
import { useShallow } from 'zustand/shallow';
import { allTasks, CURRICULUM, isUnlocked } from '@/education/curriculum';
import { listCases } from '@/cases';
import { getViewTarget } from '@/simulator/windows/viewDefinitions';
import { studyLossNotice } from './caseCatalogHelpers';

/** Staged curriculum screen (proposal 7): modules → lessons → tasks with completion state and the reason each task matters. */
export function CurriculumScreen() {
  const s = useSimStore(
    useShallow((st) => ({
      caseId: st.caseId,
      openTask: st.openTask,
      progress: st.progress,
      lossNotice: studyLossNotice({
        measurements: st.measurements.length,
        captures: st.captures.length,
        wallMotion: st.wallMotionReadings.length,
      }),
    })),
  );
  // a task on another case loads it, which clears the study: asked first, as the case picker asks
  const [pendingTaskId, setPendingTaskId] = useState<string | null>(null);
  const done = s.progress.completedTasks;
  const cases = listCases();
  const tasks = allTasks();
  const byId = new Map(tasks.map((t) => [t.id, t]));
  const total = tasks.length;
  const completed = Object.keys(done).length;
  const moduleStats = CURRICULUM.map((m) => {
    const modTasks = m.lessons.flatMap((l) => l.tasks);
    const modDone = modTasks.filter((t) => Boolean(done[t.id])).length;
    return { total: modTasks.length, done: modDone };
  });
  const firstOpenIdx = Math.max(
    0,
    moduleStats.findIndex((ms) => ms.done < ms.total),
  );
  return (
    <div className="screen curriculum">
      <h2>Currículo por etapas</h2>
      <p className="small">
        {completed}/{total} tareas completadas. Las tareas se verifican automáticamente mientras
        trabajas en el simulador (modo libre o guiado); ninguna mueve la sonda por ti.
      </p>
      {CURRICULUM.map((m, idx) => {
        const ms = moduleStats[idx]!;
        const pct = ms.total ? Math.round((ms.done / ms.total) * 100) : 0;
        return (
          <details key={m.id} className="module-acc" open={idx === firstOpenIdx}>
            <summary className="module-acc-head">
              <span className="module-acc-title">{m.title}</span>
              <span className="module-acc-meta">
                <span className="small">
                  {ms.done}/{ms.total}
                </span>
                <span className="bar module-acc-bar" aria-hidden="true">
                  <i style={{ width: `${pct}%` }} />
                </span>
              </span>
            </summary>
            <div className="module-acc-body">
              {m.lessons.map((l) => (
                <div key={l.id} className="lesson">
                  <h4>{l.title}</h4>
                  <p className="small">{l.goal}</p>
                  <ul className="tasks">
                    {l.tasks.map((t) => {
                      const ok = Boolean(done[t.id]);
                      // a task waits for the ones it builds on (decision 260)
                      const locked = !ok && !isUnlocked(t, done);
                      const caseTitle = t.caseId
                        ? cases.find((c) => c.id === t.caseId)?.title
                        : null;
                      const before = (t.requires ?? [])
                        .filter((id) => !done[id])
                        .map((id) => byId.get(id)?.title ?? id);
                      return (
                        <li
                          key={t.id}
                          className={ok ? 'done' : locked ? 'locked' : ''}
                          data-task={t.id}
                          data-done={ok ? '1' : '0'}
                          data-locked={locked ? '1' : '0'}
                        >
                          <span className={`pill ${ok ? 'ok' : ''}`}>
                            {ok ? 'hecha' : locked ? 'bloqueada' : 'pendiente'}
                          </span>{' '}
                          <b>{t.title}</b>
                          <div className="small why">{t.why}</div>
                          {locked && (
                            <div className="small requires">Antes: {before.join(' · ')}</div>
                          )}
                          {pendingTaskId === t.id && s.lossNotice ? (
                            <div className="cr-restart-confirm" role="alertdialog" aria-label="Confirmar cambio de caso">
                              <span className="small">
                                ¿Cambiar a «{caseTitle}»? {s.lossNotice}
                              </span>
                              <button className="small" onClick={() => s.openTask(t)}>
                                Sí, abrir
                              </button>
                              <button className="small ghost" onClick={() => setPendingTaskId(null)}>
                                Cancelar
                              </button>
                            </div>
                          ) : (
                            !locked &&
                            (t.caseId || t.viewId) && (
                              <button
                                className="small"
                                data-open-task={t.id}
                                data-tip={[caseTitle, t.viewId ? getViewTarget(t.viewId).name : null]
                                  .filter(Boolean)
                                  .join(' · ')}
                                onClick={() => {
                                  if (t.caseId && t.caseId !== s.caseId && s.lossNotice) setPendingTaskId(t.id);
                                  else s.openTask(t);
                                }}
                              >
                                Abrir tarea
                              </button>
                            )
                          )}
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </div>
          </details>
        );
      })}
    </div>
  );
}
