import { useEffect, useMemo, useState } from 'react';
import { frameBus } from '@/app/frameBus';
import { examClosed, modePolicy, showsCaseIdentity } from '@/app/modePolicy';
import { imageSegmentsOn, useHudStore, useSimStore } from '@/app/store';
import { LV_AHA17, type SegmentViewId, type WallMotionId } from '@/clinical/segmentation/catalog';
import type { WallMotionScore } from '@/clinical/segmentation/wallMotion';
import { beatLabel, MOTION_VIEWS, motionLabel, wallMotionStudy } from '@/education/wallMotionStudy';
import { viewLabel } from '@/simulator/windows/viewLabels';
import { nextUnscoredSegment, segmentsInView, viewScoringProgress } from './wallMotionFlow';

const MOTION_VIEW_SET = new Set<string>(MOTION_VIEWS);

const QUICK_SCORES: { value: WallMotionScore | 'na'; short: string; label: string }[] = [
  { value: 1, short: '1 Norm', label: 'Normal (1)' },
  { value: 2, short: '2 Hipo', label: 'Hipocinesia (2)' },
  { value: 3, short: '3 Acin', label: 'Acinesia (3)' },
  { value: 4, short: '4 Disc', label: 'Discinesia (4)' },
  { value: 'na', short: 'N/E', label: 'No evaluable' },
];

function isMotionView(id: string | null | undefined): id is SegmentViewId {
  return Boolean(id && MOTION_VIEW_SET.has(id));
}

export function WallMotionWorksheet() {
  const readings = useSimStore((s) => s.wallMotionReadings);
  const closed = useSimStore(examClosed);
  const mode = useSimStore((s) => s.mode);
  const modality = useSimStore((s) => s.modality);
  const moving = useSimStore((s) => s.presetAnim !== null);
  const selectedSegment = useSimStore((s) => s.ui.selectedSegment);
  const segOn = useSimStore(imageSegmentsOn);
  const setUi = useSimStore((s) => s.setUi);
  const setModality = useSimStore((s) => s.setModality);
  const policy = modePolicy(mode);
  const showView = policy.showViewFeedback;
  const bestViewId = useHudStore((h) => (showView ? (h.hud?.view?.bestViewId ?? null) : null));

  const [view, setView] = useState<SegmentViewId | ''>(() =>
    showView && isMotionView(useHudStore.getState().hud?.view?.bestViewId)
      ? (useHudStore.getState().hud!.view!.bestViewId as SegmentViewId)
      : '',
  );
  const [segment, setSegment] = useState<WallMotionId | ''>('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);
  const [reviewed, setReviewed] = useState<typeof readings | null>(null);
  const canReview = useSimStore((s) => showsCaseIdentity(s.mode, s.examFinished) && s.truth !== null);
  const reference = useSimStore((s) =>
    reviewed === readings && showsCaseIdentity(s.mode, s.examFinished)
      ? s.truth?.wallMotion.scores
      : null,
  );
  const viewSegments = useMemo(() => (view ? segmentsInView(view) : []), [view]);
  const viewProgress = useMemo(
    () => (view ? viewScoringProgress(view, readings) : null),
    [view, readings],
  );
  const selected = readings.find((r) => r.segmentId === segment && r.viewId === view);
  const activeRating = selected ? (selected.score ?? 'na') : null;
  const summary = wallMotionStudy(readings);
  const scored = summary.rows.filter((r) => r.score !== null);

  // Auto-select the recognized canonical view when opening the worksheet outside Exam mode
  useEffect(() => {
    if (!showView || view !== '' || !isMotionView(bestViewId)) return;
    setView(bestViewId);
  }, [showView, view, bestViewId]);

  // Auto-pick the first unscored segment whenever a view is selected and no valid segment is active
  useEffect(() => {
    if (!view) return;
    if (segment && viewSegments.some((s) => s.id === segment)) return;
    const next = nextUnscoredSegment(view, readings) || (viewSegments[0]?.id as WallMotionId | undefined) || '';
    if (next) {
      setSegment(next);
      if (showView) setUi({ selectedSegment: next });
    }
  }, [view]); // eslint-disable-line react-hooks/exhaustive-deps

  // Allow clicking a colored LV segment directly on the 2D canvas to select it here
  useEffect(() => {
    if (!selectedSegment || !showView) return;
    const spec = LV_AHA17.find((s) => s.id === selectedSegment && s.wallMotionEligible);
    if (!spec) return;
    let nextView = view;
    if (!nextView || !spec.canonicalViews.includes(nextView)) {
      const candidate =
        isMotionView(bestViewId) && spec.canonicalViews.includes(bestViewId)
          ? bestViewId
          : spec.canonicalViews.find((v) => isMotionView(v));
      if (!candidate) return;
      nextView = candidate;
      setView(candidate);
    }
    const id = spec.id as WallMotionId;
    setSegment(id);
    setNotice('');
  }, [selectedSegment]); // eslint-disable-line react-hooks/exhaustive-deps

  function chooseSegment(id: WallMotionId | '') {
    setSegment(id);
    setNotice('');
    if (showView) setUi({ selectedSegment: id || null });
  }

  async function saveScore(val: WallMotionScore | 'na') {
    if (!view || !segment || busy || closed || moving || modality !== '2d') return;
    const { caseId, sessionEpoch } = useSimStore.getState();
    setBusy(true);
    try {
      const result = await frameBus.request({ kind: 'wallMotionBeat' });
      const beat = result?.kind === 'wallMotionBeat' ? result.beat : null;
      if (!beat || beat.sessionEpoch !== sessionEpoch || beat.caseId !== caseId) {
        setNotice(
          'Faltan TD y TS del mismo latido. Mantén la sonda en un corte 2D y deja correr el cine al menos un ciclo.',
        );
        return;
      }
      const s = useSimStore.getState();
      if (s.sessionEpoch !== sessionEpoch || s.caseId !== caseId || examClosed(s)) return;
      const score = val === 'na' ? null : val;
      s.saveWallMotionReading({
        viewId: view,
        segmentId: segment,
        score,
        beat,
      });
      const updatedReadings = useSimStore.getState().wallMotionReadings;
      const nextSeg = nextUnscoredSegment(view, updatedReadings, segment);
      const segInfo = viewSegments.find((seg) => seg.id === segment);
      const savedText = `${segInfo ? `Seg. ${segInfo.id}` : 'Lectura'}: ${motionLabel(score)}`;
      if (nextSeg) {
        setSegment(nextSeg);
        if (showView) setUi({ selectedSegment: nextSeg });
        setNotice(`${savedText} · siguiente seg. ${nextSeg}.`);
      } else {
        setNotice(`${savedText} · vista completa (${beatLabel(beat)}).`);
      }
    } catch {
      setNotice('No se pudo leer el cine. Vuelve a intentar con la sonda estable.');
    } finally {
      setBusy(false);
    }
  }

  async function inspect(target: 'ed' | 'es') {
    if (!selected) return;
    const { beat } = selected;
    const initial = useSimStore.getState();
    if (!initial.frozen) {
      if (examClosed(initial)) return;
      initial.toggleFreeze();
      await new Promise((resolve) => window.setTimeout(resolve, 80));
    }
    const result = await frameBus
      .request({ kind: 'cinePhaseJump', target, frameId: beat[target].frameId, exact: true })
      .catch(() => null);
    const s = useSimStore.getState();
    if (!s.frozen || s.caseId !== beat.caseId || s.sessionEpoch !== beat.sessionEpoch) return;
    if (result?.kind === 'cinePhaseJump') {
      s.setCineOffset(result.offset);
      setNotice(
        `${target === 'ed' ? 'TD' : 'TS'} · cuadro #${beat[target].frameId} del latido ${beat.beatIndex}.`,
      );
    } else {
      setNotice('El cuadro ya salió del cine disponible. La lectura sigue en el informe.');
    }
  }

  return (
    <section className="section motion-sheet" aria-label="Motilidad regional del VI">
      <div className="motion-head-row">
        <h4>Motilidad regional del VI</h4>
        {viewProgress && (
          <span
            className={`protocol-progress${viewProgress.scored === viewProgress.total ? ' complete' : ''}`}
          >
            {viewProgress.scored}/{viewProgress.total}
          </span>
        )}
      </div>
      <p className="small">
        Elige un segmento y puntúa en 1 clic; avanza solo al siguiente pendiente.
      </p>
      {policy.hintsEnabled && (
        <div className="quick" style={{ marginBottom: 6 }}>
          <button
            type="button"
            className={segOn ? 'btn-primary-soft' : 'ghost'}
            aria-pressed={segOn}
            onClick={() => setUi({ imageSegments: !segOn })}
            data-tip="Colorea los segmentos sobre la imagen 2D para seleccionarlos con un clic"
          >
            {segOn ? 'Segmentos en 2D: visibles' : 'Mostrar segmentos en 2D'}
          </button>
        </div>
      )}
      <div className="motion-form" aria-label="Registrar lectura segmentaria">
        <div className="motion-field">
          <label htmlFor="motilidad-vista">Vista interpretada</label>
          <select
            id="motilidad-vista"
            name="vista"
            value={view}
            disabled={busy}
            onChange={(e) => {
              const nextV = e.target.value as SegmentViewId | '';
              setView(nextV);
              setSegment('');
              setNotice('');
            }}
          >
            <option value="">Elige la vista</option>
            {MOTION_VIEWS.map((v) => (
              <option key={v} value={v}>
                {viewLabel(v)}
              </option>
            ))}
          </select>
        </div>

        {view && (
          <div className="motion-field">
            <span className="motion-label">Segmentos en {viewLabel(view)}</span>
            <div className="motion-seg-grid" role="group" aria-label="Segmentos de la vista">
              {viewSegments.map((seg) => {
                const entry = readings.find((r) => r.viewId === view && r.segmentId === seg.id);
                const isActive = segment === seg.id;
                const badge = entry ? (entry.score === null ? 'N/E' : String(entry.score)) : null;
                return (
                  <button
                    key={seg.id}
                    type="button"
                    className={`motion-seg-btn${isActive ? ' active' : ''}${entry ? ' scored' : ''}`}
                    aria-pressed={isActive}
                    title={`${seg.id} · ${seg.nameEs}`}
                    disabled={busy}
                    onClick={() => chooseSegment(seg.id as WallMotionId)}
                  >
                    <span className="motion-seg-name">
                      {seg.id} · {seg.nameEs}
                    </span>
                    {badge && <span className="motion-seg-score">{badge}</span>}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {view && segment && !closed && (
          <div className="motion-field">
            <span className="motion-label">
              Puntuar seg. {segment}{' '}
              {viewSegments.find((s) => s.id === segment)?.nameEs ?? ''}
            </span>
            <div className="motion-score-grid" role="group" aria-label="Motilidad observada">
              {QUICK_SCORES.map((opt) => {
                const isCurrent = activeRating === opt.value;
                return (
                  <button
                    key={String(opt.value)}
                    type="button"
                    className={`motion-score-btn${isCurrent ? ' active' : ''}`}
                    aria-pressed={isCurrent}
                    aria-label={opt.label}
                    disabled={busy || moving || modality !== '2d'}
                    onClick={() => void saveScore(opt.value)}
                  >
                    {opt.short}
                  </button>
                );
              })}
            </div>
            {selected && (
              <div className="quick" style={{ marginTop: 4 }}>
                <button
                  type="button"
                  className="ghost"
                  disabled={busy}
                  onClick={() => {
                    useSimStore
                      .getState()
                      .removeWallMotionReading(selected.viewId, selected.segmentId);
                    setNotice('Lectura eliminada.');
                  }}
                >
                  Borrar lectura seg. {segment}
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {modality !== '2d' && !closed && (
        <div className="quick" style={{ marginBlock: 6 }}>
          <span className="small">Requiere modo 2D para registrar.</span>
          <button type="button" className="btn-primary-soft" onClick={() => setModality('2d')}>
            Cambiar a 2D
          </button>
        </div>
      )}
      {selected && (
        <div className="motion-source">
          <span className="small">{beatLabel(selected.beat)}</span>
          <div className="quick">
            <button
              type="button"
              disabled={closed}
              data-tip="Congela y muestra el cuadro telediastólico (TD) del latido guardado"
              onClick={() => void inspect('ed')}
            >
              Ver TD
            </button>
            <button
              type="button"
              disabled={closed}
              data-tip="Congela y muestra el cuadro telesistólico (TS) del latido guardado"
              onClick={() => void inspect('es')}
            >
              Ver TS
            </button>
          </div>
        </div>
      )}
      <p className="small" role="status">
        {notice}
      </p>
      <strong data-motion-index>{summary.heading}</strong>
      {summary.rows.length > 0 && (
        <>
          <ul className="motion-results">
            {summary.rows.map((r) => (
              <li key={r.id}>
                <span>{r.name}</span> <b>{r.result}</b>
              </li>
            ))}
          </ul>
          {summary.rows.some((r) => r.discrepant) && (
            <p className="small">
              Revisa las vistas discordantes. Ese segmento quedará fuera del WMSI hasta que
              coincidan.
            </p>
          )}
          {canReview && scored.length > 0 && (
            <div className="motion-review">
              <button
                type="button"
                className="ghost"
                aria-expanded={Boolean(reference)}
                onClick={() => setReviewed(reference ? null : readings)}
              >
                {reference ? 'Ocultar comparación' : 'Comparar con el caso'}
              </button>
              {reference && (
                <div>
                  <p>
                    <b>
                      Coinciden{' '}
                      {scored.filter((r) => r.score === reference[r.id - 1]).length}/
                      {scored.length} segmentos puntuados.
                    </b>
                  </p>
                  {scored
                    .filter((r) => r.score !== reference[r.id - 1])
                    .map((r) => (
                      <p className="small" key={r.id}>
                        {r.name} · Tu lectura {r.result}. Modelo {motionLabel(reference[r.id - 1]!)}
                        .
                      </p>
                    ))}
                </div>
              )}
            </div>
          )}
          <button
            className="ghost"
            type="button"
            onClick={() => useSimStore.getState().setUi({ screen: 'report' })}
          >
            Ver informe de motilidad
          </button>
        </>
      )}
    </section>
  );
}
