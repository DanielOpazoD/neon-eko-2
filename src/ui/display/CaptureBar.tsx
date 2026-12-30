import { examClosed, showsExamNotice } from '@/app/modePolicy';
import { useSimStore } from '@/app/store';
import { MEASUREMENT_SPECS } from '@/simulator/measurements/protocol';
import { modalityLabel } from '@/simulator/renderer/modality';
import { useShallow } from 'zustand/shallow';
import { captureModalityCheck } from '../console/measureContext';
import { captureStepPrompt, minPointsToFinish } from './measurementPreview';
import {
  AUTO_MEASURE_SPECS,
  cancelGuidedAutoMeasure,
  isAutoVtiAction,
  useAutoMeasureProgress,
} from './autoMeasureOrchestrator';
import { pendingSession, usePendingPointCount } from './pendingSession';

const TOOL_TITLE: Record<string, string> = {
  caliper: 'Caliper (2D)',
  simpson: 'Simpson (volumen)',
  tapse: 'TAPSE (modo M)',
  time: 'Tiempo',
  velocity: 'Velocidad',
  vti: 'VTI manual',
  'auto-vti': 'VTI auto',
  slope: 'TD / PHT',
};

/** Measurement steps and draft actions sit below the image in the viewer. */
export function CaptureBar() {
  const s = useSimStore(
    useShallow((st) => ({
      activeTool: st.activeTool,
      activeMeasurementId: st.activeMeasurementId,
      modality: st.modality,
      frozen: st.frozen,
      closed: examClosed(st),
      blind: showsExamNotice(st),
      setModality: st.setModality,
      toggleFreeze: st.toggleFreeze,
      setActiveMeasurement: st.setActiveMeasurement,
      setActiveTool: st.setActiveTool,
    })),
  );
  const pendingCount = usePendingPointCount();
  const autoProgress = useAutoMeasureProgress();

  if (autoProgress !== null) {
    return (
      <div className="capture-bar capture-bar-auto" role="status" aria-live="polite">
        <div className="capture-bar-main">
          <span className="capture-dot" aria-hidden="true" />
          <b className="capture-bar-title">
            {s.blind && isAutoVtiAction(autoProgress.actionId) ? 'VTI auto' : AUTO_MEASURE_SPECS[autoProgress.actionId].shortLabel}
          </b>
          <span className="capture-bar-step">{autoProgress.phaseLabel}</span>
        </div>
        <div className="capture-bar-actions">
          <button
            type="button"
            onClick={cancelGuidedAutoMeasure}
            title="Cancelar automedición (Esc)"
          >
            Cancelar
          </button>
        </div>
      </div>
    );
  }

  if (s.activeTool === 'none') return null;

  const spec = s.activeMeasurementId
    ? MEASUREMENT_SPECS.find((m) => m.id === s.activeMeasurementId)
    : undefined;
  const modCheck = captureModalityCheck(spec, s.activeTool, s.modality);
  const targetModLabel = modCheck.suggestedModality
    ? modalityLabel(modCheck.suggestedModality)
    : null;
  const blindTrace = s.blind && s.activeTool === 'auto-vti';
  const prompt = blindTrace ? `${pendingCount === 0 ? 1 : 2} / 2` : captureStepPrompt(
    s.activeTool,
    pendingCount,
    s.frozen,
    modCheck.ok,
    targetModLabel,
    s.activeMeasurementId,
    s.modality,
  );
  const minFinish = minPointsToFinish(s.activeTool);
  const canFinish = Number.isFinite(minFinish) && pendingCount >= minFinish;
  const cancel = () =>
    s.activeMeasurementId ? s.setActiveMeasurement(null) : s.setActiveTool('none');

  const toolTitle =
    s.activeTool === 'caliper' && (s.modality === 'm-mode' || s.modality === 'cmm')
      ? 'Caliper (modo M)'
      : (TOOL_TITLE[s.activeTool] ?? s.activeTool);

  return (
    <div className="capture-bar" role="group" aria-label="Captura de medición">
      <div className="capture-bar-main">
        <span className="capture-dot" aria-hidden="true" />
        <b className="capture-bar-title">
          {spec && !blindTrace ? spec.shortLabel : toolTitle}
        </b>
        <span className="capture-bar-step" role="status">{prompt}</span>
      </div>
      <div className="capture-bar-actions">
        {!modCheck.ok && modCheck.suggestedModality && !s.closed && (
          <button
            type="button"
            className="capture-bar-primary"
            onClick={() => s.setModality(modCheck.suggestedModality!)}
          >
            Cambiar a {targetModLabel}
          </button>
        )}
        {modCheck.ok && !s.frozen && !s.closed && (
          <button
            type="button"
            className="capture-bar-primary"
            onClick={() => s.toggleFreeze()}
          >
            Congelar
          </button>
        )}
        {pendingCount > 0 && (
          <button type="button" onClick={() => pendingSession.undo()} title="Deshacer último punto (Retroceso)">
            Deshacer
          </button>
        )}
        {canFinish && (
          <button
            type="button"
            className="capture-bar-primary"
            onClick={() => pendingSession.finish()}
            title="Cerrar y calcular trazado (Enter)"
          >
            Finalizar
          </button>
        )}
        <button type="button" onClick={cancel} title="Cancelar medición (Esc)">
          Cancelar
        </button>
      </div>
    </div>
  );
}
