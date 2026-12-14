import { examClosed, modePolicy, showsCaseIdentity } from '@/app/modePolicy';
import { loadCaseById } from '@/cases';
import { useHudStore, useSimStore } from '@/app/store';
import { useMemo } from 'react';
import { useShallow } from 'zustand/shallow';
import { activeFrozenPhaseGroup } from '../ChamberPhaseBar';
import { frozenImageSpecs } from '../console/measureContext';
import { IconMeasure } from '../icons';
import { cancelGuidedAutoMeasure } from './autoMeasureOrchestrator';

/**
 * After Freeze, the next labelled measurements of the view and mode sit over the image, as on a scanner's measurement
 * package: one click arms one, and each measurement taken arms the next of its sequence. It gives the slot to the
 * frozen phase bar, and shows nothing in the exam.
 */
export function FrozenMeasureStrip() {
  const s = useSimStore(
    useShallow((st) => ({
      frozen: st.frozen,
      activeTool: st.activeTool,
      modality: st.modality,
      mode: st.mode,
      caseId: st.caseId,
      examFinished: st.examFinished,
      closed: examClosed(st),
      measurements: st.measurements,
      setActiveMeasurement: st.setActiveMeasurement,
    })),
  );
  const showView = modePolicy(s.mode).showViewFeedback;
  // the frozen frame is delivered again and again: recompute only when the image on screen changes
  const imageKey = useHudStore((h) =>
    h.hud?.frozen
      ? `${h.hud.frameId}:${h.hud.strip.acquisitionId ?? '-'}:${h.hud.view?.bestViewId ?? '-'}:${h.hud.acquisition?.modality ?? '-'}`
      : '',
  );
  const specs = useMemo(() => {
    void imageKey;
    const hud = useHudStore.getState().hud;
    if (!s.frozen || s.activeTool !== 'none' || s.closed || !showView || !hud) return [];
    // the phase bar takes the same place over a frozen 2D image
    if ((s.modality === '2d' || s.modality === 'color') && activeFrozenPhaseGroup(s.measurements, hud, showView)) {
      return [];
    }
    // the case's required measurements first, as in the protocol panel (hidden in the exam, decision 234)
    const required = showsCaseIdentity(s.mode, s.examFinished)
      ? loadCaseById(s.caseId).requiredMeasurements.map((r) => r.measurementId)
      : [];
    return frozenImageSpecs(s.measurements, hud, showView, required);
  }, [imageKey, s.frozen, s.activeTool, s.closed, s.modality, s.measurements, s.mode, s.examFinished, s.caseId, showView]);

  if (specs.length === 0) return null;
  return (
    <div className="frozen-measure" role="group" aria-label="Medir en esta imagen" data-testid="frozen-measure">
      <span className="frozen-measure-icon" aria-hidden="true">
        <IconMeasure size={13} />
      </span>
      {specs.map((spec) => (
        <button
          key={spec.id}
          type="button"
          className="frozen-measure-btn"
          aria-label={`Medir ${spec.label}`}
          data-tip={spec.label}
          onClick={() => {
            cancelGuidedAutoMeasure();
            s.setActiveMeasurement(spec.id);
          }}
        >
          {spec.shortLabel}
        </button>
      ))}
    </div>
  );
}
