import { examClosed, modePolicy, showsCaseIdentity } from '@/app/modePolicy';
import { loadCaseById } from '@/cases';
import { useHudStore, useSimStore } from '@/app/store';
import { PISA_VA_MAX_CMPS, PISA_VA_MIN_CMPS } from '@/app/store/acquisitionSlice';
import { colorPisaAliasingVelocityMps } from '@/clinical/formulas';
import { resolveFrozenColorSettings } from '@/simulator/core/acquisitionKeys';
import { useMemo } from 'react';
import { useShallow } from 'zustand/shallow';
import { activeFrozenPhaseGroup } from '../ChamberPhaseBar';
import { frozenImageSpecs } from '../console/measureContext';
import { IconMeasure } from '../icons';
import { cancelGuidedAutoMeasure } from './autoMeasureOrchestrator';
import { isSystolicPisaFrame } from './ColorBoxNotice';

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
      color: st.color,
      pisaPrepared: st.pisaPrepared,
      phaseMarks: st.phaseMarks,
      examFinished: st.examFinished,
      closed: examClosed(st),
      measurements: st.measurements,
      preparePisa: st.preparePisa,
      setActiveMeasurement: st.setActiveMeasurement,
    })),
  );
  const showView = modePolicy(s.mode).showViewFeedback;
  // the frozen frame is delivered again and again: recompute only when the image on screen changes
  const imageKey = useHudStore((h) => {
    if (!showView || !h.hud?.frozen) return '';
    const st = h.hud.strip;
    const amm = Boolean(st?.anatomical || h.hud.acquisition?.anatomicalMmode?.enabled) ? 1 : 0;
    const stripRangeKey =
      st?.kind === 'spectral' && Number.isFinite(st.topValue) && Number.isFinite(st.bottomValue)
        ? `${st.topValue.toFixed(2)}:${st.bottomValue.toFixed(2)}:${h.hud.acquisition?.spectral?.invert ? 1 : 0}`
        : '-';
    const phaseKey = Number.isFinite(h.hud.phase) ? Math.round(h.hud.phase * 1000) : '-';
    const neckKey = (n: unknown) => (n === null ? '0' : n ? '1' : '?');
    return `${h.hud.frameId}:${phaseKey}:${st?.acquisitionId ?? '-'}:${stripRangeKey}:a${amm}:${h.hud.view?.bestViewId ?? '-'}:${h.hud.acquisition?.modality ?? '-'}:${neckKey(h.hud.mitralNeck)}:${neckKey(h.hud.aorticNeck)}`;
  });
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
    return frozenImageSpecs(s.measurements, hud, showView, required, { pisaPrepared: s.pisaPrepared });
  }, [imageKey, s.frozen, s.activeTool, s.closed, s.modality, s.measurements, s.mode, s.examFinished, s.caseId, s.pisaPrepared, showView]);

  const pisaInfo = useMemo(() => {
    void imageKey;
    if (!showView || !specs.some((spec) => spec.id === 'mr-pisa-radius')) return null;
    const hud = useHudStore.getState().hud;
    if (!hud?.frozen || hud.acquisition?.modality !== 'color') return null;
    const eff = hud.acquisition.color
      ? resolveFrozenColorSettings(hud.acquisition.color, s.color)
      : s.color;
    const vaCmS = Math.round(colorPisaAliasingVelocityMps(eff) * 100);
    const systolic = isSystolicPisaFrame(hud.phase, hud.acquisition.phaseMarks ?? s.phaseMarks);
    const needsVa = vaCmS > PISA_VA_MAX_CMPS || vaCmS < PISA_VA_MIN_CMPS;
    return {
      vaCmS,
      systolic,
      needsVa,
      canPreparePisa: systolic && needsVa && !s.pisaPrepared && !hud.aorticNeck,
    };
  }, [imageKey, showView, specs, s.color, s.phaseMarks, s.pisaPrepared]);

  if (specs.length === 0) return null;
  return (
    <div className="frozen-measure" role="group" aria-label="Medir en esta imagen" data-testid="frozen-measure">
      <span className="frozen-measure-icon" aria-hidden="true">
        <IconMeasure size={13} />
      </span>
      {specs.map((spec) => {
        const isPisa = spec.id === 'mr-pisa-radius' && pisaInfo !== null;
        const tip = isPisa
          ? !pisaInfo.systolic
            ? `${spec.label} · Selecciona un cuadro mesosistólico (Va ${pisaInfo.vaCmS} cm/s)`
            : pisaInfo.needsVa
              ? `${spec.label} · Va ${pisaInfo.vaCmS} cm/s (recomendado ~38 cm/s)`
              : `${spec.label} · Va ${pisaInfo.vaCmS} cm/s`
          : spec.label;
        return (
          <button
            key={spec.id}
            type="button"
            className={`frozen-measure-btn${isPisa && !pisaInfo.systolic ? ' is-off-phase' : ''}`}
            aria-label={`Medir ${spec.label}`}
            data-tip={tip}
            onClick={() => {
              cancelGuidedAutoMeasure();
              s.setActiveMeasurement(spec.id);
            }}
          >
            {spec.shortLabel}
          </button>
        );
      })}
      {pisaInfo?.canPreparePisa && (
        <button
          type="button"
          className="frozen-measure-btn is-pisa-prep"
          aria-label="Preparar PISA (ajustar Va a ~38 cm/s)"
          data-tip={`Desplazar línea base para PISA (Va ${pisaInfo.vaCmS} → ~38 cm/s)`}
          onClick={() => s.preparePisa(useHudStore.getState().hud)}
        >
          Preparar PISA
        </button>
      )}
    </div>
  );
}
