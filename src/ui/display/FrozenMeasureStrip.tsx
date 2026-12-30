import { examClosed, modePolicy, showsCaseIdentity } from '@/app/modePolicy';
import { loadCaseById } from '@/cases';
import { useHudStore, useSimStore } from '@/app/store';
import { PISA, pisaDirection, pisaTargetFor } from '@/clinical/pisa';
import { colorPisaAliasingVelocityMps } from '@/clinical/formulas';
import { resolveFrozenColorSettings } from '@/simulator/core/acquisitionKeys';
import type { SimOutput } from '@/simulator/core/protocol';
import type { MeasurementSpec } from '@/simulator/measurements/protocol';
import type { ImagingModality } from '@/simulator/renderer/types';
import { useEffect, useMemo, useState } from 'react';
import { useShallow } from 'zustand/shallow';
import { activeFrozenPhaseGroup } from '../ChamberPhaseBar';
import { frozenImageSpecs } from '../console/measureContext';
import { techniqueQuality } from '../console/MeasurementReview';
import { IconBolt, IconMeasure } from '../icons';
import {
  AUTO_MEASURE_SPECS,
  cancelGuidedAutoMeasure,
  matchesAcquisition,
  runGuidedAutoMeasure,
  useAutoMeasureProgress,
  type AutoMeasureActionId,
  type AutoMeasureSpec,
} from './autoMeasureOrchestrator';
import { isPisaFrame, pisaVaOutOfRange } from './ColorBoxNotice';

const FROZEN_AUTO_BY_MEASUREMENT: Partial<Record<string, AutoMeasureActionId>> = {
  'lv-edd': 'plax-all',
  'lv-esd': 'plax-all',
  ivsd: 'plax-all',
  lvpwd: 'plax-all',
  'aortic-root': 'plax-all',
  'la-ap': 'plax-all',
  'lvot-diameter': 'plax-all',
  'lv-edv-simpson': 'lv-a4c',
  'lv-esv-simpson': 'lv-a4c',
  'la-volume': 'la-a4c',
  'lvot-vti': 'lvot-vti',
  'lvot-peak-velocity': 'lvot-peak-velocity',
  'av-vti': 'av-vti',
  'av-vmax': 'av-vti',
  'ar-pht': 'ar-pht',
  'ar-vmax': 'ar-pht',
  'mitral-e': 'mitral-ea',
  'mitral-a': 'mitral-ea',
  'mitral-dt': 'mitral-ea',
  'mitral-vti': 'mitral-mean-gradient',
  'mitral-pht': 'mitral-mean-gradient',
  'mr-vti': 'mr-cw',
  'mr-vmax': 'mr-cw',
  'e-prime-septal': 'tdi-septal',
  'e-prime-lateral': 'tdi-lateral',
  'ra-area': 'ra-area',
  'rv-edv': 'rv-2d',
  'rv-esv': 'rv-2d',
  'rv-basal': 'rv-2d',
  tapse: 'tapse',
  'rv-s-prime': 'rv-s-prime',
  'tr-vmax': 'tr-vmax',
  'rvot-acceleration-time': 'rvot-at',
  'ivc-diameter': 'ivc-full',
  'ivc-diameter-inspiration': 'ivc-full',
};

/**
 * Resolves the highest-priority 1-click automatic measurement that can measure THIS exact frozen frame in place
 * without unfreezing or moving the probe. Iterates `specs` in
 * `frozenImageSpecs` priority order so phase/orientation/clipping filtering is strictly inherited, and always
 * returns `null` in blind exam mode (`!presetsEnabled`) or Color/CMM.
 */
export function frozenAutoActionFor(
  specs: readonly MeasurementSpec[],
  hud: SimOutput | null | undefined,
  modality: ImagingModality,
  presetsEnabled: boolean,
): AutoMeasureSpec | null {
  const viewId = hud?.view?.bestViewId ?? null;
  if (!presetsEnabled || !hud?.frozen || hud.acquisition?.modality !== modality || !viewId || specs.length === 0) return null;
  if (modality === 'color' || modality === 'cmm') return null;
  for (const primary of specs) {
    let actionId = FROZEN_AUTO_BY_MEASUREMENT[primary.id];
    if (!actionId) continue;
    if (viewId === 'a2c' && actionId === 'lv-a4c') actionId = 'lv-a2c';
    else if (viewId === 'a2c' && actionId === 'la-a4c') actionId = 'la-a2c';
    const autoSpec = AUTO_MEASURE_SPECS[actionId];
    if (!autoSpec) continue;
    if (matchesAcquisition(autoSpec, hud, true)) return autoSpec;
  }
  return null;
}

/**
 * After Freeze, the next labelled measurements of the view and mode sit over the image, as on a scanner's measurement
 * package: 1-click automatic measurement on the current frozen frame plus direct manual calipers.
 * Gives the slot to the frozen phase bar, and shows nothing in the exam.
 */
export function FrozenMeasureStrip() {
  const s = useSimStore(
    useShallow((st) => ({
      frozen: st.frozen,
      activeTool: st.activeTool,
      modality: st.modality,
      mode: st.mode,
      caseId: st.caseId,
      sessionEpoch: st.sessionEpoch,
      color: st.color,
      pisaPrepared: st.pisaPrepared,
      pisaTarget: st.pisaTarget,
      phaseMarks: st.phaseMarks,
      examFinished: st.examFinished,
      closed: examClosed(st),
      measurements: st.measurements,
      preparePisa: st.preparePisa,
      setActiveMeasurement: st.setActiveMeasurement,
    })),
  );
  const progress = useAutoMeasureProgress();
  const [autoNotice, setAutoNotice] = useState<{ kind: 'review' | 'err'; text: string } | null>(null);
  const policy = modePolicy(s.mode);
  const showView = policy.showViewFeedback;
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
    return `${h.hud.frameId}:${phaseKey}:${st?.acquisitionId ?? '-'}:${stripRangeKey}:a${amm}:${h.hud.view?.bestViewId ?? '-'}:${h.hud.acquisition?.modality ?? '-'}:${neckKey(h.hud.mitralNeck)}:${neckKey(h.hud.aorticNeck)}:${neckKey(h.hud.tricuspidNeck)}:${h.hud.acquisition?.color?.scaleMps}`;
  });

  useEffect(() => {
    setAutoNotice(null);
  }, [s.frozen, s.modality, s.caseId, s.sessionEpoch, imageKey]);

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
    return frozenImageSpecs(s.measurements, hud, showView, required, { pisaPrepared: s.pisaPrepared, pisaTarget: s.pisaTarget });
  }, [imageKey, s.frozen, s.activeTool, s.closed, s.modality, s.measurements, s.mode, s.examFinished, s.caseId, s.pisaPrepared, s.pisaTarget, showView]);

  const autoAction = useMemo(() => {
    void imageKey;
    const hud = useHudStore.getState().hud;
    const effMod = hud?.acquisition?.modality ?? s.modality;
    return frozenAutoActionFor(specs, hud, effMod, policy.presetsEnabled);
  }, [imageKey, specs, s.modality, policy.presetsEnabled]);

  const pisa = useMemo(() => {
    void imageKey;
    const hud = useHudStore.getState().hud;
    if (!showView || !hud?.frozen || hud.acquisition?.modality !== 'color') return [];
    const color = hud.acquisition.color
      ? resolveFrozenColorSettings(hud.acquisition.color, s.color)
      : s.color;
    const marks = hud.acquisition.phaseMarks ?? s.phaseMarks;
    const view = hud.view?.bestViewId;
    return specs.flatMap(spec => {
      const target = pisaTargetFor(spec.id);
      if (!target) return [];
      const vaCmS = Math.round(colorPisaAliasingVelocityMps(color, target, pisaDirection(target, view)) * 100);
      return [{
        id: spec.id, target, vaCmS, desired: Math.round(100 * PISA[target].va),
        inPhase: isPisaFrame(target, hud.phase, marks),
        needsVa: pisaVaOutOfRange(target, vaCmS),
      }];
    });
  }, [imageKey, showView, specs, s.color, s.phaseMarks]);
  const prepare = s.pisaTarget || s.pisaPrepared ? null : pisa.find(p => p.inPhase && p.needsVa);

  if (specs.length === 0) return null;
  const runningAuto = progress !== null;
  const runningThis = autoAction !== null && progress?.actionId === autoAction.id;
  const autoLabel = autoAction?.id === 'ivc-full' ? 'el diámetro de la VCI' : autoAction?.label;
  const runFrozenAuto = async (action: AutoMeasureSpec) => {
    if (useSimStore.getState().mode === 'exam' || examClosed(useSimStore.getState())) return;
    setAutoNotice(null);
    const beforeIds = new Set(useSimStore.getState().measurements.map((m) => m.id));
    const res = await runGuidedAutoMeasure(action.id, undefined, undefined, 'frozen-in-place');
    if (res.cancelled) return;
    if (!res.ok) {
      setAutoNotice({ kind: 'err', text: res.message });
      return;
    }
    for (const m of useSimStore.getState().measurements) {
      if (beforeIds.has(m.id)) continue;
      const q = techniqueQuality(m);
      if (q && q.level !== 'ok') {
        setAutoNotice({ kind: 'review', text: [q.label, q.detail].filter(Boolean).join(' · ') });
        return;
      }
    }
  };
  return (
    <>
      {autoNotice && !runningAuto && (
        <div className={`frozen-auto-notice ${autoNotice.kind}`} role="status">
          <span>{autoNotice.text}</span>
          <button
            type="button"
            className="frozen-auto-notice-close"
            aria-label="Cerrar aviso"
            onClick={() => setAutoNotice(null)}
          >
            ×
          </button>
        </div>
      )}
      <div className="frozen-measure" role="group" aria-label="Medir en esta imagen" data-testid="frozen-measure">
        {autoAction && (
          <>
            <button
              type="button"
              className={`frozen-measure-btn is-auto${runningThis ? ' running' : ''}`}
              data-auto-frozen={autoAction.id}
              disabled={runningAuto}
              aria-label={`Auto-medir ${autoLabel}`}
              data-tip={`Medir ${autoLabel} en esta adquisición`}
              onClick={() => void runFrozenAuto(autoAction)}
            >
              <IconBolt size={12} />
              {runningThis ? 'Midiendo…' : `Auto ${autoAction.id === 'ivc-full' ? 'VCI' : autoAction.shortLabel}`}
            </button>
            <i className="frozen-measure-sep" aria-hidden="true" />
          </>
        )}
        <span className="frozen-measure-icon" aria-hidden="true">
          <IconMeasure size={13} />
        </span>
        {specs.map((spec) => {
          const info = pisa.find(p => p.id === spec.id);
          const tip = !info ? spec.label : !info.inPhase
            ? `${spec.label} · Selecciona un cuadro ${info.target === 'ar' ? 'diastólico' : 'mesosistólico'} (Va ${info.vaCmS} cm/s)`
            : `${spec.label} · Va ${info.vaCmS} cm/s${info.needsVa ? ` (recomendado ~${info.desired} cm/s)` : ''}`;
          return (
            <button
              key={spec.id}
              type="button"
              className={`frozen-measure-btn${info && !info.inPhase ? ' is-off-phase' : ''}`}
              aria-label={`Medir ${spec.label}`}
              data-tip={tip}
              onClick={() => {
                cancelGuidedAutoMeasure();
                setAutoNotice(null);
                s.setActiveMeasurement(spec.id);
              }}
            >
              {spec.shortLabel}
            </button>
          );
        })}
        {prepare && (
          <button
            type="button"
            className="frozen-measure-btn is-pisa-prep"
            aria-label={`Ajustar PISA ${PISA[prepare.target].label} a ~${prepare.desired} cm/s`}
            data-tip={`Desplazar línea base para PISA (Va ${prepare.vaCmS} → ~${prepare.desired} cm/s)`}
            onClick={() => s.preparePisa(useHudStore.getState().hud, prepare.target)}
          >
            {prepare.target === 'mr' ? 'Preparar PISA' : `Va ${PISA[prepare.target].label} ~${prepare.desired}`}
          </button>
        )}
      </div>
    </>
  );
}
