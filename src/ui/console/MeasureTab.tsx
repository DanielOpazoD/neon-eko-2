import { mitralAnnularRatio, restrictedMitralInflow } from '@/clinical/guidelines/diastolicAssessment';
import { describeLvotPw, describeLvotWindows } from '@/simulator/measurements/lvotSurveyFormat';
import { formatAtrialSize } from '../format';
import { examClosed, modePolicy, showsCaseIdentity } from '@/app/modePolicy';
import { keepFocusOffTab } from '@/app/shortcuts';
import { formatCaptureCaption } from '@/app/studyCapture';
import { useHudStore, useSimStore, type SimStore } from '@/app/store';
import { rvspFromTr, simplifiedBernoulli, strokeVolume } from '@/clinical/formulas';
import {
  blindReportMeasurement,
  measuredAorticMeanGradient,
  mitralPhtArea,
  reportContext,
  measuredMitralGradient,
  measuredDynamicLvot,
  aggregateProtocolMeasurement,
  aggregateValidProtocolMeasurement,
  deriveCalculations,
  lvotVtiForFlow,
  measuredRightAtrialPressure,
} from '@/education/report';
import type { DerivedRow } from '@/education/report';
import { clinicalMeasurements, rvAreaMeasurement } from '@/education/rvVolumeStudy';
import { reportSections } from '@/education/reportSections';
import { mModeTechniqueWarning } from '@/education/technique';
import type { FrameAcquisition } from '@/simulator/core/protocol';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import { sameAcquisitionStudy } from '@/simulator/measurements/acquisitionPose';
import {
  getMeasurementSpec,
  MEASUREMENT_SPECS,
  type MeasurementTool,
} from '@/simulator/measurements/protocol';
import { modalityLabel } from '@/simulator/renderer/modality';
import { viewLabel } from '@/simulator/windows/viewLabels';
import { createContext, useContext, useEffect, useMemo, useRef, useState } from 'react';
import {
  focusMeasureAtSampleOnMount,
  MeasurementReview,
  measurementValueText,
  ResumeSample,
  techniqueQuality,
} from './MeasurementReview';
import { hasEvidenceProtocol } from '@/app/measurementEvidence';
import { blindDopplerLabel, type Measurement } from '@/simulator/measurements/types';
import { useShallow } from 'zustand/shallow';
import { Section } from '../controls';
import {
  AUTO_MEASURE_SPECS,
  cancelGuidedAutoMeasure,
  isAutoVtiAction,
  measuresAcquiredImage,
  runGuidedAutoMeasure,
  useAutoMeasureProgress,
  type AutoMeasureActionId,
  type AutoMeasureSource,
} from '../display/autoMeasureOrchestrator';
import { armManualMeasurement, MeasurementPanel } from '../MeasurementPanel';
import { CaptureLightbox } from '../CaptureLightbox';
import { chipLabel, cwPeakGradientMmHg } from '../display/overlayDraw';
import {
  isFreeToolCompatible,
  isTimeInCineWindow,
  latestByMeasurementId,
  phaseTag,
  showsMeasureAtSample,
  summarizeAutoEf,
} from './measureContext';
import { useTip } from './useTip';
import { matchingAutoMeasurements, matchingManualMeasurements } from './autoMeasurementSearch';
import { WallMotionWorksheet } from './WallMotionWorksheet';

type MeasureSubTab = 'medir' | 'motilidad' | 'capturas';
const OpenTrace = createContext<(id: string) => void>(() => {});


function TraceLink({ row, label }: { row: Measurement; label: string }) {
  const open = useContext(OpenTrace);
  return <button type="button" className="ghost" data-review-id={row.id} disabled={!row.evidence}
    onClick={() => open(row.id)}>{label}</button>;
}

/**
 * Interactive ED/ES phase button for Simpson LV and RV 2D captures:
 * switches the main frozen ultrasound viewport directly when the traced frame is in the active cine,
 * and falls back to opening the saved evidence review modal once the user has navigated elsewhere.
 */
function PhaseTraceButton({
  row,
  label,
  phase,
  inCine,
  onScreen,
  closed,
  onInspect,
}: {
  row: Measurement;
  label: string;
  phase: 'ed' | 'es';
  inCine: boolean;
  onScreen: boolean;
  closed: boolean;
  onInspect: (frameId: number, target?: 'ed' | 'es') => void;
}) {
  const open = useContext(OpenTrace);
  const canLiveJump = inCine && !closed && row.frameId > 0;
  const canOpenModal = Boolean(row.evidence);
  return (
    <button
      type="button"
      className={`ghost${onScreen ? ' active' : ''}`}
      aria-pressed={canLiveJump ? onScreen : undefined}
      data-review-id={row.id}
      disabled={!canLiveJump && !canOpenModal}
      data-tip={
        canLiveJump
          ? phase === 'es'
            ? 'Mostrar fotograma y volumen telesistólico (TS) en pantalla'
            : 'Mostrar fotograma y volumen telediastólico (TD) en pantalla'
          : 'Revisar trazado guardado'
      }
      onClick={() => (canLiveJump ? onInspect(row.frameId, phase) : open(row.id))}
    >
      {label}
    </button>
  );
}

const TOOLS_2D: { id: MeasurementTool; label: string; title: string }[] = [
  { id: 'area', label: 'Área', title: 'Planimetría libre sobre la imagen 2D' },
  { id: 'caliper', label: 'Caliper', title: 'Distancia lineal sobre imagen 2D, Color o modo M' },
  {
    id: 'simpson',
    label: 'Simpson',
    title: 'Trazado endocárdico manual (volumen por discos)',
  },
];

const TOOLS_STRIP: { id: MeasurementTool; label: string; title: string }[] = [
  { id: 'velocity', label: 'Velocidad', title: 'Velocidad pico (gradiente en CW)' },
  { id: 'auto-vti', label: 'VTI auto', title: 'Envolvente automática entre dos instantes' },
  { id: 'vti', label: 'VTI manual', title: 'Trazado manual de la envolvente espectral' },
  { id: 'slope', label: 'TD / PHT', title: 'Tiempo de desaceleración o hemipresión (pico → pendiente)' },
  { id: 'time', label: 'Tiempo', title: 'Intervalo temporal sobre tira Doppler o modo M' },
  { id: 'tapse', label: 'TAPSE', title: 'Excursión vertical sobre modo M' },
];

const ALL_TOOLS = [...TOOLS_2D, ...TOOLS_STRIP];

function secondaryMeta(m: SimStore['measurements'][number]): string {
  const parts: string[] = [];
  // peak ΔP only on a CW velocity, as on the image chip (none on PW inflow or TDI); a VTI keeps its ΔPm below
  const gradientMmHg = cwPeakGradientMmHg(m);
  if (gradientMmHg !== undefined) {
    parts.push(`ΔP ${gradientMmHg.toFixed(0)} mmHg`);
  }
  if (m.derived?.vmaxMps !== undefined && m.derived.vmaxMps > 0) {
    parts.push(
      m.modality === 'pw' || m.modality === 'tdi'
        ? `Vmáx ${Math.round(m.derived.vmaxMps * 100)} cm/s`
        : `Vmáx ${m.derived.vmaxMps.toFixed(2)} m/s`,
    );
  }
  if (m.derived?.meanGradientMmHg !== undefined) {
    const mg = m.derived.meanGradientMmHg;
    parts.push(`ΔPm ${mg < 10 ? mg.toFixed(1) : mg.toFixed(0)} mmHg`);
  }
  if (!rvAreaMeasurement(m) && m.derived?.areaCm2 !== undefined && m.derived.areaCm2 > 0) {
    parts.push(`Área ${m.derived.areaCm2.toFixed(1)} cm²`);
  }
  return parts.join(' · ');
}

function techniqueBadge(
  m: SimStore['measurements'][number],
  showFeedback: boolean,
): { level: 'ok' | 'warn' | 'bad'; label: string; tip: string } | null {
  const quality = showFeedback && techniqueQuality(m);
  if (!quality) return null;
  return {
    level: quality.level === 'invalid' ? 'bad' : quality.level,
    label: quality.label,
    tip: quality.detail || quality.label,
  };
}

/**
 * Simplified 1-click clinical measurement workspace:
 * - «Medir»: compact manual tools + search + contextual «En [Vista]» chips + collapsible 1-click
 *   measurement groups (auto-switches window, posture, and modality) + manual protocol drawer.
 * - «Estudio»: live derived calculations + measurement worksheet with frame jump, copy & Informe.
 * - «Midiendo»: protocol reference while the viewer guides the capture.
 */

export type AutoNoticeKind = 'ok' | 'review' | 'err';

export interface AutoNotice {
  kind: AutoNoticeKind;
  text: string;
}

/** How long a pure success notice stays: long enough to read (~4.5 s), then the image & KPI carry it. */
export const OK_NOTICE_MS = 4500;

/** Returns the auto-dismiss delay for transient success notices, or `null` for errors/review caveats. */
export function noticeAutoDismissMs(notice: AutoNotice | null): number | null {
  return notice?.kind === 'ok' ? OK_NOTICE_MS : null;
}

/** Classify an auto-measurement outcome into error, persistent review caveat, or transient success. */
export function classifyAutoActionNotice(
  res: { ok: boolean; message: string },
  technique?: { level: 'ok' | 'warn' | 'invalid'; label?: string; detail?: string } | null,
  context?: { actionId: AutoMeasureActionId; showIdentity: boolean },
): AutoNotice {
  // Both worker failures and success summaries can name a valve or grade the
  // acquisition. The learner already has the measured values on the strip.
  if (context && !context.showIdentity && isAutoVtiAction(context.actionId)) {
    return res.ok
      ? { kind: 'ok', text: 'Trazado guardado.' }
      : { kind: 'err', text: 'No se obtuvo un trazado medible en esta tira.' };
  }
  if (!res.ok) return { kind: 'err', text: res.message };
  if (technique && technique.level !== 'ok') {
    return {
      kind: 'review',
      text: [res.message, technique.label, technique.detail].filter(Boolean).join(' '),
    };
  }
  return {
    kind: 'ok',
    text: context?.actionId === 'lvot-vti'
      ? [res.message, technique?.label, technique?.detail].filter(Boolean).join(' ')
      : res.message,
  };
}
export function MeasureTab() {
  const [id, setId] = useState<string | null>(null);
  const selected = useSimStore(st => id ? st.measurements.find(m => m.id === id) : undefined);
  return <OpenTrace.Provider value={setId}>
    <MeasureWorkspace />
    {selected?.evidence && (
      <MeasurementReview
        measurement={selected}
        onSelect={setId}
        onClose={() => setId(null)}
      />
    )}
  </OpenTrace.Provider>;
}

function MeasureWorkspace() {
  const s = useSimStore(
    useShallow((st) => ({
      activeMeasurementId: st.activeMeasurementId,
      activeTool: st.activeTool,
      captures: st.captures,
      sessionEpoch: st.sessionEpoch,
      caseId: st.caseId,
      examFinished: st.examFinished,
      frozen: st.frozen,
      measurements: st.measurements,
      measureSection: st.ui.measureSection,
      modality: st.modality,
      mode: st.mode,
      truth: st.truth,
      jumpCinePhase: st.jumpCinePhase,
      removeCapture: st.removeCapture,
      removeMeasurement: st.removeMeasurement,
      clearMeasurements: st.clearMeasurements,
      setActiveMeasurement: st.setActiveMeasurement,
      setActiveTool: st.setActiveTool,
      setModality: st.setModality,
      setUi: st.setUi,
      toggleFreeze: st.toggleFreeze,
      closed: examClosed(st),
    })),
  );
  const subTab = s.measureSection ?? 'medir';
  const setSubTab = (measureSection: MeasureSubTab) => s.setUi({ measureSection });
  const progress = useAutoMeasureProgress();
  const [notice, setNotice] = useState<AutoNotice | null>(null);
  // Pure success is already on the image & group KPI: auto-dismiss cleanly; errors and review caveats stay until closed.
  useEffect(() => {
    const ms = noticeAutoDismissMs(notice);
    if (ms === null) return;
    const shown = notice;
    const t = window.setTimeout(() => setNotice((n) => (n === shown ? null : n)), ms);
    return () => window.clearTimeout(t);
  }, [notice]);
  const tip = useTip();
  const policy = modePolicy(s.mode);
  const showView = policy.showViewFeedback;
  const showIdentity = showsCaseIdentity(s.mode, s.examFinished);

  // Clear local notice on session or mode change; in-flight auto-measurement cancellation lives in the orchestrator
  // so switching right-console tabs (Vistas / Ajustes / Estudio / Motilidad) keeps the run alive.
  useEffect(() => {
    setNotice(null);
  }, [s.sessionEpoch, s.mode]);

  // Narrow Zustand HUD selectors: only re-render when view, frozen frameId, or 0.5 s quantized cine window changes.
  const currentViewId = useHudStore((h) => (showView ? (h.hud?.view?.bestViewId ?? null) : null));
  const activeSpec = s.activeMeasurementId ? getMeasurementSpec(s.activeMeasurementId) : undefined;
  const mModeWarning = useHudStore(({ hud }) =>
    policy.hintsEnabled && activeSpec
      ? mModeTechniqueWarning(activeSpec, hud?.acquisition?.modality ?? s.modality, currentViewId, hud?.gate ?? null)?.message
      : undefined,
  );
  const displayedFrameId = useHudStore((h) => (h.hud?.frozen ? h.hud.frameId : null));
  const measureAtSample = useHudStore((h) =>
    showsMeasureAtSample(s.modality, h.hud?.gate, h.hud?.view?.bestViewId),
  );
  const cineBucket = useHudStore((h) =>
    h.hud && h.hud.cineLength > 0
      ? h.hud.frozen
        ? `frozen:${h.hud.cineWindow.startS}:${h.hud.cineWindow.endS}`
        : `${Math.floor(h.hud.cineWindow.startS * 2)}:${Math.ceil(h.hud.cineWindow.endS * 2)}`
      : '',
  );
  const cineWindow = useMemo(() => {
    void cineBucket;
    const h = useHudStore.getState().hud;
    return h && h.cineLength > 0 ? h.cineWindow : null;
  }, [cineBucket]);
  const hudAcquisitionKey = useHudStore((h) => {
    const a = h.hud?.acquisition;
    return a ? `${a.caseId ?? ''}|${a.sessionEpoch ?? ''}|${a.anatomy ?? ''}|${a.modality}` : '';
  });
  const hudAcquisition = useMemo(() => {
    void hudAcquisitionKey;
    return useHudStore.getState().hud?.acquisition;
  }, [hudAcquisitionKey]);

  const runAction = async (actionId: AutoMeasureActionId, source: AutoMeasureSource = 'preset') => {
    if (s.closed) return;
    setNotice(null);
    const beforeIds = new Set(useSimStore.getState().measurements.map((m) => m.id));
    // the learner's frozen image of this view and modality is measured as acquired, not acquired again
    const own = policy.presetsEnabled &&
      measuresAcquiredImage(AUTO_MEASURE_SPECS[actionId], useHudStore.getState().hud, useSimStore.getState().frozen);
    const res = await runGuidedAutoMeasure(actionId, undefined, undefined, own ? 'current' : source);
    if (!res.cancelled) {
      let quality: ReturnType<typeof techniqueQuality> = null;
      if (res.ok && showView) {
        if (actionId === 'lvot-vti') {
          const m = latestByMeasurementId(useSimStore.getState().measurements, 'lvot-vti');
          quality = m ? techniqueQuality(m) : null;
        } else {
          for (const m of useSimStore.getState().measurements) {
            if (beforeIds.has(m.id)) continue;
            const q = techniqueQuality(m);
            if (!q || q.level === 'ok') continue;
            if (!quality || (quality.level !== 'invalid' && q.level === 'invalid')) quality = q;
          }
        }
      }
      setNotice(classifyAutoActionNotice(res, quality, { actionId, showIdentity }));
    }
  };

  const armFreeTool = (tool: MeasurementTool, freezeCurrentFrame = false) => {
    if (s.closed) return;
    cancelGuidedAutoMeasure();
    setNotice((n) => (n?.kind === 'ok' ? null : n));
    const st = useSimStore.getState();
    const frame = useHudStore.getState().hud;
    if (freezeCurrentFrame && !st.frozen && frame?.acquisition?.caseId === st.caseId &&
        frame.acquisition.sessionEpoch === st.sessionEpoch && frame.acquisition.modality === st.modality) {
      st.toggleFreeze();
    }
    st.setActiveTool(tool);
  };

  const inspectFrame = (frameId: number, target: 'ed' | 'es' = 'ed') => {
    if (s.closed) return;
    cancelGuidedAutoMeasure();
    if (!s.frozen) s.toggleFreeze();
    s.jumpCinePhase(target, frameId, true);
  };

  const listDerivedText = useMemo(() => {
    if (!s.measurements.length) return '';
    const derived = worksheetCalculations(s.measurements, s.truth, showIdentity);
    const presentation = derivedPresentationMap(derived, s.truth, !showIdentity);
    return derivedCopyText(derived, presentation);
  }, [s.measurements, s.truth, showIdentity]);

  const capturing = Boolean(s.activeMeasurementId) || s.activeTool !== 'none';
  if (capturing && subTab !== 'capturas') {
    const spec = activeSpec;
    const tool = ALL_TOOLS.find((t) => t.id === s.activeTool);
    return (
      <>
        <Section
          title="Midiendo"
          actions={
            <button
              type="button"
              className="tgc-btn"
              data-tip="Cancelar la medición activa"
              data-tip-key="Esc"
              onClick={() => {
                s.setActiveMeasurement(null);
              }}
            >
              Cancelar
            </button>
          }
        >
          <b>{spec && (showIdentity || s.activeTool !== 'auto-vti') ? spec.label : (tool?.label ?? s.activeTool)}</b>
          {spec && (
            <>
              <div className="capture-tags">
                {spec.modalities.map((mod) => (
                  <span key={mod} className={`mod-chip${mod === s.modality ? ' match' : ''}`}>
                    {modalityLabel(mod)}
                  </span>
                ))}
                {policy.hintsEnabled && phaseTag(spec.phase) && <span className="mod-chip">{phaseTag(spec.phase)}</span>}
                {showView && <span className="capture-views">{spec.views.map(viewLabel).join(' · ')}</span>}
              </div>
              {policy.hintsEnabled && <p className="capture-hint">{spec.instruction}</p>}
              {mModeWarning && <p className="biplane-warn" role="status">{mModeWarning}</p>}
            </>
          )}
        </Section>
        {s.measurements.length > 0 && (
          <Section title={`Mediciones (${s.measurements.length})`}>
            <MeasureList
              s={s}
              showView={showIdentity}
              displayedFrameId={displayedFrameId}
              cineWindow={cineWindow}
              hudAcquisition={hudAcquisition}
              onInspect={inspectFrame}
              derivedText={listDerivedText}
            />
          </Section>
        )}
      </>
    );
  }

  return (
    <div className="measure-workspace">
      {subTab !== 'medir' && (
        <div className="measure-subview-bar">
          <button
            type="button"
            className="ghost measure-subview-back"
            onMouseDown={keepFocusOffTab}
            onClick={() => setSubTab('medir')}
          >
            ← Volver a Medir
          </button>
          <span id="study-tab" tabIndex={-1} className="measure-subview-title">
            {subTab === 'motilidad' ? 'Motilidad VI' : 'Estudio y capturas'}
          </span>
        </div>
      )}

      {subTab === 'motilidad' ? <WallMotionWorksheet key={s.sessionEpoch} /> : subTab === 'medir' ? (
        <>
          {notice && !progress && (
            <div
              className={`auto-ef-notice auto-notice-row ${notice.kind}`}
              role="status"
            >
              <span>{notice.text}</span>
              <button
                type="button"
                className="icon-btn"
                aria-label="Cerrar aviso"
                onClick={() => setNotice(null)}
              >
                ×
              </button>
            </div>
          )}

          {policy.presetsEnabled ? (
            <>
              <div className="quick-measure-tools" role="group" aria-label="Medición manual en la modalidad actual">
                <span className="quick-measure-cap" aria-hidden="true">Manual</span>
                {ALL_TOOLS.filter((tool) => isFreeToolCompatible(tool.id, s.modality)).map((tool) => (
                  <button type="button" key={tool.id} className="ghost" disabled={s.closed || !!progress}
                    data-tip={`${tool.title}. Congela y mide sobre la imagen actual.`}
                    onClick={() => armFreeTool(tool.id, true)}>
                    {tool.label}
                  </button>
                ))}
              </div>
              {s.mode === 'guided' && <MeasurementPanel section="required" />}
              <OneClickAutoHub
                measurements={s.measurements}
                modality={s.modality}
                currentViewId={currentViewId}
                displayedFrameId={displayedFrameId}
                cineWindow={cineWindow}
                hudAcquisition={hudAcquisition}
                showViewFeedback={showView}
                showIdentity={showIdentity}
                measureAtSample={measureAtSample}
                truth={s.truth}
                closed={s.closed}
                runningActionId={progress?.actionId ?? null}
                onRun={(id, source) => void runAction(id, source)}
                onInspect={inspectFrame}
              />

              <details className="adv manual-details">
                <summary>Protocolo completo (manual)</summary>
                <div className="manual-details-body">
                  <MeasurementPanel section={s.mode === 'guided' ? 'groups' : 'all'} />
                </div>
              </details>
              {(s.measurements.length > 0 || s.captures.length > 0) && (
                <div className="measure-study-footer">
                  <button
                    type="button"
                    className="ghost"
                    onClick={() => setSubTab('capturas')}
                    data-tip="Revisar trazados, cálculos derivados y capturas del estudio"
                  >
                    Estudio ({s.measurements.length + s.captures.length})
                  </button>
                  <button
                    type="button"
                    className="btn-primary-soft"
                    onClick={() => s.setUi({ screen: 'report' })}
                    data-tip="Abrir el informe ecocardiográfico"
                  >
                    Informe →
                  </button>
                </div>
              )}
            </>
          ) : (
            <>
              <Section title="Auto sobre vista actual">
                <ExamAutoRow
                  modality={s.modality}
                  closed={s.closed}
                  runningActionId={progress?.actionId ?? null}
                  onRun={(id) => void runAction(id)}
                />
              </Section>
              <Section title="Protocolo completo">
                <MeasurementPanel />
              </Section>
              <FreeToolsSection
                modality={s.modality}
                closed={s.closed}
                tip={tip}
                onArmTool={(t) => armFreeTool(t)}
              />
              {s.measurements.length > 0 && (
                <details className="adv manual-details">
                  <summary>Mediciones tomadas ({s.measurements.length})</summary>
                  <div className="manual-details-body">
                    <MeasureList
                      s={s}
                      showView={showIdentity}
                      displayedFrameId={displayedFrameId}
                      cineWindow={cineWindow}
                      hudAcquisition={hudAcquisition}
                      onInspect={inspectFrame}
                      derivedText={listDerivedText}
                    />
                  </div>
                </details>
              )}
            </>
          )}
        </>
      ) : (
        <CapturasWorksheet
          s={s}
          showView={showIdentity}
          showIdentity={showIdentity}
          displayedFrameId={displayedFrameId}
          cineWindow={cineWindow}
          hudAcquisition={hudAcquisition}
          onInspect={inspectFrame}
          onBackToMeasure={() => setSubTab('medir')}
          onOpenReport={() => s.setUi({ screen: 'report' })}
        />
      )}
    </div>
  );
}

export type AutoGroupId = 'plax' | 'lv' | 'lvot' | 'diastole' | 'rv';

const ALL_AUTO_GROUPS: readonly AutoGroupId[] = ['plax', 'lv', 'lvot', 'diastole', 'rv'];

const AUTO_GROUP_ACTIONS: Record<AutoGroupId, readonly AutoMeasureActionId[]> = {
  plax: ['plax-all'],
  lv: ['lv-a4c', 'lv-a2c', 'la-a4c', 'la-a2c'],
  lvot: ['lvot-vti', 'lvot-peak-velocity', 'av-vti', 'ar-pht'],
  diastole: ['mitral-ea', 'mitral-mean-gradient', 'mr-cw', 'tdi-septal', 'tdi-lateral'],
  rv: ['ra-area', 'rv-2d', 'tapse', 'rv-s-prime', 'tr-vmax', 'rvot-at', 'ivc-full'],
};

/**
 * View- and modality-aware default open auto-measurement group(s): opens only the single
 * clinically pertinent group, or none (`[]`) on views without a direct 1-click group so manual
 * tools stay cleanly unobstructed.
 */
export function defaultOpenAutoGroups(
  viewId: string | null,
  modality: SimStore['modality'] = '2d',
): readonly AutoGroupId[] {
  if (viewId === 'plax') return ['plax'];
  if (viewId === 'a4c' || viewId === 'a2c') {
    return modality === 'pw' || modality === 'tdi' || modality === 'cw' ? ['diastole'] : ['lv'];
  }
  if (viewId === 'a5c' || viewId === 'a3c') return ['lvot'];
  if (viewId === 'rv-focused' || viewId === 'psax-av' || viewId === 'subcostal-ivc') return ['rv'];
  return [];
}

export function initialGroupOpenState(
  viewId: string | null,
  modality: SimStore['modality'],
  runningActionId: AutoMeasureActionId | null,
  measureAtSample: boolean,
  groupHasResult?: Partial<Record<AutoGroupId, boolean>>,
): Record<AutoGroupId, boolean> {
  const defaults = defaultOpenAutoGroups(viewId, modality);
  const viewAlreadySuggested = viewSuggestedAutoActions(viewId, modality).length > 0;
  const state = {} as Record<AutoGroupId, boolean>;
  for (const g of ALL_AUTO_GROUPS) {
    const defaultOpen =
      defaults.includes(g) &&
      (!viewAlreadySuggested || !groupHasResult || Boolean(groupHasResult[g]));
    state[g] =
      defaultOpen ||
      (runningActionId !== null && AUTO_GROUP_ACTIONS[g].includes(runningActionId)) ||
      (g === 'lvot' && measureAtSample);
  }
  return state;
}

export interface GroupOpenTrigger {
  viewId: string | null;
  modality: SimStore['modality'];
  runningActionId: AutoMeasureActionId | null;
  measureAtSample: boolean;
  groupHasResult?: Partial<Record<AutoGroupId, boolean>>;
}

/**
 * Reconcile open-group state across view/modality/action transitions while preserving manual user
 * toggles whenever neither the view nor the clinically pertinent default group changed.
 */
export function nextGroupOpenState(
  cur: Record<AutoGroupId, boolean>,
  prev: GroupOpenTrigger,
  next: GroupOpenTrigger,
): Record<AutoGroupId, boolean> {
  const prevDefaults = defaultOpenAutoGroups(prev.viewId, prev.modality).join(',');
  const nextDefaults = defaultOpenAutoGroups(next.viewId, next.modality).join(',');
  const prevHasSuggest = viewSuggestedAutoActions(prev.viewId, prev.modality).length > 0;
  const nextHasSuggest = viewSuggestedAutoActions(next.viewId, next.modality).length > 0;
  if (prev.viewId !== next.viewId || prevDefaults !== nextDefaults || prevHasSuggest !== nextHasSuggest) {
    return initialGroupOpenState(
      next.viewId,
      next.modality,
      next.runningActionId,
      next.measureAtSample,
      next.groupHasResult,
    );
  }
  const toOpen: AutoGroupId[] = [];
  if (next.runningActionId && next.runningActionId !== prev.runningActionId) {
    const g = ALL_AUTO_GROUPS.find((id) => AUTO_GROUP_ACTIONS[id].includes(next.runningActionId!));
    if (g) toOpen.push(g);
  }
  if (next.measureAtSample && !prev.measureAtSample) {
    toOpen.push('lvot');
  }
  if (next.groupHasResult) {
    for (const g of ALL_AUTO_GROUPS) {
      if (next.groupHasResult[g] && !prev.groupHasResult?.[g]) toOpen.push(g);
    }
  }
  if (toOpen.length === 0 || toOpen.every((g) => cur[g])) return cur;
  const updated = { ...cur };
  for (const g of toOpen) updated[g] = true;
  return updated;
}

const FOCUSED_STRIP_MODALITIES: ReadonlySet<SimStore['modality']> = new Set([
  'pw',
  'cw',
  'tdi',
  'm-mode',
  'cmm',
]);

/**
 * Contextual 1-click actions for the «En [Vista]» shortcut row:
 * - In focused spectral/M-mode modalities (`tdi`, `pw`, `cw`, `m-mode`, `cmm`), keeps ONLY
 *   actions matching that modality (never padding with unrelated 2D volume buttons).
 * - In `2d` / `color`, keeps the clean view-relevant shortcuts prioritized by active modality (max 4).
 */
export function viewSuggestedAutoActions(
  viewId: string | null,
  modality: SimStore['modality'],
): AutoMeasureActionId[] {
  if (!viewId) return [];
  // A view alone cannot identify a regurgitant jet. Offer MR via its tile or a matched frozen gate.
  const allIds = Object.values(AUTO_MEASURE_SPECS).map((spec) => spec.id).filter((id) => id !== 'mr-cw');
  const direct = allIds.filter((id) => AUTO_MEASURE_SPECS[id].targetViewId === viewId);
  const accepted = allIds.filter((id) => AUTO_MEASURE_SPECS[id].acceptedViews?.includes(viewId));

  if (FOCUSED_STRIP_MODALITIES.has(modality)) {
    const matchesMod = (id: AutoMeasureActionId) => AUTO_MEASURE_SPECS[id].targetModality === modality;
    const directMod = direct.filter(matchesMod);
    if (directMod.length > 0) return directMod.slice(0, 4);
    return accepted.filter(matchesMod).slice(0, 4);
  }

  const candidates = direct.length > 0 ? direct : accepted;
  return candidates
    .sort((a, b) => {
      const aMod = AUTO_MEASURE_SPECS[a].targetModality === modality ? 0 : 1;
      const bMod = AUTO_MEASURE_SPECS[b].targetModality === modality ? 0 : 1;
      return aMod - bMod;
    })
    .slice(0, 4);
}

/** Unified 5-group 1-click auto-measurement hub for Practice & Guided modes. */
export function OneClickAutoHub({
  measurements,
  modality,
  currentViewId,
  displayedFrameId,
  cineWindow,
  hudAcquisition,
  showViewFeedback,
  showIdentity,
  measureAtSample,
  truth,
  closed,
  runningActionId,
  initialQuery = '',
  onRun,
  onInspect,
}: {
  measurements: SimStore['measurements'];
  modality: SimStore['modality'];
  currentViewId: string | null;
  displayedFrameId: number | null;
  cineWindow: { startS: number; endS: number } | null;
  hudAcquisition?: FrameAcquisition;
  showViewFeedback: boolean;
  showIdentity: boolean;
  /** «Medir en esta muestra» applies: PW with the gate in the outflow or an A5C/A3C image (`showsMeasureAtSample`). */
  measureAtSample: boolean;
  truth: SimStore['truth'];
  closed: boolean;
  runningActionId: AutoMeasureActionId | null;
  initialQuery?: string;
  onRun: (id: AutoMeasureActionId, source?: 'current-pw') => void;
  onInspect: (frameId: number, target?: 'ed' | 'es') => void;
  onSelectView?: (viewId: string) => void;
}) {
  const summary = useMemo(
    () => summarizeAutoEf(measurements, currentViewId, modality, showViewFeedback),
    [measurements, currentViewId, modality, showViewFeedback],
  );
  const bsaM2 = truth?.bsaM2 && truth.bsaM2 > 0 ? truth.bsaM2 : null;
  const lvmi = summary.plax.massG !== null && bsaM2 ? summary.plax.massG / bsaM2 : null;
  const lavi = summary.la.volumeMl !== null && bsaM2 ? summary.la.volumeMl / bsaM2 : null;

  const agg = useMemo(
    () => ({
      lvotPeak: measuredDynamicLvot(measurements),
      lvotVti: aggregateProtocolMeasurement(measurements, 'lvot-vti'),
      flowVti: lvotVtiForFlow(measurements),
      avVti: aggregateValidProtocolMeasurement(measurements, 'av-vti'),
      avMeanGradient: measuredAorticMeanGradient(measurements),
      arVmax: aggregateValidProtocolMeasurement(measurements, 'ar-vmax'),
      arPht: aggregateValidProtocolMeasurement(measurements, 'ar-pht'),
      lvotDiam: aggregateValidProtocolMeasurement(measurements, 'lvot-diameter'),
      mitralGradient: measuredMitralGradient(measurements),
      mrVti: aggregateValidProtocolMeasurement(measurements, 'mr-vti'),
      mitralArea: aggregateValidProtocolMeasurement(measurements, 'mva-planimetry'),
      mitralPht: aggregateValidProtocolMeasurement(measurements, 'mitral-pht'),
      mitralE: aggregateValidProtocolMeasurement(measurements, 'mitral-e'),
      mitralA: aggregateValidProtocolMeasurement(measurements, 'mitral-a'),
      mitralDt: aggregateProtocolMeasurement(measurements, 'mitral-dt'),
      epSept: aggregateValidProtocolMeasurement(measurements, 'e-prime-septal'),
      epLat: aggregateValidProtocolMeasurement(measurements, 'e-prime-lateral'),
      rvSPrime: aggregateProtocolMeasurement(measurements, 'rv-s-prime'),
      rvotAt: aggregateProtocolMeasurement(measurements, 'rvot-acceleration-time'),
      trVmax: aggregateValidProtocolMeasurement(measurements, 'tr-vmax'),
      raArea: aggregateProtocolMeasurement(measurements, 'ra-area'),
      tapse: aggregateProtocolMeasurement(measurements, 'tapse'),
    }),
    [measurements],
  );

  const dopplerSvMl =
    agg.flowVti && agg.lvotDiam && agg.lvotDiam.value > 0
      ? strokeVolume(agg.lvotDiam.value, agg.flowVti.value)
      : null;
  const obstructed = agg.lvotPeak && simplifiedBernoulli(agg.lvotPeak.value) >= 30;
  const continuityAvaCm2 =
    !obstructed && dopplerSvMl !== null && agg.avVti && agg.avVti.value > 0
      ? dopplerSvMl / agg.avVti.value
      : null;
  const velocityRatio =
    !obstructed && agg.flowVti && agg.avVti && agg.avVti.value > 0
      ? agg.flowVti.value / agg.avVti.value
      : null;
  const reviewLvotPlacement = Boolean(showViewFeedback && agg.lvotVti && !agg.flowVti);
  const lastPw = latestByMeasurementId(measurements, 'lvot-vti');
  const pwQuality = lastPw && showViewFeedback ? techniqueQuality(lastPw) : null;
  const reviewSimpson = summary.lv.lengthMismatch || Boolean(summary.lv.poseNote);

  const eaRatio =
    agg.mitralE && agg.mitralA && agg.mitralA.value > 0
      ? agg.mitralE.value / agg.mitralA.value
      : null;
  const mitralStenosis = restrictedMitralInflow(
    agg.mitralArea?.value,
    mitralPhtArea(agg.mitralPht?.value),
    agg.mitralGradient?.value,
  );
  const eOverEPrime = mitralAnnularRatio(
    agg.mitralE?.value, agg.epSept?.value, agg.epLat?.value, mitralStenosis,
  );

  const measuredPad = measuredRightAtrialPressure(measurements, agg.trVmax?.latest.acquisition);
  const psvdMmHg = agg.trVmax && measuredPad ? rvspFromTr(agg.trVmax.value, measuredPad.rapMmHg) : null;
  const trStudy = showViewFeedback ? agg.trVmax?.latest.trComparison : undefined;

  const activeModality = hudAcquisition?.modality ?? modality;
  const inCine = (m: Measurement | null | undefined) => {
    if (!m || !m.captureSector || !(m.frameId > 0)) return false;
    if (!sameAcquisitionStudy(m.acquisition, hudAcquisition)) return false;
    const measuredModality = m.acquisition?.modality ?? m.modality;
    if (measuredModality !== activeModality) return false;
    return displayedFrameId === m.frameId || isTimeInCineWindow(m.timeS, cineWindow);
  };
  const latestForFrame = (frameId: number | null, ids: readonly string[]): Measurement | null => {
    if (frameId === null) return null;
    for (let i = measurements.length - 1; i >= 0; i--) {
      const m = measurements[i]!;
      if (m.frameId === frameId && m.measurementId && ids.includes(m.measurementId)) return m;
    }
    return null;
  };

  const showAfHint = showIdentity && truth?.rhythm === 'atrial-fibrillation';
  const [query, setQuery] = useState(initialQuery);
  const filtering = query.trim().length > 0;
  const matches = useMemo(() => matchingAutoMeasurements(query, { includeMrCw: true }), [query]);
  const manualMatches = useMemo(() => {
    const ids = matchingManualMeasurements(query);
    return MEASUREMENT_SPECS.filter((spec) => ids.includes(spec.id));
  }, [query]);
  const matching = new Set(matches);

  const laValue = (plane: typeof summary.la.a4c) => plane ? formatAtrialSize(plane.areaCm2, plane.volumeMl) : null;

  const tileValues: Record<AutoMeasureActionId, string | null> = {
    'plax-all': summary.plax.hasResult
      ? [
          summary.plax.lvEddCm !== null ? `DTD ${summary.plax.lvEddCm.toFixed(1)}` : null,
          summary.plax.lvEsdCm !== null ? `DTS ${summary.plax.lvEsdCm.toFixed(1)}` : null,
          summary.plax.lvotCm !== null ? `TSVI ${summary.plax.lvotCm.toFixed(2)}` : null,
        ]
          .filter(Boolean)
          .join(' · ')
      : null,
    'lv-a4c': summary.lv.a4c ? `${summary.lv.a4c.efPct.toFixed(0)}%` : null,
    'lv-a2c': summary.lv.a2c ? `${summary.lv.a2c.efPct.toFixed(0)}%` : null,
    'la-a4c': laValue(summary.la.a4c),
    'la-a2c': laValue(summary.la.a2c),
    'lvot-vti': lastPw ? `${lastPw.value.toFixed(1)} cm` : null,
    'lvot-peak-velocity': agg.lvotPeak ? simplifiedBernoulli(agg.lvotPeak.value).toFixed(0) + ' mmHg' : null,
    'av-vti': agg.avVti
      ? agg.avVti.latest.derived?.vmaxMps
        ? `${agg.avVti.latest.derived.vmaxMps.toFixed(2)} m/s`
        : `${agg.avVti.value.toFixed(1)} cm`
      : null,
    'ar-pht': agg.arPht
      ? `${Math.round(agg.arPht.value)} ms`
      : agg.arVmax
        ? `${agg.arVmax.value.toFixed(2)} m/s`
        : null,
    'mitral-ea': agg.mitralE
      ? [
          `E ${agg.mitralE.value.toFixed(2)}`,
          agg.mitralA ? `A ${agg.mitralA.value.toFixed(2)}` : null,
          agg.mitralDt ? `TD ${Math.round(agg.mitralDt.value)}` : null,
        ]
          .filter(Boolean)
          .join(' · ')
      : null,
    'mitral-mean-gradient': agg.mitralGradient ? agg.mitralGradient.value.toFixed(1) + ' mmHg' : null,
    'mr-cw': agg.mrVti ? `${agg.mrVti.value.toFixed(1)} cm` : null,
    'tdi-septal': agg.epSept ? `${agg.epSept.value.toFixed(1)}` : null,
    'tdi-lateral': agg.epLat ? `${agg.epLat.value.toFixed(1)}` : null,
    'ra-area': agg.raArea ? agg.raArea.value.toFixed(1) + ' cm²' : null,
    'rv-2d': summary.rv.facPct !== null ? `${summary.rv.facPct.toFixed(0)}%` : null,
    tapse: agg.tapse ? `${agg.tapse.value.toFixed(2)} cm` : null,
    'rv-s-prime': agg.rvSPrime ? `${agg.rvSPrime.value.toFixed(1)}` : null,
    'tr-vmax': agg.trVmax ? `${agg.trVmax.value.toFixed(2)} m/s` : null,
    'rvot-at': agg.rvotAt ? `${Math.round(agg.rvotAt.value)} ms` : null,
    'ivc-full': summary.ivc.hasResult
      ? summary.ivc.rapMmHg !== null
        ? `PAD ${summary.ivc.rapMmHg}`
        : `${(summary.ivc.expCm ?? summary.ivc.inspCm ?? 0).toFixed(2)}`
      : null,
  };

  const effectiveViewId = showViewFeedback ? currentViewId : null;
  const groupHasResult = useMemo<Record<AutoGroupId, boolean>>(
    () => ({
      plax: summary.plax.hasResult,
      lv: Boolean(summary.lv.hasResult || summary.lv.needsPair || summary.la.hasResult),
      lvot: Boolean(agg.lvotVti || agg.lvotPeak || agg.avVti || agg.arPht || agg.arVmax),
      diastole: Boolean(agg.mitralE || agg.mitralGradient || agg.mitralPht || agg.mrVti || agg.epSept || agg.epLat),
      rv: Boolean(
        agg.raArea ||
          summary.rv.hasResult ||
          summary.rv.needsPair ||
          agg.tapse ||
          agg.rvSPrime ||
          agg.trVmax ||
          agg.rvotAt ||
          summary.ivc.hasResult,
      ),
    }),
    [summary, agg],
  );

  const [openGroups, setOpenGroups] = useState<Record<AutoGroupId, boolean>>(() =>
    initialGroupOpenState(effectiveViewId, activeModality, runningActionId, measureAtSample, groupHasResult),
  );
  const prevTriggers = useRef<GroupOpenTrigger>({
    viewId: effectiveViewId,
    modality: activeModality,
    runningActionId,
    measureAtSample,
    groupHasResult,
  });
  useEffect(() => {
    const prev = prevTriggers.current;
    const next: GroupOpenTrigger = {
      viewId: effectiveViewId,
      modality: activeModality,
      runningActionId,
      measureAtSample,
      groupHasResult,
    };
    prevTriggers.current = next;
    setOpenGroups((cur) => nextGroupOpenState(cur, prev, next));
  }, [effectiveViewId, activeModality, runningActionId, measureAtSample, groupHasResult]);

  const isGroupOpen = (group: AutoGroupId): boolean =>
    filtering
      ? AUTO_GROUP_ACTIONS[group].some((id) => matching.has(id))
      : openGroups[group];

  const handleGroupToggle = (group: AutoGroupId, isOpen: boolean) => {
    if (filtering) return;
    setOpenGroups((cur) => (cur[group] === isOpen ? cur : { ...cur, [group]: isOpen }));
  };

  const lvotNeedsReview = reviewLvotPlacement || Boolean(pwQuality && pwQuality.level !== 'ok');

  const renderTile = (
    id: AutoMeasureActionId,
    opts: {
      wide?: boolean;
      reviewNoticeId?: string;
    } = {},
  ) => {
    const spec = AUTO_MEASURE_SPECS[id];
    if (!matching.has(id)) return null;
    const running = runningActionId === id;
    const value = tileValues[id];
    const done = Boolean(value);
    const singlePlaneLvDone =
      !summary.lv.biplane &&
      (id === 'lv-a4c' || id === 'lv-a2c') &&
      summary.lv.singleView === (id === 'lv-a4c' ? 'a4c' : 'a2c');
    const resultClass = opts.reviewNoticeId && (id !== 'lvot-vti' || pwQuality?.level !== 'ok') ? ' review' : done ? ' done' : '';
    return (
      <button
        key={id}
        type="button"
        className={`auto-tile${opts.wide ? ' wide' : ''}${resultClass}${running ? ' running' : ''}`}
        aria-describedby={opts.reviewNoticeId}
        disabled={closed || runningActionId !== null}
        data-auto-action={id}
        data-tip={spec.tip}
        onClick={() => onRun(id)}
      >
        <span className="auto-tile-name">{spec.label}{id === 'lvot-vti' && agg.lvotVti?.isAveraged && ' · último latido'}</span>
        {running ? (
          <span className="auto-tile-val">…</span>
        ) : done ? (
          <span className="auto-tile-val">{singlePlaneLvDone ? '✓' : value}</span>
        ) : (
          <span className="mod-chip">{spec.modalityBadge}</span>
        )}
        {id === 'lvot-vti' && !running && pwQuality && <span className={'measurement-quality ' + pwQuality.level}>{pwQuality.label}</span>}
      </button>
    );
  };

  const plaxEdReady = inCine(
    latestForFrame(summary.plax.edFrameId, ['lv-edd', 'ivsd', 'lvpwd', 'aortic-root']),
  );
  const plaxMidReady = inCine(latestForFrame(summary.plax.midSysFrameId, ['lvot-diameter']));
  const plaxLaReady = inCine(latestForFrame(summary.plax.laApFrameId, ['la-ap']));
  const plaxEsReady = inCine(latestForFrame(summary.plax.esFrameId, ['lv-esd', 'la-ap']));
  const laEsReady = inCine(latestForFrame(summary.la.esFrameId, ['la-volume']));
  const ivcExpReady = inCine(latestForFrame(summary.ivc.expFrameId, ['ivc-diameter']));
  const ivcInspReady = inCine(latestForFrame(summary.ivc.inspFrameId, ['ivc-diameter-inspiration']));

  return (
    <div className="auto-hub" data-auto-hub="one-click" data-filtered={filtering}>
      {!filtering && showViewFeedback && currentViewId && (() => {
        const viewActions = viewSuggestedAutoActions(currentViewId, activeModality);
        if (viewActions.length === 0) return null;
        return (
          <div className="auto-view-suggest" data-testid="view-suggested-measures">
            <span className="auto-view-suggest-label">En {viewLabel(currentViewId)}</span>
            <div className="auto-view-suggest-row">
              {viewActions.map((id) => {
                const spec = AUTO_MEASURE_SPECS[id];
                const running = runningActionId === id;
                const val = tileValues[id];
                const done = Boolean(val);
                const review = id === 'lvot-vti' && done && lvotNeedsReview;
                const compactVal = val ? val.split(' · ')[0] : null;
                const omitRepeatedLvPct = (id === 'lv-a4c' || id === 'lv-a2c') && !review;
                const chipClass = review ? ' review' : done ? ' done' : '';
                return (
                  <button
                    key={id}
                    type="button"
                    className={`ghost auto-view-chip${chipClass}${running ? ' running' : ''}`}
                    disabled={closed || runningActionId !== null}
                    data-tip={spec.tip}
                    onClick={() => onRun(id)}
                  >
                    <span>{running ? 'Midiendo…' : spec.shortLabel}</span>
                    {done && !running ? (
                      <span className="auto-tile-val">
                        {review ? compactVal : omitRepeatedLvPct ? '✓' : `✓ ${compactVal}`}
                      </span>
                    ) : (
                      <span className="mod-chip">{spec.modalityBadge}</span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        );
      })()}
      {showAfHint && (
        <p className="small" role="note">
          FA activa: repetir un botón Doppler en 3–5 latidos calcula automáticamente el promedio ASE.
        </p>
      )}
      <input type="search" aria-label="Buscar medida" placeholder="Buscar medida…"
        value={query} onChange={event => setQuery(event.target.value)}
        onKeyDown={event => {
          if (event.nativeEvent.isComposing) return;
          if (event.key === 'Escape' && filtering) {
            event.stopPropagation();
            event.preventDefault();
            setQuery('');
          }
          if (event.key === 'Enter' && !event.repeat && filtering && matches.length + manualMatches.length === 1 &&
              !closed && runningActionId === null) {
            event.preventDefault();
            if (matches[0]) onRun(matches[0]);
            else if (manualMatches[0]) armManualMeasurement(manualMatches[0]);
          }
        }} />
      {manualMatches.length > 0 && (
        <div className="auto-tile-grid">
          {manualMatches.map((spec) => (
            <button key={spec.id} type="button" className="auto-tile"
              data-manual-action={spec.id} data-tip={spec.instruction}
              disabled={closed || runningActionId !== null}
              onClick={() => armManualMeasurement(spec)}>
              <span className="auto-tile-name">{spec.shortLabel}</span>
              <span className="mod-chip">Manual</span>
            </button>
          ))}
        </div>
      )}
      {matching.size === 0 && manualMatches.length === 0 && (
        <p className="small" role="status">Ninguna medida coincide con la búsqueda.</p>
      )}

      {/* 1. PLAX 2D */}
      <details
        className="auto-group"
        data-auto-group="plax"
        open={isGroupOpen('plax')}
        onToggle={(e) => handleGroupToggle('plax', e.currentTarget.open)}
      >
        <summary className="auto-group-head">
          <span className="auto-group-title">PLAX · Dimensiones</span>
          {summary.plax.hasResult && summary.plax.lvEddCm !== null && (
            <span className="auto-group-kpi">
              DTD {summary.plax.lvEddCm.toFixed(1)}
              {summary.plax.fsPct !== null ? ` · FA ${summary.plax.fsPct.toFixed(0)}%` : ''}
            </span>
          )}
        </summary>
        <div className="auto-group-body">
          <div className="auto-tile-grid">
            {renderTile('plax-all', { wide: true })}
          </div>
          {summary.plax.hasResult && (
            <div className="auto-group-foot">
              <div className="auto-ef-metrics">
                {summary.plax.ivsdCm !== null && <span>SIV {summary.plax.ivsdCm.toFixed(2)}</span>}
                {summary.plax.lvpwdCm !== null && <span>PP {summary.plax.lvpwdCm.toFixed(2)}</span>}
                {summary.plax.aoRootCm !== null && <span>Ao {summary.plax.aoRootCm.toFixed(1)}</span>}
                {summary.plax.laApCm !== null && <span>AI {summary.plax.laApCm.toFixed(1)}</span>}
                {lvmi !== null ? (
                  <span>IMVI {lvmi.toFixed(0)} g/m²</span>
                ) : summary.plax.massG !== null ? (
                  <span>Masa {summary.plax.massG.toFixed(0)} g</span>
                ) : null}
                {summary.plax.rwt !== null && <span>GPR {summary.plax.rwt.toFixed(2)}</span>}
              </div>
              {(plaxEdReady || plaxMidReady || plaxEsReady) && (
                <div className="auto-ef-jump">
                  {summary.plax.edFrameId !== null && (
                    <button
                      type="button"
                      className={`ghost${plaxEdReady && displayedFrameId === summary.plax.edFrameId ? ' active' : ''}`}
                      disabled={closed || !plaxEdReady}
                      onClick={() => onInspect(summary.plax.edFrameId!, 'ed')}
                    >
                      Ver TD
                    </button>
                  )}
                  {summary.plax.midSysFrameId !== null && (
                    <button
                      type="button"
                      className={`ghost${plaxMidReady && displayedFrameId === summary.plax.midSysFrameId ? ' active' : ''}`}
                      disabled={closed || !plaxMidReady}
                      onClick={() => onInspect(summary.plax.midSysFrameId!, 'ed')}
                    >
                      Ver TSVI
                    </button>
                  )}
                  {summary.plax.laApFrameId !== null && summary.plax.laApFrameId !== summary.plax.esFrameId && (
                    <button
                      type="button"
                      className={`ghost${plaxLaReady && displayedFrameId === summary.plax.laApFrameId ? ' active' : ''}`}
                      disabled={closed || !plaxLaReady}
                      onClick={() => onInspect(summary.plax.laApFrameId!, 'es')}
                    >
                      Ver AI
                    </button>
                  )}
                  {summary.plax.esFrameId !== null && (
                    <button
                      type="button"
                      className={`ghost${plaxEsReady && displayedFrameId === summary.plax.esFrameId ? ' active' : ''}`}
                      disabled={closed || !plaxEsReady}
                      onClick={() => onInspect(summary.plax.esFrameId!, 'es')}
                    >
                      Ver TS
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </details>

      {/* 2. VI y AI Volúmenes (Apical) */}
      <details
        className="auto-group"
        data-auto-group="lv"
        open={isGroupOpen('lv')}
        onToggle={(e) => handleGroupToggle('lv', e.currentTarget.open)}
      >
        <summary className="auto-group-head">
          <span className="auto-group-title">VI y AI · Volúmenes</span>
          {summary.lv.hasResult && summary.lv.efPct !== null ? (
            <span
              className={reviewSimpson ? 'auto-group-kpi review-simpson' : 'auto-group-kpi'}
              aria-describedby={reviewSimpson ? 'lv-simpson-calidad' : undefined}
            >
              FEVI{' '}
              {summary.lv.biplane
                ? 'biplana'
                : showViewFeedback
                  ? summary.lv.singleView?.toUpperCase()
                  : 'monoplana'}{' '}
              {summary.lv.efPct.toFixed(0)}%
            </span>
          ) : lavi !== null ? (
            <span className="auto-group-kpi">LAVI {lavi.toFixed(0)} mL/m²</span>
          ) : null}
        </summary>
        <div className="auto-group-body">
          <div className="auto-tile-grid">
            {renderTile('lv-a4c')}
            {renderTile('lv-a2c')}
            {renderTile('la-a4c')}
            {renderTile('la-a2c')}
          </div>
          {(summary.lv.a4c || summary.lv.a2c) && <div className="trace-links" aria-label="Trazados de Simpson">
            {(['a4c', 'a2c'] as const).map(view => {
              const pair = summary.lv[view];
              if (!pair) return null;
              const edInCine = inCine(pair.ed);
              const esInCine = inCine(pair.es);
              return <div key={view}>
                <strong>{view.toUpperCase()}</strong>
                <PhaseTraceButton
                  row={pair.ed}
                  label={`TD · ${pair.edvMl.toFixed(0)} mL`}
                  phase="ed"
                  inCine={edInCine}
                  onScreen={edInCine && displayedFrameId === pair.edFrameId}
                  closed={closed}
                  onInspect={onInspect}
                />
                <PhaseTraceButton
                  row={pair.es}
                  label={`TS · ${pair.esvMl.toFixed(0)} mL`}
                  phase="es"
                  inCine={esInCine}
                  onScreen={esInCine && displayedFrameId === pair.esFrameId}
                  closed={closed}
                  onInspect={onInspect}
                />
              </div>;
            })}
            {(!summary.lv.a4c || !summary.lv.a2c) && <button type="button" className="btn-primary-soft"
              disabled={closed || !!runningActionId} onClick={() => onRun(summary.lv.a4c ? 'lv-a2c' : 'lv-a4c')}>
              Completar Simpson con {summary.lv.a4c ? 'A2C' : 'A4C'}</button>}
          </div>}
          {showViewFeedback && summary.lv.needsPair && (
            <p className="small" role="status">
              Para calcular la FEVI, completa la telediástole y la telesístole de una misma vista.
            </p>
          )}
          {(summary.lv.hasResult || summary.la.hasResult || summary.lv.lengthMismatch) && (
            <div className="auto-group-foot">
              <div className="auto-ef-metrics">
                {summary.lv.edvMl !== null && summary.lv.esvMl !== null && (
                  <span>
                    VI {summary.lv.edvMl.toFixed(0)}/{summary.lv.esvMl.toFixed(0)} mL (VS{' '}
                    {(summary.lv.svMl ?? 0).toFixed(0)})
                  </span>
                )}
                {summary.la.volumeMl !== null && (
                  <span>
                    {lavi !== null
                      ? `LAVI ${lavi.toFixed(0)} mL/m²`
                      : `AI ${summary.la.volumeMl.toFixed(0)} mL`}
                    {summary.la.biplane ? ' bipl.' : ''}
                  </span>
                )}
              </div>
              {reviewSimpson && (
                <div id="lv-simpson-calidad" role="status" className="simpson-notes">
                  {summary.lv.axisNotes.map((note) => (
                    <p key={note} className="biplane-warn">
                      {note}
                    </p>
                  ))}
                  {summary.lv.poseNote && <p className="biplane-warn">{summary.lv.poseNote}</p>}
                </div>
              )}
              {showViewFeedback && summary.la.lengthMismatch && (
                <p className="biplane-warn" role="status">
                  Las longitudes de la aurícula izquierda difieren entre A4C y A2C. Revisa el eje
                  auricular.
                </p>
              )}
              {laEsReady && (
                <div className="auto-ef-jump">
                  {laEsReady && summary.la.esFrameId !== null && (
                    <button
                      type="button"
                      className={`ghost${displayedFrameId === summary.la.esFrameId ? ' active' : ''}`}
                      onClick={() => onInspect(summary.la.esFrameId!, 'es')}
                    >
                      AI TS
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </details>

      {/* 3. TSVI y Válvula Aórtica (Continuidad A5C) */}
      <details
        className="auto-group"
        data-auto-group="lvot"
        open={isGroupOpen('lvot')}
        onToggle={(e) => handleGroupToggle('lvot', e.currentTarget.open)}
      >
        <summary className="auto-group-head">
          <span className="auto-group-title">TSVI y Aorta</span>
          {continuityAvaCm2 !== null ? (
            <span className="auto-group-kpi">AVA {continuityAvaCm2.toFixed(2)} cm²</span>
          ) : dopplerSvMl !== null ? (
            <span className="auto-group-kpi">VS {dopplerSvMl.toFixed(0)} mL</span>
          ) : null}
        </summary>
        <div className="auto-group-body">
          <div className="auto-tile-grid">
            {renderTile('lvot-vti', {
              wide: !!lastPw,
              reviewNoticeId: reviewLvotPlacement ? 'lvot-placement-note' : pwQuality?.detail ? 'pw-technique-note' : undefined,
            })}
            {renderTile('lvot-peak-velocity')}
            {renderTile('av-vti')}
            {renderTile('ar-pht')}
          </div>
          {lastPw && <div className="pw-result">
            {pwQuality?.detail && <p id="pw-technique-note" className="small">{pwQuality.detail}</p>}
            {agg.lvotVti?.isAveraged && <p className="small">Promedio de {agg.lvotVti.beatCount} latidos · {agg.lvotVti.value.toFixed(1)} cm</p>}
            <div className="trace-actions"><TraceLink row={lastPw} label="Ver trazado PW" /><ResumeSample measurement={lastPw} /></div>
          </div>}
          {measureAtSample && matching.has('lvot-vti') && <button type="button" className="ghost" id="measure-at-sample"
            ref={focusMeasureAtSampleOnMount} disabled={closed || !!runningActionId} onClick={() => onRun('lvot-vti', 'current-pw')}>Medir en esta muestra</button>}
          {showViewFeedback && agg.lvotPeak?.lvotSurvey && (
            <div className="auto-group-foot">
              <p className="small">
                {agg.lvotPeak.lvotSurvey.view.toUpperCase()} · Vmáx TSVI {agg.lvotPeak.value.toFixed(2)}{' '}
                m/s · pico al {Math.round(100 * agg.lvotPeak.derived!.peakEjectionFraction!)} % de la
                eyección
              </p>
              <p className="small">{describeLvotPw(agg.lvotPeak.lvotSurvey.pw)}</p>
              <p className="small">{describeLvotWindows(agg.lvotPeak.lvotSurvey)}</p>
            </div>
          )}
          {(agg.lvotVti || agg.avVti || agg.avMeanGradient || agg.arVmax || agg.arPht) && (
            <div className="auto-group-foot">
              {reviewLvotPlacement && (
                <p id="lvot-placement-note" className="small" role="status">
                  VTI registrado fuera del TSVI. Recoloca la muestra PW para calcular el flujo.
                </p>
              )}
              <div className="auto-ef-metrics">
                {dopplerSvMl !== null && <span>VS {dopplerSvMl.toFixed(0)} mL</span>}
                {agg.avVti && <span>VTI VAo {agg.avVti.value.toFixed(1)} cm</span>}
                {agg.avMeanGradient && (
                  <span>ΔPm {agg.avMeanGradient.value.toFixed(0)} mmHg</span>
                )}
                {velocityRatio !== null && <span>DVI {velocityRatio.toFixed(2)}</span>}
                {agg.arVmax && <span>Vmáx IAo {agg.arVmax.value.toFixed(2)} m/s</span>}
                {agg.arPht && <span>PHT IAo {Math.round(agg.arPht.value)} ms</span>}
              </div>
            </div>
          )}
        </div>
      </details>

      {/* 4. Diástole VI (A4C) */}
      <details
        className="auto-group"
        data-auto-group="diastole"
        open={isGroupOpen('diastole')}
        onToggle={(e) => handleGroupToggle('diastole', e.currentTarget.open)}
      >
        <summary className="auto-group-head">
          <span className="auto-group-title">Mitral y Diástole</span>
          {eOverEPrime !== null ? (
            <span className="auto-group-kpi">{eOverEPrime.label} {eOverEPrime.value.toFixed(1)}</span>
          ) : eaRatio !== null ? (
            <span className="auto-group-kpi">E/A {eaRatio.toFixed(2)}</span>
          ) : null}
        </summary>
        <div className="auto-group-body">
          <div className="auto-tile-grid">
            {renderTile('mitral-ea', { wide: true })}
            {renderTile('mitral-mean-gradient')}
            {renderTile('mr-cw')}
            {renderTile('tdi-septal')}
            {renderTile('tdi-lateral')}
          </div>
          {(eaRatio !== null || eOverEPrime !== null) && (
            <div className="auto-group-foot">
              <div className="auto-ef-metrics">
                {eaRatio !== null && <span>E/A {eaRatio.toFixed(2)}</span>}
                {eOverEPrime !== null && <span>{eOverEPrime.label} {eOverEPrime.value.toFixed(1)}</span>}
              </div>
            </div>
          )}
        </div>
      </details>

      {/* 5. VD, Pulmonar y VCI */}
      <details
        className="auto-group"
        data-auto-group="rv"
        open={isGroupOpen('rv')}
        onToggle={(e) => handleGroupToggle('rv', e.currentTarget.open)}
      >
        <summary className="auto-group-head">
          <span className="auto-group-title">VD, Pulmonar y VCI</span>
          {psvdMmHg !== null ? (
            <span className="auto-group-kpi">PSVD {psvdMmHg.toFixed(0)} mmHg</span>
          ) : summary.ivc.rapMmHg !== null ? (
            <span className="auto-group-kpi">PAD {summary.ivc.rapMmHg} mmHg</span>
          ) : summary.rv.facPct !== null ? (
            <span className="auto-group-kpi">FAC {summary.rv.facPct.toFixed(0)}%</span>
          ) : null}
        </summary>
        <div className="auto-group-body">
          <div className="auto-tile-grid">
            {renderTile('ra-area')}
            {renderTile('rv-2d')}
            {renderTile('tapse')}
            {renderTile('rv-s-prime')}
            {renderTile('tr-vmax')}
            {renderTile('rvot-at')}
            {renderTile('ivc-full')}
          </div>
          {(summary.rv.ed || summary.rv.es) && (() => {
            const rvEdInCine = inCine(summary.rv.ed);
            const rvEsInCine = inCine(summary.rv.es);
            return (
              <div className="trace-links" aria-label="Trazados de la FAC del VD">
                <div>
                  {summary.rv.ed && <PhaseTraceButton
                    row={summary.rv.ed}
                    label={summary.rv.edAreaCm2 !== null ? `TD · ${summary.rv.edAreaCm2.toFixed(1)} cm²` : 'Telediástole'}
                    phase="ed"
                    inCine={rvEdInCine}
                    onScreen={rvEdInCine && displayedFrameId === summary.rv.edFrameId}
                    closed={closed}
                    onInspect={onInspect}
                  />}
                  {summary.rv.es && <PhaseTraceButton
                    row={summary.rv.es}
                    label={summary.rv.esAreaCm2 !== null ? `TS · ${summary.rv.esAreaCm2.toFixed(1)} cm²` : 'Telesístole'}
                    phase="es"
                    inCine={rvEsInCine}
                    onScreen={rvEsInCine && displayedFrameId === summary.rv.esFrameId}
                    closed={closed}
                    onInspect={onInspect}
                  />}
                </div>
              </div>
            );
          })()}
          {summary.rv.needsPair && summary.rv.pairNote && (
            <p className="small" role="status">
              {summary.rv.pairNote}
            </p>
          )}
          {(summary.rv.hasResult || summary.rv.needsPair || summary.ivc.hasResult || agg.trVmax) && (
            <div className="auto-group-foot">
              <div className="auto-ef-metrics">
                {summary.rv.needsPair && summary.rv.edAreaCm2 !== null && (
                  <span>ATD VD {summary.rv.edAreaCm2.toFixed(1)} cm²</span>
                )}
                {summary.rv.needsPair && summary.rv.esAreaCm2 !== null && (
                  <span>ATS VD {summary.rv.esAreaCm2.toFixed(1)} cm²</span>
                )}
                {summary.rv.basalCm !== null && <span>Basal {summary.rv.basalCm.toFixed(1)} cm</span>}
                {summary.ivc.expCm !== null && (
                  <span>
                    VCI {summary.ivc.expCm.toFixed(2)}
                    {summary.ivc.inspCm !== null ? `→${summary.ivc.inspCm.toFixed(2)}` : ''} cm
                  </span>
                )}
                {summary.ivc.rapMmHg !== null && <span>PAD {summary.ivc.rapMmHg} mmHg</span>}
                {psvdMmHg !== null && <span>PSVD {psvdMmHg.toFixed(0)} mmHg</span>}
                {agg.trVmax && !measuredPad && (
                  <span>PSVD pendiente de VCI en espiración e inspiración</span>
                )}
                {trStudy && (
                  <span>
                    IT · apical {trStudy.windows.apical?.toFixed(2) ?? 'no estimable'} · paraesternal{' '}
                    {trStudy.windows.parasternal?.toFixed(2) ?? 'no estimable'} (m/s)
                  </span>
                )}
              </div>
              {(ivcExpReady || ivcInspReady) && (
                <div className="auto-ef-jump">
                  {ivcExpReady && summary.ivc.expFrameId !== null && (
                    <button
                      type="button"
                      className={`ghost${displayedFrameId === summary.ivc.expFrameId ? ' active' : ''}`}
                      onClick={() => onInspect(summary.ivc.expFrameId!, 'ed')}
                    >
                      VCI Esp
                    </button>
                  )}
                  {ivcInspReady && summary.ivc.inspFrameId !== null && (
                    <button
                      type="button"
                      className={`ghost${displayedFrameId === summary.ivc.inspFrameId ? ' active' : ''}`}
                      onClick={() => onInspect(summary.ivc.inspFrameId!, 'ed')}
                    >
                      VCI Insp
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </details>
    </div>
  );
}

/**
 * Exam-mode pure-signal auto-measure row: NEVER moves probe, NEVER switches views/modalities,
 * and NEVER leaks view labels — strictly offers actions valid for the modality currently on screen.
 */
function ExamAutoRow({
  modality,
  closed,
  runningActionId,
  onRun,
}: {
  modality: SimStore['modality'];
  closed: boolean;
  runningActionId: AutoMeasureActionId | null;
  onRun: (id: AutoMeasureActionId) => void;
}) {
  const items: { id: AutoMeasureActionId; label: string }[] =
    modality === '2d' || modality === 'color'
      ? [
          { id: 'plax-all', label: 'Auto PLAX' },
          { id: 'lv-a4c', label: 'Auto FE VI' },
          { id: 'la-a4c', label: 'Auto área y volumen AI' },
          { id: 'rv-2d', label: 'Auto áreas y FAC VD' },
          { id: 'ra-area', label: 'Auto área AD' },
          { id: 'ivc-full', label: 'Auto VCI' },
        ]
      : modality === 'pw'
        ? [
            { id: 'lvot-vti', label: 'Auto VTI TSVI' },
            { id: 'mitral-ea', label: 'Auto E / A / TD' },
            { id: 'rvot-at', label: 'Auto TAc pulm.' },
          ]
        : modality === 'cw'
          ? [
              { id: 'av-vti', label: 'Auto VTI VAo' },
              { id: 'ar-pht', label: 'Auto PHT / Vmáx IAo' },
              { id: 'mitral-mean-gradient', label: 'Auto gradiente / PHT mitral' },
              { id: 'mr-cw', label: 'Auto VTI / Vmáx IM' },
              { id: 'lvot-peak-velocity', label: 'Auto gradiente TSVI' },
              { id: 'tr-vmax', label: 'Auto Vmáx IT' },
            ]
          : modality === 'tdi'
            ? [
                { id: 'tdi-septal', label: 'Auto e′ sept' },
                { id: 'tdi-lateral', label: 'Auto e′ lat' },
                { id: 'rv-s-prime', label: 'Auto S′ VD' },
              ]
            : [{ id: 'tapse', label: 'Auto TAPSE' }];

  return (
    <div className="exam-auto-row">
      {items.map((item) => (
        <button
          key={item.id}
          type="button"
          className="ghost"
          disabled={closed || runningActionId !== null}
          onClick={() => onRun(item.id)}
        >
          {runningActionId === item.id ? 'Midiendo…' : item.label}
        </button>
      ))}
    </div>
  );
}

/** Manual free measurement tools grouped by 2D vs Doppler/M-mode. */
function FreeToolsSection({
  modality,
  closed,
  tip,
  onArmTool,
}: {
  modality: SimStore['modality'];
  closed: boolean;
  tip: (t: string) => string | undefined;
  onArmTool: (t: MeasurementTool) => void;
}) {
  return (
    <Section
      title="Herramientas libres · no puntúan"
      tip={tip('Medidas directas sin evaluación de técnica. Se activan según la modalidad en pantalla.')}
    >
      <div className="free-tool-group">
        <span className="free-tool-cap">Imagen 2D</span>
        <div className="tool-grid two" role="group" aria-label="Herramientas 2D">
          {TOOLS_2D.map((t) => {
            const compat = isFreeToolCompatible(t.id, modality);
            return (
              <button
                key={t.id}
                type="button"
                className={compat ? '' : 'tool-dim'}
                data-tip={
                  compat
                    ? t.title
                    : `${t.title} · óptima en ${t.id === 'caliper' ? '2D / Color / Modo M' : '2D'}`
                }
                onClick={() => onArmTool(t.id)}
                disabled={closed}
              >
                {t.label}
              </button>
            );
          })}
        </div>
      </div>
      <div className="free-tool-group">
        <span className="free-tool-cap">Doppler y modo M</span>
        <div className="tool-grid" role="group" aria-label="Herramientas Doppler y modo M">
          {TOOLS_STRIP.map((t) => {
            const compat = isFreeToolCompatible(t.id, modality);
            return (
              <button
                key={t.id}
                type="button"
                className={compat ? '' : 'tool-dim'}
                data-tip={
                  compat
                    ? t.title
                    : `${t.title} · requiere ${t.id === 'tapse' ? 'Modo M' : 'Doppler espectral (PW/CW/TDI)'}`
                }
                onClick={() => onArmTool(t.id)}
                disabled={closed}
              >
                {t.label}
              </button>
            );
          })}
        </div>
      </div>
    </Section>
  );
}

/** Dedicated «Capturas» worksheet: live derived KPIs + clickable measurement rows + copy/report actions. */
export interface DerivedPresentation {
  value: string;
  flag: 'alto' | 'bajo' | null;
}

/**
 * Report-consistent formatted value and range pill for each derived calculation (so borderline values such as
 * LAVI 34,4 mL/m² show the exact precision that explains their «alto»/«bajo» pill, matching the report).
 * Rows dropped by the report (beat averages, replaced single planes) are absent and fall back to raw `d.value`.
 */
export function derivedPresentationMap(
  derived: readonly DerivedRow[],
  truth: Pick<StructuredEchoTruth, 'sex' | 'ageYears'> | null,
  hideTruth: boolean,
): Map<string, DerivedPresentation> {
  return new Map(
    reportSections([], derived, truth, hideTruth).flatMap((sec) =>
      sec.lines.map((l) => [l.id, { value: l.value, flag: l.flag }] as const),
    ),
  );
}

/**
 * The report's range pill on each derived value (a dilated LAVI, a high E/e′): the report's rows built without the
 * measurements carry exactly these flags. A row the report drops (a beat average, a replaced single plane) has none.
 */
export function derivedRangeFlags(
  derived: readonly DerivedRow[],
  truth: Pick<StructuredEchoTruth, 'sex' | 'ageYears'> | null,
  hideTruth: boolean,
): Map<string, 'alto' | 'bajo' | null> {
  return new Map(
    [...derivedPresentationMap(derived, truth, hideTruth)].map(([id, entry]) => [id, entry.flag]),
  );
}

/** The derived values for «Copiar», one per line: «LAVI: 41 mL/m² (alto)». */
export function derivedCopyText(
  derived: readonly DerivedRow[],
  presentation: ReadonlyMap<string, DerivedPresentation | 'alto' | 'bajo' | null>,
): string {
  return derived
    .map((d) => {
      const entry = presentation.get(d.id);
      const value = entry && typeof entry === 'object' ? entry.value : d.value;
      const flag = entry && typeof entry === 'object' ? entry.flag : entry;
      return [`${d.label}: ${value}${flag ? ` (${flag})` : ''}`, d.qualityNote].filter(Boolean).join(' · ');
    })
    .join('\n');
}

/** The worksheet and clipboard must not identify a blind trace via a derived
 * formula or a valve-specific label. Scoring retains the full measurement set. */
function worksheetCalculations(
  measurements: Measurement[], truth: StructuredEchoTruth | null, showIdentity: boolean, showView = showIdentity,
) {
  const visible = showIdentity ? measurements : measurements.map(blindReportMeasurement);
  return deriveCalculations(visible, truth?.bsaM2 ?? null, showView, reportContext(truth, !showIdentity));
}

export function CapturasWorksheet({
  s,
  showView,
  showIdentity,
  displayedFrameId,
  cineWindow,
  hudAcquisition,
  onInspect,
  onBackToMeasure,
  onOpenReport,
}: {
  s: Pick<SimStore, 'captures' | 'measurements' | 'removeCapture' | 'removeMeasurement' | 'clearMeasurements' | 'truth'> & {
    closed: boolean;
    modality?: SimStore['modality'];
  };
  showView: boolean;
  showIdentity: boolean;
  displayedFrameId: number | null;
  cineWindow: { startS: number; endS: number } | null;
  hudAcquisition?: FrameAcquisition;
  onInspect: (frameId: number, target?: 'ed' | 'es') => void;
  onBackToMeasure: () => void;
  onOpenReport: () => void;
}) {
  const [lightboxId, setLightboxId] = useState<string | null>(null);
  const derived = useMemo(
    () => worksheetCalculations(s.measurements, s.truth, showIdentity, showView),
    [s.measurements, s.truth, showView, showIdentity],
  );
  const derivedPresentation = useMemo(
    () => derivedPresentationMap(derived, s.truth, !showView),
    [derived, s.truth, showView],
  );
  const showAfTip = showIdentity && s.truth?.rhythm === 'atrial-fibrillation';

  if (!s.measurements.length && !s.captures.length) {
    return (
      <div className="empty measure-empty">
        <p>Todavía no has tomado mediciones ni capturas en este estudio.</p>
        {showAfTip && (
          <p className="small">
            Fibrilación auricular: mide 3–5 latidos distintos; EchoTwin promedia automáticamente por
            latido (ASE).
          </p>
        )}
        <div className="quick">
          <button type="button" className="btn-primary-soft" onClick={onBackToMeasure}>
            Ir a medir
          </button>
        </div>
      </div>
    );
  }

  return (
    <>
      <p className="study-counts">{s.measurements.length} {s.measurements.length === 1 ? 'medición' : 'mediciones'} · {s.captures.length} {s.captures.length === 1 ? 'imagen guardada' : 'imágenes guardadas'}</p>
      {showAfTip && (
        <p className="small" role="note">
          FA activa: al medir 2–5 latidos distintos del mismo parámetro, el sistema calcula
          automáticamente el promedio ASE.
        </p>
      )}
      {s.captures.length > 0 && (
        <Section title={`Imágenes guardadas (${s.captures.length})`}>
          <div className="capture-gallery" data-capture-gallery="worksheet">
            {s.captures.map((cap, idx) => (
              <figure key={cap.id} className="capture-thumb">
                <button
                  type="button"
                  className="capture-thumb-btn"
                  aria-label={`Ampliar captura ${idx + 1}: ${formatCaptureCaption(cap, showIdentity)}`}
                  data-tip="Clic para ampliar imagen"
                  onClick={() => setLightboxId(cap.id)}
                >
                  <img
                    src={cap.dataUrl}
                    alt={`Captura ${idx + 1}: ${formatCaptureCaption(cap, showIdentity)}`}
                  />
                </button>
                <figcaption>
                  <span>{formatCaptureCaption(cap, showIdentity)}</span>
                  {!s.closed && (
                    <button
                      type="button"
                      className="capture-del"
                      aria-label={`Eliminar captura ${idx + 1}`}
                      onClick={() => s.removeCapture(cap.id)}
                    >
                      ×
                    </button>
                  )}
                </figcaption>
              </figure>
            ))}
          </div>
          {!s.measurements.length && (
            <div className="measure-head" style={{ marginTop: 8 }}>
              <button type="button" className="btn-primary-soft" onClick={onOpenReport}>
                Ver en Informe →
              </button>
            </div>
          )}
        </Section>
      )}
      {lightboxId && s.captures.length > 0 && (
        <CaptureLightbox
          captures={s.captures}
          initialId={lightboxId}
          showIdentity={showIdentity}
          closed={s.closed}
          onRemove={s.removeCapture}
          onClose={() => setLightboxId(null)}
        />
      )}
      {derived.length > 0 && (
        <Section title="Cálculos derivados">
          <div className="derived-kpi-grid">
            {derived.map((d) => {
              const shown = derivedPresentation.get(d.id);
              const value = shown?.value ?? d.value;
              const flag = shown?.flag ?? null;
              return (
                <div key={d.id} className="derived-kpi" data-tip={`${d.formula} (${d.inputs})`}
                  aria-describedby={d.qualityNote ? `hoja-nota-${d.id}` : undefined}>
                  <span className="derived-kpi-label">{d.label}</span>
                  <span className="derived-kpi-val">
                    {value}
                    {flag && <> <span className="pill warn">{flag}</span></>}
                  </span>
                </div>
              );
            })}
          </div>
          {derived.map(d => d.qualityNote && <p className="small" key={d.id} id={`hoja-nota-${d.id}`}>{d.qualityNote}</p>)}
        </Section>
      )}
      {s.measurements.length > 0 && (
        <Section title={`Mediciones tomadas (${s.measurements.length})`}>
          <MeasureList
            s={s}
            showView={showView}
            displayedFrameId={displayedFrameId}
            cineWindow={cineWindow}
            hudAcquisition={hudAcquisition}
            onInspect={onInspect}
            derivedText={derivedCopyText(derived, derivedPresentation)}
            onOpenReport={onOpenReport}
          />
        </Section>
      )}
    </>
  );
}

/**
 * `showView` false (exam) leaves out the view each measurement was taken in: it names the view (decision 154).
 * A row is titled with the abbreviation its caliper chip carries («DTDVI», «Vmax IT»), the full name on hover: in the
 * 123-187 px title column the full names cut 24-36 of 42 labels and left 12 types reading as 5 identical strings
 * (LV/RV volumes, VCI/VCI insp, TR/MR/AR Vmax, MR/AR vena contracta); every short label fits.
 */
export function MeasureList({
  s,
  showView,
  displayedFrameId,
  cineWindow,
  hudAcquisition,
  onInspect,
  derivedText,
  onOpenReport,
}: {
  s: Pick<SimStore, 'measurements' | 'removeMeasurement' | 'clearMeasurements'> & {
    closed: boolean;
    modality?: SimStore['modality'];
  };
  showView: boolean;
  displayedFrameId: number | null;
  cineWindow: { startS: number; endS: number } | null;
  hudAcquisition?: FrameAcquisition;
  onInspect: (frameId: number, target?: 'ed' | 'es') => void;
  derivedText?: string;
  onOpenReport?: () => void;
}) {
  const line = (m: SimStore['measurements'][number]) => {
    const sub = secondaryMeta(m);
    return sub ? `${measurementValueText(m)} · ${sub}` : measurementValueText(m);
  };
  const [status, setStatus] = useState<string | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const statusTimer = useRef<number | null>(null);
  useEffect(() => () => window.clearTimeout(statusTimer.current ?? undefined), []);
  useEffect(() => {
    setConfirmClear(false);
  }, [s.measurements.length]);

  const copy = async () => {
    const body = clinicalMeasurements(s.measurements).map((m) => {
      const label = showView ? m.label : blindDopplerLabel(m) ?? m.label;
      return `${label}: ${line(m)}`;
    }).join('\n');
    const text = derivedText ? `${body}\n\nCálculos derivados:\n${derivedText}` : body;
    // the browser says whether it took the text: over plain http there is no clipboard at all (decision 201)
    try {
      await navigator.clipboard.writeText(text);
      setStatus('Copiadas');
    } catch {
      setStatus('El navegador no dejó copiar');
    }
    window.clearTimeout(statusTimer.current ?? undefined);
    statusTimer.current = window.setTimeout(() => setStatus(null), 2500);
  };

  if (!s.measurements.length) return null;

  return (
    <div className="measure-list">
      <div className="measure-head">
        {status && (
          <span className="small" role="status">
            {status}
          </span>
        )}
        <button type="button" className="ghost" onClick={() => void copy()}>
          Copiar resumen
        </button>
        {!s.closed && (
          confirmClear ? (
            <span className="measure-clear-confirm" role="group" aria-label="Confirmar borrado">
              <button
                type="button"
                className="ghost measure-clear-yes"
                onClick={() => {
                  s.clearMeasurements();
                  setConfirmClear(false);
                }}
              >
                Sí, borrar ({s.measurements.length})
              </button>
              <button
                type="button"
                className="ghost"
                onClick={() => setConfirmClear(false)}
              >
                No
              </button>
            </span>
          ) : (
            <button
              type="button"
              className="ghost"
              data-tip="Eliminar todas las mediciones de este estudio"
              onClick={() => setConfirmClear(true)}
            >
              Limpiar todo
            </button>
          )
        )}
        {onOpenReport && (
          <button type="button" className="btn-primary-soft" onClick={onOpenReport}>
            Informe →
          </button>
        )}
      </div>
      {s.measurements.map((source) => {
        const m = rvAreaMeasurement(source) ?? source;
        const neutralLabel = showView ? null : blindDopplerLabel(m);
        const sub = secondaryMeta(m);
        const badge = techniqueBadge(m, showView);
        const tracked = hasEvidenceProtocol(source);
        const quality = tracked && showView && techniqueQuality(m);
        const currentModality = hudAcquisition?.modality ?? s.modality;
        const measuredModality = m.acquisition?.modality ?? m.modality;
        const compatible =
          sameAcquisitionStudy(m.acquisition, hudAcquisition) &&
          (currentModality === undefined || measuredModality === currentModality);
        const onScreen = compatible && displayedFrameId !== null && displayedFrameId === m.frameId;
        const canInspect =
          compatible &&
          Boolean(m.captureSector) &&
          m.frameId > 0 &&
          !s.closed &&
          (onScreen || isTimeInCineWindow(m.timeS, cineWindow));
        return (
          <div key={m.id} data-measurement-id={m.id} className={`measure-row${onScreen ? ' on-screen' : ''}`}>
            <span className="m-label">
              <span className="m-title-line">
                {neutralLabel || chipLabel(m) === m.label
                  ? <span>{neutralLabel ?? m.label}</span>
                  : <span data-tip={m.label} aria-label={m.label} role="img">{chipLabel(m)}</span>}
                {badge && !tracked && (
                  <span
                    className={`m-tech-dot ${badge.level}`}
                    data-tip={badge.tip}
                    aria-label={badge.label}
                  />
                )}
              </span>
              <span className="m-meta-line">
                <span className="m-src">
                  {modalityLabel(m.modality)}
                  {showView && m.sourceViewId ? ` · ${viewLabel(m.sourceViewId)}` : ''}
                </span>
                {sub && <span className="m-sub">{sub}</span>}
              </span>
              {quality && <span className={'measurement-quality ' + quality.level}>{quality.label}{quality.detail && ' · ' + quality.detail}</span>}
            </span>
            <span className="m-right">
              <span className="m-value">{measurementValueText(m)}</span>
              {/* one rule for every row: the frame itself while the cine still holds it (jump and edit), the kept
                  image after */}
              {canInspect ? (
                <button
                  type="button"
                  className={`m-inspect${onScreen ? ' active' : ''}`}
                  onClick={() => onInspect(m.frameId)}
                  data-tip="Ver el fotograma y contorno de esta medición"
                >
                  {onScreen ? 'En vista' : 'Ver'}
                </button>
              ) : m.evidence && <TraceLink row={m} label="Ver trazado" />}
              {tracked && !m.evidence && !canInspect && <small>Imagen no disponible</small>}
            </span>
            <button
              type="button"
              className="icon-btn"
              aria-label="Eliminar medición"
              onClick={() => s.removeMeasurement(m.id)}
              disabled={s.closed}
            >
              ×
            </button>
          </div>
        );
      })}
    </div>
  );
}
