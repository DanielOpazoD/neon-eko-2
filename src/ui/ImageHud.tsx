import { useLayoutEffect, useRef } from 'react';
import { useShallow } from 'zustand/shallow';
import { trAcquisitionView, viewLabel } from '@/simulator/windows/viewLabels';
import { useHudStore, useSimStore } from '@/app/store';
import { EXAM_CASE_NAME, modePolicy, showsCaseIdentity } from '@/app/modePolicy';
import { listCases } from '@/cases';
import { isStripModality } from '@/simulator/renderer/modality';
import type { ProductMode } from '@/app/modePolicy';
import { formatMHz } from './format';
import { gpuNotice } from './gpuNotice';
import { ViewQuickMenu } from './ViewQuickMenu';

const RHYTHM_LABEL: Record<string, string> = {
  sinus: 'Sinusal',
  'sinus-tachycardia': 'Taquicardia sinusal',
  'sinus-bradycardia': 'Bradicardia sinusal',
  'atrial-fibrillation': 'FA',
};

/**
 * On-image telemetry, where a real scanner prints it: exam name top-left, vitals and acquisition
 * parameters top-right, frame rate and the recognised view bottom-right. Pure overlay — it never
 * intercepts pointer events and disappears with `ui.showHud`.
 */
export function ImageHud() {
  const show = useSimStore((s) => s.ui.showHud);
  const roomMode = useSimStore((s) => s.ui.roomMode);
  const devMode = useSimStore((s) => s.ui.devMode);
  const mode = useSimStore((s) => s.mode);
  const caseId = useSimStore((s) => s.caseId);
  const examFinished = useSimStore((s) => s.examFinished);
  const truth = useSimStore((s) => s.truth);
  const liveDepthCm = useSimStore((s) => s.settings.depthCm);
  const liveFrequencyMHz = useSimStore((s) => s.settings.frequencyMHz);
  const liveHarmonics = useSimStore((s) => s.settings.harmonics);
  const liveDynamicRangeDb = useSimStore((s) => s.settings.dynamicRangeDb);
  const liveStrip = useSimStore((s) => isStripModality(s.modality));
  const { hrBpm, fps, gpu, tier, gpuLive, frozenAcq } = useHudStore(
    useShallow((h) => ({
      hrBpm: h.hud ? Math.round(h.hud.heartRateBpm) : null,
      fps: h.hud ? Math.round(h.hud.simulatedFps) : null,
      gpu: h.hud?.stats?.['gpu'] ?? null,
      tier: h.hud?.stats?.['tier'] ?? null,
      gpuLive: h.hud?.stats?.['gpuLive'] ?? null,
      frozenAcq: h.hud?.frozen ? (h.hud.acquisition ?? null) : null,
    })),
  );
  const depthCm = frozenAcq ? frozenAcq.settings.depthCm : liveDepthCm;
  const frequencyMHz = frozenAcq ? frozenAcq.settings.frequencyMHz : liveFrequencyMHz;
  const harmonics = frozenAcq ? frozenAcq.settings.harmonics : liveHarmonics;
  const dynamicRangeDb = frozenAcq ? frozenAcq.settings.dynamicRangeDb : liveDynamicRangeDb;
  const strip = frozenAcq ? isStripModality(frozenAcq.modality) : liveStrip;
  const notice = gpuNotice({ gpu, tier, gpuLive });
  const titleBoxRef = useRef<HTMLDivElement>(null);
  const acquisitionBoxRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const right = acquisitionBoxRef.current;
    const title = titleBoxRef.current;
    const host = right?.parentElement?.parentElement;
    if (!right || !host) return;
    const publish = () => {
      host.style.setProperty('--hud-tl-h', `${title?.offsetHeight ?? 0}px`);
      host.style.setProperty('--hud-tr-w', `${right.offsetWidth}px`);
      host.style.setProperty('--hud-tr-b', String(right.offsetTop + right.offsetHeight));
    };
    publish();
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(publish);
    observer?.observe(right);
    if (title) observer?.observe(title);
    return () => {
      observer?.disconnect();
      for (const name of ['--hud-tl-h', '--hud-tr-w', '--hud-tr-b']) host.style.removeProperty(name);
    };
  }, [show, roomMode]);
  if (!show) return null;
  const identity = showsCaseIdentity(mode, examFinished);
  const title = identity
    ? (listCases().find((c) => c.id === caseId)?.title ?? caseId)
    : EXAM_CASE_NAME;
  // the rhythm is a finding the exam asks for (atrial fibrillation): until it is finished the learner reads the ECG
  const rhythm = truth && identity ? ` · ${RHYTHM_LABEL[truth.rhythm] ?? truth.rhythm}` : '';
  // the view line sits bottom-right on the 2D image; with a strip below the sector it joins the top-right group, off
  // the strip's velocity scale
  const viewLine = modePolicy(mode).showViewFeedback ? (
    <ViewLine mode={mode} placement={strip ? 'down-left' : 'up-right'} />
  ) : null;
  return (
    <div className="img-hud">
      {roomMode && (
        <div className="hud-box hud-tl" ref={titleBoxRef}>
          <span className="hud-title" title={title}>{title}</span>
        </div>
      )}
      <div className="hud-box hud-tr" ref={acquisitionBoxRef}>
        <span>
          FC {hrBpm !== null ? hrBpm : '—'} lpm
          {rhythm}
        </span>
        <span>
          {depthCm} cm · {formatMHz(frequencyMHz)}
          {harmonics ? ' THI' : ''} · DR {Math.round(dynamicRangeDb)}
        </span>
        {devMode && <span>FR {fps !== null ? fps : '—'} Hz</span>}
        {strip ? viewLine : null}
        {devMode && notice ? (
          // the frame shown was formed by the CPU tracer (its tip: why, and the port now); or, frozen over one the GPU
          // formed, the port is lost since
          <span className="hud-warn" data-tip={notice.tip}>
            {notice.text}
          </span>
        ) : null}
      </div>
      {!strip && viewLine ? <div className="hud-box hud-br">{viewLine}</div> : null}
    </div>
  );
}

/** The recognised view and its score, with a ring in the colour of the guide and 1-click switcher outside exam. */
function ViewLine({
  mode,
  placement,
}: {
  mode: ProductMode;
  placement: 'up-right' | 'down-left';
}) {
  const { hasView, bestViewId, score, measuredStrip } = useHudStore(
    useShallow((h) => ({
      hasView: h.hud?.view != null,
      measuredStrip: h.hud?.frozen && h.hud.acquisition?.modality === 'cw' ? h.hud.acquisition : null,
      bestViewId: h.hud?.view?.bestViewId ?? null,
      score: h.hud?.view?.score ?? 0,
    })),
  );
  const measurement = useSimStore((st) => measuredStrip?.stripAcquisitionId == null ? null :
    st.measurements.findLast((m) => (m.trComparison || m.lvotSurvey) &&
      m.acquisition?.stripAcquisitionId === measuredStrip.stripAcquisitionId &&
      m.acquisition?.sessionEpoch === measuredStrip.sessionEpoch &&
      m.acquisition?.caseId === measuredStrip.caseId) ?? null);
  const measuredView = measurement?.lvotSurvey?.view ?? (measurement?.trComparison ? trAcquisitionView(measurement.trComparison.window) : null);
  if (!modePolicy(mode).showViewFeedback) return null;
  if (measuredView) {
    return (
      <ViewQuickMenu placement={placement} dark currentViewId={null}>
        <span className="hud-view">{viewLabel(measuredView)}</span>
      </ViewQuickMenu>
    );
  }
  return (
    <ViewQuickMenu placement={placement} dark currentViewId={bestViewId}>
      <span className="hud-view">
        {hasView ? (
          <i
            className="mini-ring"
            aria-hidden="true"
            style={{
              ['--p' as string]: `${Math.max(0, Math.min(100, score))}%`,
              color: score >= 75 ? 'var(--ok)' : score >= 50 ? 'var(--warn)' : 'var(--bad)',
            }}
          />
        ) : null}
        Vista {bestViewId ? `${viewLabel(bestViewId)} ${score}` : '—'}
      </span>
    </ViewQuickMenu>
  );
}
