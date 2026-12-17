import { useLayoutEffect, useMemo, useRef } from 'react';
import { useShallow } from 'zustand/shallow';
import { trAcquisitionView, viewLabel } from '@/simulator/windows/viewLabels';
import { useHudStore, useSimStore } from '@/app/store';
import { EXAM_CASE_NAME, modePolicy, showsCaseIdentity } from '@/app/modePolicy';
import { listCases } from '@/cases';
import { isSpectralModality, isStripModality } from '@/simulator/renderer/modality';
import type { ProductMode } from '@/app/modePolicy';
import { acquisitionOutput } from '@/simulator/core/acousticOutputModes';
import type { SimInput } from '@/simulator/core/protocol';
import { clampPowerDb } from '@/simulator/renderer/acoustic/acousticOutput';
import { formatMHz, formatOutputIndex, formatPowerDb } from './format';
import { gpuNotice } from './gpuNotice';
import { ViewQuickMenu } from './ViewQuickMenu';

/**
 * The transmit powers the HUD prints for the acquisition on screen, each only when lowered below 0 dB (decision 361).
 * The 2D power darkens the 2D image in every modality, the duplex one included: it goes on the 2D parameter line,
 * named «Pot 2D» where a Doppler beam has a power of its own. The Doppler power (PW, TDI, CW) gets a line apart.
 */
export function hudPowerReadouts(acq: Pick<SimInput, 'settings' | 'spectral' | 'modality'>): {
  bmode: string | null;
  doppler: string | null;
} {
  const spectral = isSpectralModality(acq.modality);
  const bmodeDb = clampPowerDb(acq.settings.powerDb);
  const dopplerDb = clampPowerDb(acq.spectral.powerDb);
  return {
    bmode: bmodeDb < 0 ? `Pot${spectral ? ' 2D' : ''} ${formatPowerDb(bmodeDb)}` : null,
    doppler: spectral && dopplerDb < 0 ? `Pot Doppler ${formatPowerDb(dopplerDb)}` : null,
  };
}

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
  const liveZoom = useSimStore((s) => s.settings.zoom);
  const liveStrip = useSimStore((s) => isStripModality(s.modality));
  const liveOutput = useSimStore(
    useShallow((s) => ({
      settings: s.settings,
      color: s.color,
      spectral: s.spectral,
      modality: s.modality,
      gateDepthCm: s.gateDepthCm,
    })),
  );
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
  // FrameCompositor always scan-converts frozen frames at liveZoom (like liveDynamicRangeDb), so read liveZoom here too.
  const zoom = liveZoom;
  const zoomed = Number.isFinite(zoom) && zoom >= 1.05;
  const zoomLabel = zoomed ? `Zoom ${Number(zoom.toFixed(1))}×` : null;
  const strip = frozenAcq ? isStripModality(frozenAcq.modality) : liveStrip;
  // a frozen frame, its strip's M-mode trace included, is shown at the dynamic range set now (FrameCompositor.frozenGrey)
  const dynamicRangeDb = liveDynamicRangeDb;
  // the acoustic output of what is on screen: the frozen frame's acquisition, or the live console (decision 361)
  const outputSource = frozenAcq ?? liveOutput;
  const output = useMemo(
    () => acquisitionOutput(outputSource),
    [outputSource.settings, outputSource.color, outputSource.spectral, outputSource.modality, outputSource.gateDepthCm],
  );
  const power = hudPowerReadouts(outputSource);
  const notice = gpuNotice({ gpu, tier, gpuLive });
  const titleBoxRef = useRef<HTMLDivElement>(null);
  const acquisitionBoxRef = useRef<HTMLDivElement>(null);
  const bottomRightRef = useRef<HTMLDivElement>(null);
  const hostRef = useRef<HTMLElement | null>(null);
  const showBottomView = !strip && modePolicy(mode).showViewFeedback;
  useLayoutEffect(() => {
    const right = acquisitionBoxRef.current;
    const title = titleBoxRef.current;
    const bottomRight = bottomRightRef.current;
    const host = right?.parentElement?.parentElement ?? hostRef.current;
    if (!host) return;
    hostRef.current = host;
    if (!show || !right) {
      host.style.setProperty('--hud-tl-h', '0px');
      host.style.setProperty('--hud-tr-w', '0px');
      host.style.setProperty('--hud-tr-b', '0');
      host.style.setProperty('--hud-br-w', '0px');
      return;
    }
    const publish = () => {
      host.style.setProperty('--hud-tl-h', `${title?.offsetHeight ?? 0}px`);
      host.style.setProperty('--hud-tr-w', `${right.offsetWidth}px`);
      host.style.setProperty('--hud-tr-b', String(right.offsetTop + right.offsetHeight));
      host.style.setProperty('--hud-br-w', `${bottomRight?.offsetWidth ?? 0}px`);
    };
    publish();
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(publish);
    observer?.observe(right);
    if (title) observer?.observe(title);
    if (bottomRight) observer?.observe(bottomRight);
    return () => {
      observer?.disconnect();
    };
  }, [show, roomMode, strip, showBottomView]);
  useLayoutEffect(
    () => () => {
      const host = hostRef.current;
      if (!host) return;
      for (const name of ['--hud-tl-h', '--hud-tr-w', '--hud-tr-b', '--hud-br-w']) host.style.removeProperty(name);
    },
    [],
  );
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
      <div
        className={`hud-box hud-tr${strip ? ' hud-tr-strip' : ''}${zoomed && !strip ? ' hud-tr-zoom' : ''}`}
        ref={acquisitionBoxRef}
      >
        <span>
          FC {hrBpm !== null ? hrBpm : '—'} lpm
          {rhythm}
        </span>
        <span>
          {depthCm} cm{zoomLabel ? ` · ${zoomLabel}` : ''} · {formatMHz(frequencyMHz)}
          {harmonics ? ' THI' : ''} · DR {Math.round(dynamicRangeDb)}
          {power.bmode ? ` · ${power.bmode}` : ''}
        </span>
        {power.doppler ? <span>{power.doppler}</span> : null}
        <span className="hud-output">
          FR {fps !== null ? fps : '—'} Hz · MI {formatOutputIndex(output.mi)} · TIS {formatOutputIndex(output.tis)}
          {output.stationary ? ` · TIB ${formatOutputIndex(output.tib)}` : ''}
        </span>
        {strip ? viewLine : null}
        {devMode && notice ? (
          // the frame shown was formed by the CPU tracer (its tip: why, and the port now); or, frozen over one the GPU
          // formed, the port is lost since
          <span className="hud-warn" data-tip={notice.tip}>
            {notice.text}
          </span>
        ) : null}
      </div>
      {!strip && viewLine ? (
        <div className="hud-box hud-br" ref={bottomRightRef}>
          {viewLine}
        </div>
      ) : null}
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
      score: (h.hud?.tutorView ?? h.hud?.view)?.score ?? 0,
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
