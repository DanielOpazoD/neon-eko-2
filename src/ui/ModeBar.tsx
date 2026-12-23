import { useEffect, useRef } from 'react';
import { useSlidingPill } from './useSlidingPill';
import { reviewableCineFirst, useHudStore, useSimStore } from '@/app/store';
import { useShallow } from 'zustand/shallow';
import { examClosed, modePolicy } from '@/app/modePolicy';
import { captureCurrentStudyStill } from '@/app/studyCapture';
import { activeChamberPhasePair, phaseButtonCue } from './ChamberPhaseBar';
import { ImageQuickBar } from './ImageQuickBar';
import {
  IconCamera,
  IconChevronRight,
  IconGallery,
  IconPause,
  IconPlay,
  IconTorso,
} from './icons';
import type { SimOutput } from '@/simulator/core/protocol';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { MODALITY_LIST, toggleModalityTarget } from '@/simulator/renderer/modality';

/** Milliseconds per cine step over the reviewable cine window, or null when < 2 frames are reviewable. */
export function cinePlaybackFrameMs(
  hud: Pick<SimOutput, 'cineLength' | 'cineFirst' | 'cineWindow'>,
  speed: 0.25 | 0.5 | 1,
): number | null {
  const reviewable = 1 - reviewableCineFirst(hud);
  if (reviewable < 2) return null;
  const spanS = hud.cineWindow.endS - (hud.cineWindow.reviewStartS ?? hud.cineWindow.startS);
  return (1000 * Math.max(0.1, spanS)) / (reviewable - 1) / speed;
}

const PRIMARY_MODES = MODALITY_LIST.filter((m) => m.id !== 'cmm');

/**
 * Pure acquisition bottom bar: the 6 daily modalities (CMM on demand via Shift+M / Ajustes),
 * Freeze, Store, compact cine playback when frozen, and Torso 3D toggle.
 * Class mode (F) and secondary menus live inside the single «☰» menu in TopBar.
 */
export function ModeBar({ onShowStudy }: { onShowStudy: () => void }) {
  const s = useSimStore(
    useShallow((st) => ({
      closed: examClosed(st),
      captureCount: st.captures.length,
      frozen: st.frozen,
      modality: st.modality,
      setModality: st.setModality,
      setUi: st.setUi,
      toggleFreeze: st.toggleFreeze,
      showTorso: st.ui.showTorso,
      minimal: st.ui.minimal,
      workerMode: st.workerMode,
    })),
  );
  // what the last store did, from the button or the K key
  const sessionEpoch = useSimStore((st) => st.sessionEpoch);
  const storeFeedback = useHudStore((h) => (h.storeFlash?.epoch === sessionEpoch ? h.storeFlash.result : null));
  const feedbackText =
    storeFeedback === 'saved'
      ? 'Imagen guardada'
      : storeFeedback === 'duplicate'
        ? 'Ya guardada'
        : storeFeedback === 'full'
          ? 'Estudio lleno'
          : null;
  const onStore = () => {
    if (!s.closed) captureCurrentStudyStill();
  };
  const visibleModes = s.modality === 'cmm' ? MODALITY_LIST : PRIMARY_MODES;
  const segRef = useRef<HTMLDivElement>(null);
  const pill = useSlidingPill(segRef, s.modality);
  return (
    <div className={`modebar${s.frozen ? ' frozen' : ''}`} role="toolbar" aria-label="Modalidades y cine">
      <div className="seg-bar" role="group" aria-label="Modalidad" ref={segRef}>
        {pill && <span className="seg-pill accent" style={pill} aria-hidden="true" />}
        {visibleModes.map((m) => (
          <button
            key={m.id}
            className={s.modality === m.id ? 'active' : ''}
            data-tour={m.id === 'color' ? 'color' : m.id === 'pw' ? 'pw' : undefined}
            data-tip={m.id !== '2d' && s.modality === m.id ? `${m.name} · volver a 2D` : m.name}
            data-tip-key={m.key.replace('Shift+', '⇧')}
            onClick={() => s.setModality(toggleModalityTarget(s.modality, m.id))}
            aria-pressed={s.modality === m.id}
            disabled={s.closed}
          >
            {m.label}
          </button>
        ))}
      </div>
      <div className="sep" />
      <button
        className={`freeze-btn${s.frozen ? ' active' : ''}`}
        data-tour="freeze"
        onClick={() => s.toggleFreeze()}
        data-tip={
          s.closed
            ? 'Examen finalizado: la imagen queda congelada'
            : s.frozen
              ? 'Reanudar adquisición en vivo'
              : 'Congelar la imagen'
        }
        data-tip-key={s.closed ? undefined : 'Espacio'}
        aria-pressed={s.frozen}
        disabled={s.closed}
      >
        <i className="run-dot" aria-hidden="true" />
        {s.frozen ? 'Reanudar' : 'Congelar'}
      </button>
      <button
        type="button"
        className={`store-btn${storeFeedback === 'saved' ? ' saved' : ''}`}
        onClick={onStore}
        disabled={s.closed}
        data-tip={
          s.closed
            ? 'Examen finalizado: no se pueden guardar más capturas'
            : 'Guardar imagen actual en el estudio e informe'
        }
        data-tip-key={s.closed ? undefined : 'K'}
        data-flash={storeFeedback ?? undefined}
        aria-label="Guardar imagen en el estudio"
      >
        <IconCamera size={14} />
        <span className="btn-label">{feedbackText ?? 'Guardar'}</span>
      </button>
      <span className="visually-hidden" role="status" aria-live="polite">
        {feedbackText ?? ''}
      </span>
      {s.captureCount > 0 && (
        <button type="button" className="store-btn" onClick={onShowStudy}
          data-tip="Ver las imágenes y mediciones de este estudio">
          <IconGallery size={14} />
          <span className="btn-label">Capturas</span> <span className="store-badge">{s.captureCount}</span>
        </button>
      )}
      {s.frozen ? <CineControls /> : <ImageQuickBar docked />}
      <span className="spacer" style={{ flex: 1 }} />
      <button
        onClick={() => s.setUi({ showTorso: !s.showTorso })}
        className={`icon-btn${s.showTorso ? ' active' : ''}`}
        aria-label="Torso 3D"
        data-tip={
          s.minimal
            ? undefined
            : s.showTorso
              ? 'Oculta torso, corte y guía (imagen más grande)'
              : 'Muestra torso, corte y guía'
        }
        data-tip-key={s.minimal ? undefined : 'H'}
        aria-pressed={s.showTorso}
        disabled={s.minimal}
      >
        <IconTorso />
      </button>
      {s.workerMode === 'inline' && (
        <span
          className="small modebar-status"
          data-tip="La simulación corre en el hilo de la interfaz: puede ir más lenta"
        >
          Sin worker
        </span>
      )}
    </div>
  );
}

/** Mounted only while frozen so live ModeBar never subscribes to high-frequency HUD ticks. */
function CineControls() {
  const s = useSimStore(
    useShallow((st) => ({
      cineOffset: st.cineOffset,
      cineSpeed: st.cineSpeed,
      mode: st.mode,
      measurements: st.measurements,
      activeMeasurementId: st.activeMeasurementId,
      cinePlaying: st.cinePlaying,
      modality: st.modality,
      phaseMarks: st.phaseMarks,
      jumpCinePhase: st.jumpCinePhase,
      setCineOffset: st.setCineOffset,
      setCineSpeed: st.setCineSpeed,
    })),
  );
  const hud = useHudStore((h) => h.hud);
  if (!hud || hud.cineLength < 1) return null;
  // over a frozen strip, only the frames the strip shows (`SimOutput.cineFirst`)
  const first = reviewableCineFirst(hud);
  const offset = Math.max(first, Math.min(0, s.cineOffset));
  const reviewable = 1 - first;
  const current = offset - first + 1;
  const spanS = hud.cineWindow.endS - (hud.cineWindow.reviewStartS ?? hud.cineWindow.startS);
  const showView = modePolicy(s.mode).showViewFeedback;
  const pair = activeChamberPhasePair(s.measurements, hud, showView);
  // the armed measurement's phase, while the frame is outside it: an outline on the button that jumps there
  const cue = phaseButtonCue(
    s.activeMeasurementId ? getMeasurementSpec(s.activeMeasurementId) : undefined,
    {
      phase: hud.phase,
      modality: hud.acquisition?.modality ?? s.modality,
      marks: hud.acquisition?.phaseMarks ?? s.phaseMarks,
      playing: s.cinePlaying,
    },
    showView,
  );
  // with the outline on, the button jumps by phase: a chamber pair's traced frame may itself be outside the window
  const edPair = cue === 'ed' ? null : pair;
  const esPair = cue === 'es' ? null : pair;
  return (
    <div className="cine" role="group" aria-label="Revisión del cine">
      <CinePlay length={reviewable} spanS={spanS} speed={s.cineSpeed} />
      <button
        type="button"
        className={`cine-chip cine-phase${pair?.activePhase === 'ed' ? ' active' : ''}${cue === 'ed' ? ' cue' : ''}`}
        aria-label="Ir a telediástole"
        aria-pressed={pair ? pair.activePhase === 'ed' : undefined}
        data-tip={
          edPair
            ? `Saltar a telediástole (${edPair.edLabel})`
            : 'Saltar a telediástole (TD · onda R)'
        }
        disabled={reviewable < 2}
        onClick={() =>
          edPair ? s.jumpCinePhase('ed', edPair.ed.frameId, true) : s.jumpCinePhase('ed')
        }
      >
        TD
      </button>
      <button
        type="button"
        className={`cine-chip cine-phase${pair?.activePhase === 'es' ? ' active' : ''}${cue === 'es' ? ' cue' : ''}`}
        aria-label="Ir a telesístole"
        aria-pressed={pair ? pair.activePhase === 'es' : undefined}
        data-tip={
          esPair
            ? `Saltar a telesístole (${esPair.esLabel})`
            : 'Saltar a telesístole (TS · volumen mínimo VI)'
        }
        disabled={reviewable < 2}
        onClick={() =>
          esPair ? s.jumpCinePhase('es', esPair.es.frameId, true) : s.jumpCinePhase('es')
        }
      >
        TS
      </button>
      <button type="button" className="icon-btn cine-step" aria-label="Cuadro anterior" data-tip="Cuadro anterior"
        disabled={offset <= first} onClick={() => s.setCineOffset(offset - 1)}>
        <span className="cine-back" aria-hidden="true"><IconChevronRight size={14} /></span>
      </button>
      <input
        type="range"
        aria-label="Cine"
        aria-valuetext={`Cuadro ${current} de ${reviewable}`}
        min={first}
        max={0}
        value={offset}
        disabled={reviewable < 2}
        onChange={(e) => s.setCineOffset(Number(e.target.value))}
      />
      <button type="button" className="icon-btn cine-step" aria-label="Cuadro siguiente" data-tip="Cuadro siguiente"
        disabled={offset >= 0} onClick={() => s.setCineOffset(offset + 1)}>
        <IconChevronRight size={14} />
      </button>
      <button
        type="button"
        className="cine-chip"
        aria-label={`Velocidad del cine ${s.cineSpeed}×`}
        data-tip="Velocidad del bucle (1× / 0.5× / 0.25×)"
        onClick={() => s.setCineSpeed(s.cineSpeed === 1 ? 0.5 : s.cineSpeed === 0.5 ? 0.25 : 1)}
      >
        {s.cineSpeed}×
      </button>
      <span className="small cine-read">{current}/{reviewable}</span>
    </div>
  );
}

/** Replays the frozen cine loop at the selected playback speed. */
function CinePlay({
  length,
  spanS,
  speed,
}: {
  length: number;
  spanS: number;
  speed: 0.25 | 0.5 | 1;
}) {
  const playing = useSimStore((st) => st.cinePlaying);
  const setPlaying = useSimStore((st) => st.setCinePlaying);
  const stepCine = useSimStore((st) => st.stepCine);
  useEffect(() => {
    if (!playing) return;
    if (length < 2) {
      setPlaying(false);
      return;
    }
    const frameMs = (1000 * Math.max(0.1, spanS)) / (length - 1) / speed;
    const id = setInterval(stepCine, frameMs);
    return () => clearInterval(id);
  }, [playing, length, spanS, speed, stepCine, setPlaying]);
  return (
    <button
      className={`icon-btn${playing ? ' active' : ''}`}
      aria-label={playing ? 'Pausar el cine' : 'Reproducir el cine'}
      aria-pressed={playing}
      data-tip={playing ? 'Pausar el cine' : 'Reproducir el cine'}
      disabled={length < 2}
      onClick={() => setPlaying(!playing)}
    >
      {playing ? <IconPause size={13} /> : <IconPlay size={13} />}
    </button>
  );
}
