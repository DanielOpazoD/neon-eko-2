import { useCallback, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { useShallow } from 'zustand/shallow';
import { examClosed, modePolicy } from '@/app/modePolicy';
import { useHudStore, useSimStore, type SimStore } from '@/app/store';
import {
  PISA_VA_MAX_CMPS,
  PISA_VA_MIN_CMPS,
  preparePisaState,
} from '@/app/store/acquisitionSlice';
import { colorPisaAliasingVelocityMps } from '@/clinical/formulas';
import { acquisitionLimits } from '@/simulator/core/acquisitionInput';
import {
  acquisitionSettingsKey,
  colorAcquisitionKey,
  patientKey,
  probeKey,
  resolveFrozenColorSettings,
} from '@/simulator/core/acquisitionKeys';
import type { FrameAcquisition, SimOutput } from '@/simulator/core/protocol';
import type { ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import { inWindow, phaseWindow, type PhaseMarks } from '@/simulator/measurements/phaseWindow';
import {
  colorBoxCheck,
  colorContactReader,
  ColorBoxMonitor,
  expandedColorBox,
  LateralColorFraming,
} from './colorBoxFeedback';
import type { ColorBoxSample } from './colorBoxFeedback';

type Controls = Pick<
  FrameAcquisition,
  'caseId' | 'sessionEpoch' | 'anatomy' | 'probe' | 'patient' | 'settings' | 'color'
>;
function acquisitionKey(s: Controls, ignoreAngularBox = false) {
  return [
    s.caseId,
    s.sessionEpoch,
    s.anatomy,
    probeKey(s.probe),
    patientKey(s.patient),
    acquisitionSettingsKey(s.settings),
    colorAcquisitionKey(ignoreAngularBox ? { ...s.color, boxThetaMinRad: 0, boxThetaMaxRad: 0 } : s.color),
    s.color.palette,
    s.color.showVariance,
  ].join('|');
}

type BoxNotice = { key: string; edges: number; sector: SimOutput['sector']; fit: ColorBoxSample['angles'] };
export type Notice = { box: BoxNotice | null; pisa: boolean };

let pisaPreparedEpoch = -1;
const pisaListeners = new Set<() => void>();
function emitPisaPrepared() {
  for (const l of pisaListeners) l();
}
function subscribePisaPrepared(cb: () => void) {
  pisaListeners.add(cb);
  return () => {
    pisaListeners.delete(cb);
  };
}
function getPisaPreparedEpoch() {
  return pisaPreparedEpoch;
}

/** Reset session-local PISA prepared marker (for tests). */
export function resetPisaPrepared(): void {
  if (pisaPreparedEpoch !== -1) {
    pisaPreparedEpoch = -1;
    emitPisaPrepared();
  }
}

/**
 * One-click «Preparar PISA» action: shifts Color baseline to Va ≈ 38 cm/s (live or frozen postprocess)
 * and ensures mitral ROI coverage when live on PISA views. No-op in exam mode or closed exams.
 */
export function preparePisa(): boolean {
  const cur = useSimStore.getState();
  const next = preparePisaState(cur, useHudStore.getState().hud);
  if (!next) return false;
  useSimStore.setState(next);
  if (pisaPreparedEpoch !== next.sessionEpoch) {
    pisaPreparedEpoch = next.sessionEpoch;
    emitPisaPrepared();
  }
  return true;
}

/** Whether `phase` lies within the systolic ejection window used for MR PISA grading. */
export function isSystolicPisaFrame(
  phase: number,
  marks: PhaseMarks | null | undefined,
): boolean {
  const w = marks ? phaseWindow('systole', marks) : null;
  if (w) return inWindow(phase, w.lo, w.hi);
  const p = ((phase % 1) + 1) % 1;
  return p >= 0.06 && p <= 0.42;
}

/** Effective Color Doppler settings driving the displayed PISA aliasing boundary (live PRF limit or frozen postprocess). */
export function effectiveColorForPisa(
  s: Pick<SimStore, 'color' | 'frozen' | 'settings' | 'spectral' | 'modality' | 'gateDepthCm'>,
  hud: Pick<SimOutput, 'frozen' | 'acquisition'> | null | undefined,
): ColorSettings {
  if (s.frozen && hud?.frozen && hud.acquisition?.color) {
    return resolveFrozenColorSettings(hud.acquisition.color, s.color);
  }
  const scaleMps = acquisitionLimits(s).color.scaleMps;
  return scaleMps === s.color.scaleMps ? s.color : { ...s.color, scaleMps };
}

export interface PisaCueState {
  vaCmS: number;
  vaOutOfRange: boolean;
  canAdjust: boolean;
  hint: string | null;
}

/**
 * Pure selector for the discreet PISA HUD pill over Color Doppler.
 * Obeys blind exam rules strictly: in exam mode (`!showViewFeedback`), returns only a neutral
 * `Va` readout if `mr-pisa-radius` is already armed, never phase/neck hints or adjust actions.
 */
export function derivePisaCue(
  s: Pick<
    SimStore,
    | 'mode'
    | 'examFinished'
    | 'modality'
    | 'frozen'
    | 'color'
    | 'settings'
    | 'spectral'
    | 'gateDepthCm'
    | 'activeMeasurementId'
    | 'phaseMarks'
    | 'sessionEpoch'
    | 'ui'
  >,
  hud: Pick<SimOutput, 'frozen' | 'acquisition' | 'phase' | 'mitralNeck'> | null | undefined,
  preparedEpoch = pisaPreparedEpoch,
): PisaCueState | null {
  if (s.ui.reviewMode) return null;
  const frozenAcq = s.frozen && hud?.frozen ? hud.acquisition : undefined;
  const effectiveModality = frozenAcq ? frozenAcq.modality : s.modality;
  if (effectiveModality !== 'color') return null;

  const armed = s.activeMeasurementId === 'mr-pisa-radius';
  const showFeedback = modePolicy(s.mode).showViewFeedback;
  const effective = effectiveColorForPisa(s, hud);
  const vaCmS = Math.round(colorPisaAliasingVelocityMps(effective) * 100);
  const vaOutOfRange = vaCmS > PISA_VA_MAX_CMPS || vaCmS < PISA_VA_MIN_CMPS;

  if (!showFeedback) {
    if (!armed) return null;
    return { vaCmS, vaOutOfRange: false, canAdjust: false, hint: null };
  }

  const directedShift = effective.invert ? -effective.baselineShiftMps : effective.baselineShiftMps;
  const baselineShiftedForPisa = directedShift >= 0.05;
  const preparedActive = preparedEpoch === s.sessionEpoch && !vaOutOfRange;
  if (!armed && !baselineShiftedForPisa && !preparedActive) return null;

  let hint: string | null = null;
  if (s.frozen && hud?.frozen && armed) {
    const marks = hud.acquisition?.phaseMarks ?? s.phaseMarks;
    if (!isSystolicPisaFrame(hud.phase, marks)) {
      hint = 'Selecciona un cuadro mesosistólico con convergencia visible';
    } else if (hud.mitralNeck === null) {
      hint = 'Sin cuello mitral visible en este cuadro';
    }
  }

  return {
    vaCmS,
    vaOutOfRange,
    canAdjust: vaOutOfRange && !examClosed(s),
    hint,
  };
}

export function useColorBoxFeedback() {
  const [boxNotice, setBoxNotice] = useState<BoxNotice | null>(null);
  const current = useRef<BoxNotice | null>(null);
  const reader = useRef<ReturnType<typeof colorContactReader> | null>(null);
  const monitor = useRef<ColorBoxMonitor | null>(null);
  const framing = useRef<LateralColorFraming | null>(null);
  const still = useRef('');
  const inspect = useCallback((canvas: HTMLCanvasElement, frame: SimOutput) => {
    const s = useSimStore.getState(),
      a = frame.acquisition;
    let next: BoxNotice | null = null;
    if (
      s.mode !== 'exam' &&
      s.modality === 'color' &&
      a?.modality === 'color' &&
      s.frozen === frame.frozen &&
      a.caseId === s.caseId &&
      a.sessionEpoch === s.sessionEpoch &&
      a.colorTimeS != null
    ) {
      const key = acquisitionKey(a);
      const check = colorBoxCheck(
        {
          colorBoxCustom: s.colorBoxCustom,
          presetAnim: s.presetAnim,
          reviewMode: s.ui.reviewMode,
          targetViewId: s.targetViewId,
        },
        frame.frozen,
        frame.view?.bestViewId,
      );
      if (!check.read) {
        monitor.current = null;
        framing.current = null;
        still.current = '';
      } else if (key === acquisitionKey(s)) {
        reader.current ??= colorContactReader();
        let edges = 0;
        let fit: ColorBoxSample['angles'] = null;
        if (frame.frozen) {
          const id = key + '|' + frame.frameId;
          if (still.current === id) return;
          still.current = id;
          monitor.current = null;
          framing.current = null;
          edges = reader.current(canvas, frame.sector, a.color, a.settings.tintMap).edges;
        } else {
          still.current = '';
          monitor.current ??= new ColorBoxMonitor();
          let sample: ColorBoxSample | undefined;
          edges = monitor.current.observe(key, a.colorTimeS, frame.rrS, () => {
            sample = reader.current!(canvas, frame.sector, a.color, a.settings.tintMap);
            return sample.edges;
          });
          if (!sample) return;
          framing.current ??= new LateralColorFraming();
          fit = framing.current.observe(acquisitionKey(a, true), a.colorTimeS, frame.rrS, sample, edges, a.color, frame.sector.sectorRad);
          if (fit && check.refit) {
            s.fitPresetColorBox(fit);
            edges = 0;
          }
        }
        // Flow that reaches the edge of a box is the rule in a chamber, not a fault: the view's preset box (framed on
        // its anatomy) says nothing, and widening it would cost frame rate. Only a box the learner placed gets the
        // button to widen it.
        if (edges && s.colorBoxCustom) next = { key, edges, sector: frame.sector, fit };
      }
    } else {
      monitor.current = null;
      framing.current = null;
      still.current = '';
    }
    if (current.current?.edges !== next?.edges || current.current?.key !== next?.key ||
        current.current?.fit?.boxThetaMinRad !== next?.fit?.boxThetaMinRad ||
        current.current?.fit?.boxThetaMaxRad !== next?.fit?.boxThetaMaxRad) {
      current.current = next;
      setBoxNotice(next);
    }
  }, []);

  const preparedEpoch = useSyncExternalStore(
    subscribePisaPrepared,
    getPisaPreparedEpoch,
    getPisaPreparedEpoch,
  );
  const frozenModality = useHudStore((h) =>
    h.hud?.frozen ? (h.hud.acquisition?.modality ?? null) : null,
  );
  const pisaVisible = useSimStore((s) => {
    if (s.ui.reviewMode) return false;
    const mod = s.frozen && frozenModality ? frozenModality : s.modality;
    if (mod !== 'color') return false;
    const armed = s.activeMeasurementId === 'mr-pisa-radius';
    if (!modePolicy(s.mode).showViewFeedback) return armed;
    if (armed) return true;
    const directedShift = s.color.invert ? -s.color.baselineShiftMps : s.color.baselineShiftMps;
    if (directedShift >= 0.05) return true;
    if (preparedEpoch === s.sessionEpoch) {
      const eff = effectiveColorForPisa(s, s.frozen ? useHudStore.getState().hud : null);
      const vaCmS = Math.round(colorPisaAliasingVelocityMps(eff) * 100);
      return vaCmS >= PISA_VA_MIN_CMPS && vaCmS <= PISA_VA_MAX_CMPS;
    }
    return false;
  });

  const notice = useMemo<Notice | null>(
    () => (boxNotice || pisaVisible ? { box: boxNotice, pisa: pisaVisible } : null),
    [boxNotice, pisaVisible],
  );
  return { notice, inspect };
}

export function ColorBoxNotice({ notice }: { notice?: Notice }) {
  const s = useSimStore(
    useShallow((st) => ({
      caseId: st.caseId,
      sessionEpoch: st.sessionEpoch,
      anatomy: st.anatomy,
      probe: st.probe,
      patient: st.patient,
      mode: st.mode,
      examFinished: st.examFinished,
      modality: st.modality,
      frozen: st.frozen,
      color: st.color,
      settings: st.settings,
      spectral: st.spectral,
      gateDepthCm: st.gateDepthCm,
      activeMeasurementId: st.activeMeasurementId,
      phaseMarks: st.phaseMarks,
      ui: st.ui,
    })),
  );
  const frozenHud = useHudStore(
    useShallow((h) =>
      h.hud?.frozen
        ? {
            frozen: true as const,
            phase: h.hud.phase,
            mitralNeck: h.hud.mitralNeck,
            acquisition: h.hud.acquisition,
          }
        : null,
    ),
  );
  const preparedEpoch = useSyncExternalStore(
    subscribePisaPrepared,
    getPisaPreparedEpoch,
    getPisaPreparedEpoch,
  );

  const box = notice?.box ?? null;
  const boxVisible =
    box !== null &&
    s.modality === 'color' &&
    s.mode !== 'exam' &&
    !s.ui.reviewMode &&
    acquisitionKey(s) === box.key;
  const pisaCue = derivePisaCue(s, frozenHud, preparedEpoch);

  if (!boxVisible && !pisaCue) return null;

  const shownEdges = boxVisible ? box.edges & 1 || box.edges & 2 || box.edges : 0;
  const fit = boxVisible && !(shownEdges & 3) ? box.fit : null;
  const change = boxVisible
    ? fit || expandedColorBox(shownEdges, s.color, box.sector, s.settings.frequencyMHz)
    : null;
  const edge = boxVisible ? (box.edges & 1 ? 'profundo' : box.edges & 2 ? 'cercano' : 'lateral') : '';
  function expand() {
    const now = useSimStore.getState();
    if (!box || !change || now.mode === 'exam' || now.modality !== 'color' || acquisitionKey(now) !== box.key)
      return;
    if (now.frozen) now.toggleFreeze();
    now.setColor(change);
  }
  const reason = `El flujo llega al borde ${edge} de la caja.`;

  return (
    <div className="color-box-notice">
      {pisaCue && (
        <div className="pisa-notice" role="status" aria-live="polite" data-testid="pisa-notice">
          <span className={`pisa-notice-va${pisaCue.vaOutOfRange ? ' warn' : ''}`}>
            PISA · Va {pisaCue.vaCmS} cm/s
          </span>
          {pisaCue.canAdjust && (
            <button
              type="button"
              className="pisa-notice-btn"
              onClick={() => preparePisa()}
              title="Desplazar línea base para PISA (Va ≈ 38 cm/s)"
            >
              Ajustar Va (~38 cm/s)
            </button>
          )}
          {pisaCue.hint && <span className="pisa-notice-hint">{pisaCue.hint}</span>}
        </div>
      )}
      {boxVisible && (
        <>
          <span role="status" className="ao-sr">
            {reason}
          </span>
          {change ? (
            <button type="button" onClick={expand} title={reason}>
              {s.frozen ? 'Ampliar caja en directo' : fit ? 'Reencuadrar caja' : 'Ampliar caja'}
            </button>
          ) : (
            <small title={reason}>Caja al límite: recolócala</small>
          )}
        </>
      )}
    </div>
  );
}
