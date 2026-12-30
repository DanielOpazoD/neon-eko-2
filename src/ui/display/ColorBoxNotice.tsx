import { PISA, pisaDirection, pisaEligible, pisaTargetFor, type PisaTarget } from '@/clinical/pisa';
import { useCallback, useMemo, useRef, useState } from 'react';
import { useShallow } from 'zustand/shallow';
import { examClosed, modePolicy } from '@/app/modePolicy';
import { useHudStore, useSimStore, type SimStore } from '@/app/store';
import { PISA_VA_MAX_CMPS, PISA_VA_MIN_CMPS } from '@/app/store/acquisitionSlice';
import { colorPisaAliasingVelocityMps } from '@/clinical/formulas';
import { acquisitionLimits } from '@/simulator/core/acquisitionInput';
import {
  acquisitionSettingsKey,
  colorAcquisitionKey,
  patientModelKey,
  probeKey,
  resolveFrozenColorSettings,
} from '@/simulator/core/acquisitionKeys';
import type { FrameAcquisition, SimOutput } from '@/simulator/core/protocol';
import type { ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import { inWindow, phaseWindow, type PhaseMarks } from '@/simulator/measurements/phaseWindow';
import { windowFromSkin } from '@/simulator/windows/skinWindow';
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
  'caseId' | 'sessionEpoch' | 'anatomy' | 'probe' | 'patient' | 'windowDifficulty' | 'settings' | 'color'
>;
function acquisitionKey(s: Controls, ignoreAngularBox = false) {
  return [
    s.caseId,
    s.sessionEpoch,
    s.anatomy,
    probeKey(s.probe),
    patientModelKey(s),
    acquisitionSettingsKey(s.settings),
    colorAcquisitionKey(ignoreAngularBox ? { ...s.color, boxThetaMinRad: 0, boxThetaMaxRad: 0 } : s.color),
    s.color.palette,
    s.color.showVariance,
  ].join('|');
}

type BoxNotice = { key: string; edges: number; sector: SimOutput['sector']; fit: ColorBoxSample['angles'] };
export type Notice = { box: BoxNotice | null; pisa: boolean };

/** Whether `phase` lies within the systolic ejection window used for MR PISA grading. */
export function isSystolicPisaFrame(
  phase: number,
  marks: PhaseMarks | null | undefined,
): boolean {
  return isPisaFrame('mr', phase, marks);
}

export function isPisaFrame(target: PisaTarget, phase: number, marks: PhaseMarks | null | undefined): boolean {
  const w = marks ? phaseWindow(PISA[target].phase, marks) : null;
  if (w) return inWindow(phase, w.lo, w.hi);
  const p = ((phase % 1) + 1) % 1;
  return target === 'ar' ? p >= 0.42 : p >= 0.06 && p <= 0.42;
}

export function pisaVaOutOfRange(target: PisaTarget, vaCmS: number): boolean {
  if (target === 'tr') return vaCmS < 28 || vaCmS > 35;
  if (target === 'ar') return vaCmS < 35 || vaCmS > 40;
  return vaCmS > PISA_VA_MAX_CMPS || vaCmS < PISA_VA_MIN_CMPS;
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
  target: PisaTarget;
  vaCmS: number;
  vaOutOfRange: boolean;
  canAdjust: boolean;
  hint: string | null;
}

/**
 * Single source of truth for the discreet PISA HUD pill over Color Doppler (shared by both
 * `useColorBoxFeedback` and `ColorBoxNotice`).
 * - Shown ONLY when effective modality is `'color'` and a PISA caliper is armed
 *   or a valve is prepared (explicitly activated via «Preparar PISA», never from passive baseline shifts).
 * - Obeys blind exam rules strictly: in exam mode (`!showViewFeedback`), returns only a neutral
 *   `Va` readout when a caliper is armed, never phase/neck hints or adjust actions.
 */
export function derivePisaCue(
  s: Pick<
    SimStore,
    | 'mode'
    | 'examFinished'
    | 'modality'
    | 'frozen'
    | 'color'
    | 'pisaPrepared'
    | 'settings'
    | 'spectral'
    | 'gateDepthCm'
    | 'activeMeasurementId'
    | 'phaseMarks'
    | 'ui'
  > & Partial<Pick<SimStore, 'pisaTarget' | 'targetViewId' | 'probe'>>,
  hud: Pick<SimOutput, 'frozen' | 'acquisition' | 'phase' | 'mitralNeck' | 'aorticNeck' | 'tricuspidNeck'> &
    Partial<Pick<SimOutput, 'view'>> | null | undefined,
): PisaCueState | null {
  if (s.ui.reviewMode) return null;
  const frozenAcq = s.frozen && hud?.frozen ? hud.acquisition : undefined;
  const effectiveModality = frozenAcq ? frozenAcq.modality : s.modality;
  if (effectiveModality !== 'color') return null;

  const armed = pisaTargetFor(s.activeMeasurementId);
  const showFeedback = modePolicy(s.mode).showViewFeedback;
  const target = armed ?? (showFeedback ? s.pisaTarget ?? (s.pisaPrepared ? 'mr' : null) : null);
  if (!target) return null;
  const effective = effectiveColorForPisa(s, hud);
  if (!showFeedback) {
    // Blind exam: never consult hidden view classification; derive AR convergence direction
    // purely from the examinee's own physical probe skin window.
    const probe = frozenAcq?.probe ?? s.probe;
    const examDir: 1 | -1 = target === 'ar'
      ? (probe && windowFromSkin(probe.u, probe.v) === 'parasternal' ? -1 : 1)
      : -1;
    const vaCmS = Math.round(colorPisaAliasingVelocityMps(effective, target, examDir) * 100);
    return { target, vaCmS, vaOutOfRange: false, canAdjust: false, hint: null };
  }
  const view = hud?.view?.bestViewId ?? s.targetViewId;
  if (!armed && view && !pisaEligible(target, view)) return null;
  const vaCmS = Math.round(colorPisaAliasingVelocityMps(effective, target, pisaDirection(target, view)) * 100);

  const vaOutOfRange = pisaVaOutOfRange(target, vaCmS);
  let hint: string | null = null;
  if (s.frozen && hud?.frozen && armed) {
    const marks = hud.acquisition?.phaseMarks ?? s.phaseMarks;
    const neck = target === 'ar' ? hud.aorticNeck : target === 'tr' ? hud.tricuspidNeck : hud.mitralNeck;
    if (!isPisaFrame(target, hud.phase, marks)) {
      hint = `Selecciona un cuadro ${target === 'ar' ? 'diastólico' : 'mesosistólico'} con convergencia visible`;
    } else if (neck === null) {
      hint = `Sin cuello ${target === 'ar' ? 'aórtico' : target === 'tr' ? 'tricuspídeo' : 'mitral'} visible en este cuadro`;
    }
  }
  return { target, vaCmS, vaOutOfRange, canAdjust: vaOutOfRange && !examClosed(s) && (!view || pisaEligible(target, view)), hint };
}

/** Primitive frozen-frame key so `useColorBoxFeedback` stays silent on 60 Hz live frames and re-evaluates on frozen scale/view/modality changes. */
export function frozenPisaFeedbackKey(
  hud: Pick<SimOutput, 'frozen' | 'acquisition' | 'view'> | null | undefined,
): string {
  if (!hud?.frozen) return '';
  const a = hud.acquisition;
  return `${a?.modality ?? ''}:${a?.color?.scaleMps ?? ''}:${hud.view?.bestViewId ?? ''}`;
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

  const frameKey = useHudStore(h => h.hud?.frozen ? frozenPisaFeedbackKey(h.hud) : h.hud?.view?.bestViewId);
  const pisaVisible = useSimStore((s) => {
    void frameKey;
    return derivePisaCue(s, useHudStore.getState().hud) !== null;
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
      windowDifficulty: st.windowDifficulty,
      mode: st.mode,
      examFinished: st.examFinished,
      modality: st.modality,
      frozen: st.frozen,
      color: st.color,
      pisaPrepared: st.pisaPrepared,
      pisaTarget: st.pisaTarget,
      targetViewId: st.targetViewId,
      settings: st.settings,
      spectral: st.spectral,
      gateDepthCm: st.gateDepthCm,
      activeMeasurementId: st.activeMeasurementId,
      phaseMarks: st.phaseMarks,
      ui: st.ui,
    })),
  );
  const showFeedback = modePolicy(s.mode).showViewFeedback;
  const frozenHud = useHudStore(
    useShallow((h) =>
      h.hud?.frozen
        ? {
            frozen: true as const,
            phase: h.hud.phase,
            mitralNeck: h.hud.mitralNeck,
            aorticNeck: h.hud.aorticNeck,
            tricuspidNeck: h.hud.tricuspidNeck,
            view: showFeedback ? h.hud.view : undefined,
            acquisition: h.hud.acquisition,
            acqScaleMps: h.hud.acquisition?.color?.scaleMps ?? null,
            acqModality: h.hud.acquisition?.modality ?? null,
            viewId: showFeedback ? (h.hud.view?.bestViewId ?? null) : null,
          }
        : null,
    ),
  );

  const box = notice?.box ?? null;
  const boxVisible =
    box !== null &&
    s.modality === 'color' &&
    s.mode !== 'exam' &&
    !s.ui.reviewMode &&
    acquisitionKey(s) === box.key;
  const liveView = useHudStore(h => showFeedback && !s.frozen && (s.pisaTarget || pisaTargetFor(s.activeMeasurementId))
    ? h.hud?.view?.bestViewId : null);
  const pisaCue = derivePisaCue(liveView ? { ...s, targetViewId: liveView } : s, frozenHud);
  const targetVa = pisaCue && Math.round(100 * PISA[pisaCue.target].va);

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
            {pisaCue.target === 'mr' ? 'PISA' : `PISA ${PISA[pisaCue.target].label}`} · Va {pisaCue.vaCmS} cm/s
          </span>
          {pisaCue.canAdjust && (
            <button
              type="button"
              className="pisa-notice-btn"
              onClick={() => useSimStore.getState().preparePisa(useHudStore.getState().hud, pisaCue.target)}
              title={`Desplazar línea base para PISA (Va ≈ ${targetVa} cm/s)`}
            >
              Ajustar Va (~{targetVa} cm/s)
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
