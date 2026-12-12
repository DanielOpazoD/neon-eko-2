import { useCallback, useRef, useState } from 'react';
import { useSimStore } from '@/app/store';
import type { FrameAcquisition, SimOutput } from '@/simulator/core/protocol';
import {
  acquisitionSettingsKey,
  colorAcquisitionKey,
  patientKey,
  probeKey,
} from '@/simulator/core/acquisitionKeys';
import { colorBoxCheck, colorContactReader, ColorBoxMonitor, expandedColorBox, LateralColorFraming } from './colorBoxFeedback';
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
type Notice = { key: string; edges: number; sector: SimOutput['sector']; fit: ColorBoxSample['angles'] };

export function useColorBoxFeedback() {
  const [notice, setNotice] = useState<Notice | null>(null);
  const current = useRef<Notice | null>(null);
  const reader = useRef<ReturnType<typeof colorContactReader> | null>(null);
  const monitor = useRef<ColorBoxMonitor | null>(null);
  const framing = useRef<LateralColorFraming | null>(null);
  const still = useRef('');
  const inspect = useCallback((canvas: HTMLCanvasElement, frame: SimOutput) => {
    const s = useSimStore.getState(),
      a = frame.acquisition;
    let next: Notice | null = null;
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
      setNotice(next);
    }
  }, []);
  return { notice, inspect };
}

export function ColorBoxNotice({ notice }: { notice: Notice }) {
  const visible = useSimStore(
    (s) =>
      s.modality === 'color' && s.mode !== 'exam' && !s.ui.reviewMode && acquisitionKey(s) === notice.key,
  );
  const frozen = useSimStore((s) => s.frozen);
  if (!visible) return null;
  const s = useSimStore.getState();
  const shownEdges = notice.edges & 1 || notice.edges & 2 || notice.edges;
  const fit = !(shownEdges & 3) && notice.fit;
  const change = fit || expandedColorBox(shownEdges, s.color, notice.sector, s.settings.frequencyMHz);
  const edge = notice.edges & 1 ? 'profundo' : notice.edges & 2 ? 'cercano' : 'lateral';
  function expand() {
    const now = useSimStore.getState();
    if (!change || now.mode === 'exam' || now.modality !== 'color' || acquisitionKey(now) !== notice.key)
      return;
    if (now.frozen) now.toggleFreeze();
    now.setColor(change);
  }
  // one button, no sentence: the reason is its tooltip and is read by screen readers
  const reason = `El flujo llega al borde ${edge} de la caja.`;
  return (
    <div className="color-box-notice">
      <span role="status" className="ao-sr">
        {reason}
      </span>
      {change ? (
        <button type="button" onClick={expand} title={reason}>
          {frozen ? 'Ampliar caja en directo' : fit ? 'Reencuadrar caja' : 'Ampliar caja'}
        </button>
      ) : (
        <small title={reason}>Caja al límite: recolócala</small>
      )}
    </div>
  );
}
