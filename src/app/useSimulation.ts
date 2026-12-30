import { useEffect, useRef } from 'react';
import { SimClient } from '@/simulator/core/client';
import type { SimInput, SimOutput } from '@/simulator/core/protocol';
import { imageAnatomyLabelsOn, useSimStore } from './store';
import { modePolicy, screenInMode } from './modePolicy';
import { loadCaseById } from '@/cases';
import { frameBus } from './frameBus';

/**
 * Drives the simulator from store subscriptions: snapshots the store into a SimInput, sends it,
 * and publishes outputs back (the HUD state). The heavy work happens in the worker, and
 * requestAnimationFrame runs only while a preset probe animation is active.
 */
export function useSimulation(
  displaySize: { width: number; height: number },
  onFrame: (out: SimOutput) => void,
): void {
  const clientRef = useRef<SimClient | null>(null);
  const sizeRef = useRef(displaySize);
  const onFrameRef = useRef(onFrame);
  const caseId = useSimStore((s) => s.caseId);
  // the case the client last loaded: the mount loads it, and the case effect only reloads a different one (decision
  // 172; both loaded it at start, and the worker built the first core twice)
  const loadedCaseRef = useRef<string | null>(null);
  useEffect(() => {
    sizeRef.current = displaySize;
    clientRef.current?.send(buildInput(displaySize));
  }, [displaySize]);
  useEffect(() => {
    onFrameRef.current = onFrame;
  }, [onFrame]);

  useEffect(() => {
    const store = useSimStore.getState();
    const client = new SimClient({
      onFrame: (out) => {
        onFrameRef.current(out);
      },
      // the store keeps the ready only for its own case (`caseReady`)
      onReady: (truth, caseId, phaseMarks, lvLengthCm) =>
        useSimStore
          .getState()
          .caseReady({ truth, caseId, phaseMarks, lvLengthCm, workerMode: client.mode }),
      onTruth: (truth, caseId) => {
        const s = useSimStore.getState();
        if (s.caseId === caseId) s.setTruth(truth);
      },
      onError: (m) => useSimStore.getState().setError(m),
    });
    clientRef.current = client;
    frameBus.recycle = (b) => client.recycle(b);
    frameBus.request = (req, signal) => client.request(req, undefined, signal);
    const caseDef = loadCaseById(store.caseId);
    loadedCaseRef.current = store.caseId;
    void client.loadCase(caseDef, buildInput(sizeRef.current));
    // Inputs are pushed on simulation-relevant store changes (ignoring fpsUi/HUD-only updates).
    const push = () => client.send(buildInput(sizeRef.current));
    let raf = 0;
    let disposed = false;
    const ensurePresetAnimLoop = () => {
      if (!disposed && raf === 0 && useSimStore.getState().presetAnim !== null) {
        raf = requestAnimationFrame(stepPresetAnim);
      }
    };
    const stepPresetAnim = (now: number) => {
      raf = 0;
      if (disposed) return;
      const s = useSimStore.getState();
      if (s.presetAnim === null) return;
      s.tickPresetAnimation(now);
      ensurePresetAnimLoop();
    };
    const unsub = useSimStore.subscribe((next, prev) => {
      if (next.presetAnim !== prev.presetAnim) {
        if (next.presetAnim !== null) {
          ensurePresetAnimLoop();
        } else if (raf !== 0) {
          cancelAnimationFrame(raf);
          raf = 0;
        }
      }
      if (
        next.probe === prev.probe &&
        next.patient === prev.patient &&
        next.windowDifficulty === prev.windowDifficulty &&
        next.settings === prev.settings &&
        next.presetFrequency === prev.presetFrequency &&
        next.modality === prev.modality &&
        next.frozen === prev.frozen &&
        next.cineOffset === prev.cineOffset &&
        next.color === prev.color &&
        next.spectral === prev.spectral &&
        next.cursorThetaRad === prev.cursorThetaRad &&
        next.gateDepthCm === prev.gateDepthCm &&
        next.anatomicalMmode === prev.anatomicalMmode &&
        next.quality === prev.quality &&
        next.rendererBackend === prev.rendererBackend &&
        next.anatomy === prev.anatomy &&
        next.imageFormation === prev.imageFormation &&
        next.artifactLab === prev.artifactLab &&
        next.activeTool === prev.activeTool &&
        next.activeMeasurementId === prev.activeMeasurementId &&
        next.mode === prev.mode &&
        next.sessionEpoch === prev.sessionEpoch &&
        next.targetViewId === prev.targetViewId &&
        next.ui === prev.ui
      ) {
        return;
      }
      push();
    });
    const safety = setInterval(() => {
      if (!document.hidden) push();
    }, 500);
    // a hidden tab pauses the simulator and a visible one wakes it (`SimInput.paused`)
    document.addEventListener('visibilitychange', push);
    ensurePresetAnimLoop();
    return () => {
      disposed = true;
      if (raf !== 0) {
        cancelAnimationFrame(raf);
        raf = 0;
      }
      clearInterval(safety);
      document.removeEventListener('visibilitychange', push);
      unsub();
      client.dispose();
      clientRef.current = null;
      loadedCaseRef.current = null;
    };
  }, []);

  useEffect(() => {
    const client = clientRef.current;
    if (!client || loadedCaseRef.current === caseId) return;
    loadedCaseRef.current = caseId;
    void client.loadCase(loadCaseById(caseId), buildInput(sizeRef.current));
  }, [caseId]);
}

export function buildInput(display: { width: number; height: number }): SimInput {
  const s = useSimStore.getState();
  return {
    probe: s.probe,
    patient: s.patient,
    windowDifficulty: s.mode === 'exam' ? 'case' : s.windowDifficulty,
    settings: s.settings,
    neuralRealism: s.ui.neuralRealism,
    neuralStyle: s.ui.neuralStyle,
    modality: s.modality,
    frozen: s.frozen,
    cineOffset: s.cineOffset,
    color: s.color,
    spectral: s.spectral,
    cursorThetaRad: s.cursorThetaRad,
    gateDepthCm: s.gateDepthCm,
    anatomicalMmode: s.anatomicalMmode,
    quality: s.quality,
    display,
    rendererBackend: s.rendererBackend,
    anatomy: s.anatomy,
    imageFormation: s.imageFormation,
    artifactOverrides: s.artifactLab,
    // the anatomy pills name the inferolateral wall from the segment channel (`imageAnatomyIds`) and need the structure
    // map to be drawn at all; on the GPU path the segments cost a second readback every frame, as the segment overlay
    needSegments:
      s.ui.imageSegments ||
      s.ui.navSegments ||
      s.ui.segmentsOpen ||
      s.ui.reviewMode ||
      imageAnatomyLabelsOn(s),
    needFrozenHeart: s.frozen && modePolicy(s.mode).navigatorAnatomy,
    needStructure:
      s.frozen ||
      imageAnatomyLabelsOn(s) ||
      s.ui.reviewMode ||
      s.activeTool !== 'none' ||
      s.activeMeasurementId !== null ||
      (!s.ui.minimal && s.ui.showTorso && !s.ui.railMini && modePolicy(s.mode).navigatorAnatomy),
    sessionEpoch: s.sessionEpoch,
    // Guided mode only: free practice also records the last preset pressed as its target, which must not pin the hints
    hintViewId: s.mode === 'guided' ? s.targetViewId : null,
    // nobody is looking at the scanner: the report, the references, or a hidden tab
    paused:
      screenInMode(s.ui.screen, s.mode) !== 'simulator' ||
      (typeof document !== 'undefined' && document.hidden),
  };
}
